"""Detached, resumable GPU verification of the BundleSDF route (docs/BUNDLESDF-ROUTE.md §Verification 3).

Per case: generate a synthetic 30 fps RGB-D scene (oracle masks, dense route ingest), then run the
real route stages bundlesdf -> orient -> export, sampling board memory with nvidia-smi and
attributing samples to phases from the native log (startup, tracking, global refinement,
texturing). Writes <root>/summary.json after every case; a rerun skips finished cases (--force
reruns them). Run from server/ with the server venv; never inside an agent:

    python scripts/bundlesdf/verify_route.py --root %TEMP%/scanforge-route-verify
    python scripts/bundlesdf/verify_route.py --root ... --cases debug --refine-steps 50

Cases (all 30 fps, 640x480 RGB, 160x120 depth, no depth noise, oracle masks):
  debug     same_depth_distractor, ~1.5 s (short GPU smoke; use with --refine-steps)
  failskip  debug with three masks shrunk so BundleTrack FAILs them (FAIL-skip smoke)
  scene3    same_depth_distractor, ~3.5 s (Verification 3a: scene-3 content, dense)
  fastturn  turntable_hand, full turn in 3 s (3b: failed at frame 16 under D1/D2)
  mem300    turntable_hand, 300 frames (3c / R7 memory gate)
  mem900    turntable_hand, 900 frames (3c / R7 memory gate)

Pose errors: one rigid alignment (rotation from the calibration rotations, see pose_metrics)
fitted on every third refined keyframe (calibration), errors on all other input frames
(unregistered ones count against registration). "refined" uses only the
valid globally refined poses; "tracking" also counts provisional online tracking poses.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

CASES = {
    "debug": dict(scenario="same_depth_distractor", scan_s=1.0),
    # debug + three mid-scan masks shrunk to a 6x6 patch: BundleTrack marks them Frame.FAIL
    # ("cloud is empty"), exercising upstream FAIL-skip, reason capture and continuation.
    "failskip": dict(scenario="same_depth_distractor", scan_s=1.0, shrink_masks=(24, 25, 26)),
    "scene3": dict(scenario="same_depth_distractor", scan_s=3.0),
    "fastturn": dict(scenario="turntable_hand", scan_s=3.0),
    "mem300": dict(scenario="turntable_hand", scan_s=10.0 - .5),
    "mem900": dict(scenario="turntable_hand", scan_s=30.0 - .5),
    # Diagnostics for the systematic pose/size bias (ROUTE-PROGRESS step 7): full turn without a
    # hand (camera orbits a standing object), and the fast turn with depth at the RGB resolution.
    "orbit": dict(scenario="camera_orbit", scan_s=3.0),
    "fastturn_hd": dict(scenario="turntable_hand", scan_s=3.0, depth_size=(640, 480)),
}
PHASE_MARKER = "SCANFORGE_PHASE"   # scanforge_route.PHASE_MARKER, printed before each phase's setup
PHASES = ("tracking", "global_refinement", "texturing")


def marker_phase(line: str):
    """The phase a native log line opens, or None (only the route patch's explicit markers)."""
    parts = line.strip().split()
    if len(parts) == 2 and parts[0] == PHASE_MARKER and parts[1] in PHASES:
        return parts[1]
    return None


class MemorySampler(threading.Thread):
    """nvidia-smi board memory every `interval` s, tagged with the phase the native log is in.

    Bound to the current attempt: only a route-* work dir created after the sampler was built
    is read, so a retry/--force never starts on the previous attempt's run.log."""

    def __init__(self, job_dir: Path, csv_path: Path, interval=.5):
        super().__init__(daemon=True)
        self.job_dir, self.csv_path, self.interval = job_dir, csv_path, interval
        self.stop = threading.Event()
        self.phase, self.samples, self.offset, self.log = "startup", [], 0, None
        self.previous = set(self._work_dirs())

    def _work_dirs(self):
        return sorted((self.job_dir / "hh/bundlesdf_work").glob("route-*"))

    def _advance_phase(self):
        if self.log is None:
            fresh = [d / "run.log" for d in self._work_dirs() if d not in self.previous and (d / "run.log").exists()]
            if not fresh:
                return
            self.log = max(fresh, key=lambda p: p.stat().st_mtime)
        with self.log.open("rb") as stream:
            stream.seek(self.offset)
            data = stream.read()
        cut = data.rfind(b"\n") + 1   # a partial last line is read again next time
        self.offset += cut
        for line in data[:cut].decode("utf-8", errors="replace").splitlines():
            phase = marker_phase(line)
            if phase and (self.phase not in PHASES or PHASES.index(phase) > PHASES.index(self.phase)):
                self.phase = phase

    def run(self):
        with self.csv_path.open("w", encoding="utf-8") as out:
            out.write("t,memory_used_mib,memory_total_mib,phase\n")
            while not self.stop.is_set():
                try:
                    self._advance_phase()
                    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                    used, total = (float(v) for v in q.stdout.strip().splitlines()[0].split(","))
                    row = (time.time(), used, total, self.phase)
                    self.samples.append(row)
                    out.write(",".join(map(str, row)) + "\n")
                    out.flush()
                except Exception:  # sampling must never kill the run
                    pass
                self.stop.wait(self.interval)

    def summary(self, baseline):
        out = {"baseline_mib": baseline, "samples": len(self.samples), "interval_s": self.interval,
               "note": "board memory incl. desktop/other processes; sampled, not an instantaneous high-water mark"}
        for phase in ["startup", *PHASES, "after_native"]:
            values = [s[1] for s in self.samples if s[3] == phase]
            out[phase] = {"peak_mib": max(values), "peak_over_baseline_mib": max(values) - baseline,
                          "samples": len(values)} if values else None
        out["total_mib"] = self.samples[0][2] if self.samples else None
        return out


def board_memory():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return float(q.stdout.strip().splitlines()[0])
    except Exception:
        return None


def pose_metrics(result, root: Path, input_ids):
    """Held-out pose errors. The alignment rotation comes from the calibration ROTATIONS (method
    "rotations"): Umeyama on camera centres pivots near the cameras on a short arc, so its 1-degree
    rotation slack shows up as ~4 mm object translation error (scene3: 4.3 mm vs 0.6 mm). The
    centre-Umeyama numbers are kept for comparison. scale_free: the similarity scale fitted on
    every registered frame (1.0 = no size bias; >1 = estimated cameras farther from the object)."""
    from scanforge_server.handheld.poses.metrics import fit_pose_similarity, pose_errors
    gt = json.loads((root / "gt/poses.json").read_text())
    truth = {f["id"]: np.array(f["T_CO"]).reshape(4, 4) for f in gt["frames"]}
    refined = [f.id for f in result.component_frames(0)]
    calib = refined[::3]
    evals = [i for i in input_ids if i not in calib and i in truth]
    out = {"split": {"calibration": calib, "eval_count": len(evals), "rule": "every third refined keyframe"},
           "alignment": "rotations (centre-Umeyama under *_umeyama)"}
    tracking = copy.deepcopy(result)
    for f in tracking.frames:
        if not f.valid and f.T_CO is not None and f.component == 0:
            f.valid = True
    for name, res in (("refined", result), ("tracking", tracking)):
        for suffix, method in (("", "rotations"), ("_umeyama", "umeyama")):
            try:
                out[name + suffix] = pose_errors(res, truth, calib, evals, component=0, with_scale=False,
                                                 method=method)["summary"]
            except ValueError as e:
                out[name + suffix] = {"error": str(e)}
        poses = res.poses(0)
        ids = [i for i in poses if i in truth]
        if len(ids) >= 3:
            sim, _ = fit_pose_similarity([poses[i] for i in ids], [truth[i] for i in ids], with_scale=True)
            out[name]["scale_free"] = float(sim.s) if isinstance(out[name], dict) else None
    return out


def geometry_checks(result, root: Path):
    """Mesh vs the GT object (object.ply, incl. the key tab), unclipped and supported, in the GT
    frame via a rigid alignment of ALL refined poses (rotation from rotations). Also how much of
    the GT surface the mesh covers (GT samples within 5 mm)."""
    import open3d as o3d
    import trimesh
    from scipy.spatial import cKDTree
    from scanforge_server.handheld.poses.contract import revision_path
    from scanforge_server.handheld.poses.metrics import fit_pose_similarity
    gt = json.loads((root / "gt/poses.json").read_text())
    truth = {f["id"]: np.array(f["T_CO"]).reshape(4, 4) for f in gt["frames"]}
    poses = result.poses(0)
    ids = [i for i in poses if i in truth]
    sim, _ = fit_pose_similarity([poses[i] for i in ids], [truth[i] for i in ids], with_scale=False, method="rotations")
    obj = trimesh.load(root / "gt/object.ply", force="mesh", process=False)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(obj.vertices, np.float32)), o3d.core.Tensor(np.asarray(obj.faces, np.uint32)))
    samples = obj.sample(50000, seed=0)
    folder = revision_path(root / "job/poses", result.backend["name"], result.revision).parent
    comp = result.component(0)
    support = comp.diagnostics.get("surface_support") or {}
    out = {"alignment": "rigid, all refined poses, rotation from rotations", "surface_support": support}
    for name, rel in (("unclipped", support.get("unclipped") or comp.geometry["file"]), ("product", comp.geometry["file"])):
        mesh = trimesh.load(folder / rel, force="mesh", process=False)
        V = (np.asarray(mesh.vertices) - sim.t) @ sim.R
        d = np.abs(scene.compute_signed_distance(o3d.core.Tensor(V.astype(np.float32))).numpy()) * 1000
        covered = cKDTree(V).query(samples)[0] * 1000 < 5
        out[name] = {"file": rel, "vertices": len(V), "median_mm": float(np.median(d)), "p90_mm": float(np.percentile(d, 90)),
                     "over_5mm": float((d > 5).mean()), "over_20mm": float((d > 20).mean()),
                     "gt_surface_covered_5mm": float(covered.mean())}
    return out


def texture_checks(job: Path, gt_extents_mm=None):
    import trimesh
    out = job / "output"
    report = json.loads((out / "report.json").read_text())
    glb = trimesh.load(out / "model.glb", force="mesh", process=False)
    checks = {"files": report["files"], "faces": report["faces"], "vertices": report["vertices"],
              "dimensions_mm": report["dimensions"], "glb_visual": getattr(glb.visual, "kind", None)}
    material = getattr(glb.visual, "material", None)
    image = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
    if image is not None:
        pixels = np.asarray(image.convert("RGB"), float)
        checks["texture_size"] = list(pixels.shape[:2])
        checks["texture_nonblack_fraction"] = float((pixels.sum(axis=2) > 15).mean())
        checks["texture_std"] = float(pixels.std())
    checks["obb_extents_mm"] = sorted(float(v) * 1000 for v in glb.bounding_box_oriented.primitive.extents)
    checks["gt_box_extents_mm"] = gt_extents_mm
    with zipfile.ZipFile(out / "model_obj.zip") as z:
        checks["obj_zip"] = sorted(z.namelist())
    checks["ok"] = bool(checks["glb_visual"] == "texture" and image is not None
                        and checks.get("texture_nonblack_fraction", 0) > .05
                        and any(n.endswith(".mtl") for n in checks["obj_zip"]))
    return checks


def shrink_masks(job_dir: Path, ids):
    """Republish the oracle masks with only a 6x6 object patch left in the given frames."""
    from scanforge_server.handheld import labels
    from scanforge_server.handheld.provenance import publish_masks
    source = job_dir / "hh/oracle_masks"
    for fid in ids:
        path = source / f"labels_track/f_{fid:06d}.png"
        lab = labels.load(path)
        ys, xs = np.nonzero(lab == labels.OBJECT)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        keep = np.zeros(lab.shape, bool)
        keep[cy - 3:cy + 3, cx - 3:cx + 3] = True
        lab[(lab == labels.OBJECT) & ~keep] = labels.UNCERTAIN
        labels.save(path, lab)
    publish_masks(job_dir, source, {"inputs": {}, "config": {"oracle": True, "shrunk": list(ids)},
                                    "model_revisions": {"masks": "synthetic_oracle"}, "code_version": "route-verify-1"})


def run_case(name, args, root: Path):
    from synthetic_smoke import prepare_scene
    from scanforge_server.handheld.synthetic import SceneSpec
    from scanforge_server.handheld.bundlesdf_stage import st_bundlesdf
    from scanforge_server.handheld.export import st_export_textured
    from scanforge_server.handheld.orient import st_orient
    from scanforge_server.handheld.poses import contract
    from scanforge_server.pipeline.stages import Context
    case = CASES[name]
    scene = root / name
    job_dir = scene / "job"
    spec = SceneSpec(scenario=case["scenario"], fps=30, settle_s=.2, upright_s=.3, scan_s=case["scan_s"],
                     rgb_size=(640, 480), depth_size=case.get("depth_size", (160, 120)), noise="none")
    from scanforge_server.handheld.synthetic import _half
    gt_extents = sorted(2000 * v for v in _half(spec))
    if not (job_dir / "hh/masks/current.json").exists():
        if scene.exists():
            raise RuntimeError(f"{scene} exists without a finished job; remove it to regenerate")
        prepare_scene(scene, spec, route=True)
        if case.get("shrink_masks"):
            shrink_masks(job_dir, case["shrink_masks"])
    config = {k: v for k, v in {"refine_steps": args.refine_steps, "n_train_image": args.n_train_image,
                                "n_rand": args.n_rand, "chunk": args.chunk, "netchunk": args.netchunk,
                                "timeout_s": args.timeout_s}.items() if v is not None}
    job = {"input_type": "handheld", "hh_route": "bundlesdf", "bundlesdf_config": config}
    state = {}
    ctx = Context(job_dir, job, threading.Event(), lambda f, t="": None, lambda changes: state.update(changes))
    (job_dir / "stages").mkdir(exist_ok=True)
    baseline = board_memory()
    sampler = MemorySampler(job_dir, scene / "memory.csv")
    sampler.start()
    started = time.monotonic()
    timings = {}
    try:
        st_bundlesdf(ctx)
        timings["bundlesdf_s"] = time.monotonic() - started
        sampler.phase = "after_native"
    finally:
        sampler.stop.set()
        sampler.join()
    t = time.monotonic()
    st_orient(ctx)
    st_export_textured(ctx)
    timings["orient_export_s"] = time.monotonic() - t
    result = contract.resolve_selected(job_dir / "poses")
    d = result.component(0).diagnostics
    input_ids = [f.id for f in result.frames if f.valid or f.diagnostics.get("reason") in
                 ("tracking_failed", "tracking_pose_provisional", "no_tracking_pose")]
    return {"status": "done", "scene": str(scene), "job": str(job_dir), "config": config, "timings": timings,
            "revision": result.revision, "coverage": d["coverage"], "stream": d["stream"],
            "failed_frames": d["failed_frames"], "settings": d["settings"], "deviations": d["deviations"],
            "memory": sampler.summary(baseline), "poses": pose_metrics(result, scene, input_ids),
            "texture": texture_checks(job_dir, gt_extents), "geometry": geometry_checks(result, scene),
            "orientation": json.loads((job_dir / "orient.json").read_text()),
            "warnings": ctx.warnings}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("TEMP", "/tmp")) / "scanforge-route-verify")
    parser.add_argument("--cases", default="scene3,fastturn,mem300,mem900")
    parser.add_argument("--force", action="store_true", help="rerun cases already marked done")
    parser.add_argument("--refine-steps", type=int)
    parser.add_argument("--n-train-image", type=int)
    parser.add_argument("--n-rand", type=int)
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--netchunk", type=int)
    parser.add_argument("--timeout-s", type=float)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"cases": {}}
    for name in [c.strip() for c in args.cases.split(",") if c.strip()]:
        if name not in CASES:
            raise SystemExit(f"unknown case {name}; have {', '.join(CASES)}")
        if summary["cases"].get(name, {}).get("status") == "done" and not args.force:
            print(f"{name}: done, skipped", flush=True)
            continue
        print(f"{name}: running", flush=True)
        began = time.time()
        try:
            row = run_case(name, args, root)
        except Exception as e:
            row = {"status": "failed", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]}
        row["started"], row["seconds"] = began, time.time() - began
        summary["cases"][name] = row
        summary_path.write_text(json.dumps(summary, indent=1, default=str))
        print(f"{name}: {row['status']} ({row['seconds']:.0f} s)", flush=True)
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
