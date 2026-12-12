"""Score Depth Anything 3 poses (run_da3.py) against truth and against the COLMAP solve of the same frames.

    python compare_poses.py --da3 run.npz --sfm <result>/sfm [--gt <synthetic>/gt] [--json out.json]

Both estimates are brought onto the truth with the suite's own gauge (gt_eval.pose_gauge, a free
similarity, so neither is helped by metric scale) and scored on the frames both posed: rotation and
translation error, and ADD over the truth model's points when ``--gt`` has object.ply. Gauge-free:
the rotation error between consecutive views (the measure that killed VGGT-1B on masked crops: 22 deg).
Without truth, DA3 is compared with COLMAP only, which is agreement, not accuracy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SERVER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER))

from scanforge_server.handheld.poses.metrics import read_gt_poses, rotation_angle_deg  # noqa: E402
from scanforge_server.handheld.recon import gt_eval  # noqa: E402
from scanforge_server.handheld.recon.sfm import SfmResult  # noqa: E402


def da3_poses(path: Path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta"]))
        return {int(i): T for i, T in zip(d["frame_ids"], d["w2c"])}, meta


def consecutive_deg(est: dict, ref: dict) -> dict | None:
    ids = sorted(set(est) & set(ref))
    errs = []
    for a, b in zip(ids, ids[1:]):
        rel_est = est[b][:3, :3] @ est[a][:3, :3].T
        rel_ref = ref[b][:3, :3] @ ref[a][:3, :3].T
        errs.append(rotation_angle_deg(rel_est @ rel_ref.T))
    if not errs:
        return None
    e = np.asarray(errs)
    return {"pairs": len(e), "median": float(np.median(e)), "p90": float(np.percentile(e, 90)), "max": float(e.max())}


def normalised(est: dict, ref: dict) -> tuple[dict, float]:
    """The estimate with its translations scaled so the median object-to-camera distance matches the
    reference's: SfM units are arbitrary, and the gauge's own scale search only covers 0.3-3x."""
    ids = sorted(set(est) & set(ref))
    s = np.median([np.linalg.norm(ref[i][:3, 3]) for i in ids]) / np.median([np.linalg.norm(est[i][:3, 3]) for i in ids])
    out = {}
    for i, T in est.items():
        T = np.array(T, float)
        T[:3, 3] *= s
        out[i] = T
    return out, float(s)


def score(est: dict, ref: dict, points) -> dict:
    est, pre = normalised(est, ref)
    T, k, ids = gt_eval.pose_gauge(est, ref, with_scale=True, model_points=points)
    out = gt_eval.pose_errors({i: est[i] for i in ids}, ref, T, model_points=points)
    out["scale_k"] = k / pre                         # size of the estimate's own world relative to the reference
    out["consecutive_rotation_deg"] = consecutive_deg(est, ref)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--da3", type=Path, required=True)
    ap.add_argument("--sfm", type=Path, required=True, help="the solve's work folder (sfm.npz)")
    ap.add_argument("--gt", type=Path, help="a synthetic recording's gt folder (poses.json, object.ply)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)

    da3, meta = da3_poses(a.da3)
    colmap = SfmResult.load(a.sfm / "sfm.npz").poses
    result = {"da3": meta, "frames_da3": len(da3), "frames_colmap": len(colmap),
              "frames_both": len(set(da3) & set(colmap))}
    if a.gt:
        import trimesh
        gt = read_gt_poses(a.gt / "poses.json")
        mesh = a.gt / "object.ply"
        points = np.asarray(trimesh.load(mesh, process=False).vertices) if mesh.is_file() else None
        both = set(da3) & set(colmap)
        result["vs_truth"] = {
            "da3": score(da3, gt, points),
            "colmap_same_frames": score({i: colmap[i] for i in both}, gt, points),
            "colmap_all": score(colmap, gt, points),
        }
    result["da3_vs_colmap"] = score(da3, colmap, None)
    text = json.dumps(result, indent=1)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(text, encoding="utf-8")

    def line(name, s):
        add = s.get("add_mm")
        return (f"{name:<22} n={s['frames']:>3}  rot med/p90 {s['rotation_deg']['median']:6.2f} / {s['rotation_deg']['p90']:6.2f} deg"
                + (f"  ADD med/p90 {add['median']:7.2f} / {add['p90']:7.2f} mm" if add else "")
                + f"  consecutive med {s['consecutive_rotation_deg']['median']:5.2f} deg  k={s['scale_k']:.3f}")
    print(f"{a.da3.name}: {meta['mode']} {meta['views']} views, {meta['infer_s']} s, {meta['peak_gpu_gb']} GB")
    for name, s in result.get("vs_truth", {}).items():
        print(line(f"truth <- {name}", s))
    print(line("colmap <- da3", result["da3_vs_colmap"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
