"""Reconstruct one finished v2 job into a NEW folder and score the result.

    python server/scripts/recon/evaluate_job.py JOB_DIR OUT_DIR [--gt GT_DIR] [--oracle-labels]
        [--segment focus] [--set key=value ...] [--mvs-views N] [--no-stereo]

JOB_DIR is a job folder with a published observation dataset (the job itself is only read).
OUT_DIR receives the reconstruction, ``evaluation.json`` and overlay sheets. An existing
``OUT_DIR/sfm/sfm.npz`` is reused, so surface experiments do not repeat the pose solve.

``--gt`` points at the ``gt`` folder of a synthetic recording (poses.json, object.ply,
labels/): pose and surface errors against truth are added. ``--oracle-labels`` replaces
the machine segmentation by the true labels, which separates reconstruction error from
segmentation error. Without ground truth only self-consistency is reported: agreement
with the capture's own masks and sensor depth, which is not accuracy.

``--set`` changes ReconConfig fields, also nested ones: ``--set grid=400 mvs.window_radius=9``.

``--oracle-poses`` (with ``--gt``, ``--pose-template`` and ``--frame-ids``) replaces the pose solve by the
true poses: the template's real image tracks are retriangulated at them, and the scale is the oracle's
metres. Together with ``--oracle-labels`` this separates the error of the poses from that of the masks
and of everything after them; ``run_oracle_ablation.py`` runs the four combinations. Steps that would
move the injected poses again (the second pass) are off in such a run.
``--frame-ids`` alone freezes the working frames (a JSON list), so that runs compare like with like.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scanforge_server.handheld.recon import evaluate, pipeline, render, sfm as F  # noqa: E402
from scanforge_server.handheld.recon.dataset import Observations, segment_value  # noqa: E402
from scanforge_server.handheld.recon.errors import NotReconstructable  # noqa: E402
from evaluation_inputs import diagnostic_inputs, input_manifest, oracle_solve, read_oracle_poses, sha256  # noqa: E402

GT_TO_DATASET = {1: 1, 2: 2, 4: 2}        # synthetic labels: target, hand, occluder -> focus, occluder, occluder


def oracle_hook(gt_dir: Path):
    lut = np.zeros(256, np.uint8)
    for source, target in GT_TO_DATASET.items():
        lut[source] = target

    def labels(frame_id):
        image = cv2.imread(str(gt_dir / "labels" / f"f_{frame_id:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None:       # no silent fallback to machine labels: a run is all oracle or all machine
            raise ValueError(f"Missing oracle label frame {frame_id}")
        return lut[image]

    return labels


def overlay_sheet(obs, out: Path, ids, segment: int, path: Path, columns: int = 4) -> None:
    """Model outline (green) over the mask outline (red) and occluder outline (orange)."""
    vertices, faces, poses, trusted, _, _ = evaluate.load_result(out)
    renderer = render.MeshRenderer(vertices, faces)
    size = (960, int(round(960 * obs.size[1] / obs.size[0]))) if obs.size[0] > 960 else obs.size
    K, tiles = obs.K_for(size), []
    for fid in ids:
        image = cv2.resize(obs.image(fid)[0], size)
        labels = obs.labels(fid, size)
        for mask, colour, width in ((renderer.silhouette(K, poses[fid], size), (0, 255, 0), 2),
                                    (labels == segment, (0, 0, 255), 1), (labels == 2, (255, 128, 0), 1)):
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(image, contours, -1, colour, width)
        tag = f"{fid}" + ("" if fid in set(trusted) else " not trusted")
        cv2.putText(image, tag, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        tiles.append(cv2.resize(image, (480, int(480 * size[1] / size[0]))))
    if not tiles:
        return
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("job", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--gt", type=Path)
    ap.add_argument("--oracle-labels", action="store_true")
    ap.add_argument("--oracle-poses", action="store_true")
    ap.add_argument("--oracle-pose-units", choices=["m"])
    ap.add_argument("--oracle-route", choices=["object", "scene"], default="object",
                    help="pose route the injected poses stand for (decides the stereo method downstream)")
    ap.add_argument("--pose-template", type=Path, help="sfm.npz of an estimated run: its real image tracks")
    ap.add_argument("--frame-ids", type=Path, help="JSON list of frame ids, fixed across an ablation")
    ap.add_argument("--segment", default="focus")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--mvs-views", type=int)
    ap.add_argument("--no-stereo", action="store_true")
    a = ap.parse_args(argv)
    if a.oracle_labels and not a.gt:
        ap.error("--oracle-labels needs --gt")
    if a.oracle_poses and not (a.gt and a.pose_template and a.frame_ids and a.oracle_pose_units == "m"):
        ap.error("--oracle-poses needs --gt, --pose-template, --frame-ids and --oracle-pose-units m")
    if a.out.resolve() == a.job.resolve() or a.out.resolve().is_relative_to(a.job.resolve()):
        ap.error("OUT_DIR must be outside the job, which is only read")

    obs = Observations.open(a.job)
    if a.oracle_labels:
        obs.labels_hook = oracle_hook(a.gt)
    defaults = pipeline.ReconConfig()
    changes: dict = {"segment": a.segment, "use_stereo": not a.no_stereo}
    if a.mvs_views:
        changes["mvs"] = dataclasses.replace(defaults.mvs, max_views=a.mvs_views)
    config = dataclasses.replace(defaults, **changes)
    for item in a.set:                                     # after the named options, so --set wins
        key, value = item.split("=", 1)
        group, _, name = key.rpartition(".")
        target = getattr(config, group) if group else config
        current = getattr(target, name)
        if isinstance(current, bool):
            parsed = value.lower() in ("1", "true", "yes")
        elif current is None:                              # an optional number: "none" keeps it unset
            parsed = None if value.lower() == "none" else (int(value) if value.lstrip("-").isdigit() else float(value))
        else:
            parsed = type(current)(value)
        target = dataclasses.replace(target, **{name: parsed})
        config = dataclasses.replace(config, **{group: target}) if group else target

    ids = None
    if a.frame_ids:
        ids = [int(i) for i in json.loads(a.frame_ids.read_text(encoding="utf-8"))]
        if len(ids) != len(set(ids)) or not set(ids) <= set(obs.by_id):
            ap.error("--frame-ids must be unique and present in the dataset")
    injected = None
    if a.oracle_poses:
        # Steps that would move the injected poses again are off; everything after the poses runs as configured.
        config = dataclasses.replace(config, second_pass=False)
        known = read_oracle_poses(a.gt / "poses.json", ids, units=a.oracle_pose_units)
        injected = oracle_solve(F.SfmResult.load(a.pose_template), known)
    a.out.mkdir(parents=True, exist_ok=True)
    poses_kind = "oracle" if a.oracle_poses else "estimated"
    labels_kind = "oracle" if a.oracle_labels else "dataset"
    if ids is not None:
        inputs = input_manifest(obs, config, ids, oracle_path=a.gt / "poses.json" if a.oracle_poses else None,
                                template_path=a.pose_template if a.oracle_poses else None)
        if a.oracle_labels:
            inputs["oracle_labels_sha256"] = {i: sha256(a.gt / "labels" / f"f_{i:06d}.png") for i in ids}
        (a.out / "inputs.json").write_text(json.dumps(inputs, indent=1, default=str), encoding="utf-8")

    started = time.time()
    try:
        with diagnostic_inputs(ids, injected, route=a.oracle_route):
            report = pipeline.reconstruct(obs, a.out, config, progress=lambda f, t: print(f"{f:5.2f} {t}", flush=True))
    except NotReconstructable as exc:
        if ids is not None:             # an ablation keeps a refusal as a result of its own
            (a.out / "evaluation.json").write_text(json.dumps({
                "job": str(a.job), "labels": labels_kind, "poses": poses_kind, "outcome": "refused",
                "refusal": str(exc), "frame_ids": ids, "seconds": round(time.time() - started, 1)}, indent=1),
                encoding="utf-8")
        raise
    result = {"job": str(a.job), "labels": labels_kind, "seconds": round(time.time() - started, 1),
              "report": {**{k: report[k] for k in ("registration", "scale", "consensus", "stereo",
                                                  "surface", "timings_s")}}}
    if ids is not None:
        result.update(poses=poses_kind, outcome="model", frame_ids=ids)
    segment = segment_value(a.segment)
    result["self_consistency"] = evaluate.self_consistency(obs, a.out, a.segment)
    rows = sorted(result["self_consistency"]["frames"], key=lambda r: r["iou"])
    spread = rows[:: max(1, len(rows) // 12)][:12]
    overlay_sheet(obs, a.out, [r["id"] for r in rows[:12]], segment, a.out / "overlay_worst.jpg")
    overlay_sheet(obs, a.out, sorted(r["id"] for r in spread), segment, a.out / "overlay_spread.jpg")
    if a.gt:
        result["truth"] = evaluate.against_truth(a.out, a.gt, frame_ids=ids)
    (a.out / "evaluation.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    reg, cons, surf = report["registration"], report["consensus"], report["surface"]
    print(f"views registered {reg['frames_registered']}/{reg['frames_used']}, trusted {cons['trusted']}, "
          f"trusted outline IoU median {cons['trusted_iou']['median']:.3f}")
    spread = report["scale"].get("relative_mad")         # none when the scale came from elsewhere (oracle poses)
    print(f"scale {report['scale']['metres_per_unit']:.6f} m/unit, "
          + (f"spread over frames {spread:.2%}" if spread is not None else f"from {report['scale'].get('source', 'another source')}"))
    if report["stereo"]["used"]:
        print(f"stereo: {report['stereo']['views']} views, median fill {report['stereo']['fill_median']:.1%}")
    print(f"surface: extent {surf['extent_mm']} mm, support {surf['support_vertex_fraction']}, "
          f"unobserved area {surf['unobserved_area_fraction']:.1%}{' (removed)' if surf['unobserved_removed'] else ''}")
    s = result["self_consistency"]
    print(f"self: outline IoU median {s['silhouette_iou']['median']:.3f} p10 {s['silhouette_iou']['p10']:.3f}; "
          f"sensor depth minus model {s['sensor_depth_minus_model_mm']}")
    if a.gt:
        t = result["truth"]
        for name in ("surface", "surface_best_fit"):
            m = t[name]
            print(f"truth {name}: accuracy median/p90 {m['accuracy']['median_mm']:.2f}/{m['accuracy']['p90_mm']:.2f} mm, "
                  f"completeness median/p90 {m['completeness']['median_mm']:.2f}/{m['completeness']['p90_mm']:.2f} mm, "
                  f"F@1mm {m['fscore_1mm']:.3f} F@2mm {m['fscore_2mm']:.3f}")
        print(f"truth pose: ADD {t['pose']['add_mm']}, rotation {t['pose']['rotation_deg']}, scale error {t['scale_error']:+.2%}")
    print(f"wrote {a.out / 'evaluation.json'} in {result['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
