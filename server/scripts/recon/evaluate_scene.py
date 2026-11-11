"""Reconstruct the static scene of one finished v2 job into a NEW folder and score the result.

    python server/scripts/recon/evaluate_scene.py JOB_DIR OUT_DIR [--source sensor|stereo]
        [--sfm-from OTHER_OUT] [--set key=value ...] [--mvs-views N] [--mvs-side PX]

JOB_DIR is a job folder with a published observation dataset (only read). OUT_DIR receives
the reconstruction, ``evaluation.json`` and ``check_sheet.jpg``. The pose solve in
``OUT_DIR/sfm`` is reused when it fits; ``--sfm-from`` copies one from another result first,
so depth sources can be compared on identical poses.

``--set`` changes ``scene.SceneConfig`` fields: ``--set min_voxel=0.006 max_depth=2``.

There is no ground truth for a real room. The scores are agreement of the capture with
itself: sensor depth of views that were held out of the fusion against the model (median and
90th percentile, absolute and relative to distance, and how much of those views the model
covers), and the distance of the largest plane's vertices from that plane.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scanforge_server.handheld.recon import evaluate, pipeline, preview, render, scene  # noqa: E402
from scanforge_server.handheld.recon.dataset import Observations  # noqa: E402


def check_sheet(obs, out: Path, ids, settings, path: Path) -> None:
    """Per held-out view: the photo, the model seen from there, and corrected sensor depth minus model
    (blue: the model is in front of the measurement, red: behind; full colour at 2 % of the distance)."""
    vertices, faces, poses, _, _, _ = evaluate.load_result(out)
    with np.load(out / "registration.npz") as reg:
        offset = dict(zip((int(i) for i in reg["frame_ids"]), np.nan_to_num(reg["depth_offset_m"])))
    renderer = render.MeshRenderer(vertices, faces)
    size = (480, int(round(480 * obs.size[1] / obs.size[0])))
    K, rows = obs.K_for(size), []
    for fid in ids:
        sensor = obs.depth(fid)
        if sensor is None:
            continue
        photo = cv2.resize(obs.image(fid)[0], size)
        model = renderer.depth(K, poses[fid], size)
        z = cv2.resize(sensor["depth"], size, interpolation=cv2.INTER_NEAREST)
        z = np.where(z > 0, z + offset[fid], 0)                 # the view's own depth correction
        clear = scene.clear_of_other_labels(obs.labels(fid, size), settings.label_margin)
        both = (model > 0) & (z > 0) & clear & (z <= settings.max_depth)
        relative = np.clip((z - model) / np.maximum(z, 1e-6) / 0.02, -1, 1)
        error = np.full((*model.shape, 3), 255, np.uint8)
        error[both] = np.stack([255 * (1 - np.clip(relative, 0, 1)), 255 * (1 - np.abs(relative)),
                                255 * (1 - np.clip(-relative, 0, 1))], -1)[both].astype(np.uint8)     # BGR
        cv2.putText(photo, str(fid), (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        rows.append(np.hstack([photo, preview.shade(model, K), error]))
    if rows:
        cv2.imwrite(str(path), np.vstack(rows))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("job", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", choices=["sensor", "stereo"], default="sensor")
    ap.add_argument("--sfm-from", type=Path)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--mvs-views", type=int)
    ap.add_argument("--mvs-side", type=int)
    a = ap.parse_args(argv)

    obs = Observations.open(a.job)
    settings = dataclasses.replace(scene.SceneConfig(), depth_source=a.source)
    for item in a.set:
        key, value = item.split("=", 1)
        settings = dataclasses.replace(settings, **{key: type(getattr(settings, key))(value)})
    config = pipeline.ReconConfig(segment="background")
    mvs = {k: v for k, v in (("max_views", a.mvs_views), ("max_side", a.mvs_side)) if v}
    if mvs:
        config = dataclasses.replace(config, mvs=dataclasses.replace(config.mvs, **mvs))
    if a.sfm_from and not (a.out / "sfm/sfm.npz").is_file():
        (a.out / "sfm").mkdir(parents=True, exist_ok=True)
        for name in ("sfm.npz", "inputs.sha256"):
            shutil.copyfile(a.sfm_from / "sfm" / name, a.out / "sfm" / name)

    started = time.time()
    report = scene.reconstruct_scene(obs, a.out, config, settings=settings,
                                     progress=lambda f, t: print(f"{f:5.2f} {t}", flush=True))
    result = {"job": str(a.job), "seconds": round(time.time() - started, 1),
              "report": {k: report[k] for k in ("registration", "scale", "consensus", "motion", "depth_correction", "consistency", "surface",
                                                "colour", "warnings", "timings_s")}}
    (a.out / "evaluation.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    rows = report["consistency"].get("per_view", [])
    check_sheet(obs, a.out, [r["id"] for r in rows[:: max(1, len(rows) // 6)][:6]], settings, a.out / "check_sheet.jpg")

    reg, surf, check, motion = report["registration"], report["surface"], report["consistency"], report["motion"]
    print(f"views registered {reg['frames_registered']}/{reg['frames_used']}, fused {report['consensus']['trusted']}, "
          f"held out {report['consensus']['held_out']}")
    print(f"camera travel {motion['travel_m']:.2f} m at {motion['scene_distance_m']:.2f} m from the scene "
          f"(ratio {motion['baseline_ratio']:.2f})")
    print(f"scale {report['scale']['metres_per_unit']:.6f} m/unit, spread over frames {report['scale']['relative_mad']:.2%}, "
          f"block standard error {report['scale']['relative_block_se']:.2%}, by distance {report['scale']['by_distance']}")
    print(f"surface ({surf['depth_source']}): extent {surf['extent_mm']} mm, area {surf['area_m2']:.2f} m2, "
          f"{surf['faces']} faces, voxel {surf['voxel_m'] * 1000:.1f} mm, truncation {surf['truncation_m'] * 1000:.0f} mm")
    print(f"main plane: {surf['main_plane']['vertex_fraction']:.0%} of the vertices, residual {surf['main_plane']['residual_mm']}")
    if check["views"]:
        print(f"held-out sensor depth minus model: {check['sensor_minus_model_mm']} mm, relative median "
              f"{check['relative_abs_median']:.2%} p90 {check['relative_abs_p90']:.2%}, covered {check['covered_median']:.0%}, "
              f"distance {check['distance_m']}")
    print(f"colour: observed {1 - report['colour']['unobserved_fraction']:.0%} of the vertices")
    print(f"timings {report['timings_s']}; wrote {a.out / 'evaluation.json'} in {result['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
