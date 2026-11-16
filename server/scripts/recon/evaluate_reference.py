"""Build a static reference track for one prepared job and relate an existing object solve to it.

    python server/scripts/recon/evaluate_reference.py JOB_DIR SFM_NPZ [--reference background] [--work DIR]

JOB_DIR is a job folder with a published observation dataset (only read). SFM_NPZ is an object
solve of that dataset (``sfm.SfmResult.save``; the reconstruction stage keeps it as
``reconstruction/<revision>/sfm/sfm.npz``). ``--work`` receives the background's sparse solve
(reused when it fits), ``reference.json`` and ``reference.npz``; by default a folder under the
system's temporary directory, never the job.

Printed and written: what the background track looked like (frames registered, agreement with
the gyro, camera travel, points, scale) and whether it was accepted; what ``room.relate`` says of
the object solve against it (windows, static and moving intervals, placements, the similarity's
scale against the depth sensor's, outliers); how many frames ``room.fill`` could pose. A track
that was refused is still related to the object solve, in its own units and marked as refused:
that shows what the refusal cost, it is not a result to use.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scanforge_server.handheld.recon import attitude, room, scale, sfm  # noqa: E402
from scanforge_server.handheld.recon.dataset import Observations  # noqa: E402
from scanforge_server.handheld.recon.errors import NotReconstructable  # noqa: E402
from scanforge_server.handheld.recon.reference import ReferenceTrack  # noqa: E402


def describe(relation: dict) -> None:
    summary = relation["summary"]
    print(f"  frames: object solve {summary['frames']['object']}, reference {summary['reference']['frames']}, "
          f"both {summary['frames']['common']}; units {summary['units']}; depth sensor scale {summary['depth_sensor_scale']}")
    if "unresolved" in summary:
        print(f"  unresolved: {summary['unresolved']}")
        return
    for w in summary["windows"]:
        figures = [f"{w['frames']:3d} frames"]
        if "rotation_deg" in w:
            figures.append(f"rotation {w['rotation_deg']['median']:.2f} deg, travel {w['baseline_ratio']:.2f}")
        if "centre_fraction" in w:
            figures.append(f"centre {100 * w['centre_fraction']['median']:.2f} % of the distance")
        if "direct" in w:
            figures.append(f"object shift {w['direct']['translation_spread_mm']['median']:.1f} mm (depth sensor scale)")
        print(f"  {w['t0']:5.1f}-{w['t1']:5.1f} s  {w['state']:10s} {', '.join(figures)}{'; ' + w['why'] if 'why' in w else ''}")
    for row in summary["intervals"]:
        if row["state"] == "static":
            spread = "" if row["scale_relative_se"] is None else f" +- {100 * row['scale_relative_se']:.2f} %"
            print(f"  interval {row['index']}: static {row['t0']:.1f}-{row['t1']:.1f} s, {row['frames']} frames, placement "
                  f"{row['placement']}, scale {row['scale']:.6f}{spread} from the {row['scale_from']}, rotation "
                  f"{row['rotation_deg']['median']:.2f} deg, centre {100 * row['centre_fraction']['median']:.2f} % of the "
                  f"distance, {len(row['outliers'])} frames that do not fit")
        else:
            smooth = row.get("smoothness")
            print(f"  interval {row['index']}: moving {row['t0']:.1f}-{row['t1']:.1f} s, {row['frames']} frames"
                  + (f", {len(row['outliers'])} outliers of {smooth['judged']} judged (rotation residual median "
                     f"{smooth['rotation_deg']['median']:.2f} deg, limit {smooth['rotation_limit_deg']:.1f})" if smooth else ""))
    print(f"  seconds {summary['seconds']}, placements {summary['placements']}, outliers {summary['outliers']['count']} "
          f"of {summary['outliers']['judged']} judged")
    if summary["scale"]:
        s = summary["scale"]
        against = "" if s["ratio_to_depth_sensor"] is None else (f"; depth sensor {s['depth_sensor_metres_per_unit']:.6f}, "
                                                                 f"ratio {s['ratio_to_depth_sensor']:.4f}")
        print(f"  scale of the static intervals {s['reference_units_per_unit']:.6f} per object unit ({s['intervals']} intervals){against}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("job", type=Path)
    ap.add_argument("sfm", type=Path)
    ap.add_argument("--reference", choices=["background"], default="background")
    ap.add_argument("--work", type=Path)
    a = ap.parse_args(argv)

    obs = Observations.open(a.job)
    solved = sfm.SfmResult.load(a.sfm)
    work = a.work or Path(tempfile.gettempdir()) / "scanforge-reference" / a.job.name
    work.mkdir(parents=True, exist_ok=True)
    rotations = attitude.camera_rotations(obs)
    times = {f.id: f.t for f in obs.frames if f.t is not None}
    # Every frame of the scan that shows the background at working size: the object solve's frames and those it
    # could not use, so that a pose can be filled in for the latter.
    offered = sfm.select_frames(obs, room.BACKGROUND, sfm.SfmConfig(max_frames=len(obs.frames)))
    started = time.time()
    track, record = room.background_track(obs, offered, rotations, work / "background",
                                          progress=lambda f, t: print(f"{f:5.2f} {t}", flush=True))
    seconds = round(time.time() - started, 1)

    print(f"background track: {'accepted' if track else 'REFUSED: ' + record['rejected']}")
    print(f"  frames {record['frames']}, solve took {seconds} s")
    if "registration" in record:
        reg, gyro, motion = record["registration"], record["gyro"], record["motion"]
        print(f"  registered {reg['frames_registered']}/{reg['frames_used']}, {reg['points']} points, "
              f"{reg['observations_per_frame']:.0f} per frame, reprojection {reg['mean_reprojection_px']:.2f} px, models {reg['models']}")
        if gyro:
            print(f"  gyro: step {gyro['step_deg']['median']:.2f} deg median / {gyro['step_deg']['p90']:.2f} p90, tilt "
                  f"{gyro['tilt_deg']['median']:.2f} / {gyro['tilt_deg']['p90']:.2f}, phone turned {gyro['phone_step_deg']:.1f} "
                  f"deg between frames, coverage {gyro['coverage']:.2f}")
        print(f"  camera travel / distance of the tracked points {motion['baseline_ratio']:.3f}"
              + (f" ({motion['travel_m']:.3f} m at {motion['scene_distance_m']:.3f} m)" if "travel_m" in motion else ""))
    diagnosis = work / "background/diagnosis.json"            # written by the pose solve when too few views connect
    if "registration" not in record and diagnosis.is_file() and diagnosis.stat().st_mtime >= started:
        found = json.loads(diagnosis.read_text(encoding="utf-8"))
        database = found["database"] or {}
        print(f"  largest model {max((m['frames'] for m in found['models']), default=0)} of {found['frames_used']} frames; "
              f"background features per view {database.get('features_per_image')}; verified pairs "
              f"{database.get('pairs_connected')} of {database.get('pairs_matched')}; components {database.get('components')}")
        record = {**record, "diagnosis": found}
    if "scale" in record:
        print(f"  scale {record['scale']['metres_per_unit']:.6f} m/unit from {record['scale']['frames']} frames, spread "
              f"{record['scale']['relative_mad']:.2%}, block standard error {record['scale']['relative_block_se']:.2%}")

    try:
        unit = scale.metric_scale(obs, solved)["metres_per_unit"]
    except NotReconstructable:
        unit = None
    centre = np.median(solved.points, axis=0)
    result = {"job": str(a.job), "object_solve": str(a.sfm), "reference": a.reference, "seconds": seconds,
              "background": record, "accepted": track is not None, "object_metres_per_unit": unit}
    motion = attitude.motion_windows(solved.poses, rotations, times)
    if motion:
        result["gyro_motion_seconds"] = motion["seconds"]
        print(f"object solve against the gyro (rotation only): {motion['seconds']}")

    refused = track is None and (work / "background/sfm.npz").is_file() and "registration" in record
    if refused:                                               # what the refused solve would have said, in its own units
        track = ReferenceTrack("background", dict(sfm.SfmResult.load(work / "background/sfm.npz").poses), False,
                               stats={"refused": record["rejected"]})
    arrays = {}
    if track is not None:
        relation = room.relate(solved.poses, track, times, object_metres_per_unit=unit, object_centre=centre)
        filled = room.fill(relation, track, [i for i in track.poses if i not in solved.poses])
        print("relation of the object solve to the " + ("REFUSED track (not a result to use):" if refused else "track:"))
        describe(relation)
        print(f"  frames the object solve lacks and the track poses: {sum(i not in solved.poses for i in track.poses)}, "
              f"of which inside a static interval and filled: {len(filled)}")
        result["relation_of_refused_track" if refused else "relation"] = relation["summary"]
        result["filled"] = sorted(filled)
        ids = sorted(track.poses)
        arrays = {"reference_frame_ids": np.array(ids), "T_CR": np.stack([track.poses[i] for i in ids]),
                  "interval_index": np.array(sorted(relation["arrays"]["T_RO"]), int),
                  "T_RO": np.stack([relation["arrays"]["T_RO"][i] for i in sorted(relation["arrays"]["T_RO"])])
                  if relation["arrays"]["T_RO"] else np.zeros((0, 4, 4)),
                  "filled_frame_ids": np.array(sorted(filled), int),
                  "filled_T_CO": np.stack([filled[i] for i in sorted(filled)]) if filled else np.zeros((0, 4, 4))}
    (work / "reference.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    np.savez_compressed(work / "reference.npz", **arrays)
    print(f"wrote {work / 'reference.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
