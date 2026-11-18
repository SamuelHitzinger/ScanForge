"""Replay actual Swift object odometry on saved calibrated RGB, depth and masks."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[4]


def pack(job, revision, output, masks, inputs):
    import cv2
    import numpy as np

    from proto_obj6 import replay_inputs
    from scanforge_server.handheld.adapter import CoordinateSpaces
    from scripts.coverage.segmentation.export_tracker_inputs import UnmaskedTrackerInputs
    from scripts.coverage.segmentation.mask_stream import CausalMaskStream

    observations, frames, entries, scan_rows, scan = replay_inputs(job, revision)
    size = (640, 480)
    stream = CausalMaskStream(masks) if masks is not None else None
    spaces = CoordinateSpaces(json.loads(
        (job / observations.manifest["spaces"]["path"]).read_text(encoding="utf-8"))) if stream else None
    if inputs is not None:
        raw = UnmaskedTrackerInputs(inputs)
        if any(raw.manifest[key] != stream.manifest[key] for key in ("bundle_manifest_sha256", "frame_log_sha256")):
            raise ValueError("Raw data and mask journal identify different recordings")
        observations, entries = raw, raw.info
        frames = sorted((row for row in raw.by_id.values() if row.id in scan_rows), key=lambda row: row.t)
    output.mkdir(parents=True, exist_ok=True)
    index = []

    def mask(frame, size):
        if stream is not None:
            return stream.common_grid(frame.id, frame.t, spaces, size)
        return observations.labels(frame.id, size) == 1

    with (output / "sensor.bin").open("wb") as handle:
        for frame in frames:
            foreground = mask(frame, size)
            if foreground is None:
                continue
            image, K = observations.image(frame.id, prefer="tracking")
            if any(target > saved for target, saved in zip(size, image.shape[1::-1])):
                raise ValueError(f"RGB input cannot populate a {size} replay at frame {frame.id}")
            if not np.allclose(K, observations.K_for(image.shape[1::-1]), atol=1e-8):
                raise ValueError(f"Unexpected RGB intrinsics at frame {frame.id}")
            gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
            record = dict(id=frame.id, time=frame.t, offset=handle.tell())
            gray.tofile(handle)
            np.asarray(foreground, dtype=np.uint8).tofile(handle)
            if frame.depth is not None:
                with np.load(frame.depth, allow_pickle=False) as archive:
                    z, kd = archive["depth"], archive["K"]
                    own_frame = json.loads(str(archive["provenance"]))["frame_id"]
                    if abs(float(archive["dt_ms"])) > 16.7 or entries[frame.id]["depth_association"]["frame_id"] != own_frame:
                        raise ValueError(f"Unexpected depth association at frame {frame.id}")
                depth_size = z.shape[::-1]
                depth_mask = mask(frame, depth_size)
                if depth_mask is None:
                    raise ValueError(f"Missing paired mask on the depth grid at frame {frame.id}")
                np.asarray(np.where(depth_mask, z, np.nan), dtype="<f4").tofile(handle)
                record.update(depth_size=depth_size, K_depth=kd.ravel().tolist())
            index.append(record)
    payload = dict(frames=index, size=size, K_rgb=observations.K_for(size).ravel().tolist(), scan=scan,
                   schedule_frames=len(frames), recording=str(job), revision=revision,
                   input_scope="raw_derived" if inputs is not None else "prepared_offline",
                   mask_source="exact_causal_journal" if stream else "prepared_offline_oracle")
    (output / "frames.json").write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    print(f"Packed {len(index)} RGB masks and {sum('depth_size' in row for row in index)} depth images", flush=True)


def run(source, output, swiftc, limit, stride, paired_only):
    lab = ROOT / "ScanForge/Lab"
    names = ("VisualFeatureTracking", "RGBDWindowOptimizer", "MetricRigidAlignment",
             "ObjectPlaneTracking", "ObjectVisualTracker")
    sources = [lab / f"{name}.swift" for name in names]
    sources.append(ROOT / "server/scripts/coverage/swift/ObjectReplay.swift")
    with tempfile.TemporaryDirectory(prefix="scanforge-object-") as directory:
        executable = Path(directory) / "object-replay"
        subprocess.run([swiftc, "-O", "-o", str(executable), *map(str, sources)], check=True)
        with output.open("w", encoding="utf-8") as handle:
            subprocess.run([str(executable), str(source), str(limit), str(stride), str(paired_only).lower()],
                           stdout=handle, check=True)


def evaluate(source, telemetry, registration, checkpoint):
    import numpy as np

    from proto_obj6 import load_reference, rigid_pose, score_pose, score_reference_intervals

    meta = json.loads((source / "frames.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in telemetry.read_text(encoding="utf-8").splitlines() if line]
    times = {row["id"]: row["time"] for row in rows}
    accepted = [row for row in rows if "T_CO" in row]
    poses = {row["id"]: np.array(row["T_CO"]).reshape(4, 4) for row in accepted}
    if not rows:
        raise ValueError("No frames were replayed")
    scope = set(times)
    if registration.suffix.lower() == ".json":
        truth = json.loads(registration.read_text(encoding="utf-8"))["frames"]
        reference = {int(row["id"]): pose for row in truth if int(row["id"]) in scope
                     and (pose := rigid_pose(row["T_CO"])) is not None}
    else:
        reference = load_reference(registration, scope)
    start, end = meta["scan"]
    if rows[-1]["time"] < meta["frames"][-1]["time"] - 0.5:
        end = rows[-1]["time"]
    span = [start, *(times[i] for i in poses), end]
    elapsed = [row["tracking_ms"] for row in rows if row["tracking_ms"] > 1]
    if checkpoint is not None:
        np.savez_compressed(checkpoint, frame_ids=np.array(list(poses), dtype=int),
                            measurement_times_s=np.array([times[i] for i in poses]),
                            online_T_CO=np.asarray(list(poses.values())).reshape(-1, 4, 4))
    return dict(implementation="portable Swift release, CPU host timings", input_scope=meta["input_scope"],
                mask_source=meta["mask_source"], replayed=len(rows), tracked=len(poses),
                longest_no_connected_pose_s=float(max(np.diff(span))),
                elapsed_ms_p50=float(np.median(elapsed)) if elapsed else None,
                elapsed_ms_p90=float(np.quantile(elapsed, 0.9)) if elapsed else None,
                median_inliers=float(np.median([r["feature_inliers"] for r in accepted])) if accepted else None,
                median_reprojection_px=float(np.median([r["pixel_median"] for r in accepted])) if accepted else None,
                median_direct_patch_inliers=float(np.median([r["patch_inliers"] for r in accepted])) if accepted else None,
                chronology=score_pose(reference, poses, times, (start, end)),
                relative=score_reference_intervals(reference, poses, times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    command = modes.add_parser("pack")
    command.add_argument("job", type=Path)
    command.add_argument("revision")
    command.add_argument("output", type=Path)
    command.add_argument("--masks", type=Path)
    command.add_argument("--inputs", type=Path)
    command = modes.add_parser("run")
    command.add_argument("source", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--swiftc", default="swiftc")
    command.add_argument("--limit", type=int, default=0)
    command.add_argument("--stride", type=int, default=1)
    command.add_argument("--paired-only", action="store_true", help="ablate RGB-only inputs")
    command = modes.add_parser("evaluate")
    command.add_argument("source", type=Path)
    command.add_argument("telemetry", type=Path)
    command.add_argument("registration", type=Path)
    command.add_argument("--out", type=Path)
    command.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.mode == "pack":
        if args.inputs and not args.masks:
            parser.error("Raw-derived inputs require their exact mask journal")
        pack(args.job, args.revision, args.output, args.masks, args.inputs)
    elif args.mode == "run":
        if args.limit < 0 or args.stride < 1:
            parser.error("Replay limit must be nonnegative and stride must be at least one")
        run(args.source, args.output, args.swiftc, args.limit, args.stride, args.paired_only)
    else:
        report = json.dumps(evaluate(args.source, args.telemetry, args.registration, args.checkpoint),
                            indent=2, allow_nan=False) + "\n"
        if args.out:
            args.out.write_text(report, encoding="utf-8")
        print(report, end="")
