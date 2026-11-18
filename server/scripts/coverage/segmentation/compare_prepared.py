"""Compare a completed causal mask stream to immutable prepared observations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scanforge_server.handheld.adapter import CoordinateSpaces
from scanforge_server.handheld.observations import categorical_sample
from scanforge_server.handheld.provenance import atomic_json, sha256
from scripts.coverage.segmentation.mask_stream import (
    CausalMaskStream, TIME_TOLERANCE, artifact, grid_centres, read_json, read_mask, sample_native_mask,
)


def scores(mask, labels, classes):
    focus = labels == classes["focus"]
    occluder = labels == classes["occluder"]
    background = labels == classes["other_or_background"]
    valid = focus | occluder | background
    tp = np.count_nonzero(mask & focus)
    fp = np.count_nonzero(mask & (occluder | background))
    fn = np.count_nonzero(~mask & focus)
    overlap = np.count_nonzero(mask & occluder)
    return dict(iou=tp / (tp + fp + fn) if tp + fp + fn else None,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                foreground_px=tp + fp, reference_focus_px=tp + fn,
                reference_occluder_in_mask_px=overlap, scored_px=np.count_nonzero(valid))


def distribution(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    a = np.asarray(values)
    return dict(n=len(a), mean=float(a.mean()), p10=float(np.percentile(a, 10)),
                median=float(np.median(a)), p90=float(np.percentile(a, 90)))


def summarize(rows):
    matched = [r for r in rows if r["comparison"] == "scored"]
    accepted = [r for r in rows if r["status"] == "accepted"]
    if not rows:
        return None
    return dict(sampled_frames=len(rows), accepted_frames=len(accepted),
                strict_gate_frames=sum(r["strict_gate_active"] for r in rows),
                comparison=dict(Counter(r["comparison"] for r in rows)),
                iou_all_reference_frames=distribution([r["iou"] for r in matched]),
                iou_accepted_only=distribution([r["iou"] for r in matched
                                                if r["status"] == "accepted"]),
                iou_strict_gate=distribution([r["strict_iou"] for r in matched]),
                precision_accepted_only=distribution([r["precision"] for r in matched
                                                      if r["status"] == "accepted"]),
                recall_accepted_only=distribution([r["recall"] for r in matched
                                                   if r["status"] == "accepted"]),
                fraction_scored_at_iou_50=(sum(r["iou"] >= .5 for r in matched) / len(matched)
                                           if matched else None),
                predicted_iou=distribution([r["predicted_iou"] for r in rows]),
                inference_ms=distribution([r["inference_ms"] for r in rows]))


def compare(replay_dir, job, prepared, side):
    stream = CausalMaskStream(replay_dir)
    manifest = stream.manifest
    rows = [row.copy() for row in stream.frames]

    reference = read_json(prepared)
    recording = reference["original_recording"]["immutable_physical_file_hashes"]
    if (recording["manifest.json"] != manifest["bundle_manifest_sha256"]
            or recording["frames.jsonl"] != manifest["frame_log_sha256"]):
        raise ValueError("Replay and prepared reference do not identify the same recording")
    spaces_path = artifact(job, reference["spaces"]["path"])
    if sha256(spaces_path) != reference["spaces"]["sha256"]:
        raise ValueError("Prepared coordinate-space artifact has changed")
    spaces = CoordinateSpaces(read_json(spaces_path))
    if tuple(spaces.data["native"]) != tuple(manifest["native_size"]):
        raise ValueError("Replay and prepared reference disagree on native RGB dimensions")

    tw, th = spaces.data["tracking"]
    ratio = min(1.0, side / max(tw, th))
    w, h = round(tw * ratio), round(th * ratio)
    tracking_xy = grid_centres((w, h), (tw, th))
    empty = np.zeros(len(tracking_xy), dtype=bool)
    reference_frames = {r["id"]: r for r in reference["frames"]}
    classes = reference["label_values"]
    mask_size = manifest["mask_size"]
    seed_proposal = None
    phases = defaultdict(list)
    for row in rows:
        frame_id = row["id"]
        ref = reference_frames.get(frame_id)
        phases[row["phase"] or "unmarked"].append(row)
        if ref is None or not ref.get("labels_tracking") or not ref["object_confident_machine"]:
            row["comparison"] = "reference_unavailable"
            continue
        if abs(ref["time"]["rgb_s"] - row["time_s"]) > TIME_TOLERANCE:
            raise ValueError(f"Mask timestamps differ at frame {frame_id}")
        if ref["time"]["clock_domain"] != manifest["clock_domain"]:
            raise ValueError(f"Mask timebases differ at frame {frame_id}")
        label_image = read_mask(artifact(job, ref["labels_tracking"]["path"]), (tw, th))
        native_xy = spaces.convert(tracking_xy, "tracking", "native_norm", frame_id)
        labels = categorical_sample(label_image, tracking_xy, classes["unavailable"])
        labels[~np.isfinite(native_xy).all(axis=1)] = classes["unavailable"]
        if not np.any(labels == classes["focus"]):
            row["comparison"] = "reference_focus_missing"
            continue

        image = stream.read(frame_id, row["time_s"], strict_gate=False)
        predicted = empty if image is None else sample_native_mask(image, native_xy)
        if row["seed"]:
            proposal = read_mask(replay_dir / "seed-proposal.png", mask_size)
            seed_proposal = scores(sample_native_mask(proposal, native_xy), labels, classes)
        row.update(scores(predicted, labels, classes), comparison="scored")
        row["strict_iou"] = row["iou"] if row["strict_gate_active"] else 0.0

    summary = dict(reference_revision=reference["revision"],
                   reference_mask_revision=reference["mask_revision"],
                   reference_role="offline machine-confident labels, comparative reference",
                   comparison_grid=dict(width=w, height=h, space="scaled tracking"),
                   excluded_labels=["uncertain", "unavailable"],
                   seed_proposal=seed_proposal, all_frames=summarize(rows),
                   by_phase={phase: summarize(group) for phase, group in phases.items()})
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_dir", type=Path)
    parser.add_argument("job", type=Path)
    parser.add_argument("prepared_manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", type=int, default=512)
    args = parser.parse_args()
    if args.side < 64:
        parser.error("comparison grid side must be at least 64")
    summary, rows = compare(args.replay_dir.resolve(), args.job.resolve(),
                            args.prepared_manifest, args.side)
    atomic_json(args.output, dict(summary=summary, frames=rows))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
