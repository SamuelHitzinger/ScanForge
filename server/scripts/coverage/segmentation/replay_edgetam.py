"""Replay official EdgeTAM from the recorded tap on forward RGB only."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing, nullcontext
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scanforge_server.handheld.adapter import decode_rgb
from scanforge_server.handheld.bundle import Bundle
from scanforge_server.handheld.provenance import atomic_json, sha256
from scripts.coverage.segmentation.mask_stream import SCHEMA
from scripts.edgetam.convert import SOURCE_REV, WEIGHTS_REV, WEIGHTS_SHA


SIZE = 1024
MASK_SIZE = 256


def select_frames(bundle, stride, limit):
    seed, seed_frame = bundle.seed, bundle.seed_frame()
    if not seed or not seed_frame or "seg" not in seed_frame or "t_rgb" not in seed_frame:
        raise ValueError("Recording needs a tap on a stored RGB frame")
    if abs(seed_frame["t_rgb"] - seed["t"]) > 1e-6:
        raise ValueError("Recorded tap and RGB frame disagree on timestamp")

    rgb = sorted((f for f in bundle.frames if "seg" in f and "t_rgb" in f),
                 key=lambda f: (f["seg"], f["seg_frame"]))
    if len({f["id"] for f in rgb}) != len(rgb):
        raise ValueError("Duplicate RGB frame IDs")
    if any(a["t_rgb"] >= b["t_rgb"] for a, b in zip(rgb, rgb[1:])):
        raise ValueError("Stored RGB timestamps must increase in decode order")
    start = next(i for i, f in enumerate(rgb) if f["id"] == seed["frame_id"])
    return seed, rgb[start::stride][:limit]


def load_model(work, device, seed_multimask=False):
    source = work / "source" / f"EdgeTAM-{SOURCE_REV}"
    checkpoint = work / "edgetam.pt"
    if not (source / "sam2/configs/edgetam.yaml").is_file():
        raise ValueError(f"Expected installed official EdgeTAM source at {source}")
    if sha256(checkpoint) != WEIGHTS_SHA:
        raise ValueError("Official EdgeTAM checkpoint SHA-256 mismatch")

    sys.path.insert(0, str(source))
    from sam2.build_sam import build_sam2
    from sam2.modeling.backbones import timm as backbone

    # The source constructor requests an ImageNet initialization before loading the
    # actual EdgeTAM checkpoint. The strict checkpoint load replaces all of it.
    create_model = backbone.create_model

    def create_uninitialized(name, *, pretrained, **kwargs):
        return create_model(name, pretrained=False, **kwargs)

    with patch.object(backbone, "create_model", create_uninitialized):
        # With the three-label box and tap prompt, allow the same three multimask
        # candidates that the community Core ML initializer always selects among.
        overrides = ["++model.multimask_max_pt_num=3"] if seed_multimask else []
        return build_sam2("configs/edgetam.yaml", str(checkpoint), device=device,
                          apply_postprocessing=False, hydra_overrides_extra=overrides)


class StreamingEdgeTAM:
    """One immutable seed memory and the newest accepted recurrent entries."""

    def __init__(self, torch, model, device, native_seed, native_roi, amp):
        self.torch = torch
        self.model = model
        self.device = device
        self.amp = amp
        self.mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
        points = [native_seed]
        labels = [1]
        if native_roi is not None:
            points = [native_roi[:2], native_roi[2:], *points]
            labels = [2, 3, 1]
        coords = np.clip(np.asarray(points) * SIZE - .5, 0, SIZE - 1)
        self.prompt = dict(point_coords=torch.tensor(coords, dtype=torch.float32,
                                                     device=device).unsqueeze(0),
                           point_labels=torch.tensor([labels], dtype=torch.int32, device=device))
        self.output = dict(cond_frame_outputs={}, non_cond_frame_outputs={})
        self.accepted = 0

    def step(self, bgr, *, seed):
        if seed != (self.accepted == 0):
            raise ValueError("Only the first accepted frame can condition EdgeTAM")
        torch = self.torch
        resized = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).unsqueeze(0)
        image = (image.float() / 255 - self.mean) / self.std
        prompt = self.prompt if seed else None
        # Accepted-frame indexing matches the rolling memory policy when a proposal is
        # rejected. There are no decoded future frames available to the model.
        idx = self.accepted
        autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if self.amp else nullcontext())
        with torch.inference_mode(), autocast:
            _, features, positions, sizes = self.model._prepare_backbone_features(
                self.model.forward_image(image))
            _, sam, _, _ = self.model._track_step(
                idx, seed, features, positions, sizes, prompt, None, self.output,
                idx + 1, False, None)
            _, _, ious, logits, high, pointer, score_tensor = sam
            best_iou, score = torch.stack((ious.max(), score_tensor.reshape(()))).float().cpu().tolist()
            mask = (logits[0, 0] > 0).cpu().numpy()
            if mask.shape != (MASK_SIZE, MASK_SIZE):
                raise ValueError(f"Unexpected logit output size: {mask.shape}")
            area = np.count_nonzero(mask)
            if not np.isfinite([best_iou, score]).all():
                status = "nonfinite_score"
            elif best_iou < .5 or score <= 0:
                status = "low_confidence"
            elif not 64 <= area < 58_982:
                status = "area_out_of_range"
            else:
                status = "accepted"
                entry = dict(obj_ptr=pointer)
                self.model._encode_memory_in_output(features, sizes, prompt, True,
                                                    high, score_tensor, entry)
                if seed:
                    self.output["cond_frame_outputs"][idx] = entry
                else:
                    history = self.output["non_cond_frame_outputs"]
                    history[idx] = entry
                    history.pop(idx - max(self.model.num_maskmem - 1,
                                          self.model.max_obj_ptrs_in_encoder - 1), None)
                self.accepted += 1
        return mask, dict(status=status, predicted_area_px=area,
                          predicted_iou=best_iou if np.isfinite(best_iou) else None,
                          object_score_logit=score if np.isfinite(score) else None)


def write_seed_image(path, bgr, mask, seed):
    image = cv2.resize(bgr, (960, round(bgr.shape[0] * 960 / bgr.shape[1])),
                       interpolation=cv2.INTER_AREA)
    h, w = image.shape[:2]
    mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
    overlap = mask == 1
    image[overlap] = .6 * image[overlap] + .4 * np.array([70, 245, 70])
    if seed.get("roi"):
        x0, y0, x1, y1 = np.rint(np.asarray(seed["roi"]) * [w, h, w, h] - .5).astype(int)
        cv2.rectangle(image, (x0, y0), (x1, y1), (0, 220, 255), 2)
    point = tuple(np.rint(np.array([seed["x"] * w, seed["y"] * h]) - .5).astype(int))
    cv2.drawMarker(image, point, (35, 35, 245), cv2.MARKER_CROSS, 23, 3)
    if not cv2.imwrite(str(path), image):
        raise OSError("Failed to write seed image")


def replay(bundle_path, model_work, output, stride, limit, device, amp, threads,
           seed_prompt, seed_multimask):
    import torch

    bundle = Bundle.load(bundle_path)
    seed, selected = select_frames(bundle, stride, limit)
    native_roi = seed["roi"] if seed_prompt == "tap-roi" else None
    if seed_prompt == "tap-roi" and native_roi is None:
        raise ValueError("The recorded tap has no ROI for a box prompt")
    recorded_seed = bundle.manifest["seed"]
    wanted = {f["id"]: f for f in selected}
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA PyTorch is unavailable. Use --device cpu or a CUDA environment.")
    if amp and (device != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--amp requires CUDA with bfloat16 support")
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    output.mkdir(parents=True, exist_ok=False)
    masks = output / "masks"
    masks.mkdir()
    manifest = dict(schema=SCHEMA, model="official PyTorch EdgeTAM",
                    phone_runtime_parity=False, source_revision=SOURCE_REV,
                    checkpoint_revision=WEIGHTS_REV, checkpoint_sha256=WEIGHTS_SHA,
                    bundle_manifest_sha256=sha256(bundle.root / "manifest.json"),
                    frame_log_sha256=sha256(bundle.root / "frames.jsonl"),
                    seed=seed, seed_prompt=seed_prompt, seed_multimask=seed_multimask,
                    recorded_roi_source=recorded_seed.get("roi_source"),
                    recorded_live_segmentation_prompt=recorded_seed.get("live_segmentation_prompt"),
                    mask_space="native_norm",
                    native_size=[bundle.rgb_format["width"], bundle.rgb_format["height"]],
                    clock_domain=bundle.clock_domain, mask_size=[MASK_SIZE, MASK_SIZE],
                    sampling="exact seed then every nth stored RGB frame", stride=stride,
                    frame_limit=limit, requested_frames=len(selected), phases=bundle.phases,
                    gate=dict(min_predicted_iou=.5, min_object_score_logit_exclusive=0,
                              min_area_px=64, max_area_px_exclusive=58_982),
                    rejected_proposals_update_memory=False,
                    device=device, amp_bfloat16=amp, torch_version=str(torch.__version__),
                    frames="frames.jsonl", mask_foreground=255)
    atomic_json(output / "manifest.json", manifest)

    start = time.perf_counter()
    model = load_model(model_work, device, seed_multimask)
    stream = StreamingEdgeTAM(torch, model, device, (seed["x"], seed["y"]), native_roi, amp)
    counts = Counter()
    first_rejection = None
    warnings = []
    with (output / "frames.jsonl").open("w", encoding="utf-8", buffering=1) as journal:
        with closing(decode_rgb(bundle, warnings=warnings)) as frames:
            for frame_id, bgr in frames:
                if frame_id not in wanted:
                    continue
                frame = wanted.pop(frame_id)
                t = frame["t_rgb"]
                if bgr.shape[1::-1] != tuple(manifest["native_size"]):
                    raise ValueError(f"Decoded RGB size changed at frame {frame_id}")
                if bundle.orientation["mirrored"]:
                    bgr = np.fliplr(bgr)
                start_step = time.perf_counter()
                is_seed = frame_id == seed["frame_id"]
                mask_path = None
                if not is_seed and stream.accepted == 0:
                    prediction = dict(status="seed_rejected", predicted_area_px=None,
                                      predicted_iou=None, object_score_logit=None)
                    elapsed_ms = None
                else:
                    mask, prediction = stream.step(bgr, seed=is_seed)
                    elapsed_ms = (time.perf_counter() - start_step) * 1000
                    if prediction["status"] == "accepted":
                        mask_path = f"masks/f_{frame_id:06d}.png"
                        if not cv2.imwrite(str(output / mask_path), mask.astype(np.uint8) * 255):
                            raise OSError(f"Failed to write mask for {frame_id}")
                    if is_seed:
                        write_seed_image(output / "seed-annotated.png", bgr, mask, seed)
                        if not cv2.imwrite(str(output / "seed-proposal.png"), mask.astype(np.uint8) * 255):
                            raise OSError("Failed to write seed proposal")
                status = prediction["status"]
                if status != "accepted" and first_rejection is None:
                    first_rejection = dict(id=frame_id, time_s=t, status=status)
                row = dict(id=frame_id, time_s=t, phase=bundle.phase_at(t), seed=is_seed,
                           strict_gate_active=first_rejection is None,
                           inference_ms=elapsed_ms, mask=mask_path, **prediction)
                journal.write(json.dumps(row, allow_nan=False) + "\n")
                counts[status] += 1
                done = sum(counts.values())
                if done == 1 or done % 50 == 0 or not wanted:
                    print(f"{done}/{len(selected)} frames, {counts['accepted']} accepted", flush=True)
                if not wanted:
                    break
    if wanted:
        raise ValueError(f"Decoding omitted {len(wanted)} scheduled RGB frames")
    manifest.update(status_counts=dict(counts), first_rejection=first_rejection,
                    warnings=warnings, elapsed_s=time.perf_counter() - start)
    atomic_json(output / "manifest.json", manifest)
    atomic_json(output / "replay.done", {"frames": sum(counts.values())})
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-work", type=Path, default=Path("~/scanforge-edgetam"))
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed-prompt", choices=("tap", "tap-roi"), default="tap")
    parser.add_argument("--seed-multimask", action="store_true",
                        help="allow three mask candidates for the box and tap, like the Core ML initializer")
    args = parser.parse_args()
    if min(args.stride, args.threads) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("stride, threads and limit must be positive")
    if args.seed_multimask and args.seed_prompt != "tap-roi":
        parser.error("the tap already uses multimask and needs no override")
    manifest = replay(args.bundle, args.model_work.expanduser().resolve(), args.output,
                      args.stride, args.limit, args.device, args.amp, args.threads,
                      args.seed_prompt, args.seed_multimask)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
