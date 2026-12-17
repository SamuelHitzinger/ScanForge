"""Re-evaluate the fixed working budget inside the PC masks. Keep ingest immutable."""
from contextlib import closing

import cv2
import numpy as np

from . import adapter, masks, quality
from .bundle import Bundle
from .source_catalog import file_record
from ..tools import ToolError


def groups(frames, seed):
    """Keep each original time slot and the exact tapped frame."""
    tracked = [f for f in frames if f["use"]["track"] and f.get("phase") == "scan"
               and f["id"] != seed and not f.get("focus_transition")]
    anchors = [f for f in tracked if f["use"]["pose"]]
    if not anchors:
        return
    t = [f["t"] for f in anchors]
    cuts = np.searchsorted([f["t"] for f in tracked], (np.array(t[1:]) + t[:-1]) / 2)
    for anchor, part in zip(anchors, np.split(np.array(tracked, dtype=object), cuts)):
        yield anchor["id"], [f["id"] for f in part]


def native_score(image, label, spaces, fid):
    # Map a deterministic sample of *interior* mask pixels back to the original
    # video. Avoid an expensive full-resolution remap of every candidate.
    inside = cv2.erode((label == 1).astype(np.uint8), np.ones((5, 5), np.uint8))
    y, x = np.nonzero(inside)
    area = len(x)
    if area < 128:
        return None
    step = max(1, area // 8192)
    xy = np.stack([x[::step], y[::step]], axis=1)
    native = spaces.convert(xy, "tracking", "native", fid)
    h, w = image.shape[:2]
    valid = ((native >= 1) & (native < (w - 1, h - 1))).all(axis=1)
    x, y = np.rint(native[valid]).astype(int).T
    # Vectors must stay in bounds after rounding.
    x, y = x.clip(1, w-2), y.clip(1, h-2)
    if len(x) < 128:
        return None
    def luma(x, y):
        bgr = image[y, x].astype(np.float32)
        return bgr[:, 0]*0.114 + bgr[:, 1]*0.587 + bgr[:, 2]*0.299
    a = luma(x, y)
    b, c = luma(x+1, y), luma(x, y+1)
    left, up = luma(x-1, y), luma(x, y-1)
    flat = (abs(b-left) + abs(c-up) <= 8) & (a > 5) & (a < 250)
    diagonal = (a - b - c + luma(x+1, y+1)) / 2
    noise = float(np.median(abs(diagonal[flat])) / 0.67449) if flat.sum() >= 64 else None
    lap = 4*a - b - c - left - up
    signal = max(0., float(lap.var()) - 20 * noise**2) if noise is not None else None
    return dict(area=area, detail=signal, noise=noise, clipped=float(np.mean((a >= 250) | (a <= 5))))


def score_groups(bundle, frames, seed, directory, statuses, spaces, cancel):
    by_id = {f["id"]: f for f in frames}
    # One streaming pass, at most one bin retained. A long gap must not turn
    # into an unbounded queue of native resolution buffers.
    wanted = {f["id"] for f in frames if f["use"]["track"] and masks.reconstruction_usable(statuses.get(f["id"]))}
    if not wanted:
        return
    with closing(adapter.decode_rgb(bundle, cancel=cancel, wanted_ids=wanted)) as decoder:
        current = next(decoder, None)
        for anchor, ids in groups(frames, seed):
            scores, samples = {}, {}
            nearest = sorted((i for i in ids if i in wanted), key=lambda i: abs(by_id[i]["t"] - by_id[anchor]["t"]))[:6]
            for fid in sorted(nearest):
                while current is not None and current[0] < fid:
                    current = next(decoder, None)
                if current is None or current[0] != fid:
                    continue
                label = cv2.imread(str(directory / "labels_track" / f"f_{fid:06d}.png"), cv2.IMREAD_GRAYSCALE)
                if label is None or label.shape[::-1] != tuple(spaces.data["tracking"]):
                    continue
                samples[fid] = current[1], label
                scores[fid] = native_score(current[1], label, spaces, fid)
            chosen = quality.choose(anchor, ids, scores, by_id)
            yield anchor, chosen, scores, samples
        # Let the decoder validate its final segment too.
        for _ in decoder:
            pass


def refine(root, staging, target, rows, table, ingest, directory, statuses, spaces, cancel, *, provenance=None):
    fs = table["frames"]
    seed = (table.get("seed") or {}).get("frame_id")
    if not spaces or seed is None or not any(f.get("frame_quality") for f in fs):
        return {}
    folder = (root / ingest["recording_root"]).resolve()
    if not folder.is_relative_to(root.resolve()):
        raise ToolError("Recording root escaped the job")
    if not any(masks.reconstruction_usable(s) for s in statuses.values()):
        return {}
    if provenance is not None:
        inputs = {}
        for name, digest in ingest["recording_sha256"].items():
            if name not in ("manifest.json", "frames.jsonl") and not name.startswith("video/"):
                continue
            path = (folder / name).resolve()
            if not path.is_relative_to(folder):
                raise ToolError("Recording input escaped its folder")
            inputs[path.relative_to(root.resolve()).as_posix()] = digest
        provenance.declare(inputs=list(inputs))
        if any(provenance.fingerprint["inputs"].get(name) != digest for name, digest in inputs.items()):
            raise ToolError("The original capture changed after ingest")
    bundle = Bundle.load(folder)
    if bundle.mode != "avf-lidar":
        return {}
    by_id = {f["id"]: f for f in fs}
    records = {r["id"]: r for r in rows}
    stats = dict(version=1, slots=0, changed=0, denoised=0)
    for anchor, fid, scores, samples in score_groups(bundle, fs, seed, directory, statuses, spaces, cancel):
        stats["slots"] += 1
        if not scores.get(fid):
            continue
        row = records[fid]
        row["object_image_quality"] = scores[fid]
        source = by_id[fid]
        iso = source.get("iso")
        noisy = (type(iso) in (int, float) and iso >= 800 and (scores[fid]["noise"] or 0) >= 1.5)
        neighbours = []
        if noisy:
            for i in sorted(samples, key=lambda i: abs(i-fid)):
                if i == fid or abs(source["t"] - by_id[i]["t"]) > 0.1 or not scores.get(i):
                    continue
                other = by_id[i]
                if other.get("focus_group") != source.get("focus_group") or quality.motion(other) > 2.4:
                    continue
                if type(other.get("iso")) not in (int, float) or abs(other["iso"] / iso - 1) > 0.04:
                    continue
                t0, t1 = source.get("exposure_s"), other.get("exposure_s")
                if not all(type(v) in (int, float) and 0 < v <= 1 for v in (t0, t1)) or abs(t1 / t0 - 1) > 0.04:
                    continue
                neighbours.append(i)
                if len(neighbours) == 2:
                    break
        if anchor == fid and not neighbours:
            continue

        def corrected(i):
            image, label = samples[i]
            rectified = quality.remap(image, *spaces.remap(i, "working"))
            inside = cv2.resize(label, rectified.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT) == 1
            return rectified, cv2.erode(inside.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)

        image, mask = corrected(fid)
        used = 0
        if neighbours:
            # Bound ECC work to the subject. Preserve its silhouette and background.
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
            if 0 < w*h <= 4_000_000:
                rect = np.s_[max(0, y-24):y+h+24, max(0, x-24):x+w+24]
                candidates = []
                for i in neighbours:
                    other, support = corrected(i)
                    candidates.append((other[rect].copy(), support[rect].copy()))
                image[rect], used = quality.merge_burst(image[rect], candidates, mask[rect])
        if not used and fid == anchor:
            continue
        name = f"quality_{fid:06d}.jpg"
        if not cv2.imwrite(str(staging / name), image, [cv2.IMWRITE_JPEG_QUALITY, 98]):
            raise ToolError("Could not save refined working frame")
        ref = file_record(root, staging / name, role="derived_working_rgb")
        ref["path"] = (target / name).relative_to(root).as_posix()
        if anchor != fid:
            old = records[anchor]
            old["rgb_working"] = None
            old["selection"]["working_rgb"] = False
            stats["changed"] += 1
        row["rgb_working"] = ref
        row["selection"].update(working_rgb=True, original_slot=anchor, burst_candidates=neighbours,
                                burst_used=used)
        stats["denoised"] += int(used > 0)
    return stats
