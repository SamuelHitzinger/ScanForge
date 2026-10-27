"""Object isolation: prompt / tap -> keyframe masks -> geometry-guided masks for every image.

Runs as a separate process (``python -m scanforge_server.pipeline.segment <stage> <job_dir>``)
so GPU memory is released before COLMAP's dense stereo starts.

Design (see docs/WEB-PLAN.md):
1. Detect the prompted object (Grounding DINO) on every registered image (cheap, 1024 px).
2. Estimate the object centre from detection rays, pick keyframes spread around it.
3. SAM 2.1 masks on keyframes (detection box, or the user's tap points) -> reviewed by the user.
4. Seeds = sparse SfM points actually OBSERVED inside the (eroded) keyframe masks and never
   observed outside the (dilated) masks. Negatives = observed outside in >=2 keyframes.
5. Every image: SAM 2.1 prompted with a box + positive/negative points from the seeds it
   observes. Inconsistent results are retried with the detection box, else blanked (conservative:
   an empty mask removes that view from fusion instead of letting the table in).
All coordinates are in RAW image pixels (EXIF orientation is never applied to the working
images); models see an upright copy and results are rotated back.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from .colmap_model import Model, read_model

GDINO_ID = "IDEA-Research/grounding-dino-base"
SAM_ID = "facebook/sam2.1-hiera-large"
DETECT_SIZE = 1024
REVIEW_SIZE = 768


# ----------------------------------------------------------------------------- orientation

def to_upright(arr: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 6:
        return np.rot90(arr, -1)
    if orientation == 8:
        return np.rot90(arr, 1)
    if orientation == 3:
        return np.rot90(arr, 2)
    return arr


def to_raw(arr: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 6:
        return np.rot90(arr, 1)
    if orientation == 8:
        return np.rot90(arr, -1)
    if orientation == 3:
        return np.rot90(arr, 2)
    return arr


def raw_pt_to_upright(xy: np.ndarray, orientation: int, w: int, h: int) -> np.ndarray:
    """Raw (W x H) pixel coords -> upright pixel coords."""
    x, y = xy[..., 0], xy[..., 1]
    if orientation == 6:
        return np.stack([h - y, x], axis=-1)
    if orientation == 8:
        return np.stack([y, w - x], axis=-1)
    if orientation == 3:
        return np.stack([w - x, h - y], axis=-1)
    return xy.copy()


def upright_pt_to_raw(xy: np.ndarray, orientation: int, w: int, h: int) -> np.ndarray:
    x, y = xy[..., 0], xy[..., 1]
    if orientation == 6:
        return np.stack([y, h - x], axis=-1)
    if orientation == 8:
        return np.stack([w - y, x], axis=-1)
    if orientation == 3:
        return np.stack([w - x, h - y], axis=-1)
    return xy.copy()


def raw_box_to_upright(box, orientation, w, h):
    pts = raw_pt_to_upright(np.array([[box[0], box[1]], [box[2], box[3]]], dtype=float), orientation, w, h)
    return [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]


def upright_box_to_raw(box, orientation, w, h):
    pts = upright_pt_to_raw(np.array([[box[0], box[1]], [box[2], box[3]]], dtype=float), orientation, w, h)
    return [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]


# ----------------------------------------------------------------------------- job files

@dataclass
class JobFiles:
    root: Path

    @property
    def images(self) -> Path: return self.root / "images"
    @property
    def seg(self) -> Path: return self.root / "seg"
    @property
    def masks(self) -> Path: return self.root / "masks"
    @property
    def sparse_txt(self) -> Path: return self.root / "colmap" / "txt"

    def meta(self) -> dict:
        return json.loads((self.root / "image_meta.json").read_text(encoding="utf-8"))

    def settings(self) -> dict:
        return json.loads((self.root / "job.json").read_text(encoding="utf-8"))

    def prompts(self) -> dict:
        p = self.seg / "prompts.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def log(msg: str) -> None:
    print(msg, flush=True)


def progress(fraction: float, text: str = "") -> None:
    # Parsed by the runner: lines starting with @@progress
    print(f"@@progress {fraction:.4f} {text}", flush=True)


# ----------------------------------------------------------------------------- models

class Models:
    def __init__(self, cache_dir: Path):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"loading models on {self.device}")
        self.gd_proc = AutoProcessor.from_pretrained(GDINO_ID, cache_dir=cache_dir)
        self.gd = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID, cache_dir=cache_dir).to(self.device).eval()
        self.sam_proc = Sam2Processor.from_pretrained(SAM_ID, cache_dir=cache_dir)
        self.sam = Sam2Model.from_pretrained(SAM_ID, cache_dir=cache_dir).to(self.device).eval()

    def detect(self, image: PILImage.Image, prompt: str, threshold=0.3, text_threshold=0.25):
        """Returns list of (box[x1,y1,x2,y2] in this image's pixels, score), best first."""
        text = prompt.strip().lower().rstrip(".") + "."
        inputs = self.gd_proc(images=image, text=text, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.gd(**inputs)
        res = self.gd_proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=threshold, text_threshold=text_threshold,
            target_sizes=[(image.height, image.width)])[0]
        dets = [(b.tolist(), float(s)) for b, s in zip(res["boxes"].cpu(), res["scores"].cpu())]
        return sorted(dets, key=lambda d: -d[1])

    def segment(self, image: PILImage.Image, box=None, points=None, labels=None):
        """SAM 2.1 on one upright image. Returns (bool mask HxW, score)."""
        kwargs = {}
        multimask = box is None
        if box is not None:
            kwargs["input_boxes"] = [[list(map(float, box))]]
        if points:
            kwargs["input_points"] = [[[list(map(float, p)) for p in points]]]
            kwargs["input_labels"] = [[list(map(int, labels))]]
        inputs = self.sam_proc(images=image, return_tensors="pt", **kwargs).to(self.device)
        with self.torch.inference_mode():
            out = self.sam(**inputs, multimask_output=multimask)
        masks = self.sam_proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
        # masks: (objects=1, n_masks, H, W)
        scores = out.iou_scores.cpu()[0, 0]
        best = int(scores.argmax())
        return masks[0, best].numpy().astype(bool), float(scores[best])


# ----------------------------------------------------------------------------- helpers

def load_upright(path: Path, orientation: int, max_side: int | None = None):
    im = PILImage.open(path)
    im.draft("RGB", (max_side, max_side)) if max_side else None
    im = im.convert("RGB")
    raw_w, raw_h = PILImage.open(path).size
    arr = to_upright(np.asarray(im), orientation)
    up = PILImage.fromarray(np.ascontiguousarray(arr))
    scale = 1.0
    if max_side and max(up.size) > max_side:
        scale = max_side / max(up.size)
        up = up.resize((round(up.width * scale), round(up.height * scale)), PILImage.Resampling.LANCZOS)
    # scale relative to the full-resolution upright image
    full_long = max(raw_w, raw_h)
    return up, max(up.size) / full_long, (raw_w, raw_h)


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    import cv2
    if radius <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    import cv2
    if radius <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.erode(mask.astype(np.uint8), k) > 0


def overlay(image: PILImage.Image, mask: np.ndarray, points=None) -> PILImage.Image:
    import cv2
    arr = np.asarray(image.convert("RGB")).copy()
    m = np.asarray(PILImage.fromarray(mask.astype(np.uint8) * 255).resize(image.size, PILImage.Resampling.NEAREST)) > 0
    tint = arr.copy()
    tint[m] = (0.45 * arr[m] + 0.55 * np.array([40, 220, 90])).astype(np.uint8)
    tint[~m] = (0.55 * arr[~m]).astype(np.uint8)
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(tint, contours, -1, (60, 255, 120), 2)
    for (x, y, lab) in points or []:
        cv2.circle(tint, (int(x), int(y)), 9, (255, 255, 255), -1)
        cv2.circle(tint, (int(x), int(y)), 6, (40, 200, 80) if lab else (230, 50, 50), -1)
    return PILImage.fromarray(tint)


def ray(model: Model, image, px: np.ndarray):
    cam = model.cameras[image.camera_id]
    xn = cam.image_to_normalized(px.reshape(1, 2))[0]
    d = image.R.T @ np.array([xn[0], xn[1], 1.0])
    return image.center, d / np.linalg.norm(d)


def intersect_rays(origins: np.ndarray, dirs: np.ndarray, iterations: int = 3) -> np.ndarray | None:
    """Least-squares closest point to a set of rays, with simple outlier rejection."""
    keep = np.ones(len(origins), dtype=bool)
    point = None
    for _ in range(iterations):
        if keep.sum() < 2:
            break
        A = np.zeros((3, 3))
        b = np.zeros(3)
        for o, d in zip(origins[keep], dirs[keep]):
            P = np.eye(3) - np.outer(d, d)
            A += P
            b += P @ o
        point = np.linalg.lstsq(A, b, rcond=None)[0]
        v = point - origins
        dist = np.linalg.norm(v - (np.sum(v * dirs, axis=1)[:, None]) * dirs, axis=1)
        med = np.median(dist[keep])
        keep = dist <= max(2.5 * med, 1e-9)
    return point


def farthest_directions(dirs: np.ndarray, scores: np.ndarray, k: int) -> list[int]:
    chosen = [int(np.argmax(scores))]
    dmin = 1 - dirs @ dirs[chosen[0]]
    while len(chosen) < min(k, len(dirs)):
        # prefer far-apart directions, lightly weighted by detection confidence
        idx = int(np.argmax(dmin * (0.5 + 0.5 * scores)))
        if dmin[idx] <= 1e-6:
            break
        chosen.append(idx)
        dmin = np.minimum(dmin, 1 - dirs @ dirs[idx])
    return chosen


def mask_path(files: JobFiles, name: str) -> Path:
    return files.masks / (name + ".png")


def save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.fromarray(mask.astype(np.uint8) * 255).save(path)


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(PILImage.open(path).convert("L")) > 127


# ----------------------------------------------------------------------------- stage: keyframes

def stage_keyframes(job_dir: Path) -> None:
    files = JobFiles(job_dir)
    settings = files.settings()
    prompts = files.prompts()
    text = (prompts.get("prompt") or settings.get("prompt") or "").strip()
    meta = files.meta()
    model = read_model(files.sparse_txt)
    images = sorted(model.images.values(), key=lambda im: im.name)
    models = Models(Path(settings["cache_dir"]))
    files.seg.mkdir(parents=True, exist_ok=True)
    (files.seg / "review").mkdir(exist_ok=True)

    detect_prompt = text or "the main object on the table"
    detections = {}
    for i, im in enumerate(images):
        info = meta[im.name]
        up, s, (w, h) = load_upright(files.images / im.name, info["orientation"], DETECT_SIZE)
        dets = models.detect(up, detect_prompt)
        if not text:
            # Auto mode: prefer large, central detections.
            def auto_score(d):
                bx = d[0]
                cx = (bx[0] + bx[2]) / 2 / up.width - 0.5
                cy = (bx[1] + bx[3]) / 2 / up.height - 0.5
                area = (bx[2] - bx[0]) * (bx[3] - bx[1]) / (up.width * up.height)
                return d[1] * (1 - min(1, math.hypot(cx, cy) / 0.6)) * (0.3 + min(area, 0.5))
            dets = sorted(dets, key=lambda d: -auto_score(d))
        if dets:
            box_up = [v / s for v in dets[0][0]]
            box_raw = upright_box_to_raw(box_up, info["orientation"], w, h)
            detections[im.name] = {"box": box_raw, "score": dets[0][1], "candidates": len(dets)}
        progress(0.6 * (i + 1) / len(images), f"Finding the object {i + 1}/{len(images)}")
    (files.seg / "detections.json").write_text(json.dumps(detections, indent=1), encoding="utf-8")

    user_kf = prompts.get("keyframes", {})  # name -> {"points": [[x, y, label], ...]} raw px
    names = [im.name for im in images]
    by_name = {im.name: im for im in images}

    if user_kf:
        chosen = [n for n in user_kf if n in by_name]
        # keep previously shown keyframes too, so the user sees the same set
        prev = files.seg / "keyframes.json"
        if prev.exists():
            for k in json.loads(prev.read_text(encoding="utf-8"))["keyframes"]:
                if k["name"] in by_name and k["name"] not in chosen:
                    chosen.append(k["name"])
    else:
        cands = [n for n in names if n in detections and detections[n]["score"] >= 0.3]
        if len(cands) < 2:
            cands = [n for n in names if n in detections]
        if not cands:
            # Nothing matched the prompt: show views spread around the scene so the user can tap.
            pts = np.array([p.xyz for p in model.points.values()])
            centre = np.median(pts, axis=0) if len(pts) else np.mean([im.center for im in images], axis=0)
            dirs = np.array([im.center - centre for im in images])
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            picked = [images[i].name for i in farthest_directions(dirs, np.ones(len(images)), 6)]
            keyframes = []
            for j, name in enumerate(picked):
                info = meta[name]
                up, _, (w, h) = load_upright(files.images / name, info["orientation"], REVIEW_SIZE)
                up.save(files.seg / "review" / f"kf_{j}.jpg", quality=88)
                keyframes.append({"name": name, "review": f"kf_{j}.jpg", "score": 0.0, "source": "none",
                                  "coverage": 0.0, "review_size": [up.width, up.height],
                                  "orientation": info["orientation"], "raw_size": [w, h]})
            (files.seg / "keyframes.json").write_text(json.dumps(
                {"keyframes": keyframes, "status": "not_found", "prompt": text, "trusted": []}, indent=1),
                encoding="utf-8")
            log("object not found in any image; showing views for tapping")
            return
        origins, dirs = [], []
        for n in cands:
            b = detections[n]["box"]
            o, d = ray(model, by_name[n], np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]))
            origins.append(o)
            dirs.append(d)
        centre = intersect_rays(np.array(origins), np.array(dirs))
        if centre is None:
            centre = np.mean([by_name[n].center for n in cands], axis=0)
        view_dirs = np.array([by_name[n].center - centre for n in cands])
        view_dirs /= np.linalg.norm(view_dirs, axis=1, keepdims=True)
        scores = np.array([detections[n]["score"] for n in cands])
        chosen = [cands[i] for i in farthest_directions(view_dirs, scores, 6)]

    keyframes = []
    for j, name in enumerate(chosen):
        info = meta[name]
        up, s, (w, h) = load_upright(files.images / name, info["orientation"], None)
        pts_raw = user_kf.get(name, {}).get("points", [])
        if pts_raw:
            pts_up = raw_pt_to_upright(np.array([[p[0], p[1]] for p in pts_raw], dtype=float), info["orientation"], w, h)
            mask_up, score = models.segment(up, None, pts_up.tolist(), [int(p[2]) for p in pts_raw])
            source = "tap"
        elif name in detections:
            box_up = raw_box_to_upright(detections[name]["box"], info["orientation"], w, h)
            mask_up, score = models.segment(up, box_up)
            source = "prompt"
        else:
            continue
        mask_raw = to_raw(mask_up, info["orientation"])
        save_mask(files.seg / "kf_masks" / (name + ".png"), mask_raw)
        rs = REVIEW_SIZE / max(up.size)
        small = up.resize((round(up.width * rs), round(up.height * rs)), PILImage.Resampling.LANCZOS)
        pts_small = []
        if pts_raw:
            pts_small = [(x * rs, y * rs, int(p[2])) for (x, y), p in zip(pts_up.tolist(), pts_raw)]
        overlay(small, mask_up, pts_small).save(files.seg / "review" / f"kf_{j}.jpg", quality=88)
        keyframes.append({"name": name, "review": f"kf_{j}.jpg", "score": score, "source": source,
                          "coverage": float(mask_up.mean()), "review_size": [small.width, small.height],
                          "orientation": info["orientation"], "raw_size": [w, h]})
        progress(0.6 + 0.4 * (j + 1) / len(chosen), f"Masking keyframe {j + 1}/{len(chosen)}")

    status = "ok" if keyframes else "not_found"
    (files.seg / "keyframes.json").write_text(json.dumps(
        {"keyframes": keyframes, "status": status, "prompt": text,
         "trusted": [k["name"] for k in keyframes if k["source"] == "tap"] or [k["name"] for k in keyframes]},
        indent=1), encoding="utf-8")
    log(f"keyframes: {len(keyframes)} ({status})")


# ----------------------------------------------------------------------------- stage: all masks

def compute_seeds(model: Model, kf_masks: dict[str, np.ndarray]):
    """Positive / negative sparse point ids from trusted keyframe masks, using OBSERVATIONS
    (real visibility), not projections."""
    eroded, dilated = {}, {}
    for name, m in kf_masks.items():
        r = max(2, int(0.006 * max(m.shape)))
        eroded[name] = erode(m, r)
        dilated[name] = dilate(m, r)
    name_of = {im.id: im.name for im in model.images.values()}
    counts = {}
    for pid, p in model.points.items():
        inside = outside = 0
        for iid, idx in zip(p.image_ids, p.point2D_idxs):
            n = name_of.get(int(iid))
            if n not in kf_masks:
                continue
            x, y = model.images[int(iid)].xys[idx]
            m_in, m_out = eroded[n], dilated[n]
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= xi < m_in.shape[1] and 0 <= yi < m_in.shape[0]):
                continue
            if m_in[yi, xi]:
                inside += 1
            elif not m_out[yi, xi]:
                outside += 1
        counts[pid] = (inside, outside)
    neg = {pid for pid, (i, o) in counts.items() if o >= 2 and i == 0}
    # Prefer points seen inside >= 2 keyframes (robust to a single imperfect mask). Small or
    # smooth objects have few sparse points, so fall back to one sighting inside the ERODED mask
    # (never seen outside the dilated one) when that leaves too few seeds.
    pos = {pid for pid, (i, o) in counts.items() if i >= min(2, len(kf_masks)) and o == 0}
    if len(pos) < 30:
        pos = {pid for pid, (i, o) in counts.items() if i >= 1 and o == 0}
    return pos, neg


def pick_spread(points: np.ndarray, k: int) -> np.ndarray:
    if len(points) <= k:
        return points
    chosen = [int(np.argmin(np.linalg.norm(points - points.mean(0), axis=1)))]
    d = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < k:
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(points - points[i], axis=1))
    return points[chosen]


def stage_allmasks(job_dir: Path) -> None:
    files = JobFiles(job_dir)
    settings = files.settings()
    meta = files.meta()
    model = read_model(files.sparse_txt)
    kfj = json.loads((files.seg / "keyframes.json").read_text(encoding="utf-8"))
    trusted = kfj.get("trusted") or [k["name"] for k in kfj["keyframes"]]
    kf_masks = {n: load_mask(files.seg / "kf_masks" / (n + ".png")) for n in trusted
                if (files.seg / "kf_masks" / (n + ".png")).exists()}
    if not kf_masks:
        raise SystemExit("no keyframe masks to propagate")
    detections = json.loads((files.seg / "detections.json").read_text(encoding="utf-8"))
    pos, neg = compute_seeds(model, kf_masks)
    log(f"seeds: {len(pos)} positive, {len(neg)} negative from {len(kf_masks)} keyframes")
    # Very few seeds (small/smooth object): use the per-photo prompt detections instead.
    detection_mode = len(pos) < 8
    if detection_mode:
        log(f"only {len(pos)} seed points: using per-photo detections")
        if not detections:
            raise SystemExit("The object couldn't be followed across the photos. Tap it in more of the "
                             "review photos, or describe it differently.")
    pos_xyz = np.array([model.points[p].xyz for p in pos]).reshape(-1, 3)

    models = Models(Path(settings["cache_dir"]))
    report = {"seeds_pos": len(pos), "seeds_neg": len(neg), "images": {}}
    images = sorted(model.images.values(), key=lambda im: im.name)
    (files.seg / "thumbs").mkdir(parents=True, exist_ok=True)

    for i, im in enumerate(images):
        info = meta[im.name]
        w, h = info["width"], info["height"]
        long_side = max(w, h)
        if im.name in kf_masks:
            mask_raw = kf_masks[im.name]
            status = "keyframe"
        elif detection_mode:
            if im.name in detections:
                o = info["orientation"]
                box = detections[im.name]["box"]
                up, _, _ = load_upright(files.images / im.name, o, None)
                mask_up, _ = models.segment(up, raw_box_to_upright(box, o, w, h))
                mask_raw = to_raw(mask_up, o)
                status = "ok_detection" if check_box(mask_raw, box) else "inconsistent"
            else:
                status = "no_detection"
            if status != "ok_detection":
                mask_raw = np.zeros((h, w), dtype=bool)
        else:
            obs_pos = np.array([im.xys[k] for k, pid in enumerate(im.point3D_ids) if pid in pos]).reshape(-1, 2)
            obs_neg = np.array([im.xys[k] for k, pid in enumerate(im.point3D_ids) if pid in neg]).reshape(-1, 2)
            proj, z = model.project(im, pos_xyz)
            proj = proj[(z > 0) & (proj[:, 0] >= 0) & (proj[:, 0] < w) & (proj[:, 1] >= 0) & (proj[:, 1] < h)]
            support = obs_pos if len(obs_pos) >= 8 else proj
            if len(support) < 4:
                mask_raw = np.zeros((h, w), dtype=bool)
                status = "no_view"
            else:
                lo = np.percentile(support, 2, axis=0)
                hi = np.percentile(support, 98, axis=0)
                pad = 0.12 * (hi - lo) + 0.01 * long_side
                box = [max(0, lo[0] - pad[0]), max(0, lo[1] - pad[1]), min(w, hi[0] + pad[0]), min(h, hi[1] + pad[1])]
                ppts = pick_spread(obs_pos, 5) if len(obs_pos) else np.zeros((0, 2))
                # negatives: background points inside the box but clearly away from the object
                npts = np.zeros((0, 2))
                if len(obs_neg) and len(support):
                    inbox = obs_neg[(obs_neg[:, 0] > box[0]) & (obs_neg[:, 0] < box[2]) &
                                    (obs_neg[:, 1] > box[1]) & (obs_neg[:, 1] < box[3])]
                    if len(inbox):
                        dist = np.min(np.linalg.norm(inbox[:, None] - support[None], axis=2), axis=1)
                        npts = pick_spread(inbox[dist > 0.03 * long_side], 3)
                up, _, _ = load_upright(files.images / im.name, info["orientation"], None)
                o = info["orientation"]
                pts = np.concatenate([ppts, npts]) if len(npts) else ppts
                labels = [1] * len(ppts) + [0] * len(npts)
                pts_up = raw_pt_to_upright(pts, o, w, h).tolist() if len(pts) else None
                mask_up, score = models.segment(up, raw_box_to_upright(box, o, w, h), pts_up, labels if pts_up else None)
                mask_raw = to_raw(mask_up, o)
                status = check(mask_raw, obs_pos, support)
                if status != "ok" and im.name in detections:
                    mask_up2, _ = models.segment(up, raw_box_to_upright(detections[im.name]["box"], o, w, h))
                    mask2 = to_raw(mask_up2, o)
                    status2 = check(mask2, obs_pos, support)
                    if status2 == "ok":
                        mask_raw, status = mask2, "ok_detection"
                if status not in ("ok", "ok_detection"):
                    mask_raw = np.zeros((h, w), dtype=bool)  # conservative: drop this view from fusion
        final = dilate(mask_raw, max(2, int(0.004 * long_side))) if mask_raw.any() else mask_raw
        save_mask(mask_path(files, im.name), final)
        report["images"][im.name] = {"status": status, "coverage": float(final.mean())}
        thumb, _, _ = load_upright(files.images / im.name, info["orientation"], 256)
        overlay(thumb, to_upright(final, info["orientation"])).save(files.seg / "thumbs" / f"{i:04d}.jpg", quality=80)
        progress((i + 1) / len(images), f"Isolating the object {i + 1}/{len(images)}")

    counts = {}
    for v in report["images"].values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    report["counts"] = counts
    (files.seg / "masks_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"masks: {counts}")


def check_box(mask: np.ndarray, box) -> bool:
    """A detection-box mask is plausible if it mostly lies inside the box and fills a sensible
    part of it."""
    if not mask.any():
        return False
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    inside = mask[max(0, y0):y1, max(0, x0):x1].sum()
    box_area = max((x1 - x0) * (y1 - y0), 1)
    return inside >= 0.9 * mask.sum() and 0.15 <= inside / box_area <= 1.0


def check(mask: np.ndarray, obs_pos: np.ndarray, support: np.ndarray) -> str:
    """Consistency of a mask with the seed points this image sees."""
    if not mask.any():
        return "empty"
    h, w = mask.shape
    if len(obs_pos) >= 8:
        xi = np.clip(obs_pos[:, 0].round().astype(int), 0, w - 1)
        yi = np.clip(obs_pos[:, 1].round().astype(int), 0, h - 1)
        if mask[yi, xi].mean() < 0.7:
            return "misses_seeds"
    import cv2
    hull = cv2.convexHull(support.astype(np.float32))
    hull_area = max(cv2.contourArea(hull), 1.0)
    ratio = mask.sum() / hull_area
    if ratio > 4.0:
        return "too_large"
    if ratio < 0.3:
        return "too_small"
    return "ok"


if __name__ == "__main__":
    stage, job = sys.argv[1], Path(sys.argv[2])
    {"keyframes": stage_keyframes, "allmasks": stage_allmasks}[stage](job)
