"""Four-label maps for handheld scans (docs/HANDHELD-PLAN.md §4, HANDHELD-IMPL.md §5).

Every working frame gets one uint8 label map at the working resolution
(``hh/labels/f_{id:06d}.png``):

    BACKGROUND 0  anything that isn't the target or in front of it (objects behind it included)
    OBJECT     1  the target, where it is clearly seen
    OCCLUDER   2  anything between the camera and the target: hands, objects passing in front
    UNCERTAIN  3  claimed by both, object/occluder contact bands, segmenter disagreement,
                  failed identity checks, regions masked out of all inputs (an ArUco board)

Uncertain pixels never count as geometry or texture evidence, and target pixels covered by an
occluder are unobserved, never empty space. Derived masks: pose mask = eroded object (plus a
per-feature descriptor-support check), surface validity = object minus uncertain, dense
validity = surface validity minus a band around occluder/uncertain pixels. Original images are
never painted over; masks travel next to them and are transformed with the same mapping.

Pixel coordinates follow HANDHELD-IMPL.md: the top-left pixel's centre is (0, 0) (COLMAP
keypoints use the corner; subtract 0.5). Distances are Euclidean between pixel centres, so
"within k px" means a pixel centre at distance <= k. Pixels outside the image are not
non-object pixels.

Metrics score label maps against instance maps with the ids of HANDHELD-IMPL.md §2 (0
background, 1 target, 2 hand, 3 distractor, 4 passing occluder, 5 table/support) plus
IGNORE = 255. Synthetic renders give ground truth; reviewed masks of real clips are *reference
annotations* (never called ground truth) in the same ids, see ``reference_from_labels``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image as PILImage

BACKGROUND, OBJECT, OCCLUDER, UNCERTAIN = 0, 1, 2, 3
NAMES = {BACKGROUND: "background", OBJECT: "object", OCCLUDER: "occluder", UNCERTAIN: "uncertain"}

# instance ids of synthetic ground truth and of reference annotations (HANDHELD-IMPL.md §2)
GT_BACKGROUND, GT_TARGET, GT_HAND, GT_DISTRACTOR, GT_PASSING, GT_TABLE = 0, 1, 2, 3, 4, 5
GT_OCCLUDERS = (GT_HAND, GT_PASSING)
IGNORE = 255  # reference annotations: left undecided by the reviewer, not scored
TRUTH_KINDS = ("ground_truth", "reference_annotation")

# thumbnail colours (RGB); background is dimmed
COLOURS = {OBJECT: (40, 220, 90), OCCLUDER: (230, 50, 50), UNCERTAIN: (250, 210, 40)}

# SIFT descriptor support radius per unit keypoint scale (VLFeat, as used by COLMAP: magnif 3,
# 4x4 spatial bins, window half-size sqrt(2) * magnif * sigma * (4 + 1) / 2)
SIFT_SUPPORT_PER_SCALE = float(np.sqrt(2.0) * 3.0 * 2.5)


# ----------------------------------------------------------------------------- validation, files

def _array(arr, what: str = "label map") -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 2:
        raise ValueError(f"{what} must be 2-D, got shape {a.shape}")
    if a.dtype != np.uint8:
        if a.dtype.kind not in "iu":
            raise TypeError(f"{what} must be an integer array, got {a.dtype}")
        if a.size and (a.min() < 0 or a.max() > 255):
            raise ValueError(f"{what} values must fit in uint8")
        a = a.astype(np.uint8)
    return a


def check(labels) -> np.ndarray:
    """The label map as a 2-D uint8 array; raises ValueError unless every value is 0..3."""
    a = _array(labels)
    if a.size and a.max() > UNCERTAIN:
        raise ValueError(f"label values must be 0..3, found {int(a.max())}")
    return a


def _mask(m, shape: tuple[int, int] | None, what: str) -> np.ndarray:
    a = np.asarray(m)
    if a.ndim != 2 or (shape is not None and a.shape != shape):
        raise ValueError(f"{what} has shape {a.shape}, expected {shape or '2-D'}")
    return a.astype(bool)


def _write_png(path, arr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    PILImage.fromarray(arr).save(tmp, format="PNG")
    os.replace(tmp, path)  # atomic: a resumed stage never reads half a file


def _read_png(path) -> np.ndarray:
    with PILImage.open(path) as im:
        if im.mode not in ("L", "P"):
            raise ValueError(f"{path}: expected an 8-bit single-channel PNG, got mode {im.mode}")
        return np.array(im, dtype=np.uint8)


def save(path, labels) -> None:
    """Write a label map as an 8-bit grey PNG holding the values 0..3 (atomic replace)."""
    _write_png(path, check(labels))


def load(path) -> np.ndarray:
    """Read a label map written by ``save``; raises ValueError on values outside 0..3."""
    return check(_read_png(path))


def save_mask(path, mask) -> None:
    """Write a bool mask as 0/255 PNG: COLMAP's ImageReader.mask_path (black = no features)
    and OpenMVS ``<image>.mask.png`` with ``--ignore-mask-label 0``."""
    _write_png(path, _mask(mask, None, "mask").astype(np.uint8) * 255)


def save_instances(path, ids) -> None:
    """Write an instance map (ground truth or reference annotation ids, see module doc)."""
    _write_png(path, _array(ids, "instance map"))


def load_instances(path) -> np.ndarray:
    return _array(_read_png(path), "instance map")


def label_counts(labels) -> dict[str, int]:
    """Pixels per label, e.g. for hh/seg/report.json."""
    n = np.bincount(check(labels).ravel(), minlength=4)
    return {NAMES[k]: int(n[k]) for k in NAMES}


# ----------------------------------------------------------------------------- distances

def _distance_to(mask: np.ndarray) -> np.ndarray:
    """float32 Euclidean distance (px) from every pixel centre to the nearest True pixel centre
    (0 on True pixels); inf everywhere when there is none."""
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def distance_to_non_object(labels) -> np.ndarray:
    """float32 distance (px) from each pixel centre to the nearest non-object pixel centre:
    0 on non-object pixels, >= 1 on object pixels, inf everywhere if the frame is all object."""
    return _distance_to(check(labels) != OBJECT)


# ----------------------------------------------------------------------------- composition

def compose(object_mask, occluder_mask, *, contact_band_px: float, disagreement=None) -> np.ndarray:
    """Four-label map from the object and occluder tracks (plan §4 conflict rules).

    UNCERTAIN: pixels claimed by both; the contact band, i.e. pixels within ``contact_band_px``
    of both the object and the occluder (both sides of where they touch, and gaps up to twice
    the band); and ``disagreement`` (pixels where segmenters or passes disagree). Masks are any
    2-D arrays (nonzero = set) of the same shape. Without a hand track, follow with
    ``widen_uncertain`` (plan §5 step 4)."""
    if contact_band_px < 0:
        raise ValueError("contact_band_px must be >= 0")
    obj = _mask(object_mask, None, "object_mask")
    occ = _mask(occluder_mask, obj.shape, "occluder_mask")
    labels = np.zeros(obj.shape, np.uint8)
    labels[obj] = OBJECT
    labels[occ] = OCCLUDER
    uncertain = obj & occ
    if obj.any() and occ.any():
        uncertain |= (_distance_to(obj) <= contact_band_px) & (_distance_to(occ) <= contact_band_px)
    if disagreement is not None:
        uncertain |= _mask(disagreement, obj.shape, "disagreement")
    labels[uncertain] = UNCERTAIN
    return labels


def widen_uncertain(labels, px: float) -> np.ndarray:
    """Plan §5 step 4 (no hand seed found): object and background pixels within ``px`` of the
    object boundary (inside and outside) become UNCERTAIN, so pixels of an untracked hand next to
    the object are excluded. OCCLUDER pixels are kept."""
    labels = check(labels)
    out = labels.copy()
    obj = labels == OBJECT
    if px <= 0 or not obj.any() or obj.all():
        return out
    # Only pixels within ``px`` of the object can change, so the distances are computed on the object's
    # box grown by more than ``px`` (clipped to the image): every object pixel lies inside it, and a pixel
    # within ``px`` of the boundary has its nearest pixel of the other kind inside it too. The result is
    # identical to the full-frame transform at a fraction of its cost.
    ys, xs = np.nonzero(obj.any(1))[0], np.nonzero(obj.any(0))[0]
    pad = int(np.ceil(px)) + 2
    y0, y1 = max(0, ys[0] - pad), min(obj.shape[0], ys[-1] + pad + 1)
    x0, x1 = max(0, xs[0] - pad), min(obj.shape[1], xs[-1] + pad + 1)
    crop = obj[y0:y1, x0:x1]
    if crop.all():
        to_boundary = _distance_to(~crop)
    else:
        to_boundary = np.where(crop, _distance_to(~crop), _distance_to(crop))
    region = out[y0:y1, x0:x1]
    region[(to_boundary <= px) & (labels[y0:y1, x0:x1] != OCCLUDER)] = UNCERTAIN
    return out


def _region(region, shape: tuple[int, int]) -> np.ndarray:
    if isinstance(region, np.ndarray) and region.shape == shape:
        return region.astype(bool)
    if isinstance(region, np.ndarray):
        polys = [region] if region.ndim == 2 else list(region.reshape(-1, *region.shape[-2:]))
    else:
        polys = list(region) if len(region) and np.ndim(region[0]) >= 2 else [region]
    pts = [np.round(np.asarray(p, np.float64).reshape(-1, 2) * 256).astype(np.int32) for p in polys]
    pts = [p for p in pts if len(p) >= 3]
    out = np.zeros(shape, np.uint8)
    if pts:
        cv2.fillPoly(out, pts, 1, lineType=cv2.LINE_8, shift=8)  # shift 8: 1/256 px vertices
    return out > 0


def mark_region_uncertain(labels, region, *, margin_px: float = 0) -> np.ndarray:
    """Mark a region UNCERTAIN so it is excluded from every reconstruction input, e.g. the
    object-mounted ArUco board of E1 real (plan §6) or a frame region that failed an identity
    check. ``region`` is a bool mask of the label map's shape, one polygon (N x 2 pixel
    coordinates, pixel centres at integers, as cv2.aruco corners) or a list / array of
    polygons; pixels on the outline are included, ``margin_px`` grows the region. OCCLUDER
    pixels are kept (they are excluded anyway)."""
    labels = check(labels)
    reg = _region(region, labels.shape)
    if margin_px > 0 and reg.any():
        reg = _distance_to(reg) <= margin_px
    out = labels.copy()
    out[reg & (labels != OCCLUDER)] = UNCERTAIN
    return out


# ----------------------------------------------------------------------------- derived masks

def pose_mask(labels, erode_px: float) -> np.ndarray:
    """Pose mask (plan §4): object pixels with no non-object pixel within ``erode_px`` (Euclidean
    erosion). Equals ``support_ok`` at integer positions with radius ``erode_px``."""
    if erode_px < 0:
        raise ValueError("erode_px must be >= 0")
    return distance_to_non_object(labels) > erode_px


def support_ok(labels, xy, radius, *, dist: np.ndarray | None = None) -> np.ndarray:
    """Per feature, True if no non-object pixel centre lies within ``radius`` of ``xy`` (its
    descriptor support is all object). ``xy``: N x 2 pixel coordinates, top-left pixel centre
    (0, 0) (COLMAP keypoints: subtract 0.5); ``radius``: scalar or N values (SIFT:
    ``SIFT_SUPPORT_PER_SCALE * scale``). Subpixel positions use the distance at the nearest
    pixel minus the offset, a lower bound, so a feature that touches a non-object pixel is never
    accepted. Features outside the image are rejected. Pass ``dist=distance_to_non_object(labels)``
    to reuse the distance map (``labels`` is then ignored)."""
    d = distance_to_non_object(labels) if dist is None else np.asarray(dist)
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    r = np.broadcast_to(np.asarray(radius, np.float64), (len(xy),))
    h, w = d.shape
    q = np.floor(xy + 0.5)
    with np.errstate(invalid="ignore"):
        inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    out = np.zeros(len(xy), bool)
    qi = q[inside].astype(np.int64)
    off = np.linalg.norm(xy[inside] - q[inside], axis=1)
    out[inside] = d[qi[:, 1], qi[:, 0]] - off > r[inside]
    return out


def surface_validity(labels) -> np.ndarray:
    """Surface validity mask (plan §4): object minus uncertain. Labels are exclusive, so this is
    the OBJECT pixels; every geometry/texture input uses it, transformed with its image."""
    return check(labels) == OBJECT


def boundary_band(labels, k_px: float) -> np.ndarray:
    """OCCLUDER/UNCERTAIN pixels and every pixel within ``k_px`` of one (plan §4 dense: depths
    there are rejected)."""
    labels = check(labels)
    return _distance_to((labels == OCCLUDER) | (labels == UNCERTAIN)) <= k_px


def dense_validity(labels, k_px: float) -> np.ndarray:
    """Pixels whose depth may enter fusion: surface validity minus ``boundary_band(k_px)``."""
    return surface_validity(labels) & ~boundary_band(labels, k_px)


# ----------------------------------------------------------------------------- transforms

def _size(size) -> tuple[int, int]:
    w, h = int(size[0]), int(size[1])
    if w < 1 or h < 1:
        raise ValueError(f"size must be (width, height) >= 1, got {size}")
    return w, h


def resize_nearest(arr, size: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize to (width, height) with pixel centres aligned, the same sampling
    as cv2.INTER_NEAREST_EXACT and PIL NEAREST (cv2.INTER_NEAREST takes the top-left of each
    footprint and shifts masks against their images). Works for label, instance and bool maps."""
    a = np.asarray(arr)
    h0, w0 = a.shape[:2]
    w, h = _size(size)
    xs = ((2 * np.arange(w) + 1) * w0) // (2 * w)
    ys = ((2 * np.arange(h) + 1) * h0) // (2 * h)
    return a[ys[:, None], xs[None, :]]


def resize_conservative(labels, size: tuple[int, int]) -> np.ndarray:
    """Resize to (width, height) so each output pixel describes its whole source footprint, for
    images resized by area averaging (e.g. RGB labels -> the depth resolution): OBJECT only
    where the footprint is all object; UNCERTAIN where it holds uncertain, or object together
    with occluder; else OCCLUDER if it holds occluder; else BACKGROUND (object + background
    becomes background, so silhouettes shrink instead of growing an uncertain ring)."""
    labels = check(labels)
    h0, w0 = labels.shape
    w, h = _size(size)
    i, j = np.arange(w), np.arange(h)
    x0, x1 = i * w0 // w, -(-(i + 1) * w0 // w)
    y0, y1 = j * h0 // h, -(-(j + 1) * h0 // h)

    def box(m: np.ndarray) -> np.ndarray:
        s = np.zeros((h0 + 1, w0 + 1), np.int32)
        s[1:, 1:] = m.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
        return s[np.ix_(y1, x1)] - s[np.ix_(y0, x1)] - s[np.ix_(y1, x0)] + s[np.ix_(y0, x0)]

    n_obj, n_occ, n_unc = box(labels == OBJECT), box(labels == OCCLUDER), box(labels == UNCERTAIN)
    total = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    out = np.full((h, w), BACKGROUND, np.uint8)
    out[n_occ > 0] = OCCLUDER
    out[(n_unc > 0) | ((n_obj > 0) & (n_occ > 0))] = UNCERTAIN
    out[n_obj == total] = OBJECT
    return out


def remap(labels, map1, map2=None, *, fill: int = UNCERTAIN) -> np.ndarray:
    """Apply the cv2.remap maps used for the image (e.g. the adapter's undistortion maps) with
    nearest sampling. Output pixels that map outside the source get ``fill`` (no data).
    Fixed-point maps (CV_16SC2 + fraction table, as made for bilinear images) are converted back
    to float first: cv2's nearest sampling ignores the fraction table and would floor, shifting
    the mask by up to a pixel against its image."""
    labels = check(labels)
    if map2 is not None and np.asarray(map1).dtype == np.int16:
        map1, map2 = cv2.convertMaps(map1, map2, cv2.CV_32FC1)
    return cv2.remap(labels, map1, map2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=int(fill))


def warp(labels, M, size: tuple[int, int], *, fill: int = UNCERTAIN) -> np.ndarray:
    """Warp with the matrix used for the image: 2x3 (cv2.warpAffine) or 3x3 (cv2.warpPerspective),
    source -> destination, output (width, height), nearest sampling, ``fill`` outside."""
    labels = check(labels)
    M = np.asarray(M, np.float64)
    size = _size(size)
    kw = dict(flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=int(fill))
    if M.shape == (2, 3):
        return cv2.warpAffine(labels, M, size, **kw)
    if M.shape == (3, 3):
        return cv2.warpPerspective(labels, M, size, **kw)
    raise ValueError(f"warp matrix must be 2x3 or 3x3, got {M.shape}")


# ----------------------------------------------------------------------------- thumbnails

def overlay(image, labels, *, max_side: int | None = None) -> np.ndarray:
    """RGB uint8 thumbnail: object green (outlined), occluder red, uncertain yellow, background
    dimmed. ``image``: RGB array, grey array or PIL image; ``max_side`` shrinks the output; the
    labels are resized (nearest) to the output size."""
    if isinstance(image, PILImage.Image):
        arr = np.asarray(image.convert("RGB"))
    else:
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        arr = np.clip(arr[..., :3], 0, 255).astype(np.uint8)
    h, w = arr.shape[:2]
    if max_side and max(h, w) > max_side:
        s = max_side / max(h, w)
        w, h = max(1, round(w * s)), max(1, round(h * s))
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA)
    lab = check(labels)
    if lab.shape != (h, w):
        lab = resize_nearest(lab, (w, h))
    src = arr.astype(np.float32)
    out = src * 0.45
    for value, colour in COLOURS.items():
        m = lab == value
        out[m] = 0.45 * src[m] + 0.55 * np.asarray(colour, np.float32)
    out = out.astype(np.uint8)
    contours, _ = cv2.findContours((lab == OBJECT).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (60, 255, 120), 1)
    return out


# ----------------------------------------------------------------------------- metrics (E2)

def reference_from_labels(labels, *, distractor=None) -> np.ndarray:
    """Reviewed four-label masks of a real clip -> a reference annotation in instance ids:
    OBJECT -> target, OCCLUDER -> hand (hand and passing occluders are scored together as
    occluder), UNCERTAIN -> IGNORE, BACKGROUND -> background; an optional ``distractor`` mask
    (also a reference annotation) is applied last."""
    labels = check(labels)
    lut = np.array([GT_BACKGROUND, GT_TARGET, GT_HAND, IGNORE], np.uint8)
    ref = lut[labels]
    if distractor is not None:
        ref[_mask(distractor, labels.shape, "distractor")] = GT_DISTRACTOR
    return ref


def leakage(labels, truth, *, truth_kind: str = "ground_truth", switch_share: float = 0.5,
            frame_id: int | None = None) -> dict:
    """Per-frame mask metrics against an instance map (synthetic ground truth, or a reference
    annotation with ``truth_kind="reference_annotation"``); IGNORE pixels are not scored.
    Pixel counts plus fractions of the target area (None when the target isn't visible):
    - occluder leakage: hand + passing-occluder pixels labelled OBJECT, next to the retained
      target area (target pixels labelled OBJECT), not IoU;
    - distractor leakage: distractor pixels labelled OBJECT;
    - other leakage: background/table pixels labelled OBJECT;
    - identity switch: the OBJECT label sits mostly on one non-target instance (it holds more
      OBJECT pixels than the target and at least ``switch_share`` of them)."""
    if truth_kind not in TRUTH_KINDS:
        raise ValueError(f"truth_kind must be one of {TRUTH_KINDS}")
    labels = check(labels)
    truth = _array(truth, "instance map")
    if truth.shape != labels.shape:
        raise ValueError(f"labels {labels.shape} and {truth_kind} {truth.shape} differ in shape (use resize_nearest)")
    scored = truth != IGNORE
    obj = (labels == OBJECT) & scored
    area = np.bincount(truth[scored], minlength=256)
    on = np.bincount(truth[obj], minlength=256)
    target_px, object_px = int(area[GT_TARGET]), int(obj.sum())
    retained = int(on[GT_TARGET])
    occ_leak = int(sum(on[i] for i in GT_OCCLUDERS))
    distr_leak = int(on[GT_DISTRACTOR])
    other_leak = object_px - retained - occ_leak - distr_leak
    tgt = (truth == GT_TARGET)

    def frac(n: int) -> float | None:
        return n / target_px if target_px else None

    others = on.copy()
    others[[GT_BACKGROUND, GT_TARGET, IGNORE]] = 0
    worst = int(np.argmax(others))
    switch = bool(object_px and others[worst] > retained and others[worst] >= switch_share * object_px)
    out = {
        "truth": truth_kind,
        "target_px": target_px, "object_px": object_px, "retained_px": retained,
        "occluder_px": int(sum(area[i] for i in GT_OCCLUDERS)), "occluder_leak_px": occ_leak,
        "distractor_px": int(area[GT_DISTRACTOR]), "distractor_leak_px": distr_leak,
        "other_leak_px": other_leak,
        "target_uncertain_px": int((tgt & (labels == UNCERTAIN)).sum()),
        "target_occluder_px": int((tgt & (labels == OCCLUDER)).sum()),
        "retained": frac(retained), "occluder_leakage": frac(occ_leak),
        "distractor_leakage": frac(distr_leak), "other_leakage": frac(other_leak),
        "on_target": retained / object_px if object_px else None,
        "identity_switch": switch, "switch_instance": worst if switch else None,
        "empty": object_px == 0,
    }
    if frame_id is not None:
        out["id"] = int(frame_id)
    return out


_SUM_KEYS = ("target_px", "object_px", "retained_px", "occluder_px", "occluder_leak_px",
             "distractor_px", "distractor_leak_px", "other_leak_px", "target_uncertain_px",
             "target_occluder_px")


def clip_leakage(frames: Iterable[dict]) -> dict:
    """Aggregate ``leakage`` results of one clip: area-weighted fractions (summed pixels over
    summed target area), worst frame, identity switches with their frame ids (``id``, else the
    position), lost frames (target visible, no OBJECT label) and false-positive frames (OBJECT
    label, target not visible)."""
    frames = list(frames)
    tot = {k: int(sum(f[k] for f in frames)) for k in _SUM_KEYS}
    visible = [f for f in frames if f["target_px"] > 0]
    kinds = {f["truth"] for f in frames}

    def frac(key: str) -> float | None:
        return tot[key] / tot["target_px"] if tot["target_px"] else None

    def worst(key: str) -> float | None:
        return max((f[key] for f in visible), default=None)

    ids = [f.get("id", i) for i, f in enumerate(frames)]
    switches = [ids[i] for i, f in enumerate(frames) if f["identity_switch"]]
    return {
        "truth": kinds.pop() if len(kinds) == 1 else ("mixed" if kinds else None),
        "frames": len(frames), "target_visible_frames": len(visible),
        "lost_frames": sum(1 for f in visible if f["empty"]),
        "false_positive_frames": sum(1 for f in frames if not f["target_px"] and f["object_px"]),
        "identity_switches": len(switches), "switch_frames": switches,
        "retained": frac("retained_px"), "occluder_leakage": frac("occluder_leak_px"),
        "distractor_leakage": frac("distractor_leak_px"), "other_leakage": frac("other_leak_px"),
        "median_frame_retained": float(np.median([f["retained"] for f in visible])) if visible else None,
        "max_frame_occluder_leakage": worst("occluder_leakage"),
        "max_frame_distractor_leakage": worst("distractor_leakage"),
        "totals": tot,
    }
