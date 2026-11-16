"""Model-free instance evidence and conservative identity transitions (plan §5a).

Thresholds are provisional, NOT a claim that the E2 gates pass. Feature extractors and
the video model live outside this module. Missing local/depth evidence is never a
negative match. Only accepted observations can change positive appearance memory.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import copy
import hashlib
import json

import cv2
import numpy as np

from . import labels


IDENTITY_CONFIG = {
    'version': 'identity-v1', 'calibration': 'provisional',
    'tau_hi': .78, 'tau_lo': .52, 'negative_margin': .04,
    'runner_up_margin': .08, 'confirm_frames': 3,
    'min_visible_fraction': .002, 'area_window': 10, 'area_tolerance': .20,
    'weights': {'patch': .50, 'colour': .20, 'local': .30},
    'min_modalities': 2, 'margin_weight': .20,
    'memory_every': 5, 'memory_quality': .8, 'memory_box_ratio': .7,
    'memory_prediction_agreement': .9,
    'gallery_size': 12, 'gallery_novelty': .025, 'negative_bank_size': 24,
    'pending_patch_similarity': .9, 'pending_colour_similarity': .75,
    'pending_max_gap_s': .4,
    'pending_max_displacement_ratio': .5,
    'sift_ratio': .75, 'sift_min_inliers': 8, 'sift_ransac_px': 1.5,
    'sift_ransac_confidence': .995, 'sift_ransac_iterations': 3000,
    'sift_min_hull_fraction': .06, 'sift_min_grid_cells': 4, 'sift_grid': 3,
    'depth_min_samples': 16, 'depth_slack_m': .06, 'depth_max_speed_m_s': 1.,
    'depth_spread_multiplier': 3., 'depth_max_spread_m': .25,
    'contact_band_px': 3., 'no_hand_band_px': 8.,
    'hand_detect_every': 15, 'hand_detect_early_frames': 5,
    'detector_threshold': .3, 'detector_text_threshold': .25,
    'proposal_grid_side': 4, 'proposal_max_fraction': .80,
    'proposal_min_quality': .65, 'proposal_duplicate_iou': .85,
    'proposal_recall_iou': .5,
    'review_spread_count': 12,
    'patch_min_coverage': .95,
    'video_history_frames': 16, 'video_conditioning_frames': 4,
    # Frame-to-frame merge guard while tracking (see continuity()). The band is the boundary
    # motion of one rigid visible object between tracking frames after removing translation:
    # 90 deg/s rotation over the 0.2 s maximum tracking gap moves its boundary by <= .16 of
    # its extent and a 0.25 m/s approach at 0.4 m scales it by another ~.06, rounded up to
    # .25. Beyond that band, more than a tenth of the mask is a region the previous
    # silhouette cannot explain (a merge), so identity is uncertain, never accepted.
    'continuity_band_ratio': .25, 'continuity_max_novel_fraction': .10,
    # Seed: a box-conditioned mask must stay within this factor (each bbox side, both ways)
    # of SAM's broadest point-only hypothesis at the tap. It admits a point hypothesis that
    # stopped at a part boundary (lid, handle) and rejects the doubling of an extent that a
    # merged hand, tabletop or neighbouring object produces.
    'seed_extent_ratio': 1.5,
    # Seed, near miss. A tap beside the object lands on what surrounds it, and SAM's answer is then
    # the scene (measured on a real capture: the tap 5 px beside the toy at 1024 px, in a notch of
    # its outline, while the image drifted; the tapped region was the bedsheet, 78.5 % of the image
    # and on all four borders; the detector's box held the toy at quality 0.99). A tapped region is
    # scene-like from this share of the image, or when it reaches this many image borders, or when
    # it is a lattice: an outline more ragged than an object's (outline length / sqrt(area): 4-12 for
    # the tapped objects of six captures, 172 for the speckled lattice SAM returned for a tap 9 px
    # farther out) made of more separate outlines than one object has (the toy 1, that lattice
    # 6,874). Both must hold, so a comb or a branch (ragged, but one outline) stays an object; a
    # lattice is never a seed. Only then may a single compact detector object whose mask lies within
    # ``seed_near_miss`` (share of the image width: 2.5 % is 3-4 mm under the finger on the phone's
    # screen) of the tap, covers at most ``seed_near_max_fraction`` and, where the depth sensor
    # says, stands at least ``seed_near_min_step_m`` in front of the tapped region around it (the
    # toy 55 mm in front of the sheet), take the seed. A neighbour at the same depth as a large
    # tapped object, or behind it, is not what a tap at that object's edge meant.
    'seed_scene_fraction': .6, 'seed_scene_borders': 3, 'seed_max_raggedness': 40., 'seed_max_outlines': 50,
    'seed_near_miss': .025, 'seed_near_max_fraction': .35, 'seed_near_min_step_m': .01,
}

# Coarse silhouette grid for continuity only (an implementation resolution, not a threshold).
SILHOUETTE_SIDE = 256


def config_with(overrides=None):
    cfg = copy.deepcopy(IDENTITY_CONFIG)
    if overrides:
        unknown = set(overrides) - set(cfg)
        if unknown:
            raise ValueError(f'Unknown identity settings: {sorted(unknown)}')
        cfg.update(copy.deepcopy(overrides))
    if not 0 <= cfg['tau_lo'] < cfg['tau_hi'] <= 1:
        raise ValueError('Require 0 <= tau_lo < tau_hi <= 1')
    if cfg['confirm_frames'] < 2 or cfg['memory_every'] < 1 or cfg['gallery_size'] < 1:
        raise ValueError('Invalid confirmation or memory settings')
    if (not cfg['continuity_band_ratio'] > 0 or not 0 < cfg['continuity_max_novel_fraction'] <= 1
            or not cfg['seed_extent_ratio'] >= 1):
        raise ValueError('Invalid continuity or seed-extent settings')
    return cfg


def _digest(value):
    """Canonical JSON SHA-256; identical to experiments.gates.digest (tested)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def calibration_status(config, certificate=None):
    """'frozen' only when a gates identity-freeze certificate verifies for THIS config.

    A config's own 'calibration' field is self-declared and never certifies anything.
    ``certificate`` is ``{'payload': <gates identity payload: version, config, dev, eval,
    real_test_set>, 'freeze': <gates identity freeze record>}``; the freeze hash must match
    the payload and the payload's config must normalise to exactly the running config.
    """
    if not isinstance(certificate, dict):
        return 'provisional'
    payload, freeze = certificate.get('payload'), certificate.get('freeze')
    if not isinstance(payload, dict) or not isinstance(freeze, dict):
        return 'provisional'
    try:
        same = (freeze.get('config_sha256') == _digest(payload)
                and config_with(payload.get('config')) == config_with(config))
    except (TypeError, ValueError):
        return 'provisional'
    return 'frozen' if same else 'provisional'


@dataclass(frozen=True)
class Observation:
    frame_id: int
    t: float
    area: float                       # fraction of the entire tracking image
    patch: np.ndarray | None          # mean of DINO patch tokens INSIDE the mask
    colour: np.ndarray | None         # masked, normalised colour histogram
    xy: np.ndarray                    # SIFT coordinates normalised to masked bbox
    descriptors: np.ndarray | None
    depth: float | None = None        # median of eroded, valid depth samples
    depth_spread: float | None = None  # interquartile range, metres
    quality: float | None = None      # SAM image predicted IoU; None = not measured
    box_ratio: float | None = None    # mask / ALTERNATIVE bbox area; None = not measured
    image_size: tuple[int, int] = (1, 1)
    pixel_xy: np.ndarray | None = None
    timing_uncertainty_s: float = 0.
    mask_bbox: tuple[float, float, float, float] | None = None
    silhouette: np.ndarray | None = None  # coarse bool mask on the SILHOUETTE_SIDE grid


@dataclass(frozen=True)
class Candidate:
    key: str
    observation: Observation
    source: str = 'propagation'


def _owned(obs):
    arrays = {}
    for key in ('patch', 'colour', 'xy', 'descriptors', 'pixel_xy', 'silhouette'):
        a = getattr(obs, key)
        if a is not None:
            a = np.array(a, copy=True)
            a.flags.writeable = False
        arrays[key] = a
    return replace(obs, **arrays)


def cosine(a, b):
    if a is None or b is None:
        return None
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.clip(np.dot(a, b) / denom, 0, 1)) if denom > 0 else None


def colour_similarity(a, b):
    if a is None or b is None or a.sum() <= 0 or b.sum() <= 0:
        return None
    return float(np.sqrt((a / a.sum()) * (b / b.sum())).sum())


def silhouette(mask):
    """Area-resampled bool mask whose longer side is at most SILHOUETTE_SIDE cells."""
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    scale = min(1., SILHOUETTE_SIDE / max(h, w))
    if scale == 1:
        return mask.copy()
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= .5


def depth_statistics(mask, depth, valid=None, config=None):
    """Median and interquartile range (m) of valid depth inside the eroded mask interior.

    Depth is already registered to the mask's camera. Too few samples is no evidence.
    """
    cfg = config_with(config)
    interior = labels.distance_to_non_object(np.asarray(mask, bool).astype(np.uint8)) > cfg['contact_band_px']
    depth = np.asarray(depth)
    inside = labels.resize_nearest(interior, (depth.shape[1], depth.shape[0]))
    good = inside & np.isfinite(depth) & (depth > 0)
    if valid is not None:
        good &= np.asarray(valid, bool)
    samples = depth[good]
    if len(samples) < cfg['depth_min_samples']:
        return None, None
    return float(np.median(samples)), float(np.percentile(samples, 75) - np.percentile(samples, 25))


def extract_observation(frame_id, t, rgb, mask, patch=None, *, depth=None, valid=None,
                        quality=1., timing_uncertainty_s=0., config=None):
    """CPU evidence. SIFT's full descriptor support must lie within the mask.

    OpenCV keypoint.size is a DIAMETER; labels' SIFT support multiplier uses sigma.
    Depth is already registered to this image's camera; no unregistered depth accepted.
    """
    cfg = config_with(config)
    rgb, mask = np.asarray(rgb, np.uint8), np.asarray(mask, bool)
    h, w = mask.shape
    lab = mask.astype(np.uint8)
    dist = labels.distance_to_non_object(lab)
    interior = dist > cfg['contact_band_px']
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], interior.astype(np.uint8), [24, 8], [0, 180, 0, 256]).ravel()
    hist = hist / hist.sum() if hist.sum() else None
    kp, desc = cv2.SIFT_create().detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), interior.astype(np.uint8))
    xy = np.array([p.pt for p in kp], np.float32).reshape(-1, 2)
    keep = labels.support_ok(lab, xy, np.array([p.size / 2 for p in kp]) * labels.SIFT_SUPPORT_PER_SCALE, dist=dist)
    xy = xy[keep]
    desc = desc[keep] if desc is not None else None
    yy, xx = np.where(mask)
    lo = np.array([xx.min(), yy.min()]) if len(xx) else np.zeros(2)
    span = np.array([np.ptp(xx) + 1, np.ptp(yy) + 1]) if len(xx) else np.ones(2)
    z, spread = depth_statistics(mask, depth, valid, cfg) if depth is not None else (None, None)
    return Observation(int(frame_id), float(t), float(mask.mean()), patch, hist,
                       (xy - lo) / span, desc, z, spread, float(quality) if quality is not None else None,
                       None, (w, h), xy, float(timing_uncertainty_s),
                       (*lo, *(lo + span)) if len(xx) else None, silhouette(mask))


def _aligned(a, b, cfg):
    """Silhouette ``a`` moved by the translation that maximises its overlap with ``b``.

    Searched within the pending-association displacement bound of ``a``'s extent.
    Returns (extent of a, shift y, shift x, shifted a), in grid cells.
    """
    h, w = a.shape
    ys, xs = np.nonzero(a)
    size = np.array([np.ptp(xs) + 1, np.ptp(ys) + 1], float)
    # Linear cross-correlation (zero padded): overlap[s] = sum_x a(x) b(x + s).
    shape = (2 * h, 2 * w)
    overlap = np.rint(np.fft.irfft2(np.conj(np.fft.rfft2(a.astype(float), shape)) *
                                    np.fft.rfft2(b.astype(float), shape), shape))
    dy, dx = np.r_[0:h, -h:0][:, None], np.r_[0:w, -w:0][None, :]
    limit = cfg['pending_max_displacement_ratio'] * size
    # Ties prefer the smallest motion; the penalty is always below one pixel of overlap.
    overlap = np.where((np.abs(dx) <= limit[0]) & (np.abs(dy) <= limit[1]),
                       overlap - 1e-7 * (dx ** 2 + dy ** 2), -np.inf)
    iy, ix = np.unravel_index(np.argmax(overlap), overlap.shape)
    sy, sx = int(dy[iy, 0]), int(dx[0, ix])
    shifted = np.zeros_like(a)
    shifted[max(sy, 0):h + min(sy, 0), max(sx, 0):w + min(sx, 0)] = \
        a[max(-sy, 0):h - max(sy, 0), max(-sx, 0):w - max(sx, 0)]
    return size, sy, sx, shifted


def _to_image(grid, shape):
    """A coarse silhouette at image resolution, eroded by one grid cell so that the
    resampling never grows it."""
    h, w = shape
    mask = labels.resize_nearest(grid, (w, h))
    cell = int(np.ceil(max(h / grid.shape[0], w / grid.shape[1])))
    return cv2.erode(mask.astype(np.uint8), np.ones((2 * cell + 1, 2 * cell + 1), np.uint8)).astype(bool)


def previous_extent(previous, mask, config=None):
    """Where the last accepted (hand-free) target silhouette lies now, in image pixels.

    The previous TRACKING silhouette is moved onto ``mask`` by the best-overlap translation
    of the continuity guard; None without silhouettes. Its pixels were target one tracking
    frame ago, so a hand box claiming them now is not, by itself, evidence of fingers. It
    is never widened: pixels beside the target, where gripping fingers are, stay outside.
    """
    cfg = config_with(config)
    current = silhouette(mask)
    a = previous.silhouette if previous is not None else None
    if a is None or a.shape != current.shape or not a.any() or not current.any():
        return None
    return _to_image(_aligned(a, current, cfg)[3], np.asarray(mask).shape)


def exemplar_extent(match, shape, config=None):
    """A trusted exemplar's own silhouette carried into this image by its verified matches.

    ``match`` comes from exemplar_target_points(..., with_match=True). A similarity
    transform (rotation, scale, translation) is fitted to the mutually verified
    correspondences by RANSAC with a tolerance of 5 % of the matched extent (an
    implementation tolerance). At least half of them, and never fewer than
    ``sift_min_inliers``, must agree, else there is no extent: a view change a similarity
    cannot explain is no evidence of where the target ends. Never widened.
    """
    cfg = config_with(config)
    exemplar = match.get('exemplar')
    if exemplar is None or exemplar.silhouette is None or not exemplar.silhouette.any():
        return None
    dst = np.asarray(match['points'], np.float32)
    src = np.asarray(match['exemplar_points'], np.float32)
    if len(dst) < cfg['sift_min_inliers']:
        return None
    tolerance = max(.05 * float(np.max(np.ptp(dst, axis=0))), 1.)
    M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=tolerance)
    if M is None or inliers is None or inliers.sum() < max(cfg['sift_min_inliers'], len(dst) / 2):
        return None
    h, w = shape
    source = _to_image(exemplar.silhouette, (exemplar.image_size[1], exemplar.image_size[0]))
    return cv2.warpAffine(source.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST).astype(bool)


def continuity(previous, current, config=None):
    """Frame-to-frame merge guard for propagation while tracking.

    The previous accepted silhouette is aligned by the translation that maximises its
    overlap with the current one, searched within the pending-association displacement
    bound. Current pixels farther than ``continuity_band_ratio`` x the previous extent from
    the aligned silhouette cannot come from in-envelope rotation, scale change or motion of
    that visible object; above ``continuity_max_novel_fraction`` of the mask the
    propagation has merged another region. Shrinking (occlusion) and area change of a
    rotating silhouette are never vetoes. A missing silhouette is no evidence.
    """
    cfg = config_with(config)
    a = previous.silhouette if previous is not None else None
    b = current.silhouette if current is not None else None
    if (a is None or b is None or a.shape != b.shape or previous.image_size != current.image_size
            or not a.any() or not b.any()):
        return {'measured': False, 'ok': True, 'novel_fraction': None}
    h, w = a.shape
    size, sy, sx, shifted = _aligned(a, b, cfg)
    band = cfg['continuity_band_ratio'] * size.max()
    novel = b & (cv2.distanceTransform((~shifted).astype(np.uint8), cv2.DIST_L2, 5) > band)
    fraction = float(novel.sum() / b.sum())
    px, py = previous.image_size[0] / w, previous.image_size[1] / h  # pixels per grid cell
    return {'measured': True, 'ok': fraction <= cfg['continuity_max_novel_fraction'],
            'novel_fraction': fraction, 'shift_px': [sx * px, sy * py], 'band_px': float(band * max(px, py))}


def target_support(obs, shape, config=None):
    """An accepted observation's extent in image pixels, widened by the continuity band.

    Where the target can be one tracking frame later; None when no silhouette exists.
    """
    cfg = config_with(config)
    if obs is None or obs.silhouette is None or not obs.silhouette.any():
        return None
    h, w = shape
    mask = labels.resize_nearest(obs.silhouette, (w, h))
    ys, xs = np.nonzero(mask)
    band = cfg['continuity_band_ratio'] * max(np.ptp(xs) + 1, np.ptp(ys) + 1)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) <= band


def local_similarity(a, b, config=None, *, return_points=False):
    cfg = config_with(config)
    insufficient = {'score': None, 'inliers': 0, 'status': 'insufficient'}
    if a.descriptors is None or b.descriptors is None or min(len(a.xy), len(b.xy)) < 8:
        return insufficient
    matches = cv2.BFMatcher().knnMatch(np.asarray(a.descriptors, np.float32), np.asarray(b.descriptors, np.float32), k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < cfg['sift_ratio'] * n.distance]
    # Enforce one-to-one support; repeated texture must not inflate the inlier count.
    unique = {}
    for m in sorted(good, key=lambda x: x.distance):
        unique.setdefault(m.trainIdx, m)
    good = list(unique.values())
    if len(good) < cfg['sift_min_inliers']:
        return insufficient
    ia, ib = [m.queryIdx for m in good], [m.trainIdx for m in good]
    pa = a.pixel_xy if a.pixel_xy is not None else a.xy * a.image_size
    pb = b.pixel_xy if b.pixel_xy is not None else b.xy * b.image_size
    F, inliers = cv2.findFundamentalMat(np.asarray(pa[ia], np.float32), np.asarray(pb[ib], np.float32),
                                      cv2.FM_RANSAC, cfg['sift_ransac_px'],
                                      cfg['sift_ransac_confidence'], cfg['sift_ransac_iterations'])
    if F is None or inliers is None or not np.isfinite(F).all():
        return insufficient
    keep = inliers.ravel().astype(bool)
    count = int(keep.sum())
    spread = True
    for pts in (a.xy[ia][keep], b.xy[ib][keep]):
        hull = cv2.contourArea(cv2.convexHull(np.asarray(pts, np.float32))) if len(pts) >= 3 else 0.
        cells = np.unique(np.clip((pts * cfg['sift_grid']).astype(int), 0, cfg['sift_grid'] - 1), axis=0)
        spread &= hull >= cfg['sift_min_hull_fraction'] and len(cells) >= cfg['sift_min_grid_cells']
    if count < cfg['sift_min_inliers'] or not spread:
        return {**insufficient, 'inliers': count}
    result = {'score': float(count / len(good)), 'inliers': count, 'status': 'verified'}
    if return_points:
        result['points'] = np.asarray(pa[ia][keep], float).tolist()
        result['ref_points'] = np.asarray(pb[ib][keep], float).tolist()
    return result


def _pending_association(a, b, cfg):
    """Proposal keys are frame-local; require motion continuity AND mutual geometry.

    Repeated texture on a distant candidate must not extend another candidate's
    confirmation. Missing geometry is unknown and cannot extend confirmation.
    """
    # The driver is monotonic in either direction; a reverse session must use
    # the same elapsed-time continuity bound, not fail every pending pair.
    if not 0 < abs(a.t - b.t) <= cfg['pending_max_gap_s']:
        return False
    boxes = []
    for obs in (a, b):
        if obs.mask_bbox is not None:
            box = np.asarray(obs.mask_bbox, float).reshape(2, 2)
        elif obs.pixel_xy is not None and len(obs.pixel_xy):
            box = np.array([obs.pixel_xy.min(0), obs.pixel_xy.max(0)])
        else:
            return False
        boxes.append(box / np.asarray(obs.image_size))
    size = np.minimum(boxes[0][1] - boxes[0][0], boxes[1][1] - boxes[1][0])
    if np.any(size <= 0) or np.any(np.abs(boxes[0].mean(0) - boxes[1].mean(0)) > cfg['pending_max_displacement_ratio'] * size):
        return False
    return (cosine(a.patch, b.patch) or 0) >= cfg['pending_patch_similarity'] and (
        colour_similarity(a.colour, b.colour) or 0) >= cfg['pending_colour_similarity'] and all(
        local_similarity(x, y, cfg)['status'] == 'verified' for x, y in ((a, b), (b, a)))


def verified_target_points(candidate, trusted, config=None):
    """Visible target support for negative prompts on a fresh hand proposal.

    A semantic hand box is not identity proof. Only mutually verified local
    matches with the same appearance, time and spatial-continuity requirements
    used for pending association can protect target pixels. This never accepts
    an identity, adds appearance memory, or deletes a hand on confidence alone.
    """
    cfg = config_with(config)
    if not _pending_association(candidate, trusted, cfg):
        return []
    return local_similarity(candidate, trusted, cfg, return_points=True).get('points', [])


def exemplar_target_points(candidate, exemplars, config=None, *, with_match=False):
    """Target support inside a fresh hand proposal while no session is committed.

    During re-acquisition there is no recent accepted frame, so the trusted target evidence
    is the exemplars: the immutable seeds and the gallery, both built from tracking frames
    only. Returns the candidate-image inlier points of the exemplar with the most verified
    local correspondences, else []. As for gallery corroboration the geometry must be
    MUTUAL: candidate->exemplar AND exemplar->candidate ratio-test matches verified by
    fundamental-matrix RANSAC with spread inliers. One-way matches (repeated texture, a
    hand box over half the image while the target is absent) are no target evidence. The
    hand proposal contains the hand, so its appearance cannot gate this. Like
    verified_target_points this only keeps pixels from being claimed by an unverified hand
    box; it never accepts an identity, adds appearance memory, or deletes a hand on
    confidence alone. ``with_match`` returns {'points', 'exemplar_points', 'exemplar'}.
    """
    cfg = config_with(config)
    best = {'points': [], 'exemplar_points': [], 'exemplar': None}
    for exemplar in exemplars:
        result = local_similarity(candidate, exemplar, cfg, return_points=True)
        if (result['status'] == 'verified' and len(result['points']) > len(best['points'])
                and local_similarity(exemplar, candidate, cfg)['status'] == 'verified'):
            best = {'points': result['points'], 'exemplar_points': result['ref_points'], 'exemplar': exemplar}
    return best if with_match else best['points']


def gallery_corroboration(current, previous, exemplars, config=None):
    """Whole-object evidence replacing ONLY a disagreeing candidate-box head; never identity.

    ``Models.memory_quality`` calls this only after the extent-blind point head has
    reproduced the mask (the merged-mask guard), the mask is one significant region and
    the alternative-box ratio is measured; those stay mandatory. The box head is the one
    reproduction that sees the candidate's own extent, so a box prompt that also covers
    fingers or a neighbour can disagree with a correct whole-object mask (clutter: box IoU
    0.86-0.90 while the point head reproduces 0.93-0.99). It is replaced by three
    independent measurements, each of which must be present:
    - whole-silhouette continuity with ``previous`` (the last TRACKING observation) in BOTH
      directions: nothing beyond the continuity band is new (no merge) and nothing of the
      previous silhouette is missing (no occluded or partial mask as a whole-object view);
    - measured depth: spread within the veto and a median within the same
      time-dependent motion bound as the identity depth veto;
    - mutual local geometry with one trusted exemplar (seed or gallery, tracking frames
      only): ratio-test correspondences verified by fundamental-matrix RANSAC with spread
      inliers, current->exemplar AND exemplar->current.
    Missing silhouettes, depth or correspondences block this route (no evidence is never
    corroboration). The gallery's quality, ratio, area-stability and novelty gates apply after it.
    """
    cfg = config_with(config)
    if current is None or previous is None:
        return {'ok': False, 'reason': 'missing_observation'}
    joins = [continuity(a, b, cfg) for a, b in ((previous, current), (current, previous))]
    if not all(j['measured'] and j['ok'] for j in joins):
        return {'ok': False, 'reason': 'whole_object_continuity', 'continuity': joins}
    if current.depth is None or previous.depth is None or current.depth_spread is None:
        return {'ok': False, 'reason': 'missing_depth'}
    dt = abs(current.t - previous.t) + current.timing_uncertainty_s + previous.timing_uncertainty_s
    bound = cfg['depth_slack_m'] + cfg['depth_max_speed_m_s'] * dt
    bound += cfg['depth_spread_multiplier'] * (current.depth_spread + (previous.depth_spread or 0))
    if (current.depth_spread > cfg['depth_max_spread_m'] or abs(current.depth - previous.depth) > bound):
        return {'ok': False, 'reason': 'depth_veto'}
    for ref in exemplars:
        ab = local_similarity(current, ref, cfg)
        if ab['status'] == 'verified':
            ba = local_similarity(ref, current, cfg)
            if ba['status'] == 'verified':
                return {'ok': True, 'reason': 'verified_whole_object', 'reference': ref.frame_id,
                        'inliers': [ab['inliers'], ba['inliers']], 'continuity': joins}
    return {'ok': False, 'reason': 'insufficient_local_evidence'}


class IdentityTracker:
    def __init__(self, config=None):
        self.config = config_with(config)
        self.seeds = ()
        self.gallery = []
        self.negatives = []
        self.areas = deque(maxlen=self.config['area_window'])
        self.events = []
        self.rows = []
        self.status = 'lost'
        self.tracklet_id = None
        self.last = None
        self.last_depth = None
        self.pending = None
        self.pending_count = 0
        self.ambiguous = False
        self.last_memory_frame = None
        self.since_memory = 0

    @property
    def memory_ids(self):
        return tuple(o.frame_id for o in (*self.seeds, *self.gallery))

    def add_negative(self, obs):
        self.negatives.append(_owned(obs))
        self.negatives = self.negatives[-self.config['negative_bank_size']:]
        self.events.append({'event': 'memory', 'id': obs.frame_id, 'memory_change': 'negative_add'})

    def _remember(self, obs):
        """Add a trusted view; at capacity the OLDEST gallery view leaves (seeds never do).

        Recency is deliberate. Evicting by patch redundancy instead (keep the most diverse
        views) was measured on the dev scenes (2026-10-29): it kept early views that resemble
        the look-alike distractor (dev_turntable_hand: the distractor's positive patch
        similarity rose 0.77 -> 0.82), so the runner-up margin delayed re-acquisition by
        7 frames (-5.5 pp retained). The newest views are the ones nearest the target's
        current appearance; gallery novelty already keeps adjacent views apart.
        """
        self.gallery.append(_owned(obs))
        self.gallery = self.gallery[-self.config['gallery_size']:]

    def anchor(self, obs, *, seed=True, remember=True):
        # A trusted prompt says WHICH object, not that its mask is plausible: the same
        # depth-spread veto as every tracked frame applies (e.g. a seed grown into the table).
        # remember=False tracks a review anchor without adding its view to the gallery (its
        # mask had a hand/target conflict, so it is no whole-object view).
        spread_veto = obs.depth_spread is not None and obs.depth_spread > self.config['depth_max_spread_m']
        if obs.area < self.config['min_visible_fraction'] or spread_veto:
            row = self.step([], frame_id=obs.frame_id, ambiguous=True)
            if spread_veto:
                row['scores'].update(reason='depth_veto', depth_veto=True, depth_available=True)
            return row
        if seed:
            self.seeds = (*self.seeds, _owned(obs))
        elif remember:
            self._remember(obs)
        self.tracklet_id = f't{obs.frame_id}'
        self.status, self.pending, self.pending_count, self.ambiguous = 'tracking', None, 0, False
        self.last, self.last_memory_frame = _owned(obs), obs.frame_id
        self.since_memory = 0
        self.last_depth = _owned(obs) if obs.depth is not None else None
        self.areas.clear()
        self.areas.append(obs.area)
        row = {'id': obs.frame_id, 'identity_status': self.status, 'tracklet_id': self.tracklet_id,
               'scores': {'accept': 1., 'absolute': 1., 'margin': None, 'runner_up_margin': None,
                          'area': obs.area, 'area_median': obs.area, 'area_ok': True,
                          'depth_available': obs.depth is not None, 'depth_veto': False,
                          'modalities': {}, 'reason': 'trusted_anchor'}, 'candidate': 'anchor'}
        self.rows.append(row)
        self.events.append({**row, 'event': 'anchor', 'memory_change': ('immutable_seed' if seed else
                            'review_anchor' if remember else None)})
        return row

    def score(self, obs):
        cfg = self.config
        pos = (*self.seeds, *self.gallery)
        modalities = {}
        local_evidence = {}
        for name, refs in (('positive', pos), ('negative', self.negatives)):
            local_evidence[name] = [{'id': ref.frame_id, **local_similarity(obs, ref, cfg)} for ref in refs]
        for name, fn in [('patch', lambda a, b: cosine(a.patch, b.patch)),
                         ('colour', lambda a, b: colour_similarity(a.colour, b.colour)),
                         ('local', lambda a, b: local_similarity(a, b, cfg)['score'])]:
            if name == 'local':
                ps = [r['score'] for r in local_evidence['positive'] if r['score'] is not None]
                ns = [r['score'] for r in local_evidence['negative'] if r['score'] is not None]
            else:
                ps = [x for ref in pos if (x := fn(obs, ref)) is not None]
                ns = [x for ref in self.negatives if (x := fn(obs, ref)) is not None]
            p, n = max(ps, default=None), max(ns, default=None)
            modalities[name] = {'positive': p, 'negative': n, 'margin': p - n if p is not None and n is not None else None}
        available = {k: v for k, v in modalities.items() if v['positive'] is not None}
        den = sum(cfg['weights'][k] for k in available)
        absolute = sum(cfg['weights'][k] * v['positive'] for k, v in available.items()) / den if den else 0.
        margins = [(cfg['weights'][k], v['margin']) for k, v in available.items() if v['margin'] is not None]
        margin = sum(w * m for w, m in margins) / sum(w for w, _ in margins) if margins else None
        accept = absolute if margin is None else (1 - cfg['margin_weight']) * absolute + cfg['margin_weight'] * max(0., margin)
        depth_veto = False
        if obs.depth is not None and self.last_depth is not None:
            dt = abs(obs.t - self.last_depth.t) + obs.timing_uncertainty_s + self.last_depth.timing_uncertainty_s
            bound = cfg['depth_slack_m'] + cfg['depth_max_speed_m_s'] * dt
            bound += cfg['depth_spread_multiplier'] * ((obs.depth_spread or 0) + (self.last_depth.depth_spread or 0))
            depth_veto = abs(obs.depth - self.last_depth.depth) > bound
        if obs.depth_spread is not None and obs.depth_spread > cfg['depth_max_spread_m']:
            depth_veto = True
        median = float(np.median(self.areas)) if self.areas else obs.area
        # Area stability is NOT an identity veto (rotating silhouettes change area); the
        # continuity guard catches regions the last accepted silhouette cannot explain.
        area_ok = abs(obs.area / max(median, 1e-12) - 1) <= cfg['area_tolerance']
        joined = continuity(self.last, obs, cfg) if self.status == 'tracking' else {
            'measured': False, 'ok': True, 'novel_fraction': None}
        reason = ('depth_veto' if depth_veto else 'minimum_area' if obs.area < cfg['min_visible_fraction'] else
                  'negative_margin' if margin is not None and margin < cfg['negative_margin'] else
                  'insufficient_evidence' if len(available) < cfg['min_modalities'] else
                  'below_low' if accept < cfg['tau_lo'] else
                  'continuity' if not joined['ok'] else
                  'uncertain_band' if accept < cfg['tau_hi'] or absolute < cfg['tau_hi'] else 'accepted')
        return {'accept': float(accept), 'absolute': float(absolute), 'margin': margin, 'modalities': modalities,
                'local_feature_count': len(obs.xy), 'local_evidence': local_evidence,
                'area': obs.area, 'area_median': median, 'area_ok': bool(area_ok), 'depth_veto': bool(depth_veto),
                'continuity': joined, 'depth_available': obs.depth is not None, 'reason': reason,
                'predicted_iou': obs.quality, 'alternative_box_ratio': obs.box_ratio}

    def step(self, candidates, *, frame_id, ambiguous=False, measure=None):
        """One frame's identity decision.

        ``measure(candidate) -> (observation, diagnostics)`` supplies gallery-admission
        evidence (quality, alternative-box ratio) lazily. It is called only for the
        candidate that has just CONFIRMED a re-acquisition, and only when the other
        gallery gates already hold; it never influences the identity decision itself.
        """
        scored = sorted(((c, self.score(c.observation)) for c in candidates), key=lambda x: -x[1]['accept'])
        was_tracking = self.status == 'tracking'
        self.ambiguous |= ambiguous
        # The gallery cadence counts sequence frames since the last memory update. An
        # unassigned interval is elapsed time too, so the first frames of a confirmed
        # re-acquisition (a new tracklet, by construction far from the last exemplar) are
        # not held back by frames that were never tracked.
        self.since_memory += 1
        memory_change = None
        chosen = None
        scores = {'accept': 0., 'absolute': 0., 'margin': None, 'reason': 'no_candidate',
                  'depth_veto': False, 'depth_available': False, 'runner_up_margin': None,
                  'area': 0., 'area_median': float(np.median(self.areas)) if self.areas else None,
                  'area_ok': False, 'modalities': {}}
        if scored:
            chosen, scores = scored[0]
            scores['runner_up_margin'] = scores['accept'] - scored[1][1]['accept'] if len(scored) > 1 else scores['accept']
            accepted = scores['reason'] == 'accepted'
            if accepted and scores['runner_up_margin'] < self.config['runner_up_margin']:
                accepted = False
                scores['reason'] = 'runner_up_margin'
                self.ambiguous = True
            if accepted and not was_tracking:
                obs = chosen.observation
                local_verified = scores['modalities']['local']['positive'] is not None
                if local_verified:
                    same = self.pending is not None and _pending_association(obs, self.pending, self.config)
                    self.pending_count = self.pending_count + 1 if same else 1
                    self.pending = _owned(obs)
                    accepted = self.pending_count >= self.config['confirm_frames']
                    scores['reason'] = 'accepted' if accepted else 'confirmation_pending'
                else:
                    self.pending, self.pending_count, accepted = None, 0, False
                    scores['reason'] = 'insufficient_local_evidence'
                self.status = 'tracking' if accepted else 'reacquire_pending'
                if accepted:
                    self.tracklet_id = f't{frame_id}'
                    self.ambiguous = False
            elif accepted:
                self.status = 'tracking'
            else:
                obs = chosen.observation
                # Confirmation counts frames that clear EVERY re-acquisition gate (absolute
                # threshold, runner-up margin, verified local geometry, association); it needs
                # confirm_frames of them on ONE candidate followed continuously. A frame of that
                # same candidate which only misses tau_hi (uncertain band: no negative-margin,
                # depth, area or modality failure), still beats the runner-up, still has
                # verified local correspondences with a trusted exemplar and is associated
                # with the chain's previous frame (time, displacement, appearance and mutual
                # geometry) neither counts nor contradicts: it pauses the count. Any other
                # failure, a competing or unassociated candidate, or missing local evidence
                # resets it. The paused frame stays unassigned and never enters memory.
                paused = (not was_tracking and self.pending is not None
                          and scores['reason'] == 'uncertain_band'
                          and scores['runner_up_margin'] >= self.config['runner_up_margin']
                          and scores['modalities']['local']['positive'] is not None
                          and _pending_association(obs, self.pending, self.config))
                self.status = ('lost' if scores['reason'] in ('no_candidate', 'minimum_area', 'depth_veto', 'negative_margin', 'below_low')
                               else 'uncertain')
                if paused:
                    self.pending = _owned(obs)  # frame-to-frame association continues from here
                    scores['confirmation'] = 'paused'
                else:
                    self.pending, self.pending_count = None, 0
                self.ambiguous = True
            if accepted:
                obs = chosen.observation
                self.last = _owned(obs)
                if obs.depth is not None:
                    self.last_depth = _owned(obs)
                # Only accepted, hence continuity-checked, frames enter the median window;
                # a merged or otherwise failed frame never moves it.
                self.areas.append(obs.area)
                novelty = min((1 - (cosine(obs.patch, p.patch) or 0) for p in (*self.seeds, *self.gallery)), default=1.)
                # DAM4SAM's area stability is a gallery-update safeguard,
                # not an identity veto: rotating silhouettes change area.
                eligible = (self.since_memory >= self.config['memory_every'] and scores['area_ok']
                            and novelty >= self.config['gallery_novelty'])
                if eligible and not was_tracking and measure is not None and obs.box_ratio is None:
                    # A confirmed re-acquisition is a tracking frame whose view is, by
                    # construction, the one the gallery lacks. Its candidate came from a
                    # proposal, so admission evidence is measured now, with the same rule
                    # as any tracking frame; nothing is measured for unconfirmed candidates.
                    obs, admission = measure(chosen)
                    scores['memory_admission'] = admission
                    scores.update(predicted_iou=obs.quality, alternative_box_ratio=obs.box_ratio)
                if (eligible and obs.quality is not None
                        and obs.quality >= self.config['memory_quality'] and obs.box_ratio is not None
                        and obs.box_ratio < self.config['memory_box_ratio']):
                    self._remember(obs)
                    self.last_memory_frame = frame_id
                    self.since_memory = 0
                    memory_change = 'gallery_add'
        else:
            self.status, self.pending, self.pending_count = 'lost', None, 0
        row = {'id': int(frame_id), 'identity_status': self.status,
               'tracklet_id': self.tracklet_id if self.status == 'tracking' else None,
               'candidate': chosen.key if chosen else None, 'scores': scores}
        self.rows.append(row)
        self.events.append({**row, 'event': 'identity', 'memory_change': memory_change,
                            'candidates': [{'key': c.key, 'source': c.source, **s} for c, s in scored],
                            'confirmation_count': self.pending_count})
        return row

    def finish(self):
        if self.status != 'tracking' and self.ambiguous:
            self.status = 'needs_review'
            if self.rows:
                self.rows[-1]['identity_status'] = 'needs_review'
            self.events.append({'event': 'ambiguous_disappearance', 'identity_status': 'needs_review'})
        # Any unassigned interval needs an explicit decision, even after later recovery.
        return {'status': 'needs_review' if any(r['identity_status'] != 'tracking' for r in self.rows) else 'ok'}
