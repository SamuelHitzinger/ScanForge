"""Four-label maps (docs/HANDHELD-PLAN.md §4, HANDHELD-IMPL.md §5): files, conflict rules, pose /
validity masks, transforms, thumbnails and the E2 leakage metrics, all on small arrays. Distances
are checked against scipy's exact EDT or brute force, not against the module's own cv2 calls."""
from __future__ import annotations

import time
from fractions import Fraction
from math import ceil, floor

import cv2
import numpy as np
import pytest
from PIL import Image as PILImage
from scipy import ndimage

from scanforge_server.handheld import labels as L

B, O, C, U = L.BACKGROUND, L.OBJECT, L.OCCLUDER, L.UNCERTAIN


def dist_to(mask: np.ndarray) -> np.ndarray:
    """Reference: exact distance from each pixel centre to the nearest True pixel (inf if none)."""
    return ndimage.distance_transform_edt(~mask) if mask.any() else np.full(mask.shape, np.inf)


def random_labels(shape, seed, blobs=6) -> np.ndarray:
    """Blobby label maps (smoothed noise), so distances and bands are non-trivial."""
    rng = np.random.default_rng(seed)
    lab = np.zeros(shape, np.uint8)
    for value in (O, O, C, U)[: max(1, blobs)]:
        field = ndimage.gaussian_filter(rng.random(shape), 1.5)
        lab[field > np.quantile(field, 0.7)] = value
    return lab


# ----------------------------------------------------------------------------- files

def test_constants():
    assert (B, O, C, U) == (0, 1, 2, 3)
    assert (L.GT_BACKGROUND, L.GT_TARGET, L.GT_HAND, L.GT_DISTRACTOR, L.GT_PASSING, L.GT_TABLE) == (0, 1, 2, 3, 4, 5)
    assert L.GT_OCCLUDERS == (2, 4) and L.IGNORE == 255


def test_save_load_round_trip(tmp_path):
    lab = np.random.default_rng(0).integers(0, 4, (13, 17), dtype=np.uint8)
    path = tmp_path / "hh" / "labels" / "f_000003.png"
    L.save(path, lab)
    back = L.load(path)
    assert back.dtype == np.uint8 and np.array_equal(back, lab)
    assert not list(path.parent.glob("*.tmp"))
    with PILImage.open(path) as im:
        assert im.mode == "L"
    L.save(path, lab.astype(np.int64))  # in-range integer arrays are accepted
    assert np.array_equal(L.load(path), lab)


def test_load_and_save_reject_bad_maps(tmp_path):
    PILImage.fromarray(np.full((4, 4), 7, np.uint8)).save(tmp_path / "bad.png")
    with pytest.raises(ValueError):
        L.load(tmp_path / "bad.png")
    PILImage.fromarray(np.zeros((4, 4, 3), np.uint8)).save(tmp_path / "rgb.png")
    with pytest.raises(ValueError):
        L.load(tmp_path / "rgb.png")
    with pytest.raises(ValueError):
        L.save(tmp_path / "x.png", np.full((3, 3), 4, np.uint8))
    with pytest.raises(ValueError):
        L.save(tmp_path / "x.png", np.zeros((3, 3, 1), np.uint8))
    with pytest.raises(TypeError):
        L.save(tmp_path / "x.png", np.zeros((3, 3), np.float32))


def test_save_mask_and_instances(tmp_path):
    m = np.zeros((5, 6), bool)
    m[1:3, 2:5] = True
    L.save_mask(tmp_path / "m.png", m)
    raw = np.asarray(PILImage.open(tmp_path / "m.png"))
    assert set(np.unique(raw).tolist()) == {0, 255} and np.array_equal(raw == 255, m)
    ids = np.array([[0, 1, 2], [3, 4, 255]], np.uint8)
    L.save_instances(tmp_path / "gt.png", ids)
    assert np.array_equal(L.load_instances(tmp_path / "gt.png"), ids)


def test_label_counts():
    lab = np.array([[0, 1, 1], [2, 3, 3]], np.uint8)
    assert L.label_counts(lab) == {"background": 1, "object": 2, "occluder": 1, "uncertain": 2}


# ----------------------------------------------------------------------------- compose

def test_compose_both_claimed_is_uncertain():
    obj = np.zeros((10, 10), bool)
    obj[2:7, 2:7] = True
    occ = np.zeros((10, 10), bool)
    occ[5:9, 5:9] = True
    lab = L.compose(obj, occ, contact_band_px=0)
    assert lab.dtype == np.uint8
    assert np.all(lab[obj & occ] == U)
    assert np.all(lab[obj & ~occ] == O) and np.all(lab[occ & ~obj] == C) and np.all(lab[~obj & ~occ] == B)


def test_compose_contact_band_both_sides():
    obj = np.zeros((8, 20), bool)
    obj[:, :10] = True  # object columns 0..9, hand 10..19 touching it
    lab = L.compose(obj, ~obj, contact_band_px=2)
    assert lab[4].tolist() == [O] * 8 + [U] * 4 + [C] * 8
    assert (lab == lab[4]).all()


def test_compose_contact_band_across_a_gap():
    obj = np.zeros((5, 20), bool)
    obj[:, :5] = True
    occ = np.zeros((5, 20), bool)
    occ[:, 10:15] = True  # gap columns 5..9
    assert L.compose(obj, occ, contact_band_px=3)[2].tolist() == [O] * 5 + [B, B, U, B, B] + [C] * 5 + [B] * 5
    assert not (L.compose(obj, occ, contact_band_px=2) == U).any()  # gap wider than twice the band


def test_compose_matches_reference_on_random_masks():
    rng = np.random.default_rng(3)
    for seed in range(4):
        obj = ndimage.gaussian_filter(rng.random((30, 40)), 2) > 0.5
        occ = ndimage.gaussian_filter(rng.random((30, 40)), 2) > 0.52
        dis = rng.random((30, 40)) > 0.97
        r = [0, 1, 1.5, 3][seed]
        lab = L.compose(obj.astype(np.uint8) * 255, occ, contact_band_px=r, disagreement=dis)
        expect = np.zeros((30, 40), np.uint8)
        expect[obj] = O
        expect[occ] = C
        unc = (obj & occ) | dis
        if obj.any() and occ.any():
            unc |= (dist_to(obj) <= r) & (dist_to(occ) <= r)
        expect[unc] = U
        assert np.array_equal(lab, expect)


def test_compose_without_occluder_and_disagreement():
    obj = np.zeros((6, 6), bool)
    obj[1:5, 1:5] = True
    lab = L.compose(obj, np.zeros_like(obj), contact_band_px=5)
    assert np.array_equal(lab, obj.astype(np.uint8))  # no contact, no band
    dis = np.zeros_like(obj)
    dis[0, 0] = dis[2, 2] = True
    lab = L.compose(obj, np.zeros_like(obj), contact_band_px=5, disagreement=dis)
    assert lab[0, 0] == U and lab[2, 2] == U and lab[3, 3] == O
    with pytest.raises(ValueError):
        L.compose(obj, np.zeros((5, 6), bool), contact_band_px=1)
    with pytest.raises(ValueError):
        L.compose(obj, obj, contact_band_px=-1)


# ----------------------------------------------------------------------------- distances, pose mask

def test_distance_to_non_object():
    lab = np.zeros((7, 9), np.uint8)
    lab[1:6, 1:8] = O
    d = L.distance_to_non_object(lab)
    assert d.dtype == np.float32
    np.testing.assert_allclose(d, ndimage.distance_transform_edt(lab == O), atol=1e-5)
    assert d[3, 4] == pytest.approx(3.0)
    edge = np.zeros((5, 10), np.uint8)
    edge[:, :5] = O  # touches the image border: outside isn't a non-object pixel
    assert L.distance_to_non_object(edge)[2, 0] == pytest.approx(5.0)
    assert np.isinf(L.distance_to_non_object(np.full((3, 3), O, np.uint8))).all()
    assert not L.distance_to_non_object(np.zeros((3, 3), np.uint8)).any()


def brute_pose_mask(lab: np.ndarray, r: float) -> np.ndarray:
    non = lab != O
    h, w = lab.shape
    bad = non.copy()
    R = int(ceil(r))
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            if dx * dx + dy * dy > r * r:
                continue
            shifted = np.zeros_like(non)  # outside the image: not non-object
            shifted[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)] = \
                non[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
            bad |= shifted
    return (lab == O) & ~bad


@pytest.mark.parametrize("r", [0, 1, 1.5, 2, 3.2])
def test_pose_mask_is_euclidean_erosion(r):
    for seed in range(3):
        lab = random_labels((24, 31), seed)
        assert np.array_equal(L.pose_mask(lab, r), brute_pose_mask(lab, r))
    full = np.full((5, 5), O, np.uint8)
    assert L.pose_mask(full, r).all()
    with pytest.raises(ValueError):
        L.pose_mask(full, -1)


def test_support_ok_integer_positions_match_pose_mask():
    lab = random_labels((20, 26), 5)
    ys, xs = np.mgrid[0:20, 0:26]
    xy = np.column_stack([xs.ravel(), ys.ravel()]).astype(float)
    for r in (0.5, 1, 2.5):
        assert np.array_equal(L.support_ok(lab, xy, r).reshape(20, 26), L.pose_mask(lab, r))


def test_support_ok_subpixel_and_edges():
    lab = np.zeros((10, 20), np.uint8)
    lab[:, :10] = O  # object columns 0..9
    xy = [[6.4, 5], [6.6, 5], [7.0, 5], [6.9, 5], [-3, 5], [25, 5], [np.nan, 5]]
    ok = L.support_ok(lab, xy, 3.0)
    # 6.4: distance to column 10 is 3.6 > 3; 6.6 and 6.9 are truly fine but the bound rejects
    # them (conservative); 7.0 touches column 10 at exactly 3 px; outside / NaN are rejected
    assert ok.tolist() == [True, False, False, False, False, False, False]
    assert L.support_ok(lab, [[6.4, 5], [6.4, 5]], [3.0, 3.7]).tolist() == [True, False]
    d = L.distance_to_non_object(lab)
    assert L.support_ok(None, [[2, 2]], 1, dist=d).tolist() == [True]
    assert L.support_ok(lab, np.zeros((0, 2)), 1).shape == (0,)


def test_support_ok_never_accepts_touching_features():
    lab = np.zeros((18, 22), np.uint8)
    lab[2:16, 3:20] = O
    lab[np.random.default_rng(2).random((18, 22)) > 0.97] = C  # scattered non-object pixels
    lab[8, 10] = U
    non = np.argwhere(lab != O)[:, ::-1].astype(float)  # (x, y) of non-object pixel centres
    xy = np.random.default_rng(1).uniform(-0.5, 21.5, (400, 2))
    xy[:, 1] = np.clip(xy[:, 1], -0.5, 17.4)
    for r in (0.7, 1.5, 3.0):
        ok = L.support_ok(lab, xy, r)
        true_d = np.min(np.linalg.norm(xy[:, None] - non[None], axis=2), axis=1)
        assert np.all(true_d[ok] > r)
        assert ok.any()


# ----------------------------------------------------------------------------- validity masks

def test_surface_validity_and_boundary_band():
    lab = random_labels((25, 30), 2)
    assert np.array_equal(L.surface_validity(lab), lab == O)
    bad = (lab == C) | (lab == U)
    for k in (0, 1, 2.5, 4):
        band = L.boundary_band(lab, k)
        assert np.array_equal(band, dist_to(bad) <= k)
        assert np.array_equal(L.dense_validity(lab, k), (lab == O) & ~band)
    assert not L.boundary_band(np.full((4, 4), O, np.uint8), 10).any()


def test_dense_validity_rejects_near_the_hand():
    lab = np.zeros((6, 12), np.uint8)
    lab[:, :8] = O
    lab[:, 8:] = C
    assert L.dense_validity(lab, 2)[3].tolist() == [True] * 6 + [False] * 6


# ----------------------------------------------------------------------------- widen / mark

def test_widen_uncertain_both_sides_keeps_occluder():
    lab = np.zeros((16, 16), np.uint8)
    lab[4:12, 4:12] = O
    lab[0, 0] = C
    lab[4, 2] = C  # occluder inside the outer band stays occluder
    orig = lab.copy()
    out = L.widen_uncertain(lab, 2)
    assert np.array_equal(lab, orig)  # input untouched
    obj = orig == O
    band = np.where(obj, dist_to(~obj), dist_to(obj)) <= 2
    expect = orig.copy()
    expect[band & (orig != C)] = U
    assert np.array_equal(out, expect)
    assert out[7, 7] == O and out[4, 4] == U and out[2, 4] == U and out[1, 4] == B and out[4, 2] == C
    assert np.array_equal(L.widen_uncertain(lab, 0), lab)
    assert np.array_equal(L.widen_uncertain(np.zeros((4, 4), np.uint8), 3), np.zeros((4, 4), np.uint8))


def test_mark_region_uncertain_polygon_mask_and_margin():
    lab = np.full((9, 9), O, np.uint8)
    lab[3, 3] = C
    out = L.mark_region_uncertain(lab, [[2, 2], [5, 2], [5, 5], [2, 5]])
    expect = lab.copy()
    expect[2:6, 2:6] = U
    expect[3, 3] = C
    assert np.array_equal(out, expect) and lab[2, 2] == O
    region = np.zeros((9, 9), bool)
    region[7, 7] = True
    assert L.mark_region_uncertain(lab, region)[7, 7] == U
    grown = L.mark_region_uncertain(lab, region, margin_px=1)
    assert np.array_equal(grown == U, dist_to(region) <= 1)
    assert np.array_equal(L.mark_region_uncertain(np.zeros((9, 9), np.uint8), region), region.astype(np.uint8) * U)


def test_mark_region_uncertain_aruco_corners():
    lab = np.full((20, 30), O, np.uint8)
    corners = (np.array([[[2, 2], [6, 2], [6, 6], [2, 6]]], np.float32),     # cv2.aruco: (1, 4, 2) each
               np.array([[[20, 10], [25, 10], [25, 15], [20, 15]]], np.float32))
    out = L.mark_region_uncertain(lab, corners)
    assert out[4, 4] == U and out[12, 22] == U and out[10, 10] == O
    assert np.array_equal(L.mark_region_uncertain(lab, np.concatenate(corners)), out)  # (k, 4, 2) array
    assert np.array_equal(L.mark_region_uncertain(lab, []), lab)


# ----------------------------------------------------------------------------- transforms

def test_resize_nearest_matches_cv2_exact_and_centres():
    a = np.random.default_rng(0).integers(0, 6, (37, 53), dtype=np.uint8)
    for size in [(10, 7), (53, 37), (106, 74), (20, 30), (17, 13), (1, 1)]:
        assert np.array_equal(L.resize_nearest(a, size), cv2.resize(a, size, interpolation=cv2.INTER_NEAREST_EXACT))
    g = np.arange(16, dtype=np.uint8).reshape(4, 4)
    assert L.resize_nearest(g, (2, 2)).tolist() == [[5, 7], [13, 15]]
    assert np.array_equal(L.resize_nearest(g, (8, 8)), np.repeat(np.repeat(g, 2, 0), 2, 1))
    m = g > 7
    assert L.resize_nearest(m, (2, 2)).dtype == bool
    with pytest.raises(ValueError):
        L.resize_nearest(g, (0, 2))


def test_resize_conservative_rules():
    lab = np.array([[O, O, O, O, O, C],
                    [O, O, B, B, O, O],
                    [C, B, U, B, B, B],
                    [B, B, B, B, B, B]], np.uint8)
    assert L.resize_conservative(lab, (3, 2)).tolist() == [[O, B, U], [C, U, B]]
    full = np.full((5, 5), O, np.uint8)
    assert (L.resize_conservative(full, (2, 2)) == O).all()
    full[2, 2] = C  # centre pixel lies in all four overlapping footprints of a 2.5x shrink
    assert (L.resize_conservative(full, (2, 2)) == U).all()
    g = np.random.default_rng(1).integers(0, 4, (3, 4), dtype=np.uint8)
    assert np.array_equal(L.resize_conservative(g, (8, 6)), np.repeat(np.repeat(g, 2, 0), 2, 1))


def test_resize_conservative_matches_reference():
    def ref(lab, w, h):
        h0, w0 = lab.shape
        out = np.zeros((h, w), np.uint8)
        for j in range(h):
            for i in range(w):
                y0, y1 = floor(Fraction(j * h0, h)), ceil(Fraction((j + 1) * h0, h))
                x0, x1 = floor(Fraction(i * w0, w)), ceil(Fraction((i + 1) * w0, w))
                vals = set(lab[y0:y1, x0:x1].ravel().tolist())
                if vals == {O}:
                    out[j, i] = O
                elif U in vals or {O, C} <= vals:
                    out[j, i] = U
                elif C in vals:
                    out[j, i] = C
        return out
    for seed, (w, h) in enumerate([(7, 5), (13, 9), (4, 4), (31, 23), (50, 40)]):
        lab = random_labels((23, 31), seed)
        assert np.array_equal(L.resize_conservative(lab, (w, h)), ref(lab, w, h))


def test_remap_identity_shift_fill_and_fixed_point_maps():
    lab = random_labels((12, 15), 4)
    ys, xs = np.mgrid[0:12, 0:15].astype(np.float32)
    assert np.array_equal(L.remap(lab, xs, ys), lab)
    out = L.remap(lab, xs + 0.6, ys)
    assert np.array_equal(out[:, :-1], lab[:, 1:]) and (out[:, -1] == U).all()
    assert (L.remap(lab, xs + 0.6, ys, fill=B)[:, -1] == B).all()
    assert np.array_equal(L.remap(lab, xs + 0.4, ys), lab)
    big = np.random.default_rng(0).integers(0, 4, (120, 150)).astype(np.uint8)
    K = np.array([[200.0, 0, 75], [0, 200, 60], [0, 0, 1]])
    m1, m2 = cv2.initUndistortRectifyMap(K, np.array([-0.2, 0.05, 0, 0]), None, K, (150, 120), cv2.CV_32FC1)
    a = L.remap(big, m1, m2)
    assert np.array_equal(a, cv2.remap(big, m1, m2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=U))
    f1, f2 = cv2.convertMaps(m1, m2, cv2.CV_16SC2)  # bilinear fixed-point maps: raw cv2 nearest floors
    assert (cv2.remap(big, f1, f2, cv2.INTER_NEAREST) != a).mean() > 0.3
    assert (L.remap(big, f1, f2) != a).mean() < 0.05  # 1/32 px quantisation flips only near-ties
    n1, _ = cv2.convertMaps(m1, m2, cv2.CV_16SC2, nninterpolation=True)
    assert np.array_equal(L.remap(big, n1), a)


def test_warp_affine_perspective_and_image_agreement():
    lab = random_labels((20, 24), 6)
    M = np.array([[1.0, 0, 3], [0, 1, -2]])
    out = L.warp(lab, M, (24, 20))
    assert np.array_equal(out[0:18, 3:24], lab[2:20, 0:21]) and (out[18:, :] == U).all() and (out[:, :3] == U).all()
    assert np.array_equal(L.warp(lab, np.eye(3), (24, 20)), lab)
    with pytest.raises(ValueError):
        L.warp(lab, np.eye(2), (24, 20))
    # a mask lands where its image lands: rotate an object image (bilinear) and its labels
    obj = np.zeros((60, 80), np.uint8)
    obj[15:45, 20:55] = O
    img = (obj * 200).astype(np.uint8)
    R = cv2.getRotationMatrix2D((40.3, 29.7), 23.0, 0.9)
    wimg = cv2.warpAffine(img, R, (80, 60), flags=cv2.INTER_LINEAR) > 100
    wlab = L.warp(obj, R, (80, 60), fill=B) == O
    disagree = wimg ^ wlab
    edge = (dist_to(~wlab) <= 1.5) & (dist_to(wlab) <= 1.5)
    assert wlab.sum() > 600 and not (disagree & ~edge).any()


# ----------------------------------------------------------------------------- overlay

def test_overlay_colours_outline_and_resizing():
    lab = np.zeros((12, 12), np.uint8)
    lab[3:9, 3:9] = O
    lab[0, 0] = C
    lab[0, 11] = U
    img = np.full((12, 12, 3), 100, np.uint8)
    out = L.overlay(img, lab)
    assert out.shape == (12, 12, 3) and out.dtype == np.uint8
    tint = lambda c: (0.45 * 100 + 0.55 * np.array(c)).astype(np.uint8).tolist()
    assert out[5, 5].tolist() == tint(L.COLOURS[O])
    assert out[0, 0].tolist() == tint(L.COLOURS[C])
    assert out[0, 11].tolist() == tint(L.COLOURS[U])
    assert out[11, 11].tolist() == [45, 45, 45]  # background dimmed
    assert out[3, 3].tolist() == [60, 255, 120]  # object outline
    big = np.full((40, 60), 100, np.uint8)  # grey input
    big_lab = np.zeros((40, 60), np.uint8)
    big_lab[10:30, 20:40] = O
    thumb = L.overlay(big, big_lab, max_side=30)
    assert thumb.shape == (20, 30, 3) and thumb[10, 15].tolist() == tint(L.COLOURS[O])
    pil = L.overlay(PILImage.fromarray(np.full((40, 60, 3), 100, np.uint8)), big_lab[::2, ::2])  # half-res labels
    assert pil.shape == (40, 60, 3) and pil[20, 30].tolist() == tint(L.COLOURS[O]) and pil[0, 0].tolist() == [45, 45, 45]


# ----------------------------------------------------------------------------- metrics

def scene():
    """10x10 ground truth: target rows 0-4 (50 px); hand rows 5-6 x cols 0-4; distractor rows 7-9 x
    cols 0-4; passing occluder rows 5-9 x cols 5-6; table rows 5-9 x cols 7-9."""
    gt = np.zeros((10, 10), np.uint8)
    gt[0:5] = L.GT_TARGET
    gt[5:7, 0:5] = L.GT_HAND
    gt[7:10, 0:5] = L.GT_DISTRACTOR
    gt[5:10, 5:7] = L.GT_PASSING
    gt[5:10, 7:10] = L.GT_TABLE
    lab = np.zeros((10, 10), np.uint8)
    lab[0:4] = O            # 40 target px retained
    lab[4, 0:5] = U         # 5 target px uncertain
    lab[4, 5:10] = C        # 5 target px labelled occluder
    lab[5, 0:5] = O         # 5 hand px leak
    lab[5, 5] = O           # 1 passing-occluder px leak
    lab[7, 0:2] = O         # 2 distractor px leak
    lab[5, 9] = O           # 1 table px leak
    return lab, gt


def test_leakage_counts_and_fractions():
    lab, gt = scene()
    m = L.leakage(lab, gt, frame_id=7)
    assert m["id"] == 7 and m["truth"] == "ground_truth"
    assert (m["target_px"], m["object_px"], m["retained_px"]) == (50, 49, 40)
    assert (m["occluder_px"], m["occluder_leak_px"]) == (20, 6)
    assert (m["distractor_px"], m["distractor_leak_px"], m["other_leak_px"]) == (15, 2, 1)
    assert (m["target_uncertain_px"], m["target_occluder_px"]) == (5, 5)
    assert m["retained"] == pytest.approx(0.8)
    assert m["occluder_leakage"] == pytest.approx(0.12)
    assert m["distractor_leakage"] == pytest.approx(0.04)
    assert m["other_leakage"] == pytest.approx(0.02)
    assert m["on_target"] == pytest.approx(40 / 49)
    assert m["identity_switch"] is False and m["switch_instance"] is None and m["empty"] is False


def test_leakage_identity_switch():
    _, gt = scene()
    lab = np.zeros((10, 10), np.uint8)
    lab[7:10, 0:5] = O      # 15 px on the distractor
    lab[0, 0:3] = O         # 3 px on the target
    m = L.leakage(lab, gt)
    assert m["identity_switch"] is True and m["switch_instance"] == L.GT_DISTRACTOR
    lab = np.zeros((10, 10), np.uint8)
    lab[5:7, 0:5] = O       # mostly on the hand
    assert L.leakage(lab, gt)["switch_instance"] == L.GT_HAND
    # plurality on the distractor but not "mostly": no switch by default, yes at a lower share
    gt2 = np.zeros((20, 20), np.uint8)
    gt2[0:2, 0:5] = L.GT_TARGET
    gt2[2:4, 0:6] = L.GT_DISTRACTOR
    lab2 = np.zeros((20, 20), np.uint8)
    lab2[0:4] = O           # 10 target, 12 distractor, 58 background px
    assert L.leakage(lab2, gt2)["identity_switch"] is False
    assert L.leakage(lab2, gt2, switch_share=0.1)["identity_switch"] is True


def test_leakage_target_absent_empty_ignore_and_errors():
    gt = np.zeros((6, 6), np.uint8)
    gt[0:3] = L.GT_DISTRACTOR
    lab = np.zeros((6, 6), np.uint8)
    lab[0:2] = O
    m = L.leakage(lab, gt)
    assert m["target_px"] == 0 and m["retained"] is None and m["distractor_leakage"] is None
    assert m["distractor_leak_px"] == 12 and m["identity_switch"] is True
    e = L.leakage(np.zeros((6, 6), np.uint8), gt)
    assert e["empty"] is True and e["on_target"] is None and e["identity_switch"] is False
    gt[3:] = L.GT_TARGET
    gt[5] = L.IGNORE
    lab = np.zeros((6, 6), np.uint8)
    lab[3:] = O
    m = L.leakage(lab, gt, truth_kind="reference_annotation")
    assert m["truth"] == "reference_annotation" and m["object_px"] == 12 and m["target_px"] == 12 and m["retained"] == 1.0
    with pytest.raises(ValueError):
        L.leakage(lab, gt, truth_kind="gt")
    with pytest.raises(ValueError):
        L.leakage(lab, gt[:5])


def test_reference_from_labels():
    lab = np.array([[B, O, C, U]], np.uint8)
    ref = L.reference_from_labels(lab)
    assert ref.tolist() == [[L.GT_BACKGROUND, L.GT_TARGET, L.GT_HAND, L.IGNORE]]
    dis = np.array([[True, False, False, False]])
    assert L.reference_from_labels(lab, distractor=dis)[0, 0] == L.GT_DISTRACTOR
    auto = np.array([[O, O, O, O]], np.uint8)
    m = L.leakage(auto, L.reference_from_labels(lab, distractor=dis), truth_kind="reference_annotation")
    assert (m["object_px"], m["retained_px"], m["occluder_leak_px"], m["distractor_leak_px"]) == (3, 1, 1, 1)


def test_clip_leakage_aggregates():
    lab, gt = scene()
    f_ok = L.leakage(lab, gt, frame_id=10)
    sw = np.zeros((10, 10), np.uint8)
    sw[7:10, 0:5] = O
    f_switch = L.leakage(sw, gt, frame_id=11)
    no_target = np.where(gt == L.GT_TARGET, L.GT_BACKGROUND, gt).astype(np.uint8)
    fp = np.zeros((10, 10), np.uint8)
    fp[0, 0:4] = O
    f_fp = L.leakage(fp, no_target, frame_id=12)
    f_lost = L.leakage(np.zeros((10, 10), np.uint8), gt, frame_id=13)
    c = L.clip_leakage([f_ok, f_switch, f_fp, f_lost])
    assert c["truth"] == "ground_truth" and c["frames"] == 4 and c["target_visible_frames"] == 3
    assert c["identity_switches"] == 1 and c["switch_frames"] == [11]
    assert c["lost_frames"] == 1 and c["false_positive_frames"] == 1
    assert c["totals"]["target_px"] == 150 and c["totals"]["distractor_leak_px"] == 17
    assert c["retained"] == pytest.approx(40 / 150)
    assert c["distractor_leakage"] == pytest.approx(17 / 150)
    assert c["occluder_leakage"] == pytest.approx(6 / 150)
    assert c["other_leakage"] == pytest.approx(5 / 150)
    assert c["max_frame_distractor_leakage"] == pytest.approx(15 / 50)
    assert c["median_frame_retained"] == pytest.approx(0.0)
    f_ok.pop("id")
    ref = L.leakage(lab, gt, truth_kind="reference_annotation")
    mixed = L.clip_leakage([f_ok, ref, f_switch])
    assert mixed["truth"] == "mixed" and mixed["switch_frames"] == [11]
    assert L.clip_leakage([f_ok, L.leakage(sw, gt)])["switch_frames"] == [1]  # position when no id
    empty = L.clip_leakage([])
    assert empty["frames"] == 0 and empty["retained"] is None and empty["truth"] is None


# ----------------------------------------------------------------------------- speed

def test_working_resolution_is_fast():
    h, w = 1440, 1920
    yy, xx = np.mgrid[0:h, 0:w]
    obj = (xx - 900) ** 2 + (yy - 700) ** 2 < 400 ** 2
    occ = (xx > 1150) & (yy > 600) & (yy < 900)
    t = time.perf_counter()
    lab = L.compose(obj, occ, contact_band_px=8)
    L.pose_mask(lab, 4)
    L.dense_validity(lab, 6)
    L.widen_uncertain(lab, 12)
    L.resize_conservative(lab, (256, 192))
    L.support_ok(lab, np.random.default_rng(0).uniform(0, 1900, (8000, 2)), 10.0)
    L.overlay(np.zeros((h, w, 3), np.uint8), lab, max_side=384)
    assert time.perf_counter() - t < 3.0
