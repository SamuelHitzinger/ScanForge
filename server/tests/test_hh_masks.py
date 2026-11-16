"""Mask publication/corrections/session isolation, plus opt-in real-model E2 probes."""
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scanforge_server.handheld import labels
from scanforge_server.handheld.identity import config_with
from scanforge_server.handheld.masks import (MODEL_REVISIONS, apply_review_corrections, corrections_for,
    native_to_tracking, reconstruction_usable, rotate_cw, st_masks, validate_report)
from scanforge_server.handheld.provenance import StageProvenance, atomic_json, mask_directory, publish_masks
from scanforge_server.handheld.segment_video import run_masks

slow = pytest.mark.skipif(os.environ.get('SCANFORGE_SLOW') != '1', reason='slow')


def test_box_supported_seed_selects_whole_object_over_high_scoring_patch():
    from scanforge_server.handheld.segment_video import Models
    model = Models.__new__(Models)
    model.config = config_with()
    image = np.zeros((100, 100, 3), np.uint8)
    whole = np.zeros((100, 100), bool); whole[20:80, 20:80] = True
    patch = np.zeros_like(whole); patch[40:50, 40:50] = True
    hand = np.zeros_like(whole); hand[65:85, 60:85] = True
    model.detect = lambda image, prompt: [[18, 18, 82, 82], [0, 0, 100, 100]]
    def predict(image, *, points, point_labels, box=None, return_alternatives=False, **kwargs):
        assert point_labels[0] == 1
        if box is None:
            return (patch, .99, [(patch, .99), (whole | hand, .9)]) if return_alternatives else (patch, .99)
        assert 0 in point_labels
        return (whole | hand, .96) if box[0] else (np.ones_like(whole), .999)
    model.image_mask = predict
    mask, quality = model.seed_mask(image, points=[[45, 45]], point_labels=[1], hand_mask=hand, prompt='object')
    assert mask[25, 25] and mask[75, 25]
    assert not (mask & hand).any()
    assert not mask[0, 0]
    assert quality == .96


def test_seed_in_middle_propagates_both_directions_without_future_memory(tmp_path):
    req = fake_job(tmp_path, 7, textured=True)
    req['seed']['frame_id'] = 3
    models = FakeModels()
    report = run_masks(tmp_path, req, models)
    assert report['counts'] == {'tracking': 7}
    assert [r['id'] for r in report['frames']] == list(range(7))
    assert all(labels.load(tmp_path / req['staging'] / f'labels_track/f_{fid:06d}.png')[100, 140] == labels.OBJECT for fid in range(3))
    assert any(fid == 2 and committed == (3,) for fid, committed in models.trials)
    assert any(fid == 0 and committed == (3, 2, 1) for fid, committed in models.trials)


def test_reverse_failure_never_reuses_rejected_frame(tmp_path):
    req = fake_job(tmp_path, 7, textured=True)
    req['seed']['frame_id'] = 4
    models = FakeModels(fail_frame=2)
    report = run_masks(tmp_path, req, models)
    assert report['frames'][3]['identity_status'] == 'tracking'
    assert not reconstruction_usable(report['frames'][2])
    assert all(2 not in history for _, history in models.trials)
    assert not any(fid < 2 for fid, _ in models.trials)


def test_video_quality_not_measured_is_null_not_zero(tmp_path):
    req = fake_job(tmp_path, 3)
    report = run_masks(tmp_path, req, FakeModels())
    assert report['frames'][1]['scores']['predicted_iou'] is None


def test_memory_quality_reports_measured_iou_when_prediction_disagrees():
    from scanforge_server.handheld.segment_video import Models
    model = Models.__new__(Models)
    model.config = config_with()
    mask = np.zeros((80, 100), bool); mask[20:60, 30:70] = True
    patch = np.zeros_like(mask); patch[30:40, 40:50] = True
    model.image_mask = lambda *args, **kwargs: (patch, .97) if kwargs.get('box') else (patch, .97, [(patch, .97)])
    quality, ratio = model.memory_quality(np.zeros((80, 100, 3), np.uint8), mask)
    assert quality == .97
    assert ratio is None  # disagreement still blocks gallery admission


def test_memory_quality_measures_object_head_without_losing_point_alternatives():
    from scanforge_server.handheld.segment_video import Models
    model = Models.__new__(Models)
    model.config = config_with()
    mask = np.zeros((80, 100), bool); mask[20:60, 30:70] = True
    patch = np.zeros_like(mask); patch[30:40, 40:50] = True
    wide = np.zeros_like(mask); wide[10:60, 20:80] = True  # 3000 px alternative box
    def predict(image, **kwargs):
        if kwargs.get('box'):
            assert kwargs['box'] == [30., 20., 70., 60.]
            return mask, .95
        assert kwargs['return_alternatives']
        return patch, .99, [(patch, .99), (mask, .9), (wide, .8)]
    model.image_mask = predict
    quality, ratio = model.memory_quality(np.zeros((80, 100, 3), np.uint8), mask)
    assert quality == .95
    assert ratio == pytest.approx(1600 / 3000)


def test_memory_quality_box_from_a_merged_extent_cannot_self_validate():
    from scanforge_server.handheld.segment_video import Models
    model = Models.__new__(Models)
    model.config = config_with()
    target = np.zeros((80, 100), bool); target[20:60, 20:50] = True
    merged = target.copy(); merged[20:60, 50:80] = True  # touching look-alike, one region
    patch = np.zeros_like(target); patch[30:40, 25:35] = True
    wide = np.zeros_like(target); wide[10:70, 10:90] = True
    def predict(image, **kwargs):
        if kwargs.get('box'):
            # A box drawn around the union reproduces the union; around the target, the target.
            return (merged if kwargs['box'][2] > 50 else target), .95
        return patch, .99, [(patch, .99), (target, .9), (wide, .7)]
    model.image_mask = predict
    quality, ratio = model.memory_quality(np.zeros((80, 100, 3), np.uint8), merged)
    assert quality == .95
    assert ratio is None  # no point-only hypothesis reproduces the merged extent
    good_quality, good_ratio = model.memory_quality(np.zeros((80, 100, 3), np.uint8), target)
    assert good_ratio is not None  # the same prompts accept the target alone


def test_memory_quality_rejects_a_disjoint_leak_but_not_an_object_split_by_fingers():
    from scanforge_server.handheld.segment_video import Models
    model = Models.__new__(Models)
    model.config = config_with()
    obj = np.zeros((80, 100), bool); obj[20:60, 20:70] = True
    fingers = np.zeros_like(obj); fingers[10:70, 43:47] = True
    split = labels.compose(obj, fingers, contact_band_px=model.config['contact_band_px']) == labels.OBJECT
    leak = obj.copy(); leak[20:40, 80:95] = True
    wide = np.zeros_like(obj); wide[5:75, 5:99] = True
    def predict(image, **kwargs):
        mask = model.current
        return (mask, .95) if kwargs.get('box') else (mask, .9, [(mask, .9), (wide, .7)])
    model.image_mask = predict
    model.current = split
    assert model.memory_quality(np.zeros((80, 100, 3), np.uint8), split, occluder=fingers)[1] is not None
    model.current = leak
    assert model.memory_quality(np.zeros((80, 100, 3), np.uint8), leak)[1] is None


def seed_model(point_alternatives, box_masks, boxes):
    """Deterministic SAM/GDINO stand-in for seed selection; boxes come from the 'object' prompt."""
    from scanforge_server.handheld.segment_video import Models
    model = Models.__new__(Models)
    model.config = config_with()
    model.detect = lambda image, prompt: list(boxes) if prompt == 'object' else []
    def predict(image, *, points, point_labels, box=None, return_alternatives=False, **kwargs):
        if box is not None:
            return box_masks[tuple(box)]
        best = max(point_alternatives, key=lambda a: a[1])
        return (*best, point_alternatives) if return_alternatives else best
    model.image_mask = predict
    return model


@pytest.mark.parametrize('failure', [None, 'no_matches', 'no_depth', 'depth_jump', 'partial', 'merge', 'point_disagreement'])
def test_geometry_corroborates_marginal_box_head_without_weakening_mask_guards(failure):
    from dataclasses import replace
    from scanforge_server.handheld.identity import Observation, silhouette
    from scanforge_server.handheld.segment_video import Models
    shape = (240, 320)
    target = np.zeros(shape, bool); target[40:200, 60:200] = True
    mask = target.copy()
    if failure == 'partial':
        mask[100:] = False
    if failure == 'merge':
        mask[40:200, 200:310] = True
    patch = np.zeros(shape, bool); patch[70:90, 100:120] = True
    wide = np.ones(shape, bool)
    box_head = mask.copy(); box_head[:, 60:95] = False  # < .9 IoU; no identity threshold change
    rng = np.random.default_rng(7)
    xyz = rng.uniform([-.8, -.6, 2.], [.8, .6, 4.], (50, 3))
    desc = rng.normal(size=(50, 128)).astype(np.float32)
    def obs(fid, m):
        xy = (xyz[:, :2] + [fid * .01, 0]) / xyz[:, 2:] * 140 + [130, 120]
        yy, xx = np.where(m)
        return Observation(fid, fid * .1, m.mean(), np.array([1., 0.]), np.array([1., 0.]),
                           (xy - [xx.min(), yy.min()]) / [np.ptp(xx) + 1, np.ptp(yy) + 1], desc,
                           .4, .01, .96, None, (320, 240), xy,
                           mask_bbox=(xx.min(), yy.min(), xx.max()+1, yy.max()+1), silhouette=silhouette(m))
    trusted, current = obs(0, target), obs(1, mask)
    if failure == 'no_matches':
        current = replace(current, descriptors=None)
    if failure == 'no_depth':
        current = replace(current, depth=None, depth_spread=None)
    if failure == 'depth_jump':
        current = replace(current, depth=2.)
    model = Models.__new__(Models); model.config = config_with()
    def predict(image, **kw):
        if kw.get('box'):
            return box_head, .96
        independent = patch if failure == 'point_disagreement' else mask
        return patch, .99, [(patch, .99), (independent, .9), (wide, .7)]
    model.image_mask = predict
    quality, ratio = model.memory_quality(np.zeros((*shape, 3), np.uint8), mask,
                                          observation=current, trusted=[trusted], previous=trusted)
    assert quality == .96
    assert (ratio is not None) == (failure is None)


def rect(rows, cols, shape=(100, 120)):
    mask = np.zeros(shape, bool)
    mask[rows[0]:rows[1], cols[0]:cols[1]] = True
    return mask


@pytest.mark.parametrize('hand_detected', [False, True, 'bridging_background'])
def test_seed_reference_discards_remote_sam_speckles_before_measuring_extent(hand_detected):
    # Table-resting target: SAM's part misses the tap, while the whole-object head
    # has a few remote pixels. Those pixels must not make the correct box too small.
    obj, patch = rect((30, 65), (30, 75)), rect((40, 48), (35, 43))
    speckled = obj.copy(); speckled[95, 55] = True
    hand = rect((5, 15), (95, 105)) if hand_detected else np.zeros_like(obj)
    if hand_detected == 'bridging_background':
        # A false hand detection on the background can bridge the object to a
        # remote speckle. Filter insignificant pieces before using that bridge.
        hand = rect((66, 100), (58, 85))
    box = (28, 28, 77, 67)
    model = seed_model([(patch, .99), (speckled, .15)], {box: (obj, .98)}, [list(box)])
    mask, _ = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[60, 50]], point_labels=[1],
                              hand_mask=hand)
    assert np.array_equal(mask, obj)


def test_seed_reference_vetoes_table_depth_before_choosing_the_broadest_extent():
    # Setdown: a low-quality broad head joins the target to the table; another
    # head contains the whole object plus insignificant islands. The table head
    # must not set a minimum extent that rejects the clean detector-box result.
    obj, patch = rect((25, 60), (35, 75)), rect((35, 43), (40, 48))
    table = rect((60, 90), (10, 110))
    speckled = obj.copy(); speckled[75, 55] = True
    box = (33, 23, 77, 62)
    model = seed_model([(patch, .99), (obj | table, .03), (speckled, .16)],
                       {box: (obj, .98)}, [list(box)])
    depth = np.where(table, 1.2, .4).astype(np.float32)
    mask, _ = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[60, 45]], point_labels=[1],
                              hand_mask=np.zeros_like(obj), depth=depth, valid=depth > 0)
    assert np.array_equal(mask, obj)


def test_seed_prefers_the_tightest_valid_box_over_a_higher_scoring_group_box():
    target, distractor, patch = rect((30, 70), (20, 50)), rect((30, 70), (50, 90)), rect((45, 55), (30, 40))
    group, tight = (18, 28, 92, 72), (18, 28, 52, 72)
    model = seed_model([(patch, .99), (target, .9)], {group: (target | distractor, .97), tight: (target, .9)},
                       [list(group), list(tight)])
    mask, quality = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[35, 50]], point_labels=[1],
                                    hand_mask=np.zeros((100, 120), bool))
    assert np.array_equal(mask, target) and quality == .9
    assert not mask[50, 70]  # the adjacent distractor never enters the immutable seed


@pytest.mark.parametrize('hand_detected', [False, True])
def test_seed_box_mask_cannot_grow_into_the_hand_beyond_the_taps_object_extent(hand_detected):
    obj, hand, patch = rect((30, 70), (30, 60)), rect((60, 90), (40, 70)), rect((40, 50), (40, 50))
    box = (28, 28, 72, 92)
    model = seed_model([(patch, .99), (obj, .88)], {box: (obj | hand, .96)}, [list(box)])
    mask, _ = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[45, 45]], point_labels=[1],
                              hand_mask=hand if hand_detected else np.zeros_like(hand))
    assert mask[45, 45]
    assert not (mask & hand).any()
    if hand_detected:
        assert np.array_equal(mask, obj & ~hand)  # detected hand removed: whole visible object
    else:
        assert np.array_equal(mask, patch)  # no hand evidence: never grow past the tap's object


def test_seed_box_mask_with_implausible_depth_spread_is_vetoed():
    obj, table, patch = rect((30, 70), (30, 60)), rect((70, 90), (10, 110)), rect((40, 50), (40, 50))
    box = (8, 28, 112, 92)
    model = seed_model([(patch, .99), (obj | table, .9)], {box: (obj | table, .95)}, [list(box)])
    depth = np.where(table, 1.2, .4).astype(np.float32)
    mask, _ = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[45, 45]], point_labels=[1],
                              hand_mask=np.zeros((100, 120), bool), depth=depth, valid=depth > 0)
    assert not (mask & table).any() and mask[45, 45]


def test_seed_box_mask_with_a_second_significant_region_is_rejected():
    obj, blob, patch = rect((30, 70), (20, 50)), rect((30, 70), (80, 110)), rect((45, 55), (30, 40))
    box = (18, 28, 112, 72)
    model = seed_model([(patch, .99), (obj | blob, .9)], {box: (obj | blob, .95)}, [list(box)])
    mask, _ = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[35, 50]], point_labels=[1],
                              hand_mask=np.zeros((100, 120), bool))
    assert not (mask & blob).any() and mask[50, 35]


def scene_with_hole(obj, shape=(100, 120)):
    """What SAM returns for a tap on the surroundings: everything but the object."""
    return ~obj & np.ones(shape, bool)


def test_seed_tap_beside_the_object_takes_the_object_not_the_scene():
    """The first real v2 scan: the tap fell 5 px beside the toy, in a notch of its outline, and the
    bedsheet (79 % of the image, on every border) became the focus although the detector held the toy."""
    obj = rect((30, 70), (40, 80)) & ~rect((45, 55), (40, 50))        # an object with a notch on its left side
    sheet, box = scene_with_hole(obj), (38, 28, 82, 72)
    model = seed_model([(rect((48, 52), (42, 46)), .004), (sheet, .89), (sheet, .34)], {box: (obj, .99)}, [list(box)])
    note = {}
    mask, quality = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[49, 50]], point_labels=[1],
                                    hand_mask=np.zeros_like(obj), diagnostics=note)
    assert np.array_equal(mask, obj) and quality == .99 and not mask[50, 49]     # the tap itself stays off the object
    assert note['resolved'] == 'near_miss' and note['distance_px'] <= 1.5 and note['borders'] == 4
    # Farther away than the near-miss distance (2.5 % of the width) nothing is moved: the scene was tapped.
    far = {}
    mask, _ = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[10, 50]], point_labels=[1],
                              hand_mask=np.zeros_like(obj), diagnostics=far)
    assert np.array_equal(mask, sheet) and far['scene_like'] and far['candidates'] == 0 and 'resolved' not in far


def test_seed_near_miss_with_two_objects_beside_the_tap_is_unresolved():
    left, right = rect((30, 70), (20, 59)), rect((30, 70), (60, 100))
    sheet = scene_with_hole(left | right)
    boxes = {(18, 28, 60, 72): (left, .97), (59, 28, 102, 72): (right, .96)}
    model = seed_model([(sheet, .9)], boxes, [list(b) for b in boxes])
    note = {}
    mask, quality = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[59, 50]], point_labels=[1],
                                    hand_mask=np.zeros_like(left), diagnostics=note)
    assert not mask.any() and quality == 0. and note['unresolved'] == 'several' and note['candidates'] == 2


def test_seed_ragged_lattice_is_never_a_seed():
    """A tap 9 px farther out on the same real frame: SAM's best answer was a speckled lattice over
    the sheet (39 % of the image). The object beside the tap takes the seed; with none, no seed."""
    obj = rect((30, 70), (40, 80))
    lattice = np.zeros((100, 120), bool)
    for dy in (0, 1):
        for dx in (0, 1):
            lattice[dy::4, dx::4] = True                      # 2x2 specks every 4 px
    lattice[40:60, 20:38] = True                              # holds the tap as one region
    lattice &= ~obj
    box = (38, 28, 82, 72)
    model = seed_model([(lattice, .94)], {box: (obj, .99)}, [list(box)])
    mask, _ = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[37, 50]], point_labels=[1],
                              hand_mask=np.zeros_like(obj))
    assert np.array_equal(mask, obj)
    note = {}
    mask, quality = seed_model([(lattice, .94)], {}, []).seed_mask(
        np.zeros((100, 120, 3), np.uint8), points=[[37, 50]], point_labels=[1], hand_mask=np.zeros_like(obj),
        diagnostics=note)
    assert not mask.any() and quality == 0. and note['unresolved'] == 'ragged'


@pytest.mark.parametrize('neighbour_depth, moved', [(.25, True), (.40, False), (.55, False), (None, True)])
def test_seed_at_the_edge_of_a_large_object_is_only_moved_to_what_stands_in_front(neighbour_depth, moved):
    """A deliberate tap at the edge of a large object (most of the frame, three borders) with a small
    detected object two pixels away. The depth sensor tells a toy lying on a sheet (in front of what
    was tapped) from a neighbour beside or behind a large object; without depth nothing vetoes."""
    large, small = rect((0, 100), (0, 85)), rect((30, 70), (86, 110))
    box = (84, 28, 112, 72)
    model = seed_model([(large, .95)], {box: (small, .98)}, [list(box)])
    depth = None
    if neighbour_depth is not None:
        depth = np.where(small, neighbour_depth, .40).astype(np.float32)
    note = {}
    mask, _ = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[84, 50]], point_labels=[1],
                              hand_mask=np.zeros_like(large), depth=depth,
                              valid=None if depth is None else depth > 0, diagnostics=note)
    assert np.array_equal(mask, small if moved else large)
    if neighbour_depth is not None:
        assert note['depth_steps_m'] == [pytest.approx(.40 - neighbour_depth, abs=1e-4)]


def test_seed_lattice_from_a_detector_box_is_rejected_and_a_comb_is_kept():
    """A connected grid that SAM returns for a box is no more an object than a speckled one; a comb
    is ragged too, but one outline, and stays the object that was tapped."""
    grid = np.zeros((100, 120), bool)
    grid[10:90:4, 10:110] = True
    grid[10:90, 10:110:4] = True                             # one connected piece, hundreds of holes
    patch, box = rect((10, 11), (10, 30)), (8, 8, 112, 92)
    model = seed_model([(patch, .99), (grid, .5)], {box: (grid, .97)}, [list(box)])
    mask, _ = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[20, 10]], point_labels=[1],
                              hand_mask=np.zeros_like(grid))
    assert np.array_equal(mask, patch)                       # the box mask is refused; the point fallback holds the tap
    comb = rect((20, 26), (10, 110))
    for x in range(10, 110, 4):
        comb[26:85, x:x + 2] = True                          # 25 teeth on a spine
    from scanforge_server.handheld.segment_video import _lattice, _raggedness
    assert _raggedness(comb) > model.config['seed_max_raggedness'] and not _lattice(comb, model.config)
    assert _lattice(grid, model.config)
    alone = seed_model([(comb, .9)], {}, [])
    mask, _ = alone.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[60, 22]], point_labels=[1],
                              hand_mask=np.zeros_like(comb))
    assert np.array_equal(mask, comb)


def test_seed_near_miss_keeps_the_whole_object_when_a_part_also_qualifies():
    obj, part = rect((30, 70), (40, 80)), rect((30, 50), (40, 60))
    sheet = scene_with_hole(obj)
    boxes = {(38, 28, 82, 72): (obj, .95), (38, 28, 62, 52): (part, .99)}
    model = seed_model([(sheet, .9)], boxes, [list(b) for b in boxes])
    mask, _ = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[39, 40]], point_labels=[1],
                              hand_mask=np.zeros_like(obj))
    assert np.array_equal(mask, obj)


@pytest.mark.parametrize('case', ['large_object', 'low_quality', 'too_large', 'second_region', 'depth'])
def test_seed_near_miss_never_moves_a_tap_without_grounds(case):
    """A tap inside an ordinary or a large object stays there; a beside-the-tap candidate must be
    compact, of proposal quality, one region and depth-plausible."""
    obj = rect((30, 70), (40, 80))
    sheet, box, tap = scene_with_hole(obj), (38, 28, 82, 72), [39, 50]
    candidate, quality, depth = obj, .99, None
    if case == 'large_object':                               # half the frame, two borders: an object, not a scene
        sheet, tap = rect((0, 100), (10, 59)), [58, 50]
        candidate, box = rect((30, 70), (59, 100)), (57, 28, 102, 72)
    elif case == 'low_quality':
        quality = .5
    elif case == 'too_large':
        candidate, box = rect((5, 95), (40, 115)), (38, 3, 117, 97)
        sheet = scene_with_hole(candidate)
    elif case == 'second_region':
        candidate = obj | rect((80, 95), (90, 110))
    elif case == 'depth':
        depth = np.where(rect((30, 70), (40, 60)), .3, 1.2).astype(np.float32)
    model = seed_model([(sheet, .9)], {box: (candidate, quality)}, [list(box)])
    mask, _ = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[tap], point_labels=[1],
                              hand_mask=np.zeros_like(obj), depth=depth, valid=None if depth is None else depth > 0)
    assert np.array_equal(mask, sheet)


def test_seed_fallback_must_contain_the_tap_or_return_no_seed():
    obj, hand = rect((30, 70), (30, 70)), rect((40, 60), (40, 60))
    model = seed_model([(obj, .9)], {}, [])
    mask, quality = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[50, 50]], point_labels=[1],
                                    hand_mask=hand)
    assert not mask.any() and quality == 0.


@pytest.mark.parametrize('blob', [False, True])
def test_seed_object_split_by_gripping_fingers_is_one_region_but_a_disjoint_blob_is_not(blob):
    # Fingers across a held object split its visible pixels; the pieces are one object joined
    # through the detected hand (the gallery rule), while an unrelated region stays separate.
    obj, hand, patch = rect((20, 80), (30, 60)), rect((45, 55), (20, 70)), rect((25, 35), (35, 45))
    # Within the seed extent bounds, 4 px from the object and 10 px from the hand.
    extra = rect((20, 35), (64, 72)) if blob else np.zeros_like(obj)
    box = (28, 18, 74, 82)
    model = seed_model([(patch, .99), (obj, .88)], {box: (obj | hand | extra, .96)}, [list(box)])
    mask, _ = model.seed_mask(np.zeros((100, 120, 3), np.uint8), points=[[40, 30]], point_labels=[1],
                              hand_mask=hand)
    assert mask[30, 40] and not (mask & hand).any() and not (mask & extra).any()
    if blob:
        assert np.array_equal(mask, patch)  # the box mask with a second region is rejected
    else:
        assert np.array_equal(mask, obj & ~hand)  # both visible pieces of the held object


def test_gallery_quality_is_measured_on_unconflicted_visible_object(tmp_path):
    req = fake_job(tmp_path, 6)
    class Conflict(FakeModels):
        checked = False
        def trial(self, *args, **kwargs):
            session, obj, hand = super().trial(*args, **kwargs)
            hand[55:60, 30:70] = True
            return session, obj, hand
        def memory_quality(self, image, mask, **kwargs):
            assert mask[30, 50]
            assert not mask[57, 50]  # hand conflict
            assert not mask[54, 50]  # contact band
            self.checked = True
            return .95, .5
    model = Conflict()
    run_masks(tmp_path, req, model)
    assert model.checked


@pytest.mark.parametrize('false_hand', [True, False])
def test_new_hand_proposal_cannot_swallow_verified_target_but_real_hand_is_preserved(tmp_path, false_hand):
    req = fake_job(tmp_path, 6, textured=True)
    req['identity'].update(hand_detect_every=5, hand_detect_early_frames=0)
    class HandProposal(FakeModels):
        def detect(self, image, prompt):
            return [[120, 80, 340, 270]] if prompt == 'hand' and len(self.trials) >= 4 else []
        def image_mask(self, image, **kwargs):
            if kwargs.get('box') is not None:
                hand = np.zeros(image.shape[:2], bool)
                if false_hand:
                    hand = self.mask(image)
                    if kwargs.get('point_labels') and all(s == 0 for s in kwargs['point_labels']):
                        hand[:] = False
                else:
                    hand[200:270, 260:340] = True
                return hand, .98
            return super().image_mask(image, **kwargs)
    report = run_masks(tmp_path, req, HandProposal())
    assert report['counts'] == {'tracking': 6}
    lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000005.png')
    # The target is never swallowed by the hand. Pixels removed from a hand proposal are
    # UNCERTAIN in that frame (they may be fingers), while identity keeps tracking.
    assert lab[120, 160] == (labels.UNCERTAIN if false_hand else labels.OBJECT)
    if not false_hand:
        assert lab[250, 300] == labels.OCCLUDER


def fake_job(root, count=7, *, textured=False):
    root.mkdir(parents=True, exist_ok=True)
    for directory in ('hh/track', 'images', 'hh/depth'):
        (root / directory).mkdir(parents=True, exist_ok=True)
    frames = []
    for fid in range(count):
        image = np.zeros((80, 100, 3), np.uint8)
        image[20:60, 30:70] = [180, 70, 30]
        if textured:
            # Successful re-acquisition needs real, spatially spread SIFT support.
            image = np.zeros((320, 400, 3), np.uint8)
            image[80:240, 120:280] = np.random.default_rng(12).integers(0, 256, (160, 160, 3), dtype=np.uint8)
        image[0, 0] = fid
        Image.fromarray(image).save(root / f'hh/track/f_{fid:06d}.jpg')
        Image.fromarray(image).resize((200, 160)).save(root / f'images/f_{fid:06d}.jpg')
        frames.append({'id': fid, 't': fid * .1, 'use': {'track': True, 'pose': True}, 'gravity_dev': [0, -1, 0]})
    atomic_json(root / 'hh/frames.json', {'frames': frames})
    atomic_json(root / 'hh/spaces.json', {'native_size': [image.shape[1], image.shape[0]], 'identity': True})
    return {'identity': config_with({'no_hand_band_px': 1.}), 'seed': {'frame_id': 0, 'x': .5, 'y': .5},
            'corrections': {}, 'staging': 'hh/mask_work', 'model_revisions': MODEL_REVISIONS}


class FakeModels:
    def __init__(self, fail_frame=None):
        self.fail_frame = fail_frame
        self.commits, self.trials, self.reverse_calls, self.forward_calls = [], [], [], []
        self.prompts = []

    def mask(self, image):
        m = np.zeros(image.shape[:2], bool)
        h, w = m.shape
        m[h//4:3*h//4, 3*w//10:7*w//10] = True
        return m

    def patch(self, image, mask):
        return np.array([1., 0.]) if mask.any() else None

    def detect(self, image, prompt):
        return []

    def image_mask(self, image, **kwargs):
        self.prompts.append(kwargs)
        return self.mask(image), .95

    def seed_mask(self, image, *, points, point_labels, **kwargs):
        return self.image_mask(image, points=points, point_labels=point_labels)

    def proposals(self, image, prompt):
        return [(self.mask(image), .95, 'sam_grid')]

    def memory_quality(self, image, mask, **kwargs):
        return .95, .5

    def new_session(self, image, obj, hand, frame_id, **kwargs):
        self.commits.append(frame_id)
        return [frame_id]

    def trial(self, committed, image, frame_id, **kwargs):
        assert self.fail_frame not in committed
        self.trials.append((frame_id, tuple(committed)))
        mask = self.mask(image)
        if frame_id == self.fail_frame:
            mask[:] = False
        return [*committed, frame_id], mask, np.zeros_like(mask)

    def backward(self, images, obj, hand, *, accept=None):
        self.reverse_calls.append(len(images))
        for i in range(len(images)):
            yield i, obj, hand

    def forward(self, images, obj, hand, *, accept=None):
        self.forward_calls.append(len(images))
        for i in range(len(images)):
            yield i, obj, hand

    def resources(self):
        return {'peak_vram_bytes': 0, 'device': 'fake'}


def test_session_failure_discards_interval_and_restarts_only_after_confirmation(tmp_path):
    req = fake_job(tmp_path, textured=True)
    models = FakeModels(fail_frame=1)
    report = run_masks(tmp_path, req, models, proposal_observer=lambda fid, masks: .75)
    assert models.commits == [0, 4]
    assert [r['identity_status'] for r in report['frames']][1:5] == ['lost', 'reacquire_pending', 'reacquire_pending', 'tracking']
    assert all(1 not in committed for _, committed in models.trials)
    assert not models.reverse_calls  # no replay through the failed/pending interval
    assert report['candidate_recall']['recall'] == 1.
    assert report['candidate_recall']['visible_proposal_frames'] == 3
    for row in report['frames']:
        lab = labels.load(tmp_path / f'hh/mask_work/labels_track/f_{row["id"]:06d}.png')
        assert reconstruction_usable(row) or not (lab == labels.OBJECT).any()


def test_confirmed_reacquisition_measures_its_own_mask_for_gallery_admission(tmp_path):
    # The re-acquired view is the one the gallery lacks (dev exit/re-entry: 27-43 deg past the
    # last exemplar). Admission evidence is measured for the CONFIRMING candidate's own visible
    # mask, against the last tracking observation and trusted exemplars only; pending
    # candidates are never measured.
    req = fake_job(tmp_path, textured=True)
    req['identity'].update(memory_every=3, gallery_novelty=0.)
    class Recording(FakeModels):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.measured = []
        def memory_quality(self, image, mask, **kwargs):
            self.measured.append((kwargs['observation'].frame_id, kwargs['previous'].frame_id,
                                  tuple(o.frame_id for o in kwargs['trusted']), mask.copy()))
            kwargs['diagnostics'].update(route='box_and_point')
            return .95, .5
    models = Recording(fail_frame=1)
    report = run_masks(tmp_path, req, models)
    assert [r['identity_status'] for r in report['frames']][1:5] == ['lost', 'reacquire_pending', 'reacquire_pending', 'tracking']
    frame, previous, trusted, mask = models.measured[0]
    assert (frame, previous, trusted) == (4, 0, (0,))
    target = models.mask(np.zeros((320, 400, 3), np.uint8))
    assert mask.any() and not (mask & ~target).any()
    assert [m[0] for m in models.measured] == [4, 6]  # confirmation, then the normal cadence
    assert report['frames'][4]['scores']['memory_admission'] == {'route': 'box_and_point'}
    events = [json.loads(line) for line in
              (tmp_path / req['staging'] / 'events.jsonl').read_text(encoding='utf-8').splitlines() if line]
    adds = [e['id'] for e in events if e.get('event') == 'identity' and e.get('memory_change') == 'gallery_add'
            and e.get('source') != 'bidirectional_verifier']
    assert adds[0] == 4


def test_review_corrections_clear_rejected_tracklet_and_excluded_interval():
    previous = {'frames': [{'id': 7, 'tracklet_id': 't7'}, {'id': 8, 'tracklet_id': 't7'}]}
    correction = corrections_for({'rejected_candidates': ['t7'], 'excluded_intervals': [{'from_id': 10, 'to_id': 12}]}, previous)
    for fid in (7, 8, 10, 11, 12):
        row, lab = apply_review_corrections({'id': fid, 'identity_status': 'tracking', 'tracklet_id': 'renumbered'},
                                           np.ones((4, 4), np.uint8), correction)
        assert row['excluded'] and not reconstruction_usable(row)
        assert np.all(lab == labels.UNCERTAIN)


def test_publish_layout_schema_review_coordinates_and_resize(tmp_path):
    req = fake_job(tmp_path, 3)
    report = run_masks(tmp_path, req, FakeModels())
    validate_report(report)
    fingerprint = {'inputs': {}, 'config': req['identity'], 'model_revisions': MODEL_REVISIONS, 'code_version': 'test'}
    revision = publish_masks(tmp_path, tmp_path / req['staging'], fingerprint)
    directory = mask_directory(tmp_path)
    assert directory.name == revision
    assert (directory / 'events.jsonl').is_file()
    assert (directory / 'review/index.json').is_file()
    assert labels.load(directory / 'labels/f_000000.png').shape == (160, 200)
    assert labels.load(directory / 'labels_track/f_000000.png').shape == (80, 100)
    index = json.loads((tmp_path / 'hh/review/index.json').read_text())
    assert index[0]['kind'] == 'seed' and index[0]['rotate_cw'] == 90
    assert (tmp_path / 'hh/review' / index[0]['image']).exists()
    assert report['status'] == 'ok' and report['counts'] == {'tracking': 3}


def test_native_coordinate_mapping_never_assumes_unrecorded_rectification():
    with pytest.raises(ValueError, match='unavailable'):
        native_to_tracking([[.5, .5]], 0, {'native_size': [200, 100]}, (100, 50))
    got = native_to_tracking([[.25, .5]], 0, {'native_size': [200, 100],
                              'native_to_tracking': [[.5, 0, -.25], [0, .5, -.25], [0, 0, 1]]}, (100, 50))
    assert np.allclose(got, [[24.5, 24.5]])
    assert rotate_cw({'gravity_dev': [0, -1, 0]}) == 90


def test_nontracking_gate_and_report_validation():
    assert not reconstruction_usable({})
    assert not reconstruction_usable({'identity_status': 'uncertain', 'tracklet_id': 't0'})
    with pytest.raises(ValueError, match='OBJECT'):
        validate_report({'status': 'ok', 'identity_config': {}, 'counts': {'lost': 1},
                         'frames': [{'id': 0, 'identity_status': 'lost', 'label_counts': {'object': 1}}]})


def test_exclusion_never_reaches_committed_memory(tmp_path):
    req = fake_job(tmp_path, 6, textured=True)
    req['corrections'] = {'excluded_intervals': [{'from_id': 1, 'to_id': 2}]}
    models = FakeModels()
    report = run_masks(tmp_path, req, models)
    assert models.commits == [0, 5]
    assert all(fid not in (1, 2) for fid, _ in models.trials)
    assert all(r['excluded'] for r in report['frames'][1:3])


def test_rejections_survive_another_revision_with_unassigned_tracklets():
    correction = corrections_for({'rejected_candidates': ['t7']},
                                 {'frames': [{'id': 7, 'tracklet_id': 't7'}]})
    next_report = {'frames': [{'id': 7, 'tracklet_id': None}], 'corrections': correction}
    assert corrections_for({'rejected_candidates': ['t7']}, next_report)['rejected_frame_ids'] == [7]


def test_review_object_click_is_anchor_and_bidirectional_disagreement_is_uncertain(tmp_path):
    req = fake_job(tmp_path, 3)
    req['corrections'] = {'points': {'2': [[.5, .5, 'object'], [.1, .1, 'background']]}}
    class Disagree(FakeModels):
        def backward(self, images, obj, hand, *, accept=None):
            for i in range(len(images)):
                other = obj.copy()
                other[20:30, 30:40] = False
                yield i, other, hand
    models = Disagree()
    report = run_masks(tmp_path, req, models)
    assert models.commits == [0, 2]
    assert any(p.get('point_labels') == [1, 0] for p in models.prompts)
    lab = labels.load(tmp_path / 'hh/mask_work/labels_track/f_000001.png')
    assert np.all(lab[20:30, 30:40] == labels.UNCERTAIN)
    assert report['frames'][1]['disagreement_px'] == 100


def test_sparse_ids_are_contiguous_inside_sam_and_two_objects_added_together():
    from scanforge_server.handheld.segment_video import Models
    class Processor:
        def __init__(self):
            self.inputs = []
        def init_video_session(self, **kwargs):
            assert kwargs['video_storage_device'] == 'cpu'
            return SimpleNamespace()
        def add_inputs_to_inference_session(self, session, **kwargs):
            self.inputs.append(kwargs)
    model = Models.__new__(Models)
    model.vproc, model.device, model.dtype = Processor(), 'cpu', 'fake'
    calls = []
    model._forward = lambda session, image, idx, **kwargs: (calls.append(idx) or np.ones((2, 2), bool), np.ones((2, 2), bool))
    image, mask = np.zeros((2, 2, 3), np.uint8), np.ones((2, 2), bool)
    session = model.new_session(image, mask, mask, 120)
    session, _, _ = model.trial(session, image, 126)
    session, _, _ = model.trial(session, image, 150)
    assert calls == [0, 1, 2]
    assert model.vproc.inputs[0]['obj_ids'] == [1, 2]
    assert len(model.vproc.inputs[0]['input_masks']) == 2
    calls.clear()
    session = model.new_session(image, mask, mask, 120, reverse=True, start_index=9)
    session, _, _ = model.trial(session, image, 110, reverse=True)
    session, _, _ = model.trial(session, image, 90, reverse=True)
    assert calls == [9, 8, 7]


@pytest.mark.parametrize('separable', [True, False])
def test_hand_proposal_over_the_seed_tap_is_refined_or_dropped(tmp_path, separable):
    req = fake_job(tmp_path, 3)
    fingers = np.zeros((80, 100), bool); fingers[50:75, 55:90] = True
    class TapHand(FakeModels):
        seen = None
        def detect(self, image, prompt):
            return [[25, 15, 95, 78]] if prompt == 'hand' else []
        def image_mask(self, image, **kwargs):
            if kwargs.get('box') is not None:
                if kwargs.get('point_labels'):  # the taps as negatives
                    assert set(kwargs['point_labels']) == {0}
                    return (fingers.copy() if separable else fingers | self.mask(image)), .9
                return fingers | self.mask(image), .97  # false hand swallowing the tapped object
            return super().image_mask(image, **kwargs)
        def seed_mask(self, image, *, hand_mask, **kwargs):
            if self.seen is None:
                self.seen = hand_mask.copy()
            return super().seed_mask(image, hand_mask=hand_mask, **kwargs)
    model = TapHand()
    report = run_masks(tmp_path, req, model)
    assert not model.seen[40, 50]  # the seed tap (tracking pixels) is never hand
    lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000000.png')
    if separable:
        assert model.seen[60, 80]  # real fingers remain the occluder
        assert report['frames'][0]['identity_status'] == 'tracking'
    else:
        assert not model.seen.any()  # an unresolved conflict drops the proposal
        # 2026-10-30: a tap says which object, not which pixels under the hand are object. The
        # dropped proposal swallowed the whole tapped object, so no seed (an immutable identity
        # exemplar) may be taken from those pixels: the frame asks for review instead of
        # seeding on what may be fingers. They are UNCERTAIN, never OBJECT.
        assert report['frames'][0]['identity_status'] != 'tracking'
        assert not (lab == labels.OBJECT).any() and lab[60, 80] == labels.UNCERTAIN


def test_reacquisition_frames_detect_and_exclude_the_hand(tmp_path):
    req = fake_job(tmp_path, 6, textured=True)
    req['identity'].update(hand_detect_early_frames=0, hand_detect_every=100)
    finger = np.zeros((320, 400), bool); finger[200:240, 240:280] = True
    class Gripped(FakeModels):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.session_hands = []
        def detect(self, image, prompt):
            return [[230, 190, 290, 250]] if prompt == 'hand' else []
        def image_mask(self, image, **kwargs):
            if kwargs.get('box') is not None:
                return finger.copy(), .95
            return super().image_mask(image, **kwargs)
        def proposals(self, image, prompt):
            return [(self.mask(image) | finger, .95, 'sam_grid')]  # target plus gripping fingers
        def new_session(self, image, obj, hand, frame_id, **kwargs):
            self.session_hands.append((bool(hand.any()), bool((obj & hand).any())))
            return super().new_session(image, obj, hand, frame_id, **kwargs)
    models = Gripped(fail_frame=1)
    run_masks(tmp_path, req, models)
    assert models.commits == [0, 4]
    assert models.session_hands[-1] == (True, False)  # re-acquired: hand tracked, never in the object
    lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000004.png')
    assert lab[220, 260] != labels.OBJECT


@pytest.mark.parametrize('reliable', [True, False])
def test_hand_refinement_is_bounded_and_removed_pixels_are_uncertain(tmp_path, reliable):
    req = fake_job(tmp_path, 6, textured=True)
    req['identity'].update(hand_detect_every=5, hand_detect_early_frames=0)
    fingers = np.zeros((320, 400), bool); fingers[200:315, 200:260] = True
    class Degenerate(FakeModels):
        def detect(self, image, prompt):
            return [[120, 80, 280, 316]] if prompt == 'hand' and len(self.trials) >= 4 else []
        def image_mask(self, image, **kwargs):
            if kwargs.get('box') is not None:
                if kwargs.get('point_labels'):  # negatives only: SAM drops everything
                    return np.zeros(image.shape[:2], bool), (.9 if reliable else .3)
                return self.mask(image) | fingers, .98  # target-dominated box with real fingers
            return super().image_mask(image, **kwargs)
    report = run_masks(tmp_path, req, Degenerate())
    lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000005.png')
    assert lab[220, 230] != labels.OBJECT  # fingers in front of the target are never OBJECT
    assert lab[300, 230] == labels.OCCLUDER  # beyond the last target extent: still the hand
    if reliable:
        assert report['frames'][5]['identity_status'] == 'tracking'
        assert lab[120, 160] == labels.UNCERTAIN and lab[260, 230] == labels.UNCERTAIN


class TwoObjectVideo(FakeModels):
    """Like SAM 2 with a target and a hand object: pixels prompted as hand are not target."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.hand_prompts, self.session_hands = {}, []

    def trial(self, committed, image, frame_id, hand_mask=None, **kwargs):
        session, obj, hand = super().trial(committed, image, frame_id, **kwargs)
        if hand_mask is not None:
            self.hand_prompts[frame_id] = hand_mask.copy()
            obj = obj & ~hand_mask
        return session, obj, hand

    def new_session(self, image, obj, hand, frame_id, **kwargs):
        self.session_hands.append((frame_id, hand.copy(), obj.copy()))
        return super().new_session(image, obj, hand, frame_id, **kwargs)


def test_degenerate_hand_refinement_never_hands_the_tracked_target_to_the_hand(tmp_path):
    # GPU precheck 2026-10-29, dev_clutter_v0_r0 frame 90: a periodic hand box whose mask also
    # covered the held target (97 verified target points) was refined degenerately and kept
    # whole, so the video tracker gave the target to the hand and identity never recovered
    # (retained 12.7 %). A degenerate refinement now releases the whole target extent.
    req = fake_job(tmp_path, 8, textured=True)
    req['identity'].update(hand_detect_every=5, hand_detect_early_frames=0)
    fingers = np.zeros((320, 400), bool); fingers[200:315, 200:260] = True
    class Degenerate(TwoObjectVideo):
        def detect(self, image, prompt):
            return [[120, 80, 280, 316]] if prompt == 'hand' and len(self.trials) >= 4 else []
        def image_mask(self, image, **kwargs):
            if kwargs.get('box') is not None:
                if kwargs.get('point_labels'):  # target points as negatives: degenerate result
                    return np.zeros(image.shape[:2], bool), .3
                return self.mask(image) | fingers, .98  # hand box mask swallowing the held target
            return super().image_mask(image, **kwargs)
    models = Degenerate()
    report = run_masks(tmp_path, req, models)
    assert report['counts'] == {'tracking': 8}
    assert not models.hand_prompts[5][120:240, 120:280].any()  # the target never became hand
    assert models.hand_prompts[5][300, 230]  # beyond the last target extent: still the hand
    lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000005.png')
    # Inside the extent nothing is decided in that frame (fingers may be there), never OBJECT.
    assert lab[120, 160] == labels.UNCERTAIN and lab[220, 230] == labels.UNCERTAIN
    assert lab[300, 230] == labels.OCCLUDER
    assert labels.load(tmp_path / req['staging'] / 'labels_track/f_000006.png')[120, 160] == labels.OBJECT


@pytest.mark.parametrize('separable', [True, False])
def test_false_hand_box_over_the_held_target_does_not_block_reacquisition(tmp_path, separable):
    # GPU precheck 2026-10-29, dev_clutter_v0_r0 frames 91-224: with no committed session a
    # fresh hand box was detected on every frame and its mask covered the held target; every
    # re-acquisition candidate excludes the hand, so the visible target (86-95 % labelled
    # OCCLUDER) was never re-acquired. The seed/gallery correspondences now protect it.
    req = fake_job(tmp_path, 6, textured=True)
    req['identity'].update(hand_detect_early_frames=0, hand_detect_every=100)
    fingers = np.zeros((320, 400), bool); fingers[240:300, 200:260] = True  # below the target
    class FalseHand(TwoObjectVideo):
        def detect(self, image, prompt):
            # A non-separable box at the seed tap refuses the seed (see the seed-tap test).
            return [[190, 70, 290, 310]] if prompt == 'hand' and (separable or self.commits) else []
        def image_mask(self, image, **kwargs):
            if kwargs.get('box') is not None:
                if kwargs.get('point_labels'):  # verified target points as negatives
                    assert set(kwargs['point_labels']) == {0}
                    return (fingers.copy() if separable else self.mask(image) | fingers), .9
                return self.mask(image) | fingers, .97
            return super().image_mask(image, **kwargs)
    models = FalseHand(fail_frame=1)
    report = run_masks(tmp_path, req, models)
    events = [json.loads(line) for line in
              (tmp_path / req['staging'] / 'events.jsonl').read_text(encoding='utf-8').splitlines() if line]
    conflicts = [e for e in events if e['event'] == 'hand_target_conflict']
    assert conflicts and all(e['mode'] == 'reacquisition' and e['resolved'] is separable for e in conflicts)
    if not separable:
        # 2026-10-30: when the refinement cannot tell the hand box from the target, even the
        # verified region may hold fingers lying across it, so re-acquisition waits for a frame
        # with a separable or absent hand (here: never, so the clip asks for review). The real
        # hand stays the occluder and nothing under the box is OBJECT.
        assert models.commits == [0] and 'tracking' not in [r['identity_status'] for r in report['frames']][1:]
        assert [e['id'] for e in events if e['event'] == 'reacquisition_deferred'] == [2, 3, 4, 5]
        lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000004.png')
        assert lab[295, 230] == labels.OCCLUDER and not (lab == labels.OBJECT).any()
        return
    assert models.commits == [0, 4]
    assert [r['identity_status'] for r in report['frames']][1:] == [
        'lost', 'reacquire_pending', 'reacquire_pending', 'tracking', 'tracking']
    frame, hand, obj = models.session_hands[-1]
    # The session object is the target pixels the verified correspondences resolve: never a
    # finger, nor any released pixel outside their hull (2026-10-30: such pixels used to be
    # trusted, which let fingers into the session; see test_hh_hand_conflict.py).
    target = models.mask(np.zeros((320, 400, 3), np.uint8))
    assert frame == 4 and obj[150:190, 170:230].all() and obj.sum() > .4 * target.sum()
    assert not (obj & ~target).any() and not (obj & hand).any()
    lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000004.png')
    # The release is bounded by the verified target support: the real hand beyond it stays
    # tracked.
    assert hand[295, 230] and lab[295, 230] == labels.OCCLUDER


def test_pre_seed_span_is_corroborated_forward_from_its_left_anchor(tmp_path):
    req = fake_job(tmp_path, 5)
    req['seed']['frame_id'] = 3
    req['corrections'] = {'points': {'1': [[.5, .5, 'object']]}}
    class Forward(FakeModels):
        def forward(self, images, obj, hand, *, accept=None):
            self.forward_calls.append(len(images))
            for i in range(len(images)):
                other = obj.copy()
                if i:
                    other[20:30, 30:40] = False
                yield i, other, hand
    models = Forward()
    report = run_masks(tmp_path, req, models)
    assert models.forward_calls == [3] and not models.reverse_calls
    lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000002.png')
    assert np.all(lab[20:30, 30:40] == labels.UNCERTAIN)
    assert report['frames'][2]['disagreement_px'] == 100


def test_unchecked_frames_report_null_disagreement(tmp_path):
    report = run_masks(tmp_path, fake_job(tmp_path, 3), FakeModels())
    assert all(r['disagreement_px'] is None and r['bidirectional_checked'] is False for r in report['frames'])


def test_bidirectional_check_records_where_corroboration_stopped(tmp_path):
    req = fake_job(tmp_path, 4)
    req['corrections'] = {'points': {'3': [[.5, .5, 'object']]}}
    class Stops(FakeModels):
        def backward(self, images, obj, hand, *, accept=None):
            last = len(images) - 1
            yield last, obj, hand
            for i in range(last - 1, -1, -1):
                other = obj if i != 1 else np.zeros_like(obj)
                ok = accept(i, other, hand)
                yield i, other, hand
                if not ok:
                    break
    report = run_masks(tmp_path, req, Stops())
    rows = {r['id']: r for r in report['frames']}
    assert rows[2]['bidirectional_checked'] and rows[2]['disagreement_px'] == 0
    assert rows[1]['bidirectional_checked'] and rows[1]['disagreement_px'] > 0  # rejected: union is uncertain
    assert rows[0]['disagreement_px'] is None and rows[0]['bidirectional_checked'] is False
    events = [json.loads(line) for line in (tmp_path / req['staging'] / 'events.jsonl').read_text().splitlines()]
    check = next(e for e in events if e['event'] == 'bidirectional_check')
    assert check['complete'] is False and check['stopped_id'] == 1 and check['checked_frames'] == 3
    verifier = [e for e in events if e.get('source') == 'bidirectional_verifier']
    assert verifier and all(e.get('memory_change') != 'immutable_seed' for e in verifier)


def test_provisional_warning_needs_a_verified_freeze_certificate_not_a_label(tmp_path):
    from scanforge_server.handheld.experiments import gates
    labelled = fake_job(tmp_path / 'a', 3)
    labelled['identity'] = config_with({'no_hand_band_px': 1., 'calibration': 'frozen'})
    report = run_masks(tmp_path / 'a', labelled, FakeModels())
    assert any('provisional' in w for w in report['warnings'])
    assert report['identity_calibration'] == 'provisional'
    certified = fake_job(tmp_path / 'b', 3)
    payload = {'version': 1, 'config': {'no_hand_band_px': 1.}, 'dev': ['d'], 'eval': ['e'], 'real_test_set': None}
    certified['identity_certificate'] = {'payload': payload, 'freeze': {'config_sha256': gates.digest(payload)}}
    report = run_masks(tmp_path / 'b', certified, FakeModels())
    assert not any('provisional' in w for w in report['warnings'])
    assert report['identity_calibration'] == 'frozen'


def test_stage_config_forwards_only_a_supplied_identity_certificate():
    from scanforge_server.handheld.masks import stage_config
    certificate = {'payload': {'version': 1}, 'freeze': {'config_sha256': 'x'}}
    assert stage_config(SimpleNamespace(job={'hh_identity_certificate': certificate}))['identity_certificate'] == certificate
    assert 'identity_certificate' not in stage_config(SimpleNamespace(job={}))


def synthetic_job(scene, root):
    """Adapter-independent fixture from rendered raw data (no GT enters predictions)."""
    raw = scene / 'raw'
    meta = json.loads((raw / 'meta.json').read_text())
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(scene / 'recording', root / 'bundle', dirs_exist_ok=True)
    for directory in ('hh/track', 'images', 'hh/depth'):
        (root / directory).mkdir(parents=True, exist_ok=True)
    for frame in meta['frames']:
        fid = frame['id']
        with Image.open(raw / f'rgb/f_{fid:06d}.png') as im:
            im.convert('RGB').save(root / f'hh/track/f_{fid:06d}.jpg', quality=95)
            im.convert('RGB').save(root / f'images/f_{fid:06d}.jpg', quality=95)
        depth = np.load(raw / f'depth/f_{fid:06d}.npy')
        np.savez(root / f'hh/depth/f_{fid:06d}.npz', depth=depth, valid=depth > 0, t_unc_ms=0.)
        frame['use'] = {'track': True, 'pose': True}
    atomic_json(root / 'hh/frames.json', {'frames': meta['frames']})
    atomic_json(root / 'hh/spaces.json', {'native_size': meta['rgb_size'], 'identity': True})
    atomic_json(root / 'hh/camera.json', {'width': meta['rgb_size'][0], 'height': meta['rgb_size'][1], 'K': meta['K']})
    return {'identity': config_with(), 'seed': meta['seed'], 'corrections': {}, 'staging': 'hh/mask_work',
            'prompt': meta.get('prompt') or '', 'model_revisions': MODEL_REVISIONS}, meta


def test_stage_publishes_revision_and_invalidates_after_review_edit(tmp_path):
    from scanforge_server.handheld.synthetic import make_scene, SceneSpec
    from scanforge_server.runtime import Context
    import threading
    scene = tmp_path / 'scene'
    make_scene(scene, SceneSpec(fps=5, settle_s=.2, upright_s=.2, scan_s=.2,
                               rgb_size=(100, 80), depth_size=(20, 16), noise='none'))
    root = tmp_path / 'job'
    synthetic_job(scene, root)
    # Use the deterministic model image fixture, but keep an actual Bundle seed source.
    fake_job(root, 3)
    ctx = Context(root, {'hh_identity_config': {'no_hand_band_px': 1.}}, threading.Event(), lambda *x: None, lambda *x: None)
    def subprocess(stage, module, *args):
        assert (stage, module, args[0]) == ('masks', 'scanforge_server.handheld.segment_video', 'masks')
        request = json.loads((root / 'hh/mask_request.json').read_text())
        run_masks(root, request, FakeModels())
    ctx.python_stage = subprocess
    provenance = StageProvenance(ctx, 'masks', st_masks)
    st_masks(ctx)
    provenance.publish()
    first = mask_directory(root)
    assert first and StageProvenance(ctx, 'masks', st_masks).valid()
    atomic_json(root / 'hh/review_clicks.json', {'version': 2, 'space': 'native_norm',
                 'image_revision': first.name, 'excluded_intervals': [{'from_id': 1, 'to_id': 2}]})
    provenance = StageProvenance(ctx, 'masks', st_masks)
    assert not provenance.valid()
    st_masks(ctx)
    provenance.publish()
    second = mask_directory(root)
    assert second != first and first.is_dir()
    assert json.loads((second / 'report.json').read_text())['frames'][1]['excluded']
    assert ctx.warnings


def test_shared_adapter_native_mapping_and_native_review_canvas():
    spaces = {'native': [200, 100], 'working': [100, 50], 'tracking': [50, 25],
              'mirrored': True, 'lens': {'values': None}, 'chain': [],
              'frames': {'4': {'warp': [.5, 0, -.25, 0, .5, -.25, 0, 0, 1]}}}
    # Native_norm is UNMIRRORED in the bundle. It must not get flipped twice.
    points = native_to_tracking([[.25, .5]], 4, spaces, (50, 25))
    assert np.allclose(points, [[12., 12.]])


@slow
@pytest.mark.parametrize('scenario', ['clutter', 'regrip', 'exit_reentry'])
def test_real_sam_dino_synthetic_metrics(tmp_path, scenario):
    from scanforge_server.handheld.synthetic import make_scene, SceneSpec
    from scanforge_server.handheld.segment_video import Models
    # Dense 0.2 s tracking cadence, tiny rendering; SAM still runs its native encoder.
    scene = tmp_path / 'scene'
    make_scene(scene, SceneSpec(scenario=scenario, fps=5, settle_s=.2, upright_s=.2,
                               scan_s=2.4, rgb_size=(320, 240), depth_size=(80, 60), noise='none'))
    root = tmp_path / 'job'
    request, meta = synthetic_job(scene, root)
    models = Models(Path('C:/Users/samue/ScanForgeServer/data/hf-cache'), request['identity'])
    def recall(fid, candidates):
        truth = labels.load_instances(scene / f'gt/labels/f_{fid:06d}.png') == labels.GT_TARGET
        if not truth.any():
            return None
        return max((float((m & truth).sum() / max(1, (m | truth).sum())) for m in candidates), default=0.)
    try:
        report = run_masks(root, request, models, proposal_observer=recall)
        # Exercise the installed native reverse API independently of production's
        # reversed-list fallback, including both target and occluder ids.
        import torch
        images = [Image.open(root / f'hh/track/f_{f["id"]:06d}.jpg').convert('RGB') for f in meta['frames'][:2]]
        session = models.vproc.init_video_session(images, inference_device=models.device,
                      inference_state_device='cpu', processing_device='cpu', video_storage_device='cpu', dtype=models.dtype)
        models.vproc.add_inputs_to_inference_session(session, frame_idx=1, obj_ids=[1, 2],
                      input_points=[[[[160., 120.]], [[160., 175.]]]], input_labels=[[[1], [1]]])
        with torch.inference_mode():
            models.video(session, frame_idx=1)
            reverse_ids = [out.frame_idx for out in models.video.propagate_in_video_iterator(session, start_frame_idx=1, reverse=True)]
        assert reverse_ids == [1, 0]
        del session
        anchor = labels.load(root / 'hh/mask_work/labels_track/f_000001.png') == labels.OBJECT
        reverse_stream = list(models.backward([np.array(im) for im in images], anchor, np.zeros_like(anchor)))
        assert [i for i, _, _ in reverse_stream] == [1, 0]
    finally:
        models.close()
    metrics = labels.clip_leakage(labels.leakage(labels.load(root / f'hh/mask_work/labels_track/f_{f["id"]:06d}.png'),
               labels.load_instances(scene / f'gt/labels/f_{f["id"]:06d}.png'), frame_id=f['id']) for f in meta['frames'])
    # Delay starts at the first visible target following a truly absent frame.
    absent, reentry = False, None
    for f in meta['frames']:
        visible = (labels.load_instances(scene / f'gt/labels/f_{f["id"]:06d}.png') == labels.GT_TARGET).any()
        if not visible:
            absent = True
        elif absent:
            reentry = f
            break
    confirmed = next((f for f, r in zip(meta['frames'], report['frames']) if reentry and f['id'] >= reentry['id'] and reconstruction_usable(r)), None)
    numbers = {'scenario': scenario, **metrics, 'resources': report['resources'],
               'reacquisition_delay_s': confirmed['t'] - reentry['t'] if confirmed else None,
               'candidate_recall': report['candidate_recall'], 'status': report['status'],
               'counts': report['counts'], 'native_reverse_frames': reverse_ids}
    atomic_json(root / 'measured_metrics.json', numbers)
    print('HANDHELD_METRICS ' + json.dumps(numbers))
    # Gate numbers are measurements, not success assertions: abstaining is failure of
    # retention, and remains visible even when switches/leakage happen to be zero.
    assert metrics['frames'] == len(meta['frames'])
    assert report['resources']['seconds_per_frame'] > 0
