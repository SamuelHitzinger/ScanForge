"""Simulated user review (reported only): the frame the review proposes and the one GT click."""
import json

import numpy as np
import pytest

from benchmarks import simulated_review as sim
from scanforge_server.handheld import masks


def test_click_is_the_target_interior_point_farthest_from_its_boundary():
    target = np.zeros((40, 60), bool)
    target[10:31, 20:41] = True  # 21 x 21 square, centre pixel (30, 20)
    nx, ny, x, y = sim.object_click(target)
    assert (x, y) == (30, 20)
    assert (nx, ny) == pytest.approx(((30 + .5) / 60, (20 + .5) / 40))
    # An L shape: the click lies in the thick arm, never on the thin one or a boundary.
    shape = np.zeros((50, 50), bool)
    shape[5:45, 5:9] = True
    shape[30:45, 5:45] = True
    _, _, x, y = sim.object_click(shape)
    assert shape[y, x] and 30 <= y < 45 and x >= 9
    assert min(y - 30, 44 - y) >= 6
    # The image border is a boundary too: a target cut by the frame edge is tapped inside.
    edge = np.zeros((20, 20), bool)
    edge[:, :8] = True
    _, _, x, y = sim.object_click(edge)
    assert x in (3, 4) and 0 < y < 19
    assert sim.object_click(np.zeros((5, 5), bool)) is None
    with pytest.raises(ValueError):
        sim.object_click(np.zeros(5, bool))


def test_proposed_frame_starts_the_longest_flagged_run_in_processing_order():
    order = list(range(20))
    # Seed at 5. Runs: [1, 2] before the seed, [8, 9, 10] and [14, 15, 16] after it.
    assert sim.proposed_frame(order, {1, 2, 8, 9, 10, 14, 15, 16}, 5) == 8  # tie: earliest run
    assert sim.proposed_frame(order, {1, 2, 3, 8, 9}, 5) == 3  # reverse session reaches 3 first
    assert sim.proposed_frame(order, {12}, 5) == 12
    assert sim.proposed_frame(order, set(), 5) is None
    assert sim.proposed_frame(order, {99}, 5) is None  # not a tracking frame
    # Runs follow the tracking order, not raw id arithmetic.
    assert sim.proposed_frame([0, 2, 4, 6, 8], {2, 4, 8}, 0) == 2


def job(tmp_path, *, index, geomcheck=None, revision='0123456789abcdef'):
    root = tmp_path / 'job'
    (root / 'hh/masks' / revision / 'review').mkdir(parents=True)
    frames = [{'id': i, 't': 1000 + i / 15, 'use': {'track': True, 'pose': True}} for i in range(12)]
    (root / 'hh/frames.json').write_text(json.dumps({'frames': frames}))
    (root / 'hh/masks' / revision / 'review/index.json').write_text(json.dumps(index))
    if geomcheck is not None:
        (root / 'hh/geomcheck').mkdir(parents=True)
        (root / 'hh/geomcheck/report.json').write_text(json.dumps({'status': 'needs_review', 'frames': geomcheck}))
    return root, revision


def scene(tmp_path, visible):
    root = tmp_path / 'scene'
    (root / 'gt/labels').mkdir(parents=True)
    (root / 'gt/meta.json').write_text(json.dumps({'mirrored': False, 'generator': 'test', 'split': 'dev'}))
    for i in range(12):
        lab = np.zeros((24, 32), np.uint8)
        lab[:, 28:] = 3  # a distractor
        if i in visible:
            lab[4:15, 6:17] = 1
            lab[4:15, 6:9] = 2  # a hand over the left part of the target
        _png(root / 'gt/labels' / f'f_{i:06d}.png', lab)  # instance ids 0..5, not label maps
    return root


def _png(path, array):
    import cv2
    assert cv2.imwrite(str(path), array)


def test_plan_taps_one_per_request_at_the_proposed_frame_with_one_gt_click(tmp_path):
    index = [{'id': 0, 'kind': 'spread'}, {'id': 2, 'kind': 'seed'}, {'id': 4, 'kind': 'uncertain'},
             {'id': 5, 'kind': 'uncertain'}, {'id': 6, 'kind': 'uncertain'}, {'id': 9, 'kind': 'uncertain'}]
    root, revision = job(tmp_path, index=index, geomcheck=[{'id': 9, 'large_change': True}, {'id': 10, 'large_change': False}])
    gt = scene(tmp_path, visible={4, 9})
    read = []

    def target(scene_dir, frame_id):
        read.append(frame_id)
        return sim.load_target(scene_dir, frame_id)
    taps = sim.plan_taps(root, gt, ['review', 'review2'], revision, target=target)
    assert [t['gate'] for t in taps] == ['review', 'review2']
    assert [t['frame_id'] for t in taps] == [4, 9] and read == [4, 9]  # GT: only the proposed frames
    first = taps[0]
    assert first['status'] == 'tap' and first['label'] == 'object'
    x, y = first['pixel']
    assert 9 <= x <= 16 and 4 <= y <= 14  # on the visible target, off the hand
    assert (first['nx'], first['ny']) == pytest.approx(((x + .5) / 32, (y + .5) / 24))
    doc = sim.clicks_document(taps, revision)
    assert doc['points'] == {'4': [[first['nx'], first['ny'], 'object']], '9': [[taps[1]['nx'], taps[1]['ny'], 'object']]}
    assert doc['space'] == 'native_norm' and doc['simulated_user_review'] is True and doc['label'] == sim.LABEL
    # The masks stage consumes it exactly like an API correction.
    assert masks.corrections_for(doc)['points'] == doc['points']


def test_no_tap_when_the_target_is_not_visible_or_nothing_is_flagged(tmp_path):
    index = [{'id': 2, 'kind': 'seed'}, {'id': 7, 'kind': 'uncertain'}, {'id': 8, 'kind': 'uncertain'}]
    root, revision = job(tmp_path, index=index, geomcheck=[])
    gt = scene(tmp_path, visible=set())
    taps = sim.plan_taps(root, gt, ['review', 'review2'], revision)
    assert taps[0]['frame_id'] == 7 and taps[0]['status'].startswith('no tap: the target is not visible')
    assert taps[1]['status'] == 'no tap: the review flagged no frame'
    assert sim.clicks_document(taps, revision) is None
    assert sim.plan_taps(root, gt, [], revision) == []


def test_requests_at_the_same_frame_give_one_tap(tmp_path):
    index = [{'id': 0, 'kind': 'seed'}, {'id': 3, 'kind': 'uncertain'}]
    root, revision = job(tmp_path, index=index, geomcheck=[{'id': 3, 'large_change': True}])
    taps = sim.plan_taps(root, scene(tmp_path, visible={3}), ['review2', 'review'], revision)
    assert [t['status'] for t in taps] == ['tap', 'merged: same frame as an earlier tap']
    assert list(sim.clicks_document(taps, revision)['points']) == ['3']


def test_mirrored_or_real_ground_truth_is_refused(tmp_path):
    gt = scene(tmp_path, visible={1})
    (gt / 'gt/meta.json').write_text(json.dumps({'mirrored': True, 'generator': 'x'}))
    with pytest.raises(ValueError, match='unmirrored'):
        sim.load_target(gt, 1)
