"""Protocol-v3 calibration/evaluation split: whole scan without transitions, pre-event with them."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scanforge_server.handheld import evaluation_frames as ef
from scanforge_server.handheld import synthetic as syn

GENERATOR = Path(__file__).resolve().parents[1] / 'benchmarks' / 'make_handheld_scene.py'


def generator():
    spec = importlib.util.spec_from_file_location('hh_generator_split', GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # numpy + literals only; bpy is imported inside render()
    return module


def old_pre_event(start, frames, events):
    """The protocol-v2 generator rule, kept here to prove transition scenes are unchanged."""
    boundary = min(e['frames'][0] for e in events)
    available = list(range(start, boundary)) or list(range(start))
    return sorted(set(available[round(i)] for i in np.linspace(0, len(available)-1, min(5, len(available)))))


def test_spread_is_uniform_with_both_ends():
    assert ef.spread(range(67, 226)) == [67, 107, 146, 185, 225]
    assert ef.spread([3, 4, 5]) == [3, 4, 5]
    assert ef.spread([9]) == [9] and ef.spread([]) == []
    assert ef.spread(range(10), 2) == [0, 9]


def test_scene_without_transitions_calibrates_over_the_whole_scan():
    scan = range(67, 226)
    r = ef.split(scan, [], pre_scan_ids=range(67))
    assert r['basis'] == 'whole scan' and len(r['calibration_frames']) == 5
    assert r['calibration_frames'][0] == 67 and r['calibration_frames'][-1] == 225
    gaps = np.diff(r['calibration_frames'])
    assert gaps.max() - gaps.min() <= 1  # uniform, not clustered in the early arc
    assert set(r['calibration_frames']).isdisjoint(r['eval_frames'])
    assert sorted(r['calibration_frames'] + r['eval_frames']) == list(scan)


def test_transition_scenes_keep_strictly_pre_event_calibration():
    events = [{'name': 'regrip', 'frames': [131, 161]}]
    r = ef.split(range(67, 226), events, pre_scan_ids=range(67))
    assert r['basis'] == 'strictly pre-event' and max(r['calibration_frames']) < 131
    assert r['calibration_frames'] == old_pre_event(67, 226, events) == [67, 83, 99, 114, 130]
    assert set(r['calibration_frames']).isdisjoint(r['eval_frames'])
    # An event at the first scan frame falls back to the pre-scan frames, as before.
    r = ef.split(range(10, 40), [{'frames': [10, 20]}], pre_scan_ids=range(10))
    assert r['calibration_frames'] == old_pre_event(10, 40, [{'frames': [10, 20]}]) == [0, 2, 4, 7, 9]
    assert r['eval_frames'] == list(range(10, 40))
    with pytest.raises(ValueError, match='scan'):
        ef.split([], [])


@pytest.mark.parametrize('frames', [12, 60, 226, 450])
def test_generator_schedule_uses_the_shared_rule(frames):
    gen = generator()
    for scenario in syn.SCENARIOS:
        schedule = gen.schedule(scenario, frames)
        start = schedule['scan_start']
        expected = ef.split(range(start, frames), schedule['events'], pre_scan_ids=range(start))
        assert schedule['calibration_frames'] == expected['calibration_frames']
        assert schedule['eval_frames'] == expected['eval_frames']
        assert set(schedule['calibration_frames']).isdisjoint(schedule['eval_frames'])
        if schedule['events']:
            # Unchanged from protocol v2 for every transition scene.
            assert schedule['calibration_frames'] == old_pre_event(start, frames, schedule['events'])
            for event in schedule['events']:
                assert event['calibration_frames'] == schedule['calibration_frames']
                assert max(event['calibration_frames']) < event['frames'][0]
        else:
            assert schedule['calibration_frames'][0] == start
            assert schedule['calibration_frames'][-1] == frames - 1


def scene(tmp_path, *, events, fps=15., n=40, scan_first=12, calibration=None):
    """A packed-scene skeleton: recording/frames.jsonl + gt/meta.json; nothing else."""
    root = tmp_path / 'scene'
    (root / 'recording').mkdir(parents=True)
    (root / 'gt').mkdir()
    lines = [json.dumps({'id': i, 't_rgb': round(1000 + i / fps, 6), 'chunk': 0}) for i in range(n)]
    (root / 'recording/frames.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    phases = [{'name': 'settle', 't0': 1000 - .5 / fps, 't1': 1000 + (scan_first - 4.5) / fps},
              {'name': 'upright', 't0': 1000 + (scan_first - 4.5) / fps, 't1': 1000 + (scan_first - .5) / fps},
              {'name': 'scan', 't0': 1000 + (scan_first - .5) / fps, 't1': 1000 + (n - .5) / fps}]
    calibration = calibration or list(range(scan_first, scan_first + 5))
    meta = {'scenario': 'x', 'split': 'dev', 'phases': [{k: round(v, 6) if isinstance(v, float) else v
                                                        for k, v in p.items()} for p in phases],
            'events': [{**e, 'calibration_frames': calibration} for e in events], 'frames': n,
            'recording': '../recording', 'calibration_frames': calibration,
            'eval_frames': [i for i in range(scan_first, n) if i not in calibration]}
    (root / 'gt/meta.json').write_text(json.dumps(meta), encoding='utf-8')
    return root, meta


def test_existing_scene_split_is_recomputed_from_frame_table_and_events_only(tmp_path):
    root, meta = scene(tmp_path, events=[])
    r = ef.for_scene(root)
    assert r['scan'] == [12, 39] and r['frames'] == 40
    assert r['calibration_frames'] == [12, 19, 26, 32, 39]
    assert not ef.matches(meta, r)
    new = ef.apply(meta, r)
    assert ef.matches(new, r) and new['calibration_frames'] == r['calibration_frames']
    assert {k: v for k, v in new.items() if k not in ('calibration_frames', 'eval_frames')} == \
        {k: v for k, v in meta.items() if k not in ('calibration_frames', 'eval_frames')}
    assert meta['calibration_frames'] == [12, 13, 14, 15, 16]  # input untouched
    assert ef.for_scene(root) == r  # deterministic


def test_existing_transition_scene_split_is_unchanged(tmp_path):
    events = [{'name': 'regrip', 'frames': [25, 30]}]
    start = 12
    old = old_pre_event(start, 40, events)
    root, meta = scene(tmp_path, events=events, calibration=old)
    r = ef.for_scene(root)
    assert r['calibration_frames'] == old and ef.matches(meta, r)
    assert ef.apply(meta, r)['events'][0]['calibration_frames'] == old


def test_cpu_generator_split_follows_the_same_rule(tmp_path):
    for scenario in ('turntable_hand', 'regrip'):
        spec = syn.SceneSpec(scenario=scenario, fps=10, settle_s=.2, upright_s=.2, scan_s=2.1,
                             rgb_size=(48, 36), depth_size=(12, 9), noise='none')
        raw = syn.render_raw(tmp_path / scenario / 'raw', spec)
        meta = json.loads((raw / 'meta.json').read_text())
        frames = [{'id': f['id'], 't': f['t']} for f in meta['frames']]
        scan = ef.scan_ids(frames, meta['phases'])
        expected = ef.split(scan, meta['events'], pre_scan_ids=[i for i in range(len(frames)) if i < scan[0]])
        assert meta['calibration_frames'] == expected['calibration_frames']
        assert meta['eval_frames'] == expected['eval_frames']
        assert math.isclose(len(meta['calibration_frames']), 5)
