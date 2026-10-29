"""Calibration / evaluation frame ids of a synthetic scene (protocol v3), standard library only.

Blender's benchmarks/make_handheld_scene.py loads this file by path (no server packages
inside Blender), and the benchmark recomputes the split of an already rendered scene with
for_scene(), so both use one rule. Decided before any protocol-v3 route (plan §13, E1
surface-metric fragility: five calibration frames clustered in the early scan arc turned
small pose differences into a large surface offset):

- scene WITHOUT transitions: COUNT calibration frames spread uniformly over the WHOLE scan
  phase, its first and last scan frames included;
- scene WITH transitions: strictly pre-event, uniformly over the scan frames before the
  first event (the pre-scan frames when no scan frame precedes it), never realigned per
  grip segment (plan §6);
- evaluation frames: every scan frame that is not a calibration frame (disjoint).

Inputs are the frame table (ids and timestamps), the phases and the events only; never a
result, a pose or a mask.
"""
from __future__ import annotations

import json
from pathlib import Path

RULE = 'v3: whole scan without transitions, strictly pre-event with transitions; 5 uniformly spaced frames'
COUNT = 5


def spread(ids, count=COUNT):
    """`count` ids uniformly spaced over `ids` (both ends included), in order, deduplicated."""
    ids = sorted(int(i) for i in ids)
    n = min(int(count), len(ids))
    if n <= 0:
        return []
    if n == 1:
        return [ids[0]]
    return sorted({ids[round(k * (len(ids) - 1) / (n - 1))] for k in range(n)})


def event_start(event):
    frames = event.get('frames', event.get('frame_range'))
    return int(frames[0])


def split(scan_ids, events=(), *, pre_scan_ids=(), count=COUNT):
    """{'calibration_frames', 'eval_frames', 'basis', 'window'} for one scene."""
    scan = sorted(int(i) for i in scan_ids)
    if not scan:
        raise ValueError('A scene needs scan-phase frames')
    starts = [event_start(e) for e in events]
    if starts:
        window = [i for i in scan if i < min(starts)] or sorted(int(i) for i in pre_scan_ids)
        basis = 'strictly pre-event'
    else:
        window, basis = scan, 'whole scan'
    calibration = spread(window, count)
    if not calibration:
        raise ValueError('No calibration frames available')
    if starts and max(calibration) >= min(starts):
        raise ValueError('Transition calibration frames must precede the first event')
    chosen = set(calibration)
    return {'calibration_frames': calibration, 'eval_frames': [i for i in scan if i not in chosen],
            'basis': basis, 'window': [window[0], window[-1]], 'rule': RULE}


def scan_ids(frames, phases):
    """Ids of the frame table rows whose timestamp lies in the scan phase [t0, t1]."""
    scan = [p for p in phases if p.get('name') == 'scan']
    if len(scan) != 1:
        raise ValueError('Exactly one scan phase required')
    t0, t1 = float(scan[0]['t0']), float(scan[0]['t1'])
    return sorted(int(f['id']) for f in frames if t0 <= float(f['t']) <= t1)


def frame_table(recording):
    """[{id, t}] from a recording's frames.jsonl (RGB timestamps)."""
    rows = []
    for line in (Path(recording) / 'frames.jsonl').read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            rows.append({'id': int(row['id']), 't': float(row['t_rgb'])})
    return rows


def for_scene(scene_dir):
    """Recompute the split of a packed scene (SCENE/gt/meta.json + SCENE/recording)."""
    scene_dir = Path(scene_dir)
    meta = json.loads((scene_dir / 'gt/meta.json').read_text(encoding='utf-8'))
    table = frame_table(scene_dir / 'gt' / meta.get('recording', '../recording'))
    scan = scan_ids(table, meta['phases'])
    first = scan[0]
    result = split(scan, meta.get('events', []), pre_scan_ids=[f['id'] for f in table if f['id'] < first])
    result['scan'] = [first, scan[-1]]
    result['frames'] = len(table)
    return result


def apply(meta, result):
    """A copy of gt meta with the recomputed split (events keep their shared calibration)."""
    out = json.loads(json.dumps(meta))
    out['calibration_frames'] = list(result['calibration_frames'])
    out['eval_frames'] = list(result['eval_frames'])
    for event in out.get('events', []):
        event['calibration_frames'] = list(result['calibration_frames'])
    return out


def matches(meta, result):
    return (meta.get('calibration_frames') == result['calibration_frames']
            and meta.get('eval_frames') == result['eval_frames']
            and all(e.get('calibration_frames') == result['calibration_frames'] for e in meta.get('events', [])))
