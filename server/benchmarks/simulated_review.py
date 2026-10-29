"""Simulated user review for the synthetic benchmark: reported, NEVER gating (protocol v3).

A development route whose automatic run requested review (`review` after masks, `review2`
after the geometry check) gets exactly ONE simulated user tap per request:

- frame: the one the job's own review proposes. The review lists the frames it needs a
  decision on (`review`: index entries of kind "uncertain", i.e. unassigned frames;
  `review2`: geometry-check frames with large corrections). The proposal is where the
  longest run of consecutive flagged tracking frames starts in processing order: its first
  frame after the seed (forward session), its last frame before the seed (the reverse
  session reaches it first). Ties: the earliest run. No ground truth is used for this.
- pixel: one positive "object" click at the ground-truth target's interior point farthest
  from its visible boundary (image borders count as boundary) in that frame. This is the
  only use of ground truth. No target pixel there means the simulated user cannot tap.

The taps go to hh/review_clicks.json exactly as POST /api/jobs/{id}/review action "points"
writes them, before the masks stage of a fresh job; masks -> poses -> identity then re-run
and are measured like pass 1 / pass 2. Rows are labelled "simulated user review" and are
excluded from the automatic gates and from identity calibration.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

LABEL = 'simulated user review'
CONFIGURATIONS = ('pass1+review', 'pass2+review')
GATES = ('review', 'review2')
SCOPE = ('reported only: excluded from the automatic gates, the verdicts and identity calibration; '
         'one simulated positive tap per review request')


def _read(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


def flagged_runs(order, flagged):
    """Maximal runs of consecutive flagged ids along the tracking order."""
    runs, current = [], []
    for fid in order:
        if fid in flagged:
            current.append(fid)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def proposed_frame(order, flagged, seed_id):
    """The frame where the longest flagged run starts in processing order, or None."""
    order = [int(i) for i in order]
    flagged = {int(i) for i in flagged} & set(order)
    runs = flagged_runs(order, flagged)
    if not runs:
        return None
    position = {fid: i for i, fid in enumerate(order)}
    seed = position.get(int(seed_id), 0) if seed_id is not None else 0
    run = max(runs, key=lambda r: (len(r), -position[r[0]]))
    # Frames before the seed are tracked backwards from it, so that run starts at its end.
    return run[-1] if position[run[-1]] < seed else run[0]


def object_click(target):
    """(nx, ny, x, y) of the target pixel farthest from its boundary, or None if absent.

    native_norm corner convention: pixel (x, y) covers [x, x+1] x [y, y+1] of the
    normalised image, so its centre is ((x + .5) / W, (y + .5) / H).
    """
    target = np.asarray(target, bool)
    if target.ndim != 2:
        raise ValueError('A 2-D target mask is required')
    if not target.any():
        return None
    h, w = target.shape
    padded = np.pad(target, 1).astype(np.uint8)  # outside the image is boundary too
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(distance)), distance.shape)  # first maximum, row-major
    return (float((x + .5) / w), float((y + .5) / h), int(x), int(y))


def review_flags(job_dir, gate, mask_revision):
    """(tracking order, flagged ids, seed id, source) of one review request of a job."""
    job_dir = Path(job_dir)
    table = _read(job_dir / 'hh/frames.json') or {}
    frames = [f for f in table.get('frames', []) if f.get('use', {}).get('track')]
    order = [f['id'] for f in sorted(frames, key=lambda f: (f['t'], f['id']))]
    directory = job_dir / 'hh/masks' / mask_revision if mask_revision else None
    index = _read(directory / 'review/index.json') if directory else None
    if index is None:
        raise ValueError(f'Review index of mask revision {mask_revision} is unavailable')
    seed = next((e['id'] for e in index if e.get('kind') == 'seed'), None)
    if gate == 'review':
        flagged = [e['id'] for e in index if e.get('kind') == 'uncertain']
        source = f'hh/masks/{mask_revision}/review/index.json kind "uncertain"'
    elif gate == 'review2':
        report = _read(job_dir / 'hh/geomcheck/report.json') or {}
        flagged = [f['id'] for f in report.get('frames', []) if f.get('large_change')]
        source = 'hh/geomcheck/report.json frames with large_change'
    else:
        raise ValueError(f'Unknown review gate {gate!r}')
    return order, flagged, seed, source


def load_target(scene_dir, frame_id):
    """GT target pixels (instance 1) of ONE frame, in the native landscape image."""
    from scanforge_server.handheld import labels
    scene_dir = Path(scene_dir)
    meta = _read(scene_dir / 'gt/meta.json') or {}
    if meta.get('mirrored') or not meta.get('generator'):
        raise ValueError('Simulated taps require unmirrored synthetic ground truth in native coordinates')
    return labels.load_instances(scene_dir / 'gt/labels' / f'f_{int(frame_id):06d}.png') == 1


def plan_taps(job_dir, scene_dir, requests, mask_revision, *, target=load_target):
    """One simulated tap per review request of the automatic route (deduplicated per frame)."""
    taps, seen = [], set()
    for gate in [g for g in GATES if g in set(requests)]:
        order, flagged, seed, source = review_flags(job_dir, gate, mask_revision)
        entry = {'gate': gate, 'flag_source': source, 'flagged_frames': len(set(flagged)),
                 'seed_frame': seed, 'proposal_rule': 'start of the longest flagged run in processing order'}
        frame = proposed_frame(order, flagged, seed)
        if frame is None:
            taps.append({**entry, 'status': 'no tap: the review flagged no frame'})
            continue
        entry['frame_id'] = int(frame)
        click = object_click(target(scene_dir, frame))
        if click is None:
            taps.append({**entry, 'status': 'no tap: the target is not visible in the proposed frame'})
            continue
        nx, ny, x, y = click
        entry.update(nx=nx, ny=ny, pixel=[x, y], label='object',
                     click_rule='ground-truth target interior point farthest from its boundary')
        if frame in seen:
            taps.append({**entry, 'status': 'merged: same frame as an earlier tap'})
            continue
        seen.add(frame)
        taps.append({**entry, 'status': 'tap'})
    return taps


def clicks_document(taps, image_revision):
    """hh/review_clicks.json as the review API's "points" action writes it."""
    points = {str(t['frame_id']): [[t['nx'], t['ny'], 'object']] for t in taps if t['status'] == 'tap'}
    if not points:
        return None
    event = {'action': 'points', 'image_revision': image_revision, 'space': 'native_norm', 'points': points}
    return {'version': 2, 'revision': 1, 'space': 'native_norm', 'image_revision': image_revision,
            'coords': 'normalised', 'image': 'native_landscape', 'points': points,
            'history': [{'revision': 1, **event}], 'simulated_user_review': True, 'label': LABEL}
