"""Short real-recording slices for the fast test tier (docs/PIPELINE-ROBUSTNESS-PLAN.md).

A slice is a small job directory built from an ingested real job: the tracking frames in an id
range, hardlinked (read-only inputs: hh/track, hh/depth, images), with a seed tap derived from a
reference mask revision. Nothing in the source job is modified; the masks code writes only new
files (hh/review, hh/seg/thumbs, staging) inside the slice.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from scanforge_server.handheld import labels
from scanforge_server.handheld.masks import native_to_tracking
from scanforge_server.handheld.track_video import interior_point


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def tracking_to_native(xy, frame_id, spaces, track_size, job_dir):
    """Invert native_to_tracking numerically (grid search + Newton steps): native_norm (x, y)."""
    gx, gy = np.meshgrid(np.linspace(.01, .99, 49), np.linspace(.01, .99, 37))
    grid = np.c_[gx.ravel(), gy.ravel()]
    mapped = native_to_tracking(grid, frame_id, spaces, track_size, job_dir=job_dir)
    target = np.asarray(xy, float)
    p = grid[np.nanargmin(np.linalg.norm(mapped - target, axis=1))]
    for _ in range(8):
        f = native_to_tracking([p], frame_id, spaces, track_size, job_dir=job_dir)[0] - target
        if np.linalg.norm(f) < .05:
            break
        h = 1e-4
        J = np.column_stack([(native_to_tracking([p + d], frame_id, spaces, track_size, job_dir=job_dir)[0]
                              - native_to_tracking([p], frame_id, spaces, track_size, job_dir=job_dir)[0]) / h
                             for d in (np.array([h, 0]), np.array([0, h]))])
        p = np.clip(p - np.linalg.solve(J, f), 1e-4, 1 - 1e-4)
    return [float(p[0]), float(p[1])]


def make_slice(src: Path, dst: Path, first_id: int, last_id: int, seed_id: int, reference: Path,
               request_base: dict | None = None) -> dict:
    """Build a slice job. ``reference`` is a mask revision directory of ``src`` whose OBJECT label
    at ``seed_id`` places the seed tap (its interior point). Returns the masks request."""
    src, dst, reference = Path(src), Path(dst), Path(reference)
    frames = json.loads((src / 'hh/frames.json').read_text(encoding='utf-8'))
    keep = [f for f in frames['frames'] if first_id <= int(f['id']) <= last_id]
    if not any(int(f['id']) == seed_id and f.get('use', {}).get('track') for f in keep):
        raise ValueError(f'seed frame {seed_id} is not a tracking frame inside the slice')
    (dst / 'hh').mkdir(parents=True, exist_ok=True)
    (dst / 'hh/frames.json').write_text(json.dumps({**frames, 'frames': keep}), encoding='utf-8')
    for name in ('camera.json', 'spaces.json'):
        shutil.copy2(src / 'hh' / name, dst / 'hh' / name)
    for f in keep:
        fid = int(f['id'])
        for rel in (f'hh/track/f_{fid:06d}.jpg', f'hh/depth/f_{fid:06d}.npz', f'images/f_{fid:06d}.jpg'):
            if (src / rel).exists():
                _link(src / rel, dst / rel)
    obj = labels.load(reference / f'labels_track/f_{seed_id:06d}.png') == labels.OBJECT
    if not obj.any():
        raise ValueError(f'reference has no object at seed frame {seed_id}')
    spaces = json.loads((src / 'hh/spaces.json').read_text(encoding='utf-8'))
    x, y = tracking_to_native(interior_point(obj), seed_id, spaces, obj.shape[::-1], src)
    request = dict(request_base or {})
    request.update(seed={'frame_id': seed_id, 'x': x, 'y': y, 'space': 'native_norm', 'image_revision': 'native-v1'},
                   corrections={'points': {}, 'seed': None, 'rejected_candidates': [], 'rejected_frame_ids': [],
                                'rejected_tracklets': {}, 'excluded_intervals': []},
                   staging='hh/mask_work', segmenter='tracker')
    (dst / 'hh/mask_request.json').write_text(json.dumps(request), encoding='utf-8')
    return request
