"""Synthetic edge-case jobs for the fast tier: handheld/synthetic.py EDGE_CASES, packed into a phone
bundle and read by the real ingest (so ingest is exercised too), with exact per-frame expectations
from the generator's ground truth (gt/meta.json frame_presence, gt/labels)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from scanforge_server.handheld import synthetic as syn

# Frames darker than this exposure gain may hide the object: not scored for object presence.
DARK_GAIN = .3
# The fast tier renders the presets closer to a real capture: 640x480 RGB (the tracker's pixel bands
# are sized for ~1000 px images), 160x120 depth, and a skin-toned hand (the default magenta proxy has
# no skin colour, so it cannot exercise colour cues).
# Known limits, scored as unknown and listed in the results: after its hidden stretch the hand_only
# target returns turned ~200 deg (a 360 deg turn in 2 s): a side neither SAM's memory nor the colour
# model has seen, so nothing in the frame says it is the same object (docs/PIPELINE-ROBUSTNESS-PLAN.md).
KNOWN_LIMITS = {'hand_only': 'returns showing a side never seen before (turned ~200 deg while hidden)'}
TIER_OVERRIDES = {'rgb_size': (640, 480), 'depth_size': (160, 120), 'hand_color': (.86, .62, .50)}


def _key(spec) -> str:
    return hashlib.sha256(json.dumps(dataclasses.asdict(spec), sort_keys=True, default=str).encode()).hexdigest()[:12]


def build(root: Path, name: str):
    """(job dir, masks request, per-frame expectations) for EDGE_CASES[name], cached by spec."""
    from scanforge_server.handheld.bundle import Bundle, find_root
    from scanforge_server.handheld.ingest import st_ingest
    from scanforge_server.pipeline.stages import Context
    spec = dataclasses.replace(syn.EDGE_CASES[name], **TIER_OVERRIDES)
    base = Path(root) / 'synthetic' / f'{name}-{_key(spec)}'
    scene, job = base / 'scene', base / 'job'
    if not (scene / 'gt/meta.json').exists():
        shutil.rmtree(scene, ignore_errors=True)
        syn.make_scene(scene, spec, keep_raw=False)
    if not (job / 'hh/frames.json').exists():
        shutil.rmtree(job, ignore_errors=True)
        shutil.copytree(scene / 'recording', job / 'bundle' / 'recording')
        ctx = Context(job, {'input_type': 'handheld', 'recording': {'root': 'bundle/recording'}},
                      threading.Event(), lambda *args: None, lambda patch: None)
        st_ingest(ctx)
    bundle = Bundle.load(find_root(job / 'bundle'))
    request = {'seed': bundle.seed, 'corrections': {}, 'prompt': '', 'segmenter': 'tracker',
               'camera_position': bundle.manifest.get('orientation', {}).get('camera_position', 'back'),
               'staging': 'hh/mask_work'}
    gt = json.loads((scene / 'gt/meta.json').read_text(encoding='utf-8'))
    expect = {}
    hidden_end = max((b for _, b in spec.target_hidden), default=None)
    for p in gt['frame_presence']:
        fid = int(p['id'])
        dark = (p.get('exposure_gain') or 1.) < DARK_GAIN
        obj = None if dark else bool(p['target_visible'])
        if not p['hand_visible']:
            hand = 'free'
        elif p['target_visible']:
            hand = 'hold'      # the synthetic hand always holds the target when both are in view
        else:
            hand = 'view'
        known = bool(name in KNOWN_LIMITS and hidden_end is not None and obj
                     and p.get('t', 0) - gt_t0(gt) >= hidden_end - 1e-6)
        if known:
            obj = None   # not scored; its unusable frames are still counted (known_limit_frames_unusable)
        expect[fid] = {'object': obj, 'hand': hand, 'gt': scene / 'gt/labels' / f'f_{fid:06d}.png',
                       'known_limit': known}
    return job, request, expect, spec


def gt_t0(gt):
    return min(p.get('t', 0) for p in gt['frame_presence'])


def gt_object(path: Path, shape):
    """The generator's exact target label at the tracking label size (nearest neighbour)."""
    lab = np.array(Image.open(path))
    if lab.shape != tuple(shape):
        lab = np.array(Image.fromarray(lab).resize((shape[1], shape[0]), Image.Resampling.NEAREST))
    return lab == 1
