"""Fast test tier stamps: has the code that is about to run a long job passed the fast tier?

``server/scripts/fast_tier/fast_tier.py`` records a stamp per part when it passes: ``masks`` (the
segmentation cases) and ``bundlesdf`` (the route on a short real slice), each keyed by the code
fingerprint of that stage (provenance.stage_fingerprint). The BundleSDF stage, the start of the
long part of a job, warns when the current code has no passing stamp. It does not run the tier
itself: that would put a GPU test inside a production job (docs/PIPELINE-ROBUSTNESS-PLAN.md §5.7).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

PARTS = {'masks': 'scanforge_server.handheld.masks:st_masks',
         'bundlesdf': 'scanforge_server.handheld.bundlesdf_stage:st_bundlesdf'}


def stamp_path(data_dir=None) -> Path:
    from ..config import settings
    return Path(data_dir or settings.data) / 'fast_tier' / 'pass.json'


def fingerprint(part: str) -> str:
    import importlib
    from .provenance import stage_fingerprint
    module, _, name = PARTS[part].partition(':')
    return stage_fingerprint(getattr(importlib.import_module(module), name))


def record(part: str, summary: dict | None = None, data_dir=None) -> None:
    from .provenance import atomic_json
    path = stamp_path(data_dir)
    try:
        stamps = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        stamps = {}
    stamps[part] = {'fingerprint': fingerprint(part), 'passed_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'summary': summary or {}}
    atomic_json(path, stamps)


def missing(data_dir=None) -> list[str]:
    """Parts whose current code has no passing fast-tier stamp."""
    try:
        stamps = json.loads(stamp_path(data_dir).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        stamps = {}
    return [part for part in PARTS if stamps.get(part, {}).get('fingerprint') != fingerprint(part)]
