"""Additive delivered-timestamp diagnostics; never infer a physical drop cause.

Legacy Bundle timing/gaps retain their definitions. Slot counts are conditional on
a fixed cadence model, not measured missing source frames. No boundary extrapolation.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

CADENCE_VERSION = 'capture-cadence-v2'
SLOT_TOLERANCE = .25  # nearest integer slot, +/- quarter interval (diagnostic policy)
DISCONTINUITY_S = .2  # explicit segmentation policy, not a sensor failure threshold


def cadence(timestamps, nominal_fps=None, sample_durations=None):
    t = np.asarray(timestamps, dtype=float)
    d = np.diff(t)
    finite = np.isfinite(d) & np.isfinite(t[:-1]) & np.isfinite(t[1:])
    positive = finite & (d > 0)
    pos = d[positive]
    median = float(np.median(pos)) if len(pos) else None
    nominal = (float(nominal_fps) if isinstance(nominal_fps, (int, float))
               and not isinstance(nominal_fps, bool) and math.isfinite(nominal_fps) and nominal_fps > 0 else None)
    interval = 1 / nominal if nominal else (median if len(pos) >= 3 else None)
    ordinary = positive & (d <= DISCONTINUITY_S)
    segment_reports = []
    start = None
    for i in range(len(t)):
        if start is not None and (not np.isfinite(t[i]) or not ordinary[i-1]):
            end = i-1
            segment_reports.append(dict(first_index=start, last_index=end, samples=end-start+1,
                effective_fps=float((end-start)/(t[end]-t[start])) if end > start else None))
            start = None
        if start is None and np.isfinite(t[i]):
            start = i
    if start is not None:
        end = len(t)-1
        segment_reports.append(dict(first_index=start, last_index=end, samples=end-start+1,
            effective_fps=float((end-start)/(t[end]-t[start])) if end > start else None))
    durations = list(sample_durations) if sample_durations is not None else [None]*len(t)
    if len(durations) != len(t):
        raise ValueError('sample durations must correspond to timestamps')
    durations = [float(x) if isinstance(x, (int, float)) and not isinstance(x, bool)
                 and math.isfinite(x) and x > 0 else None for x in durations]
    available = [x for x in durations if x is not None]
    gaps = []
    off_grid = 0
    expected_slots = 0
    modelled = 0
    for i in np.flatnonzero(ordinary):
        local_interval = durations[i] or interval
        if local_interval:
            modelled += 1
            ratio = float(d[i] / local_interval)
            slots = int(math.floor(ratio + .5))
            if slots < 1 or abs(ratio - slots) > SLOT_TOLERANCE + 1e-9:
                off_grid += 1
            elif slots >= 2:
                gaps.append(dict(after_index=int(i), dt_s=float(d[i]), inferred_missing_slots=slots - 1))
                expected_slots += slots
            else:
                expected_slots += slots
    clean = len(t) >= 2 and np.isfinite(t).all() and positive.all()
    return dict(samples=len(t), effective_fps=float((len(t)-1)/(t[-1]-t[0])) if clean else None,
        median_interval_s=median, median_interval_fps=1/median if median else None,
        effective_definition='(N-1)/(last-first), only finite strictly increasing timestamps in recorded order',
        segmented_effective_fps=float(ordinary.sum()/d[ordinary].sum()) if ordinary.any() else None,
        segments=len(segment_reports), per_segment=segment_reports, nonincreasing_intervals=int((finite & (d <= 0)).sum()),
        nonfinite_timestamps=int((~np.isfinite(t)).sum()), discontinuity_intervals=int((positive & ~ordinary).sum()),
        slot_model=dict(interval_s=interval, source='per_sample_duration_with_fallback' if available else 'declared_stream_fps' if nominal else 'observed_positive_median' if interval else 'unavailable',
            duration_samples=len(available), variable_sample_durations=bool(available and max(available)/min(available) > 1.05),
            tolerance_slots=SLOT_TOLERANCE, maximum_interval_s=DISCONTINUITY_S,
            modelled_intervals=modelled, expected_slots=expected_slots if interval or available else None,
            gap_intervals=len(gaps) if interval or available else None,
            inferred_missing_slots=sum(g['inferred_missing_slots'] for g in gaps) if interval or available else None,
            off_grid_intervals=off_grid if interval or available else None, gaps=gaps[:20],
            interpretation='conditional fixed-cadence estimate; variable rate can mimic missing slots; no source/writer drop cause; no start/end extrapolation'))


def capture_cadence(bundle):
    """Advisory metadata must never add an ingest failure for malformed optional data."""
    try:
        return _capture_cadence(bundle)
    except (TypeError, ValueError, AttributeError, KeyError, OverflowError):
        return dict(version=CADENCE_VERSION, status='unavailable', reason='invalid_optional_diagnostic_metadata')


def _object(value):
    return value if isinstance(value, dict) else {}


def _capture_cadence(bundle):
    """Use stored samples' own timestamps. Backend RGB/depth pairing stays unchanged."""
    # Imported here to avoid a Bundle import cycle.
    from .bundle import _nearest_offsets

    def window(start=None, end=None):
        def inside(row, key):
            t = row.get(key)
            return isinstance(t, (int, float)) and math.isfinite(t) and (start is None or t >= start) and (end is None or t < end)
        rgb_rows = [f for f in bundle.frames if 'seg' in f and inside(f, 't_rgb')]
        rgb = [f['t_rgb'] for f in rgb_rows]
        depth_rows = [f for f in bundle.depth_frames() if inside(f, 't_depth')]
        depth = [f['t_depth'] for f in depth_rows]
        def periods(rows, stream):
            targets = [f.get(f'target_{stream}_fps') for f in rows]
            result = []
            variable = 15 in targets
            for i, row in enumerate(rows):
                dt = row.get(f'{stream}_sample_duration_s')
                if 15 in targets[i:i+2]:
                    dt = max(1/15, dt if type(dt) in (int, float) else 0)
                elif stream == 'depth' and variable:
                    dt = 1/30
                result.append(dt)
            return result
        pairs = _nearest_offsets(np.asarray(rgb), np.sort(np.asarray(depth)))
        return dict(rgb=cadence(rgb, _object(bundle.manifest.get('rgb_format')).get('fps'),
                               periods(rgb_rows, 'rgb')),
            depth=cadence(depth, sample_durations=periods(depth_rows, 'depth')),
            timestamp_pairing=dict(rgb_samples=len(rgb), paired_rgb_samples=len(pairs), unpaired_rgb_samples=len(rgb)-len(pairs),
                paired_fraction=len(pairs)/len(rgb) if rgb else None,
                method='existing_nearest_timestamp_half_median_depth_interval; reported clocks, not physical lag'))

    locks = _object(_object(bundle.manifest.get('rgb_format')).get('locks'))
    verified = locks.get('t_verified')
    phases = []
    for phase in bundle.phases:
        phases.append(dict(name=phase['name'], t0=phase['t0'], t1=phase['t1'], **window(phase['t0'], phase['t1'])))
    verified_scan = [dict(t0=max(p['t0'], verified), t1=p['t1'], **window(max(p['t0'], verified), p['t1']))
        for p in bundle.phases if p['name'] == 'scan' and isinstance(verified, (int, float)) and not isinstance(verified, bool)
        and math.isfinite(verified) and p['t1'] > max(p['t0'], verified)]
    flags = {}
    for stream in ('rgb', 'depth'):
        states = [f.get(f'{stream}_sync_state') for f in bundle.frames]
        flags[stream] = dict(nil_synchronized_data=states.count('nil_synchronized_data'),
            flagged_source_drops=states.count('flagged_drop'), state_not_recorded=states.count(None),
            all_states=dict(Counter(s if isinstance(s, str) else 'not_recorded' if s is None else 'invalid_metadata' for s in states)))
    flags['rgb']['encoder_rejected'] = sum(f.get('rgb_storage_state') == 'encoder_rejected' for f in bundle.frames)
    flags['manifest_source_writer_counts'] = {k: _object(bundle.manifest.get('stats')).get(k)
        for k in ('rgb_source_dropped', 'rgb_writer_dropped', 'depth_source_dropped')}
    return dict(version=CADENCE_VERSION, status='complete', whole=window(), phases=phases, post_verified_lock_scan=verified_scan,
        recorded_states=flags, boundary_convention='[t0,t1); own sample timestamps; no inferred samples outside window',
        legacy_fields='timing.*_fps and gaps retain reciprocal-median and strict >2x-median historical definitions')
