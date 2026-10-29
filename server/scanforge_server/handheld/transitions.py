"""Conservative transition observability gates, independent of identity acceptance.

Decisions partition the image lists BEFORE mapping; no transitive/remote match can
bypass a rejected boundary. Thresholds are provisional development values, not E1 gates.
"""
from __future__ import annotations

from contextlib import closing
import sqlite3

import numpy as np

CONFIG = {'version': 'transitions-1', 'window_s': 2.0, 'long_occlusion_s': .5,
          'min_inliers': 30, 'min_verified_pairs': 2, 'min_total_inliers': 60,
          'occluder_change_fraction': .20}
PAIR_BASE = 2147483647


def configuration(overrides=None):
    out = {**CONFIG, **(overrides or {})}
    if set(out) - set(CONFIG):
        raise ValueError('Unknown transition configuration option')
    for key in set(CONFIG) - {'version'}:
        if not np.isfinite(out[key]) or out[key] <= 0:
            raise ValueError(f'Transition {key} must be positive and finite')
    for key in ('min_inliers', 'min_verified_pairs', 'min_total_inliers'):
        if isinstance(out[key], bool) or int(out[key]) != out[key]:
            raise ValueError(f'Transition {key} must be an integer')
    return out


def detect_events(frame_table, report, events=(), *, config=None):
    """Normalize explicit events plus identity gaps, hand/occluder and support changes.

    report is a mask revision's report.json; events is its decoded events.jsonl.
    Missing hand/contact metadata is unknown, never evidence of no transition.
    Without an explicit occluder_fraction, published label_counts provide its
    fraction of foreground (object + occluder + uncertain), excluding background.
    """
    cfg = configuration(config)
    rows = frame_table['frames'] if isinstance(frame_table, dict) else frame_table
    rows = sorted(rows, key=lambda r: r['id'])
    known = {r['id']: r for r in rows}
    if not known:
        return []
    states = {r['id']: r for r in report.get('frames', [])}
    found = []

    def occluder_fraction(state):
        if 'occluder_fraction' in state:
            return state['occluder_fraction']
        counts = state.get('label_counts', {})
        total = sum(counts.get(k, 0) for k in ('object', 'occluder', 'uncertain'))
        return counts.get('occluder', 0) / total if total > 0 else None

    def add(kind, a, b, source):
        ids = [i for i in known if a <= i <= b]
        if ids:
            found.append(dict(type=kind, frame_range=[min(ids), max(ids)], source=source))

    aliases = {'regrip': 'regrip', 'release': 'regrip', 'recontact': 'regrip',
               'setdown': 'setdown', 'set_down': 'setdown', 'support_contact': 'setdown',
               'exit': 'exit', 'exit_reentry': 'exit', 'reentry': 'exit',
               'occlusion': 'occlusion', 'long_occlusion': 'occlusion'}
    for ev in events:
        kind = aliases.get(ev.get('type', ev.get('name')))
        interval = ev.get('frame_range', ev.get('frames'))
        fid = ev.get('frame_id', ev.get('id'))
        if interval is None and isinstance(fid, int):
            interval = [fid, fid]
        if kind:
            if (not isinstance(interval, (list, tuple)) or len(interval) != 2
                    or any(not isinstance(i, int) or isinstance(i, bool) for i in interval)
                    or interval[0] > interval[1]):
                raise ValueError('Transition needs an ordered integer frame_range or frame_id')
            add(kind, *interval, 'mask_events')

    previous, gap = None, []
    for row in rows:
        # The source table contains undecoded frames without identity reports.
        # Only sampled tracking failures are evidence of an identity gap.
        if row.get('use', {}).get('track') is False:
            continue
        state = states.get(row['id'], {})
        tracking = state.get('identity_status') == 'tracking'
        if not tracking:
            gap.append(row)
        elif gap:
            duration = row['t'] - gap[0]['t']
            lost = any(states.get(r['id'], {}).get('identity_status') == 'lost' for r in gap)
            if lost or duration >= cfg['long_occlusion_s']:
                kind = 'exit' if lost else 'occlusion'
                add(kind, gap[0]['id'], gap[-1]['id'], 'identity_gap')
            gap = []
        if previous is not None and tracking:
            p = states.get(previous['id'], {})
            a, b = previous['id'], row['id']
            for key in ('hand_track_id', 'hand_track_ids', 'grip_id'):
                if key in p and key in state and p[key] != state[key]:
                    add('regrip', a, b, key)
            if 'support_contact' in p and 'support_contact' in state and p['support_contact'] != state['support_contact']:
                add('setdown', a, b, 'support_contact')
            if p.get('tracklet_id') is not None and state.get('tracklet_id') is not None and p['tracklet_id'] != state['tracklet_id']:
                add('occlusion', a, b, 'identity_tracklet')
            before, after = occluder_fraction(p), occluder_fraction(state)
            if before is not None and after is not None:
                if abs(after - before) >= cfg['occluder_change_fraction']:
                    add('regrip', a, b, 'occluder_change')
        if tracking:
            previous = row
    if gap:
        lost = any(states.get(r['id'], {}).get('identity_status') == 'lost' for r in gap)
        if lost or gap[-1]['t'] - gap[0]['t'] >= cfg['long_occlusion_s']:
            add('exit' if lost else 'occlusion', gap[0]['id'], gap[-1]['id'], 'terminal_identity_gap')
    # Overlapping evidence of the same type is one event, not repeated cuts.
    merged = []
    for ev in sorted(found, key=lambda e: (e['type'], e['frame_range'])):
        if merged and merged[-1]['type'] == ev['type'] and ev['frame_range'][0] <= merged[-1]['frame_range'][1]:
            merged[-1]['frame_range'][1] = max(ev['frame_range'][1], merged[-1]['frame_range'][1])
            # An explicit transition interval must stay excluded even when it
            # overlaps an inferred endpoint-to-endpoint change. Treat the merged
            # interval conservatively as explicit, never erase its exclusion.
            if ev['source'] == 'mask_events':
                merged[-1]['source'] = 'mask_events'
        else:
            merged.append(ev)
    return sorted(merged, key=lambda e: (e['frame_range'], e['type']))


def unverified_backend_events(frame_table, report, events=()):
    """Fail-closed policy for adapters without a verified cross-event graph.

    BundleSDF and recovery runners execute each partition independently. Neither
    currently supplies an explicit cross-boundary tracking check, so EVERY shared
    detector event is unverified. Inferred ranges bracket two observations: keep
    those endpoints in separate gauges and exclude intervening transition frames.
    Explicit event ranges describe the transition itself and are excluded whole.
    """
    decisions = []
    for event in detect_events(frame_table, report, events):
        a, b = event['frame_range']
        explicit = event['source'] == 'mask_events'
        decisions.append({**event, 'accepted': False, 'verified_connections': [],
            'reason': 'backend_cross_boundary_tracking_not_verified',
            'cut_after': b if explicit else a,
            'exclude_range': [a, b] if explicit else [a + 1, b - 1] if b - a > 1 else None})
    return decisions


def read_connections(database):
    """Only geometrically verified inliers (never raw descriptor matches)."""
    from .poses.contract import parse_frame_name
    with closing(sqlite3.connect(database)) as db:
        ids = {iid: parse_frame_name(name) for iid, name in db.execute('SELECT image_id, name FROM images')}
        result = []
        for pair, rows, cols, blob, model in db.execute('SELECT pair_id, rows, cols, data, config FROM two_view_geometries'):
            # UNDEFINED=0, DEGENERATE=1, WATERMARK=7 do not establish geometry.
            if model not in (2, 3, 4, 5, 6, 8) or rows <= 0 or cols != 2:
                continue
            if blob is None or len(blob) != rows * cols * 4:
                raise ValueError('Malformed COLMAP two-view inlier data')
            i, j = divmod(pair, PAIR_BASE)
            if ids.get(i) is None or ids.get(j) is None:
                raise ValueError('Unknown image in COLMAP two-view geometry')
            count = len(np.unique(np.frombuffer(blob, np.uint32).reshape(-1, 2), axis=0))
            if count:
                result.append({'frames': sorted([ids[i], ids[j]]), 'inliers': count})
    return sorted(result, key=lambda c: c['frames'])


def verify_events(events, frame_table, connections, *, config=None):
    cfg = configuration(config)
    rows = frame_table['frames'] if isinstance(frame_table, dict) else frame_table
    times = {r['id']: r['t'] for r in rows}
    result = []
    for event in events:
        a, b = event['frame_range']
        links = []
        for link in connections:
            i, j = sorted(link['frames'])
            if (i < a and j > b and i in times and j in times and
                    times[a] - times[i] <= cfg['window_s'] and times[j] - times[b] <= cfg['window_s'] and
                    link['inliers'] >= cfg['min_inliers']):
                links.append(link)
        total = sum(c['inliers'] for c in links)
        accepted = len(links) >= cfg['min_verified_pairs'] and total >= cfg['min_total_inliers']
        result.append({**event, 'accepted': accepted, 'verified_connections': links,
                       'verified_pairs': len(links), 'inliers': total,
                       'cut_after': b, 'reason': 'verified_overlap' if accepted else 'insufficient_observable_overlap'})
    return result


def partition_frames(frame_ids, decisions):
    """Disjoint mapper image lists. Every rejected event is a hard temporal boundary."""
    cuts = sorted({d['cut_after'] for d in decisions if not d['accepted']})
    groups = {}
    for fid in sorted(frame_ids):
        group = sum(fid > cut for cut in cuts)
        groups.setdefault(group, []).append(fid)
    return list(groups.values())


def attach_diagnostics(result, decisions, *, config=None):
    """Contract diagnostics contain only registered endpoints; all decisions stay in events."""
    valid = {f.id: f for f in result.frames if f.valid}
    splits = []
    for decision in decisions:
        if decision['accepted']:
            continue
        cut = decision['cut_after']
        left = [i for i in valid if i <= cut]
        right = [i for i in valid if i > cut]
        if left and right:
            i, j = max(left), min(right)
            if valid[i].component == valid[j].component:
                raise ValueError('Rejected transition was joined by the mapper')
            splits.append({'frames': [i, j], 'reason': decision['reason']})
    for c in result.components:
        links = {tuple(link['frames']): link for d in decisions if d['accepted']
                 for link in d['verified_connections']
                 if all(i in valid and valid[i].component == c.id for i in link['frames'])}
        c.diagnostics['transitions'] = {
            'config': configuration(config), 'events': decisions,
            'verified_connections': list(links.values()),
            'splits': [s for s in splits if any(valid[i].component == c.id for i in s['frames'])]}
