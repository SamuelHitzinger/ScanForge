"""recon/rigidity.py: the two-object rigidity verdict on synthetic pose tracks (no images)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from scanforge_server.handheld.recon import rigidity as R

CFG = R.RigidityConfig(rigid_mm=3.0, moved_mm=8.0)
N = 120


def _rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(deg)
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def _T(R_=None, t=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = np.eye(3) if R_ is None else R_
    T[:3, 3] = t
    return T


def _points(n=600, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.uniform(-1, 1, (n, 3)) * [0.03, 0.025, 0.04]
    return P


def _tracks(rel=lambda t: _T(t=(0.08, 0, 0)), turn=300.0, noise_m=0.0, scale_b=1.0, seed=1):
    """A turns ``turn`` degrees in front of the camera; B sits at rel(t) in A's frame (B -> A)."""
    rng = np.random.default_rng(seed)
    pa, pb = {}, {}
    for t in range(N):
        TA = _T(_rot([0.2, 0, 1], turn * t / N), (0, 0, 0.3))
        TB = TA @ rel(t)
        TB = TB.copy()
        TB[:3, 3] += rng.normal(0, noise_m, 3)
        TB[:3, 3] /= scale_b                     # B's solve in its own (wrong) depth scale
        pa[t], pb[t] = TA, TB
    return pa, pb


def _run(pa, pb, trusted=None, covisible=None, scale_b=1.0, cfg=CFG, se=(0.0, 0.0)):
    frames = list(range(N))
    trusted = set(frames) if trusted is None else trusted
    covisible = set(frames) if covisible is None else covisible
    return R.verdict(frames, covisible, pa, pb, trusted, trusted, _points() / scale_b, cfg, se)


def test_rigid_pair_is_rigid():
    out = _run(*_tracks())
    assert out["verdict"] == R.RIGID and out["inter_mm"] < 1e-6 and out["intra_mm"] < 1e-6


def test_a_knock_halfway_is_not_rigid_at_its_full_size():
    rel = lambda t: _T(t=(0.08, 0.03 if t >= 60 else 0.0, 0))
    out = _run(*_tracks(rel))
    assert out["verdict"] == R.NOT_RIGID
    assert out["inter_mm"] == pytest.approx(30.0, abs=2.0)        # the bounded scale ratio leans a little
    assert abs(out["alpha"] - 1) <= out["alpha_bound"] + 1e-12


def test_slow_drift_shows_at_its_full_size_not_halved():
    rel = lambda t: _T(t=(0.08, 0.02 * t / (N - 1), 0))
    out = _run(*_tracks(rel))
    assert out["verdict"] == R.NOT_RIGID and out["inter_mm"] > 16.0


def test_turn_in_place_is_seen():
    rel = lambda t: _T(_rot([0, 0, 1], 40.0 * t / N), (0.08, 0, 0))
    assert _run(*_tracks(rel))["verdict"] == R.NOT_RIGID


def test_one_constant_scale_ratio_is_absorbed_within_its_bound():
    pa, pb = _tracks(scale_b=1.08)
    ok = _run(pa, pb, scale_b=1.08, se=(0.02, 0.02))
    assert ok["verdict"] == R.RIGID and ok["alpha"] == pytest.approx(1.08, abs=1e-3)
    capped = _run(pa, pb, scale_b=1.08, se=(0.0, 0.0))      # bound 3 %: the rest shows as motion
    assert capped["alpha"] == pytest.approx(1.03) and capped["verdict"] != R.RIGID


def test_a_scale_ratio_cannot_hide_a_move():
    rel = lambda t: _T(t=(0.08, 0.03 if t >= 60 else 0.0, 0))
    pa, pb = _tracks(rel, scale_b=1.1)
    assert _run(pa, pb, scale_b=1.1, se=(0.03, 0.03))["verdict"] == R.NOT_RIGID


def test_noise_stays_rigid_and_a_small_move_is_not_enough_evidence():
    assert _run(*_tracks(noise_m=0.0005))["verdict"] == R.RIGID
    rel = lambda t: _T(t=(0.08, 0.005 if t >= 60 else 0.0, 0))
    out = _run(*_tracks(rel))
    assert out["verdict"] == R.UNKNOWN and 4.0 < out["inter_mm"] < 6.0


def test_a_quick_move_and_return_inside_one_window_is_seen():
    rel = lambda t: _T(t=(0.08, 0.03 if 62 <= t < 66 else 0.0, 0))
    out = _run(*_tracks(rel))
    assert out["verdict"] == R.NOT_RIGID and out["intra_mm"] > 8.0


def test_visible_but_unposed_part_is_not_enough_evidence():
    trusted = set(range(N)) - set(range(40, 62))
    out = _run(*_tracks(), trusted=trusted)
    assert out["verdict"] == R.UNKNOWN and any("could not be posed" in r for r in out["reasons"])


def test_gap_policy_lets_a_short_unposed_part_through_and_lists_the_frames_the_model_may_use():
    import dataclasses
    gap = dataclasses.replace(CFG, missing_policy="gap")
    trusted = set(range(N)) - set(range(40, 62))
    out = _run(*_tracks(), trusted=trusted, cfg=gap)
    assert out["verdict"] == R.RIGID and out["missing_windows"] >= 1
    assert not set(out["audited_frames"]) & set(range(40, 62))
    rel = lambda t: _T(t=(0.08, 0.03 if t >= 50 else 0.0, 0))           # moved inside the unposed part
    assert _run(*_tracks(rel), trusted=trusted, cfg=gap)["verdict"] == R.NOT_RIGID


def test_a_move_while_hidden_is_caught_from_both_sides():
    rel = lambda t: _T(t=(0.08, 0.03 if t >= 50 else 0.0, 0))
    hidden = set(range(42, 58))
    out = _run(*_tracks(rel), trusted=set(range(N)) - hidden, covisible=set(range(N)) - hidden)
    assert out["verdict"] == R.NOT_RIGID


def test_a_short_bracketed_hidden_span_keeps_a_rigid_pair_rigid_but_a_long_one_does_not():
    hidden = set(range(42, 58))
    out = _run(*_tracks(), trusted=set(range(N)) - hidden, covisible=set(range(N)) - hidden)
    assert out["verdict"] == R.RIGID
    hidden = set(range(20, 70))
    out = _run(*_tracks(), trusted=set(range(N)) - hidden, covisible=set(range(N)) - hidden)
    assert out["verdict"] == R.UNKNOWN and any("not both seen and posed" in r for r in out["reasons"])


def test_too_little_turn_is_not_enough_evidence():
    out = _run(*_tracks(turn=30.0))
    assert out["verdict"] == R.UNKNOWN and any("deg of turn" in r for r in out["reasons"])


def test_nothing_posed_together_is_not_enough_evidence():
    pa, pb = _tracks()
    out = R.verdict(list(range(N)), set(range(N)), pa, pb, set(range(0, 60)), set(range(60, N)), _points(), CFG)
    assert out["verdict"] == R.UNKNOWN


def test_an_unchecked_end_of_the_scan_is_not_enough_evidence_unless_allowed():
    import dataclasses
    rel = lambda t: _T(t=(0.08, 0.03 if t >= 110 else 0.0, 0))           # a late knock, then out of sight
    late = set(range(108, N))
    pa, pb = _tracks(rel)
    out = _run(pa, pb, trusted=set(range(N)) - late, covisible=set(range(N)) - late)
    assert out["verdict"] == R.UNKNOWN and out["unbracketed_exempt_windows"] >= 1
    allowed = _run(pa, pb, trusted=set(range(N)) - late, covisible=set(range(N)) - late,
                   cfg=dataclasses.replace(CFG, allow_edge_gaps=True))
    assert allowed["verdict"] == R.RIGID


def test_frame_consistency_drops_odd_frames_but_a_short_move_is_never_dropped_away():
    import dataclasses
    cfg = dataclasses.replace(CFG, max_rejected_share=0.25, window_frames=24)
    rng = np.random.default_rng(5)
    odd = set(rng.choice(N, 6, replace=False).tolist())
    def wobbly(t):
        return _T(_rot([0, 0, 1], 25.0), (0.08, 0.02, 0)) if t in odd else _T(t=(0.08, 0, 0))
    out = _run(*_tracks(wobbly), cfg=cfg)
    assert out["verdict"] == R.RIGID and not set(out["audited_frames"]) & odd
    excursion = lambda t: _T(t=(0.08, 0.03 if 50 <= t < 62 else 0.0, 0))   # half a window out and back
    out = _run(*_tracks(excursion), cfg=cfg)
    assert out["verdict"] != R.RIGID and out["unsettled_windows"]
