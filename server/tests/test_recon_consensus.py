"""Consensus must certify the exact final hull, including its last strict rebuild."""

from types import SimpleNamespace

import numpy as np
import pytest

from scanforge_server.handheld.recon import hull as H, verify
from scanforge_server.handheld.recon.errors import NotReconstructable


def views(count):
    return [H.HullView(i, np.eye(3), np.eye(4), np.ones((2, 3), np.uint8)) for i in range(count)]


def controlled_consensus(monkeypatch, score):
    """Keep hull voters observable; scores may change after removing a contradictory view."""
    calls = []

    def carve(voters, *args, **kwargs):
        hull = SimpleNamespace(voters=tuple(v.id for v in voters))
        calls.append(hull)
        return hull

    def score_views(hull, candidates, tolerance, segment):
        values = score(hull.voters, tolerance)
        return {v.id: {"iou": values.get(v.id, 0.95), "excess": 0.0, "missing": 0.0, "mask_px": 6}
                for v in candidates}

    monkeypatch.setattr(verify.H, "carve", carve)
    monkeypatch.setattr(verify, "score_views", score_views)
    return calls


def certify(result):
    assert tuple(result.trusted) == result.hull.voters
    assert result.rounds[-1]["trusted_in"] == result.rounds[-1]["trusted_out"] == len(result.trusted)
    assert result.rounds[-1]["tolerance"] == result.tolerance
    threshold = result.summary()["threshold"]
    assert all(np.isfinite(result.scores[i]["iou"]) and result.scores[i]["iou"] >= threshold
               for i in result.trusted)


@pytest.mark.parametrize("bad_score", [0.2, float("nan")], ids=["bad-mask", "unscorable-pose"])
def test_last_strict_rebuild_rejects_newly_visible_bad_view(monkeypatch, bad_score):
    calls = controlled_consensus(monkeypatch, lambda voters, t: {5: bad_score} if t == 0.04 else {})
    result = verify.consensus(views(6), [-1] * 3, [1] * 3, voxel=0.1, max_rounds=1)
    assert result.trusted == list(range(5))
    assert result.rejected == [5]
    assert [h.voters for h in calls] == [tuple(range(6)), tuple(range(6)), tuple(range(5))]
    certify(result)


def test_final_rebuilds_prune_cascading_pose_errors_without_readmission(monkeypatch):
    def scores(voters, tolerance):
        if tolerance != 0.04:
            return {5: 0.1}
        # Rebuilding without one wrong pose reveals another. Earlier rejected views now
        # appear plausible, but may not vote again during final cleanup.
        return {max(voters): 0.1} if len(voters) > 3 else {}

    calls = controlled_consensus(monkeypatch, scores)
    result = verify.consensus(views(6), [-1] * 3, [1] * 3, voxel=0.1, max_rounds=1)
    assert result.trusted == [0, 1, 2]
    assert result.rejected == [3, 4, 5]
    assert all(result.scores[i]["iou"] >= result.summary()["threshold"] for i in result.rejected)
    assert [len(h.voters) for h in calls] == [6, 5, 4, 3]
    for previous, current in zip(calls, calls[1:]):
        assert set(current.voters) <= set(previous.voters)
    certify(result)


@pytest.mark.parametrize("count,fraction,keep", [(7, 0.6, 4), (6, 0.0, 2)])
def test_strict_cleanup_never_certifies_a_minority_or_fewer_than_three(monkeypatch, count, fraction, keep):
    controlled_consensus(monkeypatch, lambda voters, t: {i: 0.1 for i in range(keep, count)} if t == 0.04 else {})
    with pytest.raises(NotReconstructable, match=f"Only {keep} of {count}"):
        verify.consensus(views(count), [-1] * 3, [1] * 3, voxel=0.1, max_rounds=1,
                         min_trusted_fraction=fraction)


def test_final_cleanup_budget_exhaustion_fails_instead_of_returning_stale_scores(monkeypatch):
    calls = controlled_consensus(monkeypatch, lambda voters, t: {5: 0.1} if t == 0.04 else {})
    with pytest.raises(NotReconstructable, match="stable strict outline consensus.*budget"):
        verify.consensus(views(6), [-1] * 3, [1] * 3, voxel=0.1, max_rounds=1, max_final_rounds=1)
    assert len(calls) == 2


def test_default_cleanup_can_finish_a_long_valid_pruning_cascade(monkeypatch):
    controlled_consensus(monkeypatch, lambda voters, t: {max(voters): 0.1}
                         if t == 0.04 and len(voters) > 15 else {})
    result = verify.consensus(views(30), [-1] * 3, [1] * 3, voxel=0.1, max_rounds=1)
    assert result.trusted == list(range(15))
    assert len(result.rounds) == 17
    certify(result)


def test_discovery_oscillation_is_bounded_and_final_pruning_cannot_restart_it(monkeypatch):
    calls = controlled_consensus(monkeypatch, lambda voters, t: {5 if 5 in voters else 4: 0.1})
    result = verify.consensus(views(6), [-1] * 3, [1] * 3, voxel=0.1, max_rounds=4)
    assert [h.voters for h in calls[:4]] == [tuple(range(6)), tuple(range(5)), (0, 1, 2, 3, 5), tuple(range(5))]
    assert [h.voters for h in calls[4:]] == [(0, 1, 2, 3, 5), (0, 1, 2, 3)]
    assert result.trusted == [0, 1, 2, 3]
    certify(result)


def test_support_requirement_is_checked_after_each_cascading_prune(monkeypatch):
    calls = controlled_consensus(monkeypatch, lambda voters, t: {max(voters): 0.1} if t == 0.04 else {})
    with pytest.raises(NotReconstructable, match="Only 3 of 6"):
        verify.consensus(views(6), [-1] * 3, [1] * 3, voxel=0.1, max_rounds=1,
                         min_trusted_fraction=0.6)
    assert [len(h.voters) for h in calls] == [6, 6, 5, 4]


def test_stable_strict_discovery_result_needs_no_extra_rebuild(monkeypatch):
    calls = controlled_consensus(monkeypatch, lambda voters, t: {})
    result = verify.consensus(views(6), [-1] * 3, [1] * 3, voxel=0.1)
    assert len(calls) == 3
    assert [r["tolerance"] for r in result.rounds] == [0.1, 0.05, 0.04]
    assert result.trusted == list(range(6)) and result.rejected == []
    certify(result)


def test_tolerant_discovery_can_still_recover_a_view(monkeypatch):
    calls = controlled_consensus(monkeypatch, lambda voters, t: {5: 0.1} if t == 0.1 else {})
    result = verify.consensus(views(6), [-1] * 3, [1] * 3, voxel=0.1)
    assert [len(h.voters) for h in calls] == [6, 5, 6]
    assert result.trusted == list(range(6))
    certify(result)


def test_threshold_still_adapts_to_weak_masks(monkeypatch):
    controlled_consensus(monkeypatch, lambda voters, t: {i: 0.67 for i in voters})
    result = verify.consensus(views(6), [-1] * 3, [1] * 3, voxel=0.1)
    assert result.summary()["threshold"] == pytest.approx(0.57)
    certify(result)


@pytest.mark.parametrize("kwargs", [{"max_rounds": 0}, {"max_final_rounds": 0},
                                    {"min_trusted_fraction": float("nan")}, {"min_trusted_fraction": 1.1}])
def test_invalid_consensus_controls_fail_before_carving(monkeypatch, kwargs):
    calls = controlled_consensus(monkeypatch, lambda voters, t: {})
    with pytest.raises(ValueError):
        verify.consensus(views(6), [-1] * 3, [1] * 3, voxel=0.1, **kwargs)
    assert not calls


def test_duplicate_view_ids_cannot_overwrite_the_evidence(monkeypatch):
    calls = controlled_consensus(monkeypatch, lambda voters, t: {})
    candidates = views(6)
    candidates[-1].id = candidates[0].id
    with pytest.raises(ValueError, match="unique IDs"):
        verify.consensus(candidates, [-1] * 3, [1] * 3, voxel=0.1)
    assert not calls


def test_outline_scores_and_legacy_median_use_the_same_deterministic_samples(monkeypatch):
    candidates = views(11)
    rendered_ids = []

    class Renderer:
        def __init__(self, vertices, faces):
            pass

        def silhouette(self, K, T_CO, size):
            rendered_ids.append(int(T_CO[0, 3]))
            assert size == (3, 2)
            return np.zeros((2, 3), np.uint8)

    for v in candidates:
        v.T_CO[0, 3] = v.id
        v.labels[:] = v.id
    monkeypatch.setattr(verify, "MeshRenderer", Renderer)
    monkeypatch.setattr(verify.H, "silhouette_agreement",
                        lambda rendered, labels, segment: {"iou": float(labels[0, 0]) / 10, "mask_px": 6})
    scores = verify.outline_scores([], [], candidates, segment=2, max_views=4)
    expected = np.unique(np.linspace(0, 10, 4).round().astype(int)).tolist()
    assert list(scores) == rendered_ids == expected
    assert all(score["mask_px"] == 6 for score in scores.values())
    median = verify.outline_iou([], [], candidates, segment=2, max_views=4)
    assert rendered_ids[len(expected):] == expected
    assert median == np.nanmedian([scores[i]["iou"] for i in expected])
    assert verify.outline_scores([], [], [], max_views=4) == {}
    assert np.isnan(verify.outline_iou([], [], [], max_views=4))
