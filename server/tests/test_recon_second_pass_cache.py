"""The second pass of the pose solve (sfm.continue_solve) is reused while its inputs are unchanged (2026-11-18).

COLMAP's mapper does not give the same poses twice, so a second pass computed again moved every later step (the
stereo of the hand-turned duck scan2: ~30 min, and the model by tenths of a mm). These tests replace COLMAP by a
stand-in that returns a different answer on every call, which is what makes reuse visible."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scanforge_server.handheld.recon import sfm as F


def _first(ids) -> F.SfmResult:
    K = np.array([[500.0, 0, 319.5], [0, 500.0, 239.5], [0, 0, 1]])
    poses = {i: np.eye(4) for i in ids}
    points = np.zeros((4, 3))
    obs = {i: (np.zeros((2, 2)), np.array([0, 1])) for i in ids}
    return F.SfmResult((640, 480), K, poses, points, np.full(4, 0.5), obs,
                       {"models": [{"model": "0", "frames": len(ids), "points": 4}]})


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A first pass's folder (stamp, database, images, one model) and a COLMAP stand-in."""
    ids = list(range(10))
    (tmp_path / "images").mkdir()
    for i in ids:
        (tmp_path / "images" / f"f_{i:06d}.jpg").write_bytes(b"x")
    (tmp_path / "sparse" / "0").mkdir(parents=True)
    (tmp_path / "sparse" / "0" / "images.bin").write_bytes(b"model-a")
    (tmp_path / "database.db").write_bytes(b"db")
    (tmp_path / "inputs.sha256").write_text("first-pass-a")
    calls = []
    answer = {"register": ids}

    def fake_run(args, log, **kwargs):
        calls.append(args[1])
        if args[1] == "mapper":
            (tmp_path / "database.db").write_bytes(b"db" + bytes([len(calls)]))   # the mapper writes to it

    def fake_read(text_dir, K, size):
        n = len(calls)                                    # a different solve every time it runs
        poses = {i: np.eye(4) + n * 1e-3 for i in answer["register"]}
        return F.SfmResult(tuple(size), K, poses, np.full((4, 3), float(n)), np.full(4, 0.5),
                           {i: (np.zeros((2, 2)), np.array([0, 1])) for i in poses})

    monkeypatch.setattr(F, "run", fake_run)
    monkeypatch.setattr(F, "_read", fake_read)
    monkeypatch.setattr(F, "colmap_executable", lambda: Path("colmap.exe"))
    monkeypatch.setattr(F, "tool_identity", lambda path: (str(path), 1, 1))
    monkeypatch.setattr(F, "tool_env", lambda: {})
    return tmp_path, ids, calls, answer


def test_unchanged_second_pass_is_reused_bit_identical(work):
    path, ids, calls, _ = work
    first, keep = _first(ids), ids[:6]
    a = F.continue_solve(path, first, keep)
    assert a is not None and calls.count("mapper") == 1
    b = F.continue_solve(path, first, keep)
    assert calls.count("mapper") == 1                     # nothing ran again
    assert sorted(a.poses) == sorted(b.poses)
    assert all(np.array_equal(a.poses[i], b.poses[i]) for i in a.poses)
    assert np.array_equal(a.points, b.points) and a.stats == b.stats
    assert b.stats["second_pass"]["registered_again"] == 4
    # The saved files do not change on reuse.
    before = (path / "again" / "sfm.npz").read_bytes()
    F.continue_solve(path, first, keep)
    assert (path / "again" / "sfm.npz").read_bytes() == before


@pytest.mark.parametrize("change", ["keep", "first_pass", "model", "config", "images"])
def test_a_changed_input_solves_the_second_pass_again(work, change):
    path, ids, calls, _ = work
    first, keep, config = _first(ids), ids[:6], F.SfmConfig()
    a = F.continue_solve(path, first, keep, config=config)
    if change == "keep":
        keep = ids[:5]
    elif change == "first_pass":
        (path / "inputs.sha256").write_text("first-pass-b")
    elif change == "model":
        (path / "sparse" / "0" / "images.bin").write_bytes(b"model-b")
    elif change == "config":
        config = replace(config, min_num_matches=config.min_num_matches + 1)
    elif change == "images":
        (path / "images" / "f_000010.jpg").write_bytes(b"x")
    b = F.continue_solve(path, first, keep, config=config)
    assert calls.count("mapper") == 2
    assert not np.array_equal(a.points, b.points)


def test_a_second_pass_that_is_no_continuation_is_remembered(work):
    path, ids, calls, answer = work
    answer["register"] = ids[2:]                          # the trusted views 0 and 1 are lost: not a continuation
    first, keep = _first(ids), ids[:6]
    assert F.continue_solve(path, first, keep) is None
    assert F.continue_solve(path, first, keep) is None
    assert calls.count("mapper") == 1
