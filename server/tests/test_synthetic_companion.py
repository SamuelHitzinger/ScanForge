"""Milestone 2 redesign fixtures in synthetic.py (docs/SCAN-MODES.md section 7): companion paths, styles, contact,
hidden spans and the continuous texture. Fast, CPU only."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from scanforge_server.handheld import synthetic as S


def _spec(**kw):
    return S.SceneSpec(**{"companion": "independent", **kw})


def _moved_mm(spec, u):
    """Largest displacement (mm) of the companion's box corners at scan fraction u against its rest pose."""
    half = np.asarray(S._companion_half(spec))
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    rest, now = S._companion_T(spec, "settle", 0.0), S._companion_T(spec, "scan", u)
    M = now @ np.linalg.inv(rest)
    rest_pts = corners @ rest[:3, :3].T + rest[:3, 3]
    return float(np.linalg.norm(rest_pts @ M[:3, :3].T + M[:3, 3] - rest_pts, axis=1).max() * 1000)


@pytest.mark.parametrize("path", S.COMPANION_PATHS)
def test_every_path_starts_at_rest_and_moves(path):
    spec = _spec(companion_path=path)
    assert _moved_mm(spec, 0.0) == pytest.approx(0.0, abs=1e-9)
    assert max(_moved_mm(spec, u) for u in np.linspace(0, 1, 41)) > 10.0


def test_rigid_companion_never_moves_whatever_the_path():
    spec = S.SceneSpec(companion="rigid", companion_path="knock")
    assert max(_moved_mm(spec, u) for u in np.linspace(0, 1, 11)) == 0.0


def test_return_ends_where_it_started_and_knock_only_moves_inside_its_window():
    assert _moved_mm(_spec(companion_path="return"), 1.0) == pytest.approx(0.0, abs=1e-6)
    knock = _spec(companion_path="knock", companion_window=(0.4, 0.6))
    assert _moved_mm(knock, 0.39) == 0.0
    assert _moved_mm(knock, 0.61) == pytest.approx(_moved_mm(knock, 1.0))
    assert _moved_mm(knock, 1.0) > 10.0


def test_excursion_goes_out_and_back_inside_its_window():
    spec = _spec(companion_path="excursion", companion_window=(0.3, 0.5))
    assert _moved_mm(spec, 0.29) == 0.0 and _moved_mm(spec, 0.51) == pytest.approx(0.0, abs=1e-9)
    assert _moved_mm(spec, 0.4) > 10.0


def test_turn_keeps_the_companion_centre_in_place():
    spec = _spec(companion_path="turn")
    assert np.allclose(S._companion_T(spec, "scan", 0.7)[:3, 3], S._companion_T(spec, "settle", 0.0)[:3, 3])


def test_the_first_fixture_motion_is_unchanged():
    spec = _spec(companion_motion=0.5)
    u, k = 0.3, 0.5
    T0 = S._T(t=[S._half(spec)[0] + 0.03 + S.COMPANION_HALF[0], 0.0, 0.0])
    want = T0 @ S._T(S._rot([0, 0, 1], 120.0 * k * u), [0.0, 0.04 * k * math.sin(math.pi * u), 0.0])
    assert np.array_equal(S._companion_T(spec, "scan", u), want)


@pytest.mark.parametrize("kw, message", [
    (dict(texture="glossy"), "texture"),
    (dict(companion_path="spin"), "companion_path"),
    (dict(companion_style="twin"), "companion_style"),
    (dict(companion_window=(0.6, 0.5)), "companion_window"),
    (dict(companion_gap=-0.01), "companion_gap"),
    (dict(companion_gap=0.0, companion_path="turn"), "only slide"),
    (dict(companion_hidden=((2.0, 1.0),)), "companion_hidden"),
])
def test_invalid_options_are_refused(kw, message):
    with pytest.raises(ValueError, match=message):
        S._validate_companion(_spec(**kw))


def test_continuous_texture_has_no_seam_at_a_box_edge():
    tex = S._continuous_tex(7, 70)
    p = np.array([[0.045, 0.01, 0.02], [0.045, 0.01, 0.02]])          # one point on the +x / +y edge region
    a = S._albedo(tex, p, np.array([1, 3]))                            # seen as two different faces
    assert np.array_equal(a[0], a[1])
    faces = {"kind": "faces", "colors": S._FACE_COLORS, "seed": 7, "freq": 70}
    b = S._albedo(faces, p, np.array([1, 3]))
    assert not np.array_equal(b[0], b[1])                              # the per-face texture does have one


def test_similar_companion_is_the_targets_twin_and_symmetric_is_a_plain_cylinder():
    twin = S._companion_prims(_spec(companion_style="similar", texture="continuous"))
    target = S._target_prims(_spec(texture="continuous"))
    assert [(p.kind, p.size, p.tex) for p in twin] == [(p.kind, p.size, p.tex) for p in target]
    assert all(p.label == S.COMPANION_LABEL and p.body == "companion" for p in twin)
    (sym,) = S._companion_prims(_spec(companion_style="symmetric"))
    assert sym.kind == "cylinder" and sym.tex["kind"] == "solid"
    v, f = S._companion_mesh(_spec(companion_style="symmetric", companion_path="slide"))
    import trimesh
    assert trimesh.Trimesh(v, f).is_watertight


def test_contact_companion_touches_the_target():
    spec = _spec(companion_gap=0.0, companion_path="slide")
    x = S._companion_T(spec, "settle", 0.0)[0, 3]
    assert x - S.COMPANION_HALF[0] == pytest.approx(S._half(spec)[0])


def test_render_writes_companion_poses_and_hides_the_companion(tmp_path):
    spec = S.SceneSpec(fps=10, companion="independent", companion_path="knock", companion_window=(0.0, 1.0),
                       companion_hidden=((1.6, 2.2),), texture="continuous")
    raw = S.render_raw(tmp_path / "raw", spec)
    meta = json.loads((raw / "meta.json").read_text())
    poses = json.loads((raw / "companion_poses.json").read_text())["frames"]
    assert len(poses) == len(meta["frames"]) and meta["texture"] == "continuous"
    assert meta["companion"]["companion_path"] == "knock" and meta["companion"]["companion_hidden"] == [[1.6, 2.2]]
    import cv2
    for f in meta["frames"]:
        inst = cv2.imread(str(raw / "instances" / f"f_{f['id']:06d}.png"), cv2.IMREAD_UNCHANGED)
        hidden = 1.6 <= f["id"] / spec.fps < 2.2
        assert f["companion_hidden"] == hidden
        if hidden:
            assert not (inst == 2).any()
    T_first = np.asarray(poses[0]["T_O_companion"]).reshape(4, 4)
    T_last = np.asarray(poses[-1]["T_O_companion"]).reshape(4, 4)
    assert not np.allclose(T_first, T_last)


def test_default_options_add_nothing_to_the_metadata(tmp_path):
    raw = S.render_raw(tmp_path / "raw", S.SceneSpec(fps=5, companion="rigid"))
    meta = json.loads((raw / "meta.json").read_text())
    assert "texture" not in meta
    assert set(meta["companion"]) == {"motion", "half_extents_m", "T_O_companion"}
    assert "companion_hidden" not in meta["frames"][0]
