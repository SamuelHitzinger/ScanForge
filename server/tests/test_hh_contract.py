"""Pose back-end output contract (plan §3, IMPL §6) and E1 pose metrics: poses.json round
trip and validation, COLMAP export / import with the 0.5 px origin shift, the reprojection
adapter check, and the similarity alignment fitted on calibration frames only."""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess

import numpy as np
import pytest

from scanforge_server.handheld.poses import contract as pc
from scanforge_server.handheld.poses import metrics as pm
from scanforge_server.handheld.poses.contract import Component, FramePose, Points, PoseContractError, PoseResult
from scanforge_server.pipeline.colmap_model import qvec_to_rotmat, read_model

slow = pytest.mark.skipif(os.environ.get("SCANFORGE_SLOW") != "1", reason="slow")

W, H = 640, 480
K9 = [512.25, 0.0, 317.125, 0.0, 509.75, 243.375, 0.0, 0.0, 1.0]


# ----------------------------------------------------------------------------- synthetic scenes

def rot(axis, deg) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a /= np.linalg.norm(a)
    x = math.radians(deg)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(x) * Kx + (1 - math.cos(x)) * Kx @ Kx


def look_at(C, target=(0.0, 0.0, 0.0), roll_deg=0.0) -> np.ndarray:
    """T_CO of an OpenCV camera at object-frame position C looking at target (object z up)."""
    C = np.asarray(C, dtype=float)
    z = np.asarray(target, dtype=float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = rot([0, 0, 1], roll_deg) @ np.stack([x, y, z])
    return pc.rigid(R, -R @ C)


def orbit(n: int, seed: int = 0, radius: float = 0.3) -> dict[int, np.ndarray]:
    """GT poses (metres) of a camera circling the object at varying height and roll."""
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n):
        az = 2 * math.pi * i / n
        el = math.radians(rng.uniform(-30, 50))
        C = radius * np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
        out[i] = look_at(C, rng.normal(0, 0.01, 3), rng.uniform(-20, 20))
    return out


def project(T, P):
    K = np.array(K9).reshape(3, 3)
    Xc = P @ T[:3, :3].T + T[:3, 3]
    return np.stack([K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2], K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]], 1)


def make_result(n: int = 24) -> PoseResult:
    """Frames 0-15 in component 0, 16-19 in component 1, 20-23 invalid (22 keeps its pose)."""
    gt = orbit(n)
    frames = []
    for i in range(n):
        if i < 16:
            frames.append(FramePose(i, 0, True, gt[i], {"inliers": 100 + i, "reproj_px": 0.5}))
        elif i < 20:
            frames.append(FramePose(i, 1, True, gt[i], {"inliers": 50}))
        elif i == 22:
            frames.append(FramePose(i, 0, False, gt[i], {"rejected": "reproj_px"}))
        else:
            frames.append(FramePose(i))
    return PoseResult(pc.backend_block("colmap_masked", "COLMAP 4.2.1", {"mapper": {"min_inliers": 15}, "masks": True}),
                      "model", "similarity", {"width": W, "height": H, "K": list(K9), "model": "PINHOLE"},
                      [Component(0, 16, 300), Component(1, 4, 0)], frames,
                      {"file": "points.ply", "units": "model"})


def make_points(result: PoseResult, n: int = 60, seed: int = 1) -> Points:
    rng = np.random.default_rng(seed)
    P = rng.uniform(-0.04, 0.04, (n, 3))
    tracks = []
    for j in range(n):
        ids = rng.choice([f.id for f in result.component_frames(0)], size=int(rng.integers(2, 7)), replace=False)
        ids = sorted(int(i) for i in ids) + ([17] if j % 5 == 0 else [])   # 17: other component, dropped
        tracks.append([(i, *project(result.frame(i).T_CO, P[j:j + 1])[0]) for i in ids])
    return Points(P, tracks, rng.integers(0, 256, (n, 3)).astype(np.uint8))


# ----------------------------------------------------------------------------- poses.json

def test_config_hash_is_canonical():
    a = {"b": [1, 2.5, {"y": True, "x": None}], "a": "é", "c": (1, 2)}
    b = {"c": [1, 2], "a": "é", "b": [1, 2.5, {"x": None, "y": True}]}
    assert pc.config_hash(a) == pc.config_hash(b)
    assert pc.config_hash({"k": np.float64(0.25), "n": np.int64(3)}) == pc.config_hash({"k": 0.25, "n": 3})
    assert pc.config_hash({"k": 0.25}) != pc.config_hash({"k": 0.2500001})
    assert len(pc.config_hash({})) == 64
    with pytest.raises(ValueError):
        pc.config_hash({"k": float("nan")})
    block = pc.backend_block("x", "1", {"t": (1, 2), "f": np.float32(0.1)})
    assert block["config"] == {"f": float(np.float32(0.1)), "t": [1, 2]}
    assert block["config_hash"] == pc.config_hash(json.loads(json.dumps(block["config"])))


def test_round_trip(tmp_path):
    r = make_result()
    r.frames[3].diagnostics["reproj_px"] = float("nan")       # becomes null, file stays strict JSON
    r.frames[4].diagnostics["arr"] = np.array([1.5, 2.0], dtype=np.float32)
    path = r.write(tmp_path / "poses" / "colmap_masked" / "poses.json")
    text = path.read_text(encoding="utf-8")
    data = json.loads(text, parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))
    assert data["format"] == "scanforge-poses" and data["version"] == 1
    assert set(data) == {"format", "version", "backend", "units", "scale_status", "intrinsics", "components",
                         "frames", "geometry"}
    assert set(data["frames"][0]) == {"id", "component", "valid", "T_CO", "diagnostics"}
    assert len(data["frames"][0]["T_CO"]) == 16 and data["frames"][20]["T_CO"] is None
    back = PoseResult.read(path)
    assert back.to_dict() == json.loads(text)
    assert back.frame(3).diagnostics["reproj_px"] is None
    assert back.frame(4).diagnostics["arr"] == [1.5, 2.0]
    for f in r.frames:
        g = back.frame(f.id)
        assert (g.component, g.valid) == (f.component, f.valid)
        assert (f.T_CO is None and g.T_CO is None) or np.array_equal(f.T_CO, g.T_CO)   # exact, row-major
    np.testing.assert_array_equal(back.frame(5).T_CO.reshape(-1), np.asarray(data["frames"][5]["T_CO"]))
    assert back.write(tmp_path / "again.json").read_text(encoding="utf-8") == text
    assert not list(tmp_path.rglob("*.tmp"))


def test_component_frames_and_recount():
    r = make_result()
    assert [f.id for f in r.component_frames(0)] == list(range(16))     # 22 is invalid
    assert [f.id for f in r.component_frames(1)] == [16, 17, 18, 19]
    assert r.component_frames(5) == []
    r.components[0].frames = 0
    r.recount()
    assert [c.frames for c in r.components] == [16, 4]
    np.testing.assert_allclose(r.K, np.array(K9).reshape(3, 3))
    assert pm.largest_component(r) == 0


def _mutate(path, value):
    def f(d):
        node = d
        for k in path[:-1]:
            node = node[k]
        if value is _DEL:
            del node[path[-1]]
        else:
            node[path[-1]] = value(node[path[-1]]) if callable(value) else value
    return f


_DEL = object()
_EYE = [float(v) for v in np.eye(4).reshape(-1)]


def _scaled(T):
    T = list(T)
    T[0] *= 1.01
    return T


def _reflected(T):
    T = np.asarray(T).reshape(4, 4).copy()
    T[:3, 0] *= -1
    return T.reshape(-1).tolist()


def _dup_frame(d):
    d["frames"].append(copy.deepcopy(d["frames"][20]))


def _dup_component(d):
    d["components"].append({"id": 0, "frames": 0, "points": 0})


BAD = [
    ("duplicate frame id 20", _dup_frame),
    ("frame 2: T_CO is not a rigid transform (rotation is not orthonormal)", _mutate(["frames", 2, "T_CO"], _scaled)),
    ("frame 2: T_CO is not a rigid transform (rotation has det -1", _mutate(["frames", 2, "T_CO"], _reflected)),
    ("last row is not 0 0 0 1", _mutate(["frames", 2, "T_CO"], lambda T: T[:12] + [0.0, 0.0, 0.1, 1.0])),
    ("non-finite", _mutate(["frames", 2, "T_CO"], lambda T: [float("nan")] + T[1:])),
    ("shape (15,)", _mutate(["frames", 2, "T_CO"], lambda T: T[:15])),
    ("frame 2: valid frame without T_CO", _mutate(["frames", 2, "T_CO"], None)),
    ("frame 2: valid frame without a component", _mutate(["frames", 2, "component"], None)),
    ("frame 22: unknown component 7", _mutate(["frames", 22, "component"], 7)),
    ("component 0: frames 16 but 15 valid frames", _mutate(["frames", 2, "valid"], False)),
    ("frame 2: valid must be true/false", _mutate(["frames", 2, "valid"], 1)),
    ("duplicate component ids", _dup_component),
    ("component 1: frames 5 but 4", _mutate(["components", 1, "frames"], 5)),
    ("units 'mm' not in", _mutate(["units"], "mm")),
    ("scale_status 'scaled' not in", _mutate(["scale_status"], "scaled")),
    ("scale_status 'metric' needs units 'm'", _mutate(["scale_status"], "metric")),
    ("intrinsics missing", _mutate(["intrinsics"], None)),
    ("intrinsics.width must be a positive integer", _mutate(["intrinsics", "width"], _DEL)),
    ("intrinsics.height must be a positive integer", _mutate(["intrinsics", "height"], 0)),
    ("intrinsics.model must be 'PINHOLE'", _mutate(["intrinsics", "model"], "OPENCV")),
    ("intrinsics.K must be 9 finite numbers", _mutate(["intrinsics", "K"], [1.0, 2.0])),
    ("intrinsics.K must be [fx, 0, cx", _mutate(["intrinsics", "K", 1], 0.5)),
    ("intrinsics.K must be [fx, 0, cx", _mutate(["intrinsics", "K", 0], -500.0)),
    ("backend.config_hash does not match", _mutate(["backend", "config", "masks"], False)),
    ("backend.name missing", _mutate(["backend", "name"], "")),
    ("backend.version missing", _mutate(["backend", "version"], _DEL)),
    ("geometry.file must be a relative path", _mutate(["geometry", "file"], "../points.ply")),
    ("geometry.file must be a relative path", _mutate(["geometry", "file"], "C:/x/points.ply")),
    ("geometry.units 'cm' not in", _mutate(["geometry", "units"], "cm")),
    ("geometry.file missing", _mutate(["geometry"], {"units": "model"})),
]


@pytest.mark.parametrize("expected,mutate", BAD, ids=[b[0][:40] for b in BAD])
def test_validation_failures(tmp_path, expected, mutate):
    d = make_result().to_dict()
    mutate(d)
    path = tmp_path / "poses.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(PoseContractError) as e:
        PoseResult.read(path)
    assert expected in str(e.value)


def test_valid_variants_pass():
    r = make_result()
    r.validate()
    r.units, r.scale_status = "m", "metric"
    r.geometry = None
    r.validate()
    r.units, r.scale_status = "m", "unknown"          # metres but not trusted: allowed
    r.validate()
    PoseResult(pc.backend_block("bundlesdf", "", {}), "model", "unknown",
               {"width": 8, "height": 6, "K": [5, 0, 3.5, 0, 5, 2.5, 0, 0, 1], "model": "PINHOLE"}).validate()


def test_read_rejects_other_formats(tmp_path):
    d = make_result().to_dict()
    for key, value, msg in [("format", "scanforge-rgbd", "not a scanforge-poses file"),
                            ("version", 2, "unsupported scanforge-poses version 2")]:
        bad = dict(d, **{key: value})
        (tmp_path / "p.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(PoseContractError, match=msg):
            PoseResult.read(tmp_path / "p.json")
    (tmp_path / "p.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(PoseContractError, match="cannot read"):
        PoseResult.read(tmp_path / "p.json")
    del d["frames"][0]["valid"]
    with pytest.raises(PoseContractError, match="malformed"):
        PoseResult.from_dict(d)


def test_write_refuses_invalid(tmp_path):
    r = make_result()
    r.frames[0].T_CO = r.frames[0].T_CO * 2
    with pytest.raises(PoseContractError, match="frame 0"):
        r.write(tmp_path / "poses.json")
    assert not (tmp_path / "poses.json").exists()


def test_rigid_helpers():
    T = orbit(3)[1]
    assert pc.rigid_problem(T) is None
    noisy = T.copy()
    noisy[:3, :3] += 1e-4
    assert pc.rigid_problem(noisy) is not None
    assert pc.rigid_problem(pc.orthonormalize(noisy)) is None
    assert pc.frame_name(12) == "f_000012.jpg"
    assert pc.parse_frame_name("f_000012.jpg") == 12 and pc.parse_frame_name("sub/f_1234567.png") == 1234567
    assert pc.parse_frame_name("frame_12.jpg") is None


@pytest.mark.parametrize("R", [np.eye(3), rot([1, 0, 0], 180), rot([0, 1, 0], 180), rot([0, 0, 1], 180),
                               rot([1, 1, 0], 180), rot([1, 2, 3], 179.999), rot([3, -1, 2], 37), rot([0, 0, 1], -90)])
def test_quaternion_round_trip(R):
    q = pc.rotmat_to_qvec(R)
    assert q[0] >= 0 and abs(np.linalg.norm(q) - 1) < 1e-15
    np.testing.assert_allclose(qvec_to_rotmat(q), R, atol=1e-14)


# ----------------------------------------------------------------------------- COLMAP export / import

def test_colmap_export_read_back(tmp_path):
    r = make_result()
    pts = make_points(r)
    out = r.to_colmap(0, tmp_path / "colmap" / "0", pts)
    m = read_model(out)
    assert list(m.cameras) == [1]
    cam = m.cameras[1]
    assert (cam.model, cam.width, cam.height) == ("PINHOLE", W, H)
    np.testing.assert_array_equal(cam.params, [K9[0], K9[4], K9[2] + 0.5, K9[5] + 0.5])   # corner origin
    assert sorted(im.name for im in m.images.values()) == [f"f_{i:06d}.jpg" for i in range(16)]
    for im in m.images.values():
        f = r.frame(pc.parse_frame_name(im.name))
        assert im.id == f.id + 1 and im.camera_id == 1
        np.testing.assert_allclose(im.R, f.R, atol=1e-14)
        np.testing.assert_array_equal(im.tvec, f.t)
    # points: every observation in component 0 survives (+0.5), the component-1 one is dropped
    assert len(m.points) == len(pts.xyz)
    for j, p in enumerate(sorted(m.points.values(), key=lambda p: p.id)):
        np.testing.assert_array_equal(p.xyz, pts.xyz[j])
        np.testing.assert_array_equal(p.rgb, pts.rgb[j])
        assert p.error < 1e-9                           # computed from the native poses
        want = sorted((i, x, y) for i, x, y in pts.tracks[j] if i < 16)
        got = []
        for iid, idx in zip(p.image_ids, p.point2D_idxs):
            im = m.images[int(iid)]
            assert im.point3D_ids[idx] == p.id
            got.append((int(iid) - 1, im.xys[idx][0] - 0.5, im.xys[idx][1] - 0.5))
        assert [g[0] for g in sorted(got)] == [w[0] for w in want]
        np.testing.assert_allclose([g[1:] for g in sorted(got)], [w[1:] for w in want], atol=1e-9)
    # COLMAP's own projection of the points lands on the exported observations
    for im in m.images.values():
        has = im.point3D_ids >= 0
        P = np.array([m.points[int(i)].xyz for i in im.point3D_ids[has]])
        px, z = m.project(im, P)
        assert (z > 0).all() and np.abs(px - im.xys[has]).max() < 1e-9


def test_pixel_origin_shift_on_the_optical_axis(tmp_path):
    r = make_result()
    f = r.frame(0)
    P = (np.linalg.inv(f.T_CO) @ [0.0, 0.0, 0.25, 1.0])[:3].reshape(1, 3)   # on frame 0's optical axis
    m = read_model(r.to_colmap(0, tmp_path / "m"))
    px, _ = m.project(m.images[1], P)
    np.testing.assert_allclose(px[0], [K9[2] + 0.5, K9[5] + 0.5], atol=1e-9)
    np.testing.assert_allclose(project(f.T_CO, P)[0], [K9[2], K9[5]], atol=1e-9)


def test_export_without_points_and_empty_component(tmp_path):
    r = make_result()
    out = r.to_colmap(1, tmp_path / "c1")
    m = read_model(out)
    assert sorted(im.id for im in m.images.values()) == [17, 18, 19, 20] and not m.points
    assert all(len(im.xys) == 0 for im in m.images.values())
    r.frames.append(FramePose(30))
    r.components.append(Component(2, 0, 0))
    with pytest.raises(PoseContractError, match="component 2 has no valid frames"):
        r.to_colmap(2, tmp_path / "c2")


def test_colmap_round_trip_poses_and_points(tmp_path):
    r = make_result()
    pts = make_points(r)
    r.to_colmap(0, tmp_path / "0", pts)
    r.to_colmap(1, tmp_path / "1")
    back = pc.from_colmap([tmp_path / "0", tmp_path / "1"], None,
                          {"name": "colmap_masked", "version": "COLMAP 4.2.1", "config": {"a": 1}},
                          frame_ids=range(24), intrinsics=r.intrinsics)
    assert back.backend["config_hash"] == pc.config_hash({"a": 1})
    assert [(c.id, c.frames, c.points) for c in back.components] == [(0, 16, len(pts.xyz)), (1, 4, 0)]
    np.testing.assert_allclose(back.intrinsics["K"], K9, atol=1e-12)
    assert len(back.frames) == 24
    for f in r.frames:
        g = back.frame(f.id)
        if f.valid:
            assert g.valid and g.component == f.component
            np.testing.assert_allclose(g.T_CO, f.T_CO, atol=1e-14)
        else:
            assert not g.valid and g.component is None and g.T_CO is None
    n_obs = {i: sum(1 for t in pts.tracks for fid, _, _ in t if fid == i) for i in range(16)}
    for i in range(16):
        d = back.frame(i).diagnostics
        assert d["inliers"] == n_obs[i] and d["colmap_image_id"] == i + 1
        assert d["reproj_px"] is None if not n_obs[i] else d["reproj_px"] < 1e-9
    # same object points reproject identically through both results
    P = np.random.default_rng(2).uniform(-0.05, 0.05, (40, 3))
    for i in range(20):
        np.testing.assert_allclose(project(back.frame(i).T_CO, P), project(r.frame(i).T_CO, P), atol=1e-9)
    # points come back with their tracks in our pixel convention
    got = pc.colmap_points(tmp_path / "0")
    np.testing.assert_array_equal(got.xyz, pts.xyz)
    np.testing.assert_array_equal(got.rgb, pts.rgb)
    for j in range(len(pts.xyz)):
        want = [(i, x, y) for i, x, y in pts.tracks[j] if i < 16]
        assert len(got.tracks[j]) == len(want)
        for (a, x, y), (b, u, v) in zip(sorted(got.tracks[j]), sorted(want)):
            assert a == b and abs(x - u) < 1e-9 and abs(y - v) < 1e-9


def test_from_colmap_overlap_and_errors(tmp_path):
    r = make_result()
    r.to_colmap(0, tmp_path / "0")
    r.to_colmap(1, tmp_path / "1")
    # COLMAP may register a frame in two models (Mapper.max_model_overlap): the larger one keeps it
    with open(tmp_path / "1" / "images.txt", "a", encoding="utf-8") as f:
        f.write("99 1 0 0 0 0 0 1 1 f_000003.jpg\n\n")
    info = {"name": "colmap_masked", "version": "4.2.1", "config": {}}
    back = pc.from_colmap([tmp_path / "0", tmp_path / "1"], {f"f_{i:06d}.jpg": i for i in range(24)}, info)
    f3 = back.frame(3)
    assert f3.component == 0 and f3.diagnostics["also_in"] == [1]
    np.testing.assert_allclose(f3.T_CO, r.frame(3).T_CO, atol=1e-14)
    assert [c.frames for c in back.components] == [16, 4]
    assert [f.id for f in back.frames] == list(range(20))       # no frame_ids: registered frames only

    with pytest.raises(PoseContractError, match="was not given"):
        pc.from_colmap([tmp_path / "0"], None, info, frame_ids=range(10))
    with pytest.raises(PoseContractError, match="is not a known frame"):
        pc.from_colmap([tmp_path / "0"], lambda name: None, info)
    other = dict(r.intrinsics, K=[K9[0] + 1e-3] + K9[1:])
    with pytest.raises(PoseContractError, match="differs"):
        pc.from_colmap([tmp_path / "0"], None, info, intrinsics=other)
    text = (tmp_path / "1" / "cameras.txt").read_text(encoding="utf-8")
    (tmp_path / "1" / "cameras.txt").write_text(text.replace(f"{K9[0]!r}", f"{K9[0] + 0.5!r}"), encoding="utf-8")
    with pytest.raises(PoseContractError, match="one camera"):
        pc.from_colmap([tmp_path / "0", tmp_path / "1"], None, info)
    (tmp_path / "1" / "cameras.txt").write_text("1 SIMPLE_RADIAL 640 480 500 320 240 0.01\n", encoding="utf-8")
    with pytest.raises(PoseContractError, match="distortion"):
        pc.from_colmap([tmp_path / "1"], None, info)
    with pytest.raises(PoseContractError, match="no registered images"):
        pc.from_colmap([], None, info)
    empty = pc.from_colmap([], None, info, frame_ids=[0, 1], intrinsics=r.intrinsics)
    assert not empty.components and [f.valid for f in empty.frames] == [False, False]


def test_reprojection_check(tmp_path):
    r = make_result()
    P = np.random.default_rng(3).uniform(-0.05, 0.05, (200, 3))
    rep = pc.reprojection_check(r, P, 0)
    assert rep["frames"] == 16 and rep["compared"] == 16 * 200 and rep["max_px"] <= 1e-6
    assert r.reprojection_check(P, 1)["frames"] == 4
    # an existing export is checked as written ...
    out = r.to_colmap(0, tmp_path / "m", make_points(r))
    assert pc.reprojection_check(r, P, 0, colmap_dir=out)["max_px"] <= 1e-6
    # ... so an exporter that forgot the 0.5 px shift fails it
    cams = (out / "cameras.txt").read_text(encoding="utf-8")
    (out / "cameras.txt").write_text(cams.replace(repr(K9[2] + 0.5), repr(K9[2])), encoding="utf-8")
    with pytest.raises(PoseContractError, match="differ by 0.5 px"):
        pc.reprojection_check(r, P, 0, colmap_dir=out)
    # a pose change of a micrometre is caught as well
    r.to_colmap(0, out)
    images = (out / "images.txt").read_text(encoding="utf-8").splitlines(keepends=True)
    i = next(k for k, ln in enumerate(images) if ln.startswith("1 "))
    e = images[i].split()
    e[5] = repr(float(e[5]) + 1e-6)
    images[i] = " ".join(e) + "\n"
    (out / "images.txt").write_text("".join(images), encoding="utf-8")
    with pytest.raises(PoseContractError, match="differ by"):
        pc.reprojection_check(r, P, 0, colmap_dir=out)
    with pytest.raises(PoseContractError, match="frames differ"):
        pc.reprojection_check(r, P, 1, colmap_dir=out)


@slow
def test_colmap_binary_accepts_export(tmp_path):
    """COLMAP itself reads our TXT model, converts it to BIN and back without changing it."""
    from scanforge_server.pipeline.tools import colmap_cmd
    r = make_result()
    txt = r.to_colmap(0, tmp_path / "txt", make_points(r))
    for src, dst, kind in [(txt, tmp_path / "bin", "BIN"), (tmp_path / "bin", tmp_path / "txt2", "TXT")]:
        dst.mkdir()
        cmd, env = colmap_cmd("model_converter", "--input_path", str(src), "--output_path", str(dst),
                              "--output_type", kind)
        subprocess.run(cmd, env=env, check=True, capture_output=True)
    P = np.random.default_rng(4).uniform(-0.05, 0.05, (100, 3))
    assert pc.reprojection_check(r, P, 0, colmap_dir=tmp_path / "txt2")["max_px"] <= 1e-6
    back = pc.from_colmap([tmp_path / "txt2"], None, {"name": "colmap_masked", "version": "", "config": {}})
    for f in r.component_frames(0):
        np.testing.assert_allclose(back.frame(f.id).T_CO, f.T_CO, atol=1e-12)
    assert len(pc.colmap_points(tmp_path / "txt2").xyz) == len(make_points(r).xyz)


# ----------------------------------------------------------------------------- metrics

def random_similarity(seed: int = 5, s: float = 3.7) -> pm.Similarity:
    rng = np.random.default_rng(seed)
    return pm.Similarity(s, rot(rng.normal(size=3), rng.uniform(20, 170)), rng.normal(0, 2.0, 3))


def estimate_from_gt(gt: dict, sim: pm.Similarity, *, invalid=(), component_of=None) -> PoseResult:
    """A back-end result whose object frame is sim(GT object frame)."""
    frames = []
    for i, G in sorted(gt.items()):
        if i in invalid:
            frames.append(FramePose(i))
        else:
            c = component_of(i) if component_of else 0
            frames.append(FramePose(i, c, True, pc.orthonormalize(sim.gt_to_est(G))))
    comps = sorted({f.component for f in frames if f.valid})
    r = PoseResult(pc.backend_block("test", "1", {}), "model", "similarity",
                   {"width": W, "height": H, "K": list(K9), "model": "PINHOLE"}, [Component(c) for c in comps], frames)
    r.recount()
    r.validate()
    return r


def test_umeyama_recovers_known_similarity():
    rng = np.random.default_rng(0)
    sim = random_similarity()
    X = rng.normal(size=(50, 3))
    fit = pm.umeyama(X, sim.apply(X))
    assert abs(fit.s - sim.s) < 1e-12
    np.testing.assert_allclose(fit.R, sim.R, atol=1e-12)
    np.testing.assert_allclose(fit.t, sim.t, atol=1e-11)
    # planar points: still a rotation (det +1), not a reflection
    Xp = X.copy()
    Xp[:, 2] = 0
    fit = pm.umeyama(Xp, sim.apply(Xp))
    assert abs(np.linalg.det(fit.R) - 1) < 1e-12
    np.testing.assert_allclose(fit.R, sim.R, atol=1e-12)
    # noise: close, not exact
    fit = pm.umeyama(X, sim.apply(X) + rng.normal(0, 1e-3, X.shape))
    assert abs(fit.s / sim.s - 1) < 1e-3 and pm.rotation_angle_deg(fit.R @ sim.R.T) < 0.05
    rigid = pm.umeyama(X, X @ sim.R.T + sim.t, with_scale=False)
    assert rigid.s == 1.0
    np.testing.assert_allclose(rigid.R, sim.R, atol=1e-12)
    with pytest.raises(ValueError):
        pm.umeyama(X[:2], X[:2])


def test_similarity_maps_poses_consistently():
    sim = random_similarity()
    G = orbit(5)[2]
    E = sim.gt_to_est(G)
    np.testing.assert_allclose(sim.est_to_gt(E), G, atol=1e-12)
    # estimated camera sees est-frame points exactly where the GT camera sees the GT points (scaled by s)
    X = np.random.default_rng(1).normal(0, 0.05, (10, 3))
    xc_gt = X @ G[:3, :3].T + G[:3, 3]
    xc_est = sim.apply(X) @ E[:3, :3].T + E[:3, 3]
    np.testing.assert_allclose(xc_est, sim.s * xc_gt, atol=1e-12)
    # camera centres map like object points
    np.testing.assert_allclose(pm.camera_centre(E), sim.apply(pm.camera_centre(G)), atol=1e-12)


def test_rotation_angle_precision():
    for deg in (0.0, 1e-7, 0.01, 1.0, 90.0, 179.9, 180.0):
        assert abs(pm.rotation_angle_deg(rot([1, 2, 3], deg)) - deg) < 1e-9


CALIB = list(range(0, 40, 4))
EVAL = [i for i in range(40) if i not in CALIB]


def test_pose_errors_perfect_data():
    gt = orbit(40, seed=3)
    sim = random_similarity()
    est = estimate_from_gt(gt, sim)
    rep = pm.pose_errors(est, gt, CALIB, EVAL)
    a = rep["alignment"]
    assert a["method"] == "umeyama" and a["calib_frames"] == len(CALIB)
    assert abs(a["scale"] - sim.s) < 1e-9 and abs(a["gt_units_per_est_unit"] - 1 / sim.s) < 1e-9
    np.testing.assert_allclose(a["R"], sim.R, atol=1e-9)
    np.testing.assert_allclose(a["t"], sim.t, atol=1e-9)
    s = rep["summary"]
    assert s["eval_frames"] == len(EVAL) and s["registration_share"] == 1.0
    assert s["rot_deg"]["max"] < 1e-6 and s["trans_mm"]["max"] < 1e-6 and s["centre_mm"]["max"] < 1e-6
    assert [r["id"] for r in rep["frames"]] == EVAL
    json.dumps(rep)                                                         # report-ready


def test_pose_errors_on_perturbed_frames():
    gt = orbit(40, seed=3)
    sim = random_similarity()
    rng = np.random.default_rng(7)
    expected, pert = {}, dict(gt)
    for i in EVAL:                                   # calibration frames stay exact
        D = pc.rigid(rot(rng.normal(size=3), rng.uniform(0.1, 3.0)), rng.normal(0, 0.002, 3))
        pert[i] = D @ gt[i]                          # known error in the (metric) camera frame
        expected[i] = (pm.rotation_angle_deg(D[:3, :3]),
                       np.linalg.norm((D[:3, :3] - np.eye(3)) @ gt[i][:3, 3] + D[:3, 3]) * 1000,
                       np.linalg.norm(pm.camera_centre(pert[i]) - pm.camera_centre(gt[i])) * 1000)
    est = estimate_from_gt(pert, sim)
    rep = pm.pose_errors(est, gt, CALIB, EVAL)
    assert abs(rep["alignment"]["scale"] - sim.s) < 1e-9                    # fitted on calibration frames only
    for row in rep["frames"]:
        r, t, c = expected[row["id"]]
        assert abs(row["rot_deg"] - r) < 1e-7
        assert abs(row["trans_mm"] - t) < 1e-6
        assert abs(row["centre_mm"] - c) < 1e-6
    assert abs(rep["summary"]["rot_deg"]["median"] - np.median([e[0] for e in expected.values()])) < 1e-7
    # evaluating on the perturbed frames themselves would be a different, leaky alignment
    with pytest.raises(ValueError, match="overlap"):
        pm.pose_errors(est, gt, CALIB + EVAL[:3], EVAL)


def test_pose_errors_with_noise_match_oracle_alignment():
    """With noisy calibration frames the fitted alignment is close to the true one, so the
    reported errors stay close to the errors under the true similarity."""
    gt = orbit(60, seed=4)
    sim = random_similarity(seed=8, s=0.42)
    rng = np.random.default_rng(9)
    noisy = {i: pc.rigid(rot(rng.normal(size=3), abs(rng.normal(0, 0.15))), rng.normal(0, 0.0005, 3)) @ G
             for i, G in gt.items()}
    calib = list(range(0, 60, 3))
    evals = [i for i in range(60) if i not in calib]
    est = estimate_from_gt(noisy, sim)
    rep = pm.pose_errors(est, gt, calib, evals)
    assert abs(rep["alignment"]["scale"] / sim.s - 1) < 5e-3
    assert pm.rotation_angle_deg(np.array(rep["alignment"]["R"]) @ sim.R.T) < 0.15
    oracle = [pm._errors(sim.est_to_gt(est.frame(i).T_CO), gt[i], 1000.0) for i in evals]
    s = rep["summary"]
    assert abs(s["rot_deg"]["median"] - np.median([o["rot_deg"] for o in oracle])) < 0.08
    assert abs(s["trans_mm"]["median"] - np.median([o["trans_mm"] for o in oracle])) < 0.3
    assert 0.05 < s["rot_deg"]["median"] < 0.5 and 0.2 < s["trans_mm"]["median"] < 3.0
    assert rep["alignment"]["residual"]["trans_mm"]["median"] > 0


def test_pose_errors_collinear_calibration_uses_rotations():
    gt = {i: look_at([0.3, -0.1 + 0.02 * i, 0.05]) for i in range(12)}     # centres on a line
    sim = random_similarity()
    est = estimate_from_gt(gt, sim)
    rep = pm.pose_errors(est, gt, [0, 3, 6, 9], [1, 2, 4, 5, 7, 8, 10, 11])
    assert rep["alignment"]["method"] == "rotations (calibration centres collinear)"
    assert abs(rep["alignment"]["scale"] - sim.s) < 1e-9
    assert rep["summary"]["rot_deg"]["max"] < 1e-6 and rep["summary"]["trans_mm"]["max"] < 1e-6
    rep = pm.pose_errors(est, gt, [0, 3, 6, 9], [1, 2], method="rotations")
    assert rep["alignment"]["method"] == "rotations" and rep["summary"]["trans_mm"]["max"] < 1e-6
    with pytest.raises(ValueError, match="unobservable"):
        pm.pose_errors(estimate_from_gt({0: gt[0], 1: gt[0], 2: gt[2]}, sim), {0: gt[0], 1: gt[0], 2: gt[2]},
                       [0, 1], [2])


def test_pose_errors_rigid_for_metric_results():
    gt = orbit(20, seed=1)
    sim = random_similarity(s=1.0)
    rep = pm.pose_errors(estimate_from_gt(gt, sim), gt, [0, 5, 10, 15], [1, 2, 3], with_scale=False)
    assert rep["alignment"]["scale"] == 1.0 and rep["summary"]["trans_mm"]["max"] < 1e-6
    # a 1 % scale error is visible when the scale is not fitted
    est = estimate_from_gt(gt, pm.Similarity(1.01, sim.R, sim.t))
    rep = pm.pose_errors(est, gt, [0, 5, 10, 15], [1, 2, 3], with_scale=False)
    assert rep["summary"]["trans_mm"]["median"] > 1.0


def test_registration_share_and_components():
    gt = orbit(30, seed=2)
    sim = random_similarity()
    est = estimate_from_gt(gt, sim, invalid={5, 6, 25}, component_of=lambda i: 1 if 20 <= i < 24 else 0)
    evals = [i for i in range(30) if i % 3]
    calib = [i for i in range(30) if not i % 3]
    assert pm.largest_component(est) == 0
    share = pm.registration_share(est, evals)
    registered = [i for i in evals if i not in {5, 6, 25} and not 20 <= i < 24]
    assert share == len(registered) / len(evals)
    assert pm.registration_share(est, evals, component=1) == sum(1 for i in evals if 20 <= i < 24) / len(evals)
    rep = pm.pose_errors(est, gt, calib, evals)
    assert rep["component"] == 0 and rep["summary"]["registration_share"] == share
    assert {r["id"] for r in rep["frames"] if not r["registered"]} == set(evals) - set(registered)
    assert rep["summary"]["rot_deg"]["max"] < 1e-6
    with pytest.raises(ValueError, match="no ground truth"):
        pm.pose_errors(est, {i: gt[i] for i in calib}, calib, evals)
    with pytest.raises(ValueError, match="no calibration frame"):
        pm.pose_errors(est, gt, [6, 21], evals)          # invalid / registered in component 1 only


def test_loop_consistency():
    gt = orbit(16, seed=6)
    sim = random_similarity()
    Rd = rot([0, 1, 0], 2.0)
    d = np.array([0.001, 0.0, 0.0])
    pert = dict(gt)
    pert[14] = pc.rigid(Rd, [0, 0, 0]) @ gt[14]        # 2 deg about camera 14's centre
    pert[15] = pc.rigid(np.eye(3), d) @ gt[15]          # 1 mm shift in camera 15's frame
    est = estimate_from_gt(pert, sim, invalid={8})

    def ref(i, j):                                     # independent relative motion i -> j, est units
        T = gt[j] @ np.linalg.inv(gt[i])
        T[:3, 3] *= sim.s
        return T

    rep = pm.loop_consistency(est, [(0, 1, ref(0, 1)), (3, 3), (0, 14, ref(0, 14)), (0, 15, ref(0, 15)),
                                    (0, 8, ref(0, 8))])
    assert rep["name"] == "loop consistency" and "not accuracy" in rep["note"]
    a, b, c, e, f = rep["pairs"]
    assert a["rot_deg"] < 1e-7 and a["trans"] < 1e-9
    assert b["rot_deg"] < 1e-9 and b["trans"] < 1e-12                       # same frame: identity
    t_rel = ref(0, 14)[:3, 3]
    assert abs(c["rot_deg"] - 2.0) < 1e-7
    assert abs(c["trans"] - np.linalg.norm((Rd - np.eye(3)) @ t_rel)) < 1e-9
    assert e["rot_deg"] < 1e-7 and abs(e["trans"] - sim.s * 0.001) < 1e-9   # result units
    C = np.array([pm.camera_centre(pert[i]) for i in range(16) if i != 8])
    spread = np.median(np.linalg.norm(C - C.mean(0), axis=1))
    assert abs(rep["length"] - sim.s * spread) < 1e-9
    assert abs(e["trans_rel"] - 0.001 / spread) < 1e-9                       # unit-free
    assert f == {"i": 0, "j": 8, "registered": False}
    assert rep["summary"]["evaluated"] == 4 and rep["summary"]["pairs"] == 5


def test_read_gt_poses(tmp_path):
    gt = orbit(3)
    (tmp_path / "poses.json").write_text(json.dumps({"frames": [{"id": i, "T_CO": T.reshape(-1).tolist()}
                                                                for i, T in gt.items()]}), encoding="utf-8")
    back = pm.read_gt_poses(tmp_path / "poses.json")
    assert set(back) == {0, 1, 2} and all(np.array_equal(back[i], gt[i]) for i in gt)
