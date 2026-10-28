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
    assert data["format"] == "scanforge-poses" and data["version"] == "1.1"
    assert set(data) == {"format", "version", "backend", "units", "scale_status", "intrinsics", "components",
                         "frames", "geometry", "revision", "joins"}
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
    d["components"].append(dict(d["components"][0], frames=0, points=0))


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
    r.components[0].geometry = None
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

# ----------------------------------------------------------------------------- v1.1 components


def test_v11_components_and_v1_migration(tmp_path):
    r = make_result()
    d = r.to_dict()
    assert d['version'] == '1.1'
    assert d['components'][0]['object_frame'] != d['components'][1]['object_frame']
    assert d['components'][0]['scale'] == {
        'status': 'similarity', 'provisional_meters_per_unit': None, 'uncertainty': None}
    assert d['components'][1]['geometry'] is None  # v1's geometry never belongs to every component
    d['version'] = 1
    d.pop('revision')
    d.pop('joins')
    for c in d['components']:
        for key in ('object_frame', 'geometry', 'scale', 'revision', 'diagnostics', 'units'):
            c.pop(key)
    path = tmp_path / 'legacy.json'
    path.write_text(json.dumps(d), encoding='utf-8')
    migrated = PoseResult.read(path)
    assert migrated.components[0].geometry == d['geometry']
    assert migrated.components[1].geometry is None
    assert migrated.revision is None
    migrated.validate()


def transition_result():
    r = make_result()
    r.components[0].diagnostics = {'transitions': {
        'events': [{'type': 'regrip', 'frame_range': [5, 7]}],
        'verified_connections': [{'frames': [4, 8], 'inliers': 32}],
        'splits': [{'frames': [15, 16], 'reason': 'insufficient overlap'}]}}
    r.components[0].geometry = {'file': 'c0/points.ply', 'units': 'model'}
    r.components[1].geometry = {'file': 'c1/points.ply', 'units': 'model'}
    r.components[0].scale = {'status': 'similarity', 'provisional_meters_per_unit': 0.1,
                             'uncertainty': 0.003}
    r.joins = [{'from': 0, 'to': 1, 'T': np.eye(4).reshape(-1).tolist(),
                'method': 'geometry', 'checks': {'inliers': 25}, 'accepted': False}]
    return r


def test_component_metadata_roundtrip(tmp_path):
    r = transition_result()
    back = PoseResult.read(r.write(tmp_path / 'poses.json'))
    assert back.components[0].diagnostics == r.components[0].diagnostics
    assert back.components[1].geometry == r.components[1].geometry
    assert back.components[0].scale == r.components[0].scale
    assert back.joins == r.joins


@pytest.mark.parametrize('path,value,message', [
    (['components', 1, 'object_frame'], 'object/0', 'object_frame'),
    (['components', 0, 'geometry', 'units'], 'mm', 'geometry.units'),
    (['components', 0, 'geometry', 'file'], '../escape.ply', 'relative path'),
    (['components', 0, 'scale', 'provisional_meters_per_unit'], -1, 'scale'),
    (['components', 0, 'scale', 'uncertainty'], float('inf'), 'scale'),
    (['components', 0, 'scale', 'status'], 'export-calibrated', 'scale'),
    (['components', 0, 'revision'], 'bad', 'revision'),
    (['revision'], 'bad', 'revision'),
    (['components', 0, 'diagnostics', 'transitions', 'events', 0, 'type'], 'unknown', 'event'),
    (['components', 0, 'diagnostics', 'transitions', 'events', 0, 'frame_range'], [7, 5], 'frame_range'),
    (['components', 0, 'diagnostics', 'transitions', 'events', 0, 'frame_range'], [5, 999], 'frame_range'),
    (['components', 0, 'diagnostics', 'transitions', 'verified_connections', 0, 'frames'], [4, 17], 'connection'),
    (['components', 0, 'diagnostics', 'transitions', 'verified_connections', 0, 'inliers'], 0, 'inliers'),
    (['components', 0, 'diagnostics', 'transitions', 'splits', 0, 'frames'], [14, 15], 'split'),
    (['joins', 0, 'to'], 99, 'join'),
    (['joins', 0, 'accepted'], 1, 'accepted'),
    (['joins', 0, 'T'], _reflected(_EYE), 'join'),
    (['joins', 0, 'T'], _EYE[:12] + [0, 1, 0, 1], 'join'),
])
def test_v11_validation(path, value, message):
    d = transition_result().to_dict()
    _mutate(path, value)(d)
    with pytest.raises(PoseContractError, match=message):
        PoseResult.from_dict(d).validate()


def test_missing_expected_frames_are_not_silently_accepted():
    r = make_result()
    r.validate(expected_frame_ids=range(24))
    with pytest.raises(PoseContractError, match='missing frames'):
        r.validate(expected_frame_ids=range(25))
    with pytest.raises(PoseContractError, match='unexpected frames'):
        r.validate(expected_frame_ids=range(23))


def test_gauge_change_preserves_points_poses_projections_and_joins(tmp_path):
    r = transition_result()
    pts = make_points(r)
    R, t, s = rot([1, 2, 3], 31), np.array([0.2, -0.1, 0.3]), 2.5
    changed, transformed = pc.change_gauge(r, 0, pts, scale=s, R=R, t=t, object_frame='changed')
    np.testing.assert_allclose(transformed.xyz, s * pts.xyz @ R.T + t)
    for f in r.frames:
        if f.component == 0 and f.T_CO is not None:
            np.testing.assert_allclose(project(changed.frame(f.id).T_CO, transformed.xyz),
                                       project(f.T_CO, pts.xyz), atol=1e-9)
        elif f.T_CO is not None:
            np.testing.assert_array_equal(changed.frame(f.id).T_CO, f.T_CO)
    assert changed.components[0].object_frame == 'changed'
    assert changed.components[0].geometry is None  # caller must write transformed geometry
    assert changed.components[1].geometry == r.components[1].geometry
    assert changed.components[0].scale['provisional_meters_per_unit'] == pytest.approx(0.04)
    assert changed.components[0].scale['uncertainty'] == pytest.approx(0.0012)
    J = np.asarray(changed.joins[0]['T']).reshape(4, 4)
    np.testing.assert_allclose(transformed.xyz @ J[:3, :3].T + J[:3, 3], pts.xyz, atol=1e-12)
    assert r.components[0].geometry is not None and r.components[0].object_frame != 'changed'
    changed.validate()
    assert pc.reprojection_check(changed, transformed.xyz, 0)['max_px'] < 1e-9


@pytest.mark.parametrize('kwargs', [{'scale': 0}, {'scale': -1}, {'scale': float('nan')},
                                    {'R': np.diag([-1, 1, 1])}, {'t': [0, 0, float('inf')]}])
def test_gauge_change_rejects_invalid_similarity(kwargs):
    with pytest.raises(PoseContractError):
        pc.change_gauge(make_result(), 0, np.zeros((2, 3)), **kwargs)

# ----------------------------------------------------------------------------- immutable revision layout


def publish(r, root, **kwargs):
    return pc.write_revision(r, root, input_fingerprint='input-sha',
                             model_revisions={'matcher': 'model-v1'}, code_version='code-v1', **kwargs)


def revision_result():
    r = make_result()
    r.geometry = None
    r.components[0].geometry = None
    return r


def test_revision_id_hashes_all_inputs_and_unambiguous_boundaries():
    import hashlib
    values = ['input', {'b': 2, 'a': 1}, {'model': 'v1'}, 'code', 'output']
    canonical = '["input",{"a":1,"b":2},{"model":"v1"},"code","output"]'
    assert pc.revision_id(*values) == hashlib.sha256(canonical.encode('ascii')).hexdigest()[:16]
    original = pc.revision_id(*values)
    for i, changed in enumerate(['input2', {'a': 1, 'b': 3}, {'model': 'v2'}, 'code2', 'output2']):
        changed_values = list(values)
        changed_values[i] = changed
        assert pc.revision_id(*changed_values) != original
    assert pc.revision_id('ab', {}, {}, 'c', 'd') != pc.revision_id('a', {}, {}, 'bc', 'd')


def test_revision_publication_idempotent_and_selected_is_pinned(tmp_path):
    root, r = tmp_path / 'poses', revision_result()
    path = publish(r, root)
    first = r.revision
    assert path == root / 'colmap_masked' / first / 'poses.json'
    assert len(first) == 16 and all(c.revision == first for c in r.components)
    before = path.read_bytes()
    assert pc.read_revision(root, 'colmap_masked').revision == first
    assert json.loads((path.parent.parent / 'current.json').read_text()) == {'revision': first}
    selected_path = pc.write_selected(root, 'colmap_masked', first, 0, pass_number=1, manual=True)
    assert json.loads(selected_path.read_text()) == {'backend': 'colmap_masked', 'revision': first,
                                                     'component': 0, 'pass': 1, 'manual': True}
    assert publish(r, root) == path
    assert path.read_bytes() == before
    r.frame(0).diagnostics['new'] = 'result changed'
    new_path = publish(r, root)
    assert r.revision != first and new_path != path
    assert pc.read_revision(root, 'colmap_masked').revision == r.revision
    assert pc.resolve_selected(root).revision == first
    assert pc.read_selected(root)['manual'] is True
    assert PoseResult.read(root / 'colmap_masked' / 'poses.json').revision == r.revision
    assert path.read_bytes() == before
    assert not list(root.rglob('*.tmp'))


def test_revision_snapshots_geometry_and_changes_with_artifact_bytes(tmp_path):
    root, r = tmp_path / 'poses', revision_result()
    geom = tmp_path / 'points.ply'
    geom.write_bytes(b'first geometry')
    r.components[0].geometry = {'file': 'c0/points.ply', 'units': 'model'}
    first = publish(r, root, artifacts={'c0/points.ply': geom})
    assert (first.parent / 'c0/points.ply').read_bytes() == b'first geometry'
    compatibility = PoseResult.read(root / 'colmap_masked/poses.json')
    assert compatibility.components[0].geometry['file'] == r.revision + '/c0/points.ply'
    geom.write_bytes(b'second geometry')
    second = publish(r, root, artifacts={'c0/points.ply': geom})
    assert second != first
    assert (first.parent / 'c0/points.ply').read_bytes() == b'first geometry'
    assert pc.read_revision(root, 'colmap_masked', first.parent.name).revision == first.parent.name
    (second.parent / 'c0/points.ply').write_bytes(b'tampered')
    with pytest.raises(PoseContractError, match='digest|hash'):
        pc.read_revision(root, 'colmap_masked', second.parent.name)


def test_missing_geometry_fails_before_publication(tmp_path):
    r = revision_result()
    r.components[0].geometry = {'file': 'missing.ply', 'units': 'model'}
    with pytest.raises(PoseContractError, match='geometry|artifact'):
        publish(r, tmp_path / 'poses')
    assert r.revision is None
    assert not list(tmp_path.rglob('current.json'))


def test_revision_prunes_old_runs_but_preserves_selection(tmp_path):
    root, r, paths = tmp_path / 'poses', revision_result(), []
    for n in range(6):
        r.frames[0].diagnostics['run'] = n
        paths.append(publish(r, root))
        if n == 0:
            pc.write_selected(root, 'colmap_masked', r.revision, 0)
    assert paths[0].exists() and not paths[1].exists() and not paths[2].exists()
    assert all(p.exists() for p in paths[3:])
    assert pc.resolve_selected(root).revision == paths[0].parent.name


def test_legacy_read_and_selected_pointer_compatibility(tmp_path):
    root = tmp_path / 'poses'
    r = revision_result()
    r.write(root / 'colmap_masked/poses.json')
    (root / 'selected.json').write_text(json.dumps({'backend': 'colmap_masked', 'component': 1, 'pass': 1}))
    assert pc.read_revision(root, 'colmap_masked').revision is None
    assert pc.resolve_selected(root).component(1).frames == 4
    assert pc.read_selected(root) == {'backend': 'colmap_masked', 'revision': None,
                                     'component': 1, 'pass': 1, 'manual': False}
    # An explicit nonexistent revision MUST NOT silently fall back to a legacy/current result.
    (root / 'selected.json').write_text(json.dumps({'backend': 'colmap_masked', 'revision': '0' * 16,
                                                   'component': 1, 'pass': 1, 'manual': False}))
    with pytest.raises(PoseContractError):
        pc.resolve_selected(root)


@pytest.mark.parametrize('backend,revision,component,kwargs', [
    ('../outside', '0' * 16, 0, {}), ('colmap_masked', '../outside', 0, {}),
    ('colmap_masked', '0' * 16, 99, {}), ('colmap_masked', '0' * 16, 0, {'pass_number': 3}),
    ('colmap_masked', '0' * 16, 0, {'manual': 1}),
])
def test_selected_rejects_invalid_references(tmp_path, backend, revision, component, kwargs):
    root, r = tmp_path / 'poses', revision_result()
    publish(r, root)
    if revision == '0' * 16:
        revision = r.revision
    with pytest.raises(PoseContractError):
        pc.write_selected(root, backend, revision, component, **kwargs)
    assert not (root / 'selected.json').exists()


def test_revision_refuses_mutated_pose_json_and_path_traversal(tmp_path):
    root, r = tmp_path / 'poses', revision_result()
    path = publish(r, root)
    d = json.loads(path.read_text())
    d['frames'][0]['diagnostics']['tampered'] = True
    path.write_text(json.dumps(d))
    with pytest.raises(PoseContractError, match='digest|hash'):
        pc.read_revision(root, 'colmap_masked', r.revision)
    with pytest.raises(PoseContractError):
        publish(revision_result(), root, artifacts={'../escape.ply': path})
    assert not (tmp_path / 'escape.ply').exists()

# ----------------------------------------------------------------------------- E1 transitions


def transition_eval(est, gt, events=None, **kwargs):
    if events is None:
        events = [{'type': 'regrip', 'frame_range': [8, 10], 'window': [6, 12], 'post_range': [11, 19]}]
    return pm.transition_metrics(est, gt, events, [0, 1, 2, 3, 4], range(5, 20),
                                 rot_threshold_deg=1.0, trans_threshold_mm=2.0, **kwargs)


def test_transition_metrics_fixed_pre_event_alignment_detects_wrong_join():
    gt = orbit(20, seed=52)
    est = estimate_from_gt(gt, random_similarity())
    # The second segment is internally perfect but in a DIFFERENT object gauge. Realigning
    # per segment would erase this 20 mm wrong join. One pre-event alignment must expose it.
    second_gauge = pm.Similarity(1.0, np.eye(3), np.array([0.02, 0, 0]))
    for f in est.frames:
        if f.id > 10:
            f.T_CO = second_gauge.gt_to_est(f.T_CO)
    report = transition_eval(est, gt)
    assert report['alignment']['calib_ids'] == [0, 1, 2, 3, 4]
    assert report['summary']['transition_window_registration_share'] == 1.0
    assert report['events'][0]['wrong_join'] is True
    assert report['events'][0]['wrong_join_frames'] == list(range(11, 20))
    assert report['summary']['wrong_joins'] == 1
    assert report['events'][0]['post_event']['trans_mm']['p99'] > 2
    assert report['summary']['pose_error_tails']['trans_mm']['max'] > 2
    assert report['summary']['pose_error_tails']['trans_mm']['p90'] > 2


def test_transition_metrics_does_not_call_split_a_wrong_join():
    gt = orbit(20)
    est = estimate_from_gt(gt, random_similarity(), invalid={8, 9},
                           component_of=lambda i: 0 if i <= 10 else 1)
    report = transition_eval(est, gt)
    assert report['component'] == 0
    assert report['summary']['transition_window_registration_share'] == pytest.approx(3 / 7)
    event = report['events'][0]
    assert event['wrong_join'] is False
    assert event['status'] == 'split_or_unregistered'
    assert event['post_event']['registered'] == 0
    assert event['post_event']['trans_mm'] is None
    assert report['summary']['wrong_joins'] == 0


def test_transition_metrics_good_join_and_rotation_tail():
    gt = orbit(20)
    good = transition_eval(estimate_from_gt(gt, random_similarity()), gt)
    assert good['events'][0]['wrong_join'] is False
    assert good['events'][0]['post_event']['trans_mm']['max'] < 1e-8
    perturbed = {i: T.copy() for i, T in gt.items()}
    perturbed[19][:3, :3] = rot([1, 0, 0], 5) @ perturbed[19][:3, :3]
    report = transition_eval(estimate_from_gt(perturbed, random_similarity()), gt)
    assert report['events'][0]['wrong_join_frames'] == [19]
    tail = report['summary']['pose_error_tails']['rot_deg']
    assert tail['p99'] == pytest.approx(4.3)
    assert tail['max'] == pytest.approx(5.0)


def test_transition_metrics_rejects_post_event_calibration_and_invalid_thresholds():
    gt = orbit(20)
    est = estimate_from_gt(gt, random_similarity())
    events = [{'type': 'regrip', 'frame_range': [8, 10]}]
    with pytest.raises(ValueError, match='pre-event'):
        pm.transition_metrics(est, gt, events, [0, 1, 12], [6, 7, 13, 14],
                              rot_threshold_deg=1, trans_threshold_mm=2)
    with pytest.raises(ValueError, match='threshold'):
        pm.transition_metrics(est, gt, events, [0, 1, 2], range(5, 20),
                              rot_threshold_deg=float('nan'), trans_threshold_mm=2)
    with pytest.raises(ValueError, match='post_range'):
        transition_eval(est, gt, events=[dict(events[0], post_range=[7, 15])])


def test_transition_metrics_reports_insufficient_pre_event_evidence():
    gt = orbit(20)
    est = estimate_from_gt(gt, random_similarity())
    est.frame(3).T_CO[:3, 3] += 1  # calibration itself cannot support a reliable alignment
    report = transition_eval(est, gt)
    assert report['events'][0]['wrong_join'] is None
    assert report['events'][0]['status'] == 'inconsistent_calibration'
    assert report['summary']['evaluable_events'] == 0


def test_transition_metrics_uses_one_alignment_across_multiple_events():
    gt = orbit(20)
    est = estimate_from_gt(gt, random_similarity())
    events = [{'type': 'setdown', 'frame_range': [6, 7], 'window': [5, 9]},
              {'type': 'occlusion', 'frame_range': [13, 14], 'window': [12, 16]}]
    report = transition_eval(est, gt, events)
    assert [e['post_range'] for e in report['events']] == [[8, 12], [15, 19]]
    assert all(e['wrong_join'] is False for e in report['events'])
    assert report['alignment']['calib_frames'] == 5
    assert report['summary']['evaluable_events'] == 2


def test_v11_cannot_hide_null_metadata_with_legacy_defaults():
    d = revision_result().to_dict()
    for key in ('object_frame', 'units', 'scale', 'diagnostics'):
        bad = copy.deepcopy(d)
        bad['components'][0][key] = None
        with pytest.raises(PoseContractError, match=key):
            PoseResult.from_dict(bad).validate()


def test_publishing_shared_geometry_references_prefixes_exactly_once(tmp_path):
    root, r = tmp_path / 'poses', revision_result()
    geom = tmp_path / 'points.ply'
    geom.write_bytes(b'geometry')
    r.geometry = r.components[0].geometry = {'file': 'points.ply', 'units': 'model'}
    path = publish(r, root, artifacts={'points.ply': geom})
    alias = PoseResult.read(root / 'colmap_masked/poses.json')
    assert alias.geometry['file'] == r.revision + '/points.ply'
    assert alias.components[0].geometry == alias.geometry
    assert (path.parent / 'points.ply').read_bytes() == b'geometry'


def test_publishing_legacy_geometry_and_colmap_artifacts(tmp_path):
    root, r = tmp_path / 'poses', make_result()
    old_dir = root / 'colmap_masked'
    old_dir.mkdir(parents=True)
    (old_dir / 'points.ply').write_bytes(b'legacy geometry')
    pts = make_points(r)
    colmap_dir = r.to_colmap(0, tmp_path / 'colmap', pts)
    path = publish(r, root, artifacts={f'colmap/0/{name}': colmap_dir / name
                                      for name in ('cameras.txt', 'images.txt', 'points3D.txt')})
    back = pc.read_revision(root, 'colmap_masked', r.revision)
    assert pc.reprojection_check(back, pts.xyz, 0, colmap_dir=path.parent / 'colmap/0')['max_px'] < 1e-9
    alias = PoseResult.read(old_dir / 'poses.json')
    assert (old_dir / alias.geometry['file']).read_bytes() == b'legacy geometry'


def test_revision_reuse_does_not_overwrite_corruption(tmp_path):
    root, r = tmp_path / 'poses', revision_result()
    path = publish(r, root)
    path.write_bytes(b'corrupt')
    with pytest.raises(PoseContractError, match='hash'):
        publish(r, root)
    assert path.read_bytes() == b'corrupt'


def test_change_gauge_updates_incoming_join_and_metric_scale():
    r = revision_result()
    r.units, r.scale_status = 'm', 'metric'
    r.joins = [{'from': 1, 'to': 0, 'T': _EYE, 'method': 'test', 'checks': {}, 'accepted': True}]
    pts = np.array([[0.01, 0.02, 0.03]])
    out, transformed = pc.change_gauge(r, 0, pts, scale=2, t=[0.1, 0.2, 0.3])
    J = np.asarray(out.joins[0]['T']).reshape(4, 4)
    np.testing.assert_allclose(pts @ J[:3, :3].T + J[:3, 3], transformed)
    assert out.component_units(0) == 'model' and out.component_units(1) == 'm'
    assert out.component_scale(0)['status'] == 'similarity'
    assert out.component_scale(0)['provisional_meters_per_unit'] == 0.5
    assert out.component_scale(1)['status'] == 'metric'
    out.validate()


def test_transition_empty_post_support_is_not_a_pass():
    gt = orbit(20)
    est = estimate_from_gt(gt, random_similarity())
    report = transition_eval(est, gt, [{'type': 'exit', 'frame_range': [18, 19]}])
    assert report['events'][0]['wrong_join'] is None
    assert report['events'][0]['status'] == 'no_post_event_evaluation'
    assert report['summary']['evaluable_events'] == 0


@pytest.mark.parametrize('path,value', [
    (['components', 0, 'id'], []), (['frames', 0, 'component'], []),
    (['frames', 0, 'diagnostics'], []), (['components', 0, 'diagnostics', 'transitions'], None),
])
def test_malformed_membership_and_diagnostics_raise_contract_error(path, value):
    d = transition_result().to_dict()
    _mutate(path, value)(d)
    with pytest.raises(PoseContractError):
        PoseResult.from_dict(d).validate()


def test_join_matrices_are_written_flat_row_major(tmp_path):
    r = transition_result()
    r.joins[0]['T'] = np.eye(4)
    data = json.loads(r.write(tmp_path / 'poses.json').read_text())
    assert data['joins'][0]['T'] == _EYE


def test_selected_validation_failure_keeps_previous_selection(tmp_path):
    root, r = tmp_path / 'poses', revision_result()
    publish(r, root)
    path = pc.write_selected(root, 'colmap_masked', r.revision, 0)
    previous = path.read_bytes()
    with pytest.raises(PoseContractError):
        pc.write_selected(root, 'colmap_masked', r.revision, 99)
    assert path.read_bytes() == previous
