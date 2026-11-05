"""Known-shape holdout, uncertainty, grouping, provenance and finite-box checks."""
from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scanforge_server.handheld.poses import silhouette_fusion as hull
from scanforge_server.handheld.poses import reconstruction_eval as evaluation


def _scene(kind="sphere", hole=True):
    h = w = 128
    K = np.array([[200., 0, 63.5], [0, 200., 63.5], [0, 0, 1.]])
    y, x = np.indices((h, w))
    rays = np.stack([(x-K[0, 2])/K[0, 0], (y-K[1, 2])/K[1, 1], np.ones((h, w))], -1)
    frames, poses = {}, {}
    for fid in range(24):
        angle = 2*np.pi*(fid % 8)/8
        elevation = np.radians([-40, 0, 40][fid//8])
        direction = np.array([np.cos(angle)*np.cos(elevation), np.sin(elevation), np.sin(angle)*np.cos(elevation)])
        camera = .3*direction
        forward = -direction
        right = np.cross([0, 1, 0], forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)
        R = np.array([right, up, forward])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, -R@camera
        poses[fid] = T
        ray = rays@R
        if kind == "sphere":
            a, b = (ray*ray).sum(-1), 2*(ray*camera).sum(-1)
            c = camera@camera-.045**2
            disc = b*b-4*a*c
            obj = disc >= 0
            depth = (-b-np.sqrt(np.maximum(disc, 0)))/(2*a)
        else:
            extent = np.array([.035, .045, .025])
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (-extent-camera)/ray, (extent-camera)/ray
            enter = np.minimum(t1, t2).max(-1)
            leave = np.maximum(t1, t2).min(-1)
            obj = (leave >= enter) & (enter > 0)
            depth = enter
        points = camera+depth[..., None]*ray
        raw = np.where(obj, depth, .7).astype(np.float32)
        if hole:
            raw[obj & (points[..., 0] > .02)] = 0
        empty = np.zeros((h, w), bool)
        frames[fid] = (np.full((h, w, 3), 120, np.uint8), raw, obj, empty.copy(), empty.copy(), empty.copy())
    train = [fid for fid in poses if fid % 3 != 1]
    heldout = [fid for fid in poses if fid not in train]
    reads = []

    def read_frame(fid):
        assert fid in train, "heldout reconstruction read"
        reads.append(fid)
        return tuple(a.copy() for a in frames[fid])

    inputs = SimpleNamespace(frame_ids=list(poses), poses=poses, K=K, width=w, height=h,
                             read_frame=read_frame, provenance={"manifest_sha256": "m", "native_result_sha256": "r"})
    return inputs, frames, train, heldout, reads


def _params(**kwargs):
    return hull.HullParams(voxel_m=.002, truncation_m=.006, padding_m=.04,
                           background_boundary_px=1, foreground_boundary_px=0, **kwargs)


@pytest.mark.parametrize("kind", ["sphere", "box"])
def test_known_shape_with_withheld_views_and_missing_surface_depth(kind):
    pytest.importorskip("open3d")
    pytest.importorskip("skimage")
    inputs, frames, train, heldout, reads = _scene(kind)
    mesh, evidence, report = hull.fuse_saved(inputs, reversed(train), _params())
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    if kind == "sphere":
        error = np.abs(np.linalg.norm(v, axis=1)-.045)
    else:
        q = np.abs(v)-[.035, .045, .025]
        error = np.linalg.norm(np.maximum(q, 0), axis=1)+np.abs(np.minimum(q.max(axis=1), 0))
    assert np.percentile(error, 90) < .006
    assert report["mesh"]["inferred_area_fraction"] > .05
    assert evidence["face_depth_supported"].any()
    assert (~evidence["face_depth_supported"]).any()
    assert len(evidence["face_depth_supported"]) == len(f)
    assert reads == train
    assert report["volume"]["boundary_components_rejected"] == 0
    ious, coverage = [], []
    for fid in heldout:
        _, raw, obj, hand, unknown, _ = frames[fid]
        depth = evaluation.rasterize_mesh(v, f, inputs.K, inputs.poses[fid], obj.shape)
        metrics, _ = evaluation.score_view(depth, obj, raw, occluder=hand, unavailable=unknown)
        ious.append(metrics["silhouette_iou"])
        coverage.append(metrics["silhouette_coverage"])
    assert np.mean(ious) > .85
    assert np.mean(coverage) > .9


@pytest.mark.parametrize("exclusion", ["hand", "unavailable", "missing", "rejected"])
def test_background_uncertainty_never_votes_empty(exclusion):
    inputs, frames, train, _, _ = _scene()
    fid = train[0]
    rgb, raw, obj, hand, unknown, rejected = [a.copy() for a in frames[fid]]
    if exclusion == "hand":
        hand[~obj] = True
    elif exclusion == "unavailable":
        unknown[~obj] = True
    elif exclusion == "rejected":
        rejected[~obj] = True
    else:
        raw[~obj] = 0
    inputs.read_frame = lambda _: (rgb, raw, obj, hand, unknown, rejected)
    prepared, cloud, _ = hull._prepare(inputs, [fid], _params())
    assert not prepared[0][1].any()
    assert len(cloud)
    assert np.any(prepared[0][2] & (raw == 0))  # foreground label survives missing depth


def test_group_labels_do_not_invent_angular_separation():
    first = np.full((2, 3), np.nan, np.float32)
    separated = np.zeros(2, bool)
    cosine = np.cos(np.radians(15))
    hull._separated_update(first, separated, np.array([0, 1]), np.array([1., 0, 0]), cosine)
    hull._separated_update(first, separated, np.array([0]), np.array([np.cos(.03), np.sin(.03), 0]), cosine)
    assert not separated.any()
    hull._separated_update(first, separated, np.array([1]), np.array([0., 1, 0]), cosine)
    assert separated.tolist() == [False, True]


def test_repeated_nearby_views_are_one_group():
    inputs, _, train, _, _ = _scene()
    groups, _ = hull._groups(inputs, train, np.zeros(3), 15.)
    original = len(groups)
    for fid in range(100, 115):
        inputs.poses[fid] = inputs.poses[train[0]].copy()
    groups, _ = hull._groups(inputs, train+list(range(100, 115)), np.zeros(3), 15.)
    assert len(groups) == original
    assert len(groups[0]) == 16


def test_larger_finite_bounds_do_not_change_closed_hull():
    pytest.importorskip("open3d")
    pytest.importorskip("skimage")
    from scipy.spatial import cKDTree
    inputs, _, train, _, _ = _scene()
    p = _params(use_depth=False)
    first, _, _ = hull.fuse_saved(inputs, train, p)
    second, _, _ = hull.fuse_saved(inputs, train, replace(p, padding_m=.048, chunk_voxels=90_000))
    a, b = np.asarray(first.vertices), np.asarray(second.vertices)
    assert len(a) == len(b)
    assert cKDTree(a).query(b)[0].max() < 1e-6


def test_boundary_leaks_are_rejected_instead_of_box_caps():
    occupied = np.zeros((12, 12, 12), bool)
    occupied[:4, :4, :4] = True
    occupied[6:10, 6:10, 6:10] = True
    result, report = hull._reject_boundary_components(occupied, 8)
    assert not result[:4].any()
    assert result.sum() == 64
    assert report["boundary_components_rejected"] == 1
    assert report["boundary_occupied_voxels_rejected"] == 64


def test_unconstrained_hull_fails_without_box_surface():
    pytest.importorskip("open3d")
    pytest.importorskip("skimage")
    inputs, frames, train, _, _ = _scene(hole=False)
    fid = train[0]
    rgb, depth, obj, hand, unknown, rejected = frames[fid]
    inputs.read_frame = lambda _: (rgb, depth, obj, hand, ~obj, rejected)
    inputs.poses = {fid: inputs.poses[fid]}
    with pytest.raises(ValueError, match="no bounded occupied component"):
        hull.fuse_saved(inputs, [fid], _params(use_depth=False, min_foreground_groups=1))


@pytest.mark.parametrize("kwargs", [{"voxel_m": float("nan")}, {"group_deg": 180}, {"min_empty_groups": 0},
                                    {"chunk_voxels": True}, {"bounds_quantile": .1}, {"use_depth": 1}])
def test_invalid_parameters_fail_early(kwargs):
    with pytest.raises(ValueError):
        hull.HullParams(**kwargs)


def test_split_rejects_leakage_and_wrong_provenance():
    inputs, _, train, heldout, _ = _scene()
    split = {"train_frame_ids": train, "heldout_frame_ids": heldout, "eval_frame_ids": heldout}
    assert hull._validate_split(inputs, split) == train
    with pytest.raises(ValueError, match="partition"):
        hull._validate_split(inputs, {**split, "train_frame_ids": train+heldout[:1]})
    with pytest.raises(ValueError, match="provenance"):
        hull._validate_split(inputs, {**split, "manifest_sha256": "changed"})


def test_export_is_train_only_readonly_and_face_labels_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("open3d")
    pytest.importorskip("skimage")
    import trimesh
    inputs, _, train, heldout, reads = _scene()
    inputs.route_dir = tmp_path/"jobs"/"source"/"route"
    inputs.route_dir.mkdir(parents=True)
    sentinel = inputs.route_dir/"immutable.bin"
    sentinel.write_bytes(b"immutable source")
    inputs.image_sha256 = {"synthetic": "fixed"}
    monkeypatch.setattr(hull.rgbd, "load_saved_inputs", lambda *a, **k: inputs)
    split = {"train_frame_ids": train, "heldout_frame_ids": heldout, "eval_frame_ids": heldout}
    with pytest.raises(ValueError, match="immutable"):
        hull.reconstruct(inputs.route_dir, inputs.route_dir.parent/"oops", split=split)
    out = tmp_path/"hull"
    report = hull.reconstruct(inputs.route_dir, out, params=_params(), split=split)
    assert sentinel.read_bytes() == b"immutable source"
    assert reads == train
    with np.load(out/"evidence.npz", allow_pickle=False) as evidence:
        saved = trimesh.load(out/"model.ply", process=False)
        assert len(saved.faces) == len(evidence["face_depth_supported"])
        for name, choose in (("depth_supported", evidence["face_depth_supported"]), ("inferred", ~evidence["face_depth_supported"])):
            part = trimesh.load(out/f"{name}.ply", process=False)
            assert len(part.faces) == choose.sum()
        assert np.isfinite(evidence["vertex_nearest_depth_m"]).all()
    assert json.loads((out/"report.json").read_text())["split"] == split
    assert set(report["outputs_sha256"]) >= {"model.ply", "evidence.npz"}
    with pytest.raises(FileExistsError):
        hull.reconstruct(inputs.route_dir, out, params=_params(), split=split)


def test_api_rejects_invalid_ids_and_unsafe_grid_size():
    pytest.importorskip("open3d")
    pytest.importorskip("skimage")
    inputs, _, train, _, _ = _scene()
    for bad in ([], [train[0], train[0]], [999]):
        with pytest.raises(ValueError, match="unique IDs"):
            hull.fuse_saved(inputs, bad, _params())
    with pytest.raises(ValueError, match="voxels; limit"):
        hull.fuse_saved(inputs, train, _params(max_voxels=10))


def test_combined_preserves_measured_detail_and_labels_completion():
    o3d = pytest.importorskip("open3d")
    pytest.importorskip("skimage")
    inputs, _, train, _, _ = _scene()
    # A known plane patch on the sphere's leftmost tangent remains bit-for-bit
    # intact; the missing-depth right cap can only arrive as inferred hull faces.
    vertices = np.array([[-.045, -.004, -.004], [-.045, .004, -.004], [-.045, 0, .004],
                         [-.075, -.004, -.004], [-.075, .004, -.004], [-.075, 0, .004]])
    observed = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                        o3d.utility.Vector3iVector([[0, 1, 2], [3, 4, 5]]))
    mesh, evidence, report = hull.fuse_saved(inputs, train, _params(use_depth=False), observed_mesh=observed)
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    assert report["observed_combination"]["observed_retained_faces"] == 1
    assert report["observed_combination"]["observed_contradicted_faces_removed"] == 1
    assert report["observed_combination"]["hull_completion_faces"] > 0
    np.testing.assert_array_equal(v[f[evidence["face_source"] == 0]][0], vertices[:3])
    assert not evidence["face_depth_supported"][evidence["face_source"] == 1].any()


def test_input_tsdf_hash_gauge_and_train_provenance_are_required(tmp_path):
    pytest.importorskip("open3d")
    inputs, _, train, heldout, _ = _scene()
    split = {"train_frame_ids": train, "heldout_frame_ids": heldout, "eval_frame_ids": heldout}
    path = tmp_path/"model.ply"
    path.write_bytes(b"not yet read: fail provenance first")
    report = {"engine": "open3d.t.geometry.VoxelBlockGrid", "frame_ids": train, "split": split,
              "outputs_sha256": {"model.ply": hull._sha(path)}, "source": inputs.provenance}
    for changed in ({"frame_ids": train+heldout[:1]}, {"outputs_sha256": {"model.ply": "stale"}},
                    {"source": {**inputs.provenance, "native_result_sha256": "other gauge"}}):
        (tmp_path/"report.json").write_text(json.dumps({**report, **changed}))
        with pytest.raises(ValueError, match="hashed, exact train-only"):
            hull.load_observed_mesh(path, inputs, split)
