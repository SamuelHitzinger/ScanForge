"""Reconstruction building blocks on a small analytic scene (no COLMAP, no recordings).

A bumpy ellipsoid is rendered from known poses; masks, depth and "features" come from the
renderer, so every expected value is known exactly.
"""

import cv2
import numpy as np
import pytest
import trimesh

from scanforge_server.handheld.recon import gt_eval, hull as H, scale as S, silhouette, support, verify, volume as V
from scanforge_server.handheld.recon.mvs import _qvec, read_colmap_array, select_views
from scanforge_server.handheld.recon.preview import look_at
from scanforge_server.handheld.recon.render import MeshRenderer
from scanforge_server.handheld.recon.sfm import SfmResult, segment_mask
from scanforge_server.pipeline.colmap_model import qvec_to_rotmat

SIZE = (160, 120)
K = np.array([[420.0, 0, 79.5], [0, 420.0, 59.5], [0, 0, 1]])


def make_object():
    body = trimesh.creation.icosphere(subdivisions=3, radius=0.03)
    body.apply_scale([1.0, 0.8, 1.3])
    bump = trimesh.creation.icosphere(subdivisions=2, radius=0.012)
    bump.apply_translation([0.028, 0.0, 0.02])
    mesh = trimesh.util.concatenate([body, bump])      # overlapping shells: fine for ray casting
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def ring_poses(count=24, distance=0.3, elevations=(-35.0, 0.0, 35.0)):
    poses, index = {}, 0
    for elevation in elevations:
        for k in range(count // len(elevations)):
            a, e = 2 * np.pi * k / (count // len(elevations)) + 0.2 * index, np.radians(elevation)
            eye = distance * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
            poses[index] = look_at(eye, np.zeros(3))
            index += 1
    return poses


@pytest.fixture(scope="module")
def scene():
    vertices, faces = make_object()
    renderer = MeshRenderer(vertices, faces)
    poses = ring_poses()
    depth = {i: renderer.depth(K, T, SIZE) for i, T in poses.items()}
    labels = {i: (d > 0).astype(np.uint8) for i, d in depth.items()}
    return vertices, faces, poses, depth, labels


def views_of(scene, poses=None):
    _, _, true_poses, _, labels = scene
    return [H.HullView(i, K, (poses or true_poses)[i], labels[i]) for i in sorted(true_poses)]


def test_renderer_depth_is_axial_and_matches_projection(scene):
    vertices, faces, poses, depth, _ = scene
    T = poses[0]
    cam = vertices @ T[:3, :3].T + T[:3, 3]
    uv = cam @ K.T
    uv = np.rint(uv[:, :2] / uv[:, 2:]).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < SIZE[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < SIZE[1])
    rendered = depth[0][uv[ok, 1], uv[ok, 0]]
    front = rendered > 0
    # Vertices do not lie in front of the rendered first surface (a few sit on outline pixels
    # whose centre ray passes them and reaches the surface behind).
    assert np.mean(cam[ok][front, 2] >= rendered[front] - 0.003) > 0.98
    assert np.isclose(np.median(depth[0][depth[0] > 0]), 0.3 - 0.03, atol=0.012)


def test_hull_matches_object_and_tolerates_one_bad_view(scene):
    vertices, faces, poses, _, _ = scene
    lo, hi = vertices.min(0) - 0.01, vertices.max(0) + 0.01
    hull = H.carve(views_of(scene), lo, hi, voxel=0.001, device="cpu")
    hv, hf = hull.mesh(0.0, min_votes=0)
    result = gt_eval.compare(hv, hf, vertices, faces, samples=20000)
    assert result["accuracy"]["median_mm"] < 0.8 and result["completeness"]["p90_mm"] < 2.0
    # One view with a badly wrong pose: strict carving loses volume, tolerant carving does not.
    wrong = dict(poses)
    wrong[3] = look_at([0.0, 0.3, 0.05], [0.02, 0.0, 0.0])
    bad = H.carve(views_of(scene, wrong), lo, hi, voxel=0.001, device="cpu")
    strict, tolerant = bad.occupied(0.0, min_votes=0).sum(), bad.occupied(0.1).sum()
    assert strict < 0.9 * hull.occupied(0.0, min_votes=0).sum()
    assert tolerant > 0.97 * hull.occupied(0.1).sum()


def test_unknown_pixels_do_not_carve(scene):
    vertices, _, poses, _, labels = scene
    lo, hi = vertices.min(0) - 0.01, vertices.max(0) + 0.01
    views = views_of(scene)
    reference = H.carve(views, lo, hi, voxel=0.0015, device="cpu").occupied(0.0, min_votes=0).sum()
    hidden = []
    for v in views:                                   # an occluder covers the left half of every image
        lab = v.labels.copy()
        lab[:, : SIZE[0] // 2] = 2
        hidden.append(H.HullView(v.id, v.K, v.T_CO, lab))
    assert H.carve(hidden, lo, hi, voxel=0.0015, device="cpu").occupied(0.0, min_votes=0).sum() >= reference


def test_consensus_rejects_wrong_poses_and_keeps_right_ones(scene):
    vertices, _, poses, _, _ = scene
    wrong = dict(poses)
    for i in (2, 11):
        wrong[i] = look_at([0.05, 0.28, 0.1], [0.03, 0.0, -0.02])
    lo, hi = vertices.min(0) - 0.01, vertices.max(0) + 0.01
    agreed = verify.consensus(views_of(scene, wrong), lo, hi, voxel=0.0015)
    assert set(agreed.rejected) == {2, 11}
    assert agreed.summary()["trusted_iou"]["median"] > 0.9


def test_consensus_refuses_when_nothing_agrees(scene):
    vertices, _, poses, _, _ = scene
    rng = np.random.default_rng(0)
    scrambled = {i: look_at(rng.normal(size=3) * 0.3, rng.normal(size=3) * 0.02) for i in poses}
    lo, hi = vertices.min(0) - 0.01, vertices.max(0) + 0.01
    with pytest.raises(ValueError):
        verify.consensus(views_of(scene, scrambled), lo, hi, voxel=0.002)


def test_support_marks_the_never_seen_side(scene):
    vertices, faces, poses, _, _ = scene
    one_side = [v for v in views_of(scene) if (-v.T_CO[:3, :3].T @ v.T_CO[:3, 3])[0] > 0.05]
    counts = support.face_support(vertices, faces, one_side)
    seen = support.supported_faces(vertices, faces, counts["seen"], min_views=2)
    centres = vertices[faces].mean(axis=1)
    assert seen[centres[:, 0] > 0.015].mean() > 0.7           # facing the cameras (small faces, 160 px images)
    assert seen[centres[:, 0] < -0.02].mean() < 0.1           # the far side (outline faces leak a little)
    kept_v, kept_f, kept = support.trim(vertices, faces, seen)
    assert len(kept_f) == len(kept) < len(faces) and kept_f.max() < len(kept_v)
    assert kept_v[:, 0].min() > -0.028                           # the far cap (x down to -0.03) is gone


def test_depth_fusion_recovers_the_surface_and_carving_never_adds(scene):
    vertices, faces, poses, depth, labels = scene
    lo, hi = vertices.min(0) - 0.008, vertices.max(0) + 0.008
    dviews = [V.DepthView(i, K, poses[i], depth[i], V.surface_pixels(depth[i], labels[i], 1, erode=0, max_jump=0.004))
              for i in poses]
    fused = V.integrate(dviews, lo, hi, voxel=0.001, truncation=0.004, behind=0.002, device="cpu")
    assert fused.count is not None and fused.count.max() >= 5
    # A hull that is 2 mm too fat everywhere: measured depth must pull it back, and only inwards.
    fat = trimesh.Trimesh(vertices, faces, process=False)
    fat_vertices = vertices + 0.002 * fat.vertex_normals
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in fused.tsdf.shape], indexing="ij"), -1).reshape(-1, 3)
    import open3d as o3d

    solid = o3d.t.geometry.RaycastingScene()
    solid.add_triangles(o3d.core.Tensor(fat_vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    inside = solid.compute_occupancy(o3d.core.Tensor((lo + grid * 0.001).astype(np.float32))).numpy() > 0.5
    hull_sdf = V.hull_field(inside.reshape(fused.tsdf.shape), 0.001, 0.004)
    field, confidence = V.carve_with(fused, hull_sdf, min_views=3)
    assert np.all(field >= hull_sdf - 1e-6)                      # never more solid than the hull
    mv, mf = V.extract_mesh(field, lo, 0.001, smooth=0.5)
    carved = gt_eval.compare(mv, mf, vertices, faces, samples=20000)
    hv, hf = V.extract_mesh(hull_sdf, lo, 0.001, smooth=0.5)
    plain = gt_eval.compare(hv, hf, vertices, faces, samples=20000)
    assert plain["accuracy"]["median_mm"] > 1.5
    assert carved["accuracy"]["median_mm"] < 0.6
    assert confidence.max() == 1.0


def test_surface_pixels_reject_steps_and_other_labels():
    depth = np.full((20, 20), 0.3, np.float32)
    depth[:, 10:] = 0.36
    labels = np.ones((20, 20), np.uint8)
    labels[:3] = 2
    ok = V.surface_pixels(depth, labels, 1, erode=1, max_jump=0.01)
    assert not ok[:4].any() and not ok[:, 9:11].any() and ok[10, 4] and ok[10, 15]


def sparse_result(scene, units_per_metre=7.3):
    """A fake SfM result in arbitrary units: surface points seen where the renderer sees them."""
    vertices, faces, poses, depth, _ = scene
    rng = np.random.default_rng(1)
    points = gt_eval.sample_surface(vertices, faces, 600, seed=2)
    observations, scaled = {}, {}
    for i, T in poses.items():
        cam = points @ T[:3, :3].T + T[:3, 3]
        uv = cam @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        px = np.rint(uv).astype(int)
        ok = (px[:, 0] >= 1) & (px[:, 0] < SIZE[0] - 1) & (px[:, 1] >= 1) & (px[:, 1] < SIZE[1] - 1)
        visible = ok.copy()
        visible[ok] = np.abs(depth[i][px[ok, 1], px[ok, 0]] - cam[ok, 2]) < 0.002
        index = np.flatnonzero(visible)
        observations[i] = (uv[index] + rng.normal(0, 0.2, (len(index), 2)), index)
        M = T.copy()
        M[:3, 3] *= units_per_metre
        scaled[i] = M
    return SfmResult(SIZE, K, scaled, points * units_per_metre, np.full(len(points), 0.5), observations), points


class FakeObs:
    def __init__(self, scene, bias=0.0, noise=0.002):
        self.scene, self.bias, self.noise = scene, bias, noise

    def depth(self, frame_id):
        d = self.scene[3][frame_id]
        rng = np.random.default_rng(frame_id)
        noisy = np.where(d > 0, d + self.bias + rng.normal(0, self.noise, d.shape), 0).astype(np.float32)
        return {"depth": noisy, "K": K, "conf": None}


def test_metric_scale_from_noisy_depth(scene):
    sfm, _ = sparse_result(scene)
    metric = S.metric_scale(FakeObs(scene), sfm)
    assert abs(metric["metres_per_unit"] * 7.3 - 1) < 0.003
    assert metric["frames"] == len(scene[2]) and metric["relative_mad"] < 0.01
    metres = S.apply_scale(sfm, metric["metres_per_unit"])
    assert np.allclose(metres.poses[0][:3, 3], scene[2][0][:3, 3], rtol=0.01)
    # A constant sensor offset is not noise: it moves the scale (documented limit).
    biased = S.metric_scale(FakeObs(scene, bias=0.003), sfm)
    assert biased["metres_per_unit"] > metric["metres_per_unit"] * 1.005


def test_a_solve_whose_frames_disagree_on_the_scale_is_refused(scene):
    """Points that sit at the cameras in half of the views (a broken solve) make each such view's scale
    millions of times larger: that is no unit, and no model may be carved from it."""
    NotReconstructable = S.NotReconstructable                # the class scale raises (other tests reload modules)

    sfm, _ = sparse_result(scene)
    broken = dict(sfm.poses)
    for i in list(broken)[::2]:                              # every other view: a million times farther off
        T = broken[i].copy()
        T[:3, 3] *= 1e6
        broken[i] = T
    sfm.poses = broken
    with pytest.raises(NotReconstructable, match="disagree on the size"):
        S.metric_scale(FakeObs(scene), sfm)


def test_sample_depth_refuses_edges_and_holes():
    depth = np.full((10, 10), 0.3, np.float32)
    depth[:, 5:] = 0.5
    depth[2, 2] = 0
    z = S.sample_depth(depth, np.eye(3), [[1.5, 6.5], [4.5, 6.5], [2.2, 2.2], [7.5, 3.5]], np.eye(3))
    assert np.isclose(z[0], 0.3) and np.isnan(z[1]) and np.isnan(z[2]) and np.isclose(z[3], 0.5)


def test_outline_resection_pulls_a_perturbed_pose_back(scene):
    vertices, faces, poses, _, _ = scene
    sfm, points = sparse_result(scene, units_per_metre=1.0)
    rng = np.random.default_rng(3)
    perturbed, error_before = {}, []
    for i, T in poses.items():
        w = rng.normal(size=3)
        w *= np.radians(4.0) / np.linalg.norm(w)
        M = T.copy()
        M[:3, :3] = silhouette._exp(w) @ T[:3, :3]
        M[:3, 3] = T[:3, 3] + rng.normal(0, 0.0015, 3)
        perturbed[i] = M
        error_before.append(np.linalg.norm(gt_eval.apply(M, vertices) - gt_eval.apply(T, vertices), axis=1).mean())
    views = views_of(scene, perturbed)
    features = {i: (points[idx], xy) for i, (xy, idx) in sfm.observations.items()}
    # Outline only: the bump breaks the symmetry, so the outline alone must already help.
    alone = silhouette.refine_poses(views, vertices, faces)
    both = silhouette.refine_poses(views, vertices, faces, features=features, feature_K=K)

    def add(result):
        return np.median([np.linalg.norm(gt_eval.apply(result["poses"][i], vertices)
                                         - gt_eval.apply(poses[i], vertices), axis=1).mean() for i in poses])

    assert add(alone) < 0.6 * np.median(error_before)
    assert add(both) < 0.25 * np.median(error_before)


def test_pose_gauge_is_exact_and_ignores_a_few_bad_frames(scene):
    vertices, _, poses, _, _ = scene
    A = np.eye(4)
    A[:3, :3] = silhouette._exp(np.array([0.3, -0.2, 0.5]))
    A[:3, 3] = [0.01, -0.02, 0.03]
    est = {i: T @ np.linalg.inv(A) for i, T in poses.items()}     # same poses, object frame moved by A
    est[5] = look_at([0.3, 0.1, 0.0], [0.0, 0.02, 0.0]) @ np.linalg.inv(A)
    T, free_scale, ids = gt_eval.pose_gauge(est, poses, model_points=vertices)
    assert np.allclose(T, np.linalg.inv(A), atol=2e-4) and abs(free_scale - 1) < 2e-3 and len(ids) == len(poses)
    errors = gt_eval.pose_errors({i: est[i] for i in est if i != 5}, poses, T, vertices)
    assert errors["add_mm"]["max"] < 0.3


def test_mesh_scores_know_units(scene):
    vertices, faces, _, _, _ = scene
    shifted = vertices + [0.001, 0, 0]
    result = gt_eval.compare(shifted, faces, vertices, faces, samples=20000)
    assert 0.2 < result["accuracy"]["median_mm"] < 1.0 and result["accuracy"]["max_mm"] <= 1.01
    assert result["fscore_2mm"] == 1.0 and result["fscore_1mm"] > 0.95
    fit = gt_eval.icp_rigid(gt_eval.sample_surface(shifted, faces, 4000), vertices, faces)
    assert np.allclose(fit[:3, 3], [-0.001, 0, 0], atol=2e-4)


def test_small_helpers(tmp_path):
    R = silhouette._exp(np.array([0.4, -1.1, 0.7]))
    assert np.allclose(qvec_to_rotmat(_qvec(R)), R, atol=1e-12)
    data = np.arange(24, dtype=np.float32).reshape(4, 6)          # h=4, w=6
    path = tmp_path / "depth.bin"
    with open(path, "wb") as f:
        f.write(b"6&4&1&")
        f.write(np.transpose(data[:, :, None], (1, 0, 2)).tobytes(order="F"))
    assert np.array_equal(read_colmap_array(path), data)
    labels = np.zeros((40, 100), np.uint8)
    labels[10:30, 20:80] = 1
    eroded = segment_mask(labels, 1, 0.02)
    assert eroded.sum() < (labels == 1).sum() and eroded[20, 50] == 1 and eroded[10, 20] == 0
    poses = ring_poses(24)
    chosen = select_views(poses, 6)
    assert len(chosen) == 6 and len(set(chosen)) == 6
    sfm = SfmResult((4, 3), np.eye(3), {7: np.eye(4)}, np.zeros((2, 3)), np.ones(2),
                    {7: (np.array([[1.0, 2.0]]), np.array([1]))}, {"a": 1})
    sfm.save(tmp_path / "sfm.npz")
    loaded = SfmResult.load(tmp_path / "sfm.npz")
    assert loaded.size == (4, 3) and list(loaded.poses) == [7] and loaded.stats == {"a": 1}
    assert np.array_equal(loaded.observations[7][1], [1])


@pytest.mark.parametrize("factor", [0.8, 1.0, 1.2])
def test_scale_error_is_seen_when_the_whole_estimate_is_too_large_or_small(scene, factor):
    """An estimate whose world is `factor` times too large: poses keep their rotations, camera
    distances scale. The gauge must report that factor (a fit on object points alone cannot)."""
    vertices, _, poses, _, _ = scene
    rng = np.random.default_rng(4)
    est = {}
    for i, T in poses.items():
        M = T.copy()
        M[:3, :3] = silhouette._exp(rng.normal(0, np.radians(0.5), 3)) @ T[:3, :3]
        M[:3, 3] = factor * T[:3, 3]
        est[i] = M
    _, free_scale, _ = gt_eval.pose_gauge(est, poses, model_points=vertices)
    assert abs(free_scale - factor) < 0.02
    T, _, _ = gt_eval.pose_gauge(est, poses, model_points=vertices, with_scale=True)
    assert gt_eval.pose_errors(est, poses, T, vertices)["add_mm"]["median"] < 0.6


def test_select_views_never_repeats_and_counts_translation_as_new_views():
    same_rotation = {i: np.eye(4) for i in range(30)}
    for i, T in same_rotation.items():                      # one orientation, camera sliding sideways
        T = T.copy()
        T[:3, 3] = [0.01 * i - 0.15, 0.0, 0.3]
        same_rotation[i] = T
    chosen = select_views(same_rotation, 10, centre=np.zeros(3))
    assert len(set(chosen)) == 10 and min(chosen) == 0 and max(chosen) == 29
    identical = {i: np.eye(4) for i in range(12)}
    assert len(set(select_views(identical, 5))) == 5


class SceneObs(FakeObs):
    """Enough of the dataset interface for the whole pipeline, on the analytic scene."""
    revision = "0123456789abcdef"
    size = SIZE
    K = K
    labels_hook = None

    def K_for(self, size):
        assert tuple(size) == SIZE
        return K

    def image(self, frame_id, prefer="working"):
        mask = self.scene[4][frame_id] > 0
        image = np.full((SIZE[1], SIZE[0], 3), 230, np.uint8)
        image[mask] = (40, 90, 200)                         # BGR: an orange object on a light sheet
        return image, K

    def labels(self, frame_id, size=None):
        assert size is None or tuple(size) == SIZE
        return self.scene[4][frame_id]


@pytest.mark.parametrize("stereo", ["measured", "none", "refused"])
def test_pipeline_end_to_end_on_the_analytic_scene(scene, tmp_path, monkeypatch, stereo):
    """Everything after the pose solve, with COLMAP replaced by exact stand-ins: a metric,
    coloured model in three formats, also when stereo returns nothing."""
    from scanforge_server.handheld.recon import evaluate, mvs, pipeline
    from scanforge_server.handheld.recon.errors import NotReconstructable

    vertices, faces, poses, depth, labels = scene
    sfm, _ = sparse_result(scene)

    def fake_sfm(obs, segment, work, **kwargs):
        sfm.stats = {"frames_used": len(poses), "frames_registered": len(poses)}
        return sfm

    def fake_mvs(obs, sfm_m, trusted, segment, work, **kwargs):
        if stereo == "refused":
            raise NotReconstructable("too few views show enough of the segment for stereo")
        if stereo == "none":
            return [mvs.StereoView(i, K, trusted[i], np.zeros_like(depth[i]), labels[i] > 0) for i in trusted]
        # The "estimated" frame is the true one (gauge identity): true depth is valid stereo depth.
        return [mvs.StereoView(i, K, trusted[i], depth[i], labels[i] > 0) for i in trusted]

    monkeypatch.setattr(pipeline.F, "run_sfm", fake_sfm)
    monkeypatch.setattr(pipeline.M, "run_mvs", fake_mvs)
    config = pipeline.ReconConfig(grid=110, coarse_grid=140, hull_width=SIZE[0],
                                  affinegs=pipeline.affinegs.AffineGSConfig(enabled=False))
    report = pipeline.reconstruct(SceneObs(scene), tmp_path / "out", config)
    out = tmp_path / "out"

    assert report["schema"] == pipeline.SCHEMA and report["dataset_revision"] == SceneObs.revision
    assert report["consensus"]["trusted"] == len(poses) and report["coverage"]["sphere_fraction"] > 0.6
    assert abs(report["scale"]["metres_per_unit"] * 7.3 - 1) < 0.005
    for name, record in report["files"].items():            # every listed file exists with that hash
        data = (out / name).read_bytes()
        assert len(data) == record["bytes"], name
    assert {"model.glb", "model.ply", "model.stl", "thumbnail.jpg", "preview.jpg", "registration.npz",
            "support.npz", "surface_object.ply"} <= set(report["files"])
    extent = np.sort(report["surface"]["extent_mm"])            # display frame: rotated, so only sizes compare
    assert 70 < extent[-1] < 86 and 44 < extent[0] < 60
    support_share = report["surface"]["support_vertex_fraction"]
    if stereo == "measured":
        assert report["stereo"]["used"] and support_share["stereo"] > 0.8 and not report["warnings"]
    else:
        assert not report["stereo"]["used"] and support_share["stereo"] == 0
        assert any("outlines only" in w for w in report["warnings"])
    mv, mf, est_poses, trusted, _, _ = evaluate.load_result(out)
    truth = gt_eval.compare(mv, mf, vertices, faces, samples=20000)   # same frame: SfM stand-in used true poses
    assert truth["accuracy"]["median_mm"] < (0.5 if stereo == "measured" else 1.2)
    assert truth["completeness"]["p90_mm"] < 2.5
    with np.load(out / "support.npz") as saved:
        assert saved["colour_valid"].mean() > 0.9
    import trimesh

    glb = trimesh.load(out / "model.glb", force="mesh", process=False)
    assert np.allclose(np.sort(glb.extents * 1000), extent, atol=0.05)   # GLB is in metres
    ply = trimesh.load(out / "model.ply", process=False)
    colours = np.asarray(ply.visual.vertex_colors)[:, :3].astype(float)
    assert np.median(colours[:, 0]) > 150 and np.median(colours[:, 2]) < 90   # the orange survived as RGB


def test_the_models_outline_shape_can_have_a_tighter_vote_than_the_consensus(scene, tmp_path, monkeypatch):
    """``tight_outline`` carves the shape that becomes the model without the consensus's margin: the same views
    are trusted, and the model stands less far outside the object."""
    from scanforge_server.handheld.recon import evaluate, pipeline

    vertices, faces, poses, _, _ = scene
    sfm, _ = sparse_result(scene)

    def fake_sfm(obs, segment, work, **kwargs):
        sfm.stats = {"frames_used": len(poses), "frames_registered": len(poses)}
        return sfm

    monkeypatch.setattr(pipeline.F, "run_sfm", fake_sfm)
    results = {}
    for tight in (False, True):
        config = pipeline.ReconConfig(grid=110, coarse_grid=140, hull_width=SIZE[0], use_stereo=False, tight_outline=tight,
                                      affinegs=pipeline.affinegs.AffineGSConfig(enabled=False))
        out = tmp_path / f"tight_{tight}"
        report = pipeline.reconstruct(SceneObs(scene), out, config)
        mv, mf, _, _, _, _ = evaluate.load_result(out)
        results[tight] = (report, gt_eval.compare(mv, mf, vertices, faces, samples=20000), trimesh.Trimesh(mv, mf).volume)
    (loose, loose_truth, loose_volume), (tight, tight_truth, tight_volume) = results[False], results[True]
    assert tight["consensus"]["trusted"] == loose["consensus"]["trusted"] == len(poses)
    assert tight["consensus"]["trusted_iou"] == loose["consensus"]["trusted_iou"]      # the consensus kept its own vote
    assert tight_volume < 0.97 * loose_volume
    assert tight_truth["accuracy"]["median_mm"] < 0.8 * loose_truth["accuracy"]["median_mm"]
    assert tight_truth["completeness"]["p90_mm"] < 2.5                                 # and nothing of the object is lost


def test_truncated_stereo_depth_file_is_an_error_not_a_hang(tmp_path):
    # The error class that read_colmap_array itself raises (other test files reload the package,
    # and a freshly imported class would be a different one).
    ToolError = read_colmap_array.__globals__["ToolError"]

    for name, content in (("empty.bin", b""), ("header.bin", b"6&4"), ("short.bin", b"6&4&1&" + b"\0" * 20)):
        (tmp_path / name).write_bytes(content)
        with pytest.raises(ToolError):
            read_colmap_array(tmp_path / name)


def test_stereo_that_contradicts_the_outlines_is_not_used(scene, tmp_path, monkeypatch):
    """Depth maps that put the surface far behind the object vote free space where the object is.
    The outline check must notice and fall back to the outline shape, with a warning."""
    from scanforge_server.handheld.recon import evaluate, mvs, pipeline

    vertices, faces, poses, depth, labels = scene
    sfm, _ = sparse_result(scene)

    def fake_sfm(obs, segment, work, **kwargs):
        sfm.stats = {"frames_used": len(poses), "frames_registered": len(poses)}
        return sfm

    def bad_mvs(obs, sfm_m, trusted, segment, work, **kwargs):
        return [mvs.StereoView(i, K, trusted[i], np.where(depth[i] > 0, depth[i] + 0.05, 0).astype(np.float32),
                               labels[i] > 0) for i in trusted]

    monkeypatch.setattr(pipeline.F, "run_sfm", fake_sfm)
    monkeypatch.setattr(pipeline.M, "run_mvs", bad_mvs)
    out = tmp_path / "out"
    report = pipeline.reconstruct(SceneObs(scene), out, pipeline.ReconConfig(grid=110, coarse_grid=140, hull_width=SIZE[0]))
    assert not report["stereo"]["used"]
    assert report["stereo"]["outline_iou"]["with_stereo"] < report["stereo"]["outline_iou"]["hull"] - 0.05
    assert any("contradicted the outlines" in w for w in report["warnings"])
    assert report["surface"]["support_vertex_fraction"]["stereo"] == 0
    mv, mf, *_ = evaluate.load_result(out)
    assert gt_eval.compare(mv, mf, vertices, faces, samples=20000)["accuracy"]["median_mm"] < 1.2


def test_stereo_guard_detects_damage_hidden_by_median_outline_agreement(scene, tmp_path, monkeypatch):
    """Most views improve, but a feature visible from one side is lost: reject the carve."""
    from scanforge_server.handheld.recon import mvs, pipeline

    _, _, poses, depth, labels = scene
    sfm, _ = sparse_result(scene)
    sfm.stats = {"frames_used": len(poses), "frames_registered": len(poses)}
    monkeypatch.setattr(pipeline.F, "run_sfm", lambda *args, **kwargs: sfm)
    monkeypatch.setattr(pipeline.M, "run_mvs", lambda obs, sfm_m, trusted, *args, **kwargs: [
        mvs.StereoView(i, K, trusted[i], depth[i], labels[i] > 0) for i in trusted])
    calls = []

    def scores(vertices, faces, views, segment):
        calls.append(len(views))
        # A minority of viewpoints loses an outline; improvement elsewhere must
        # not cancel this evidence. Only the outline measurements are controlled.
        return {v.id: {"iou": (0.94 if len(calls) == 1 else 0.70 if n < 6 else 0.97)}
                for n, v in enumerate(views)}

    monkeypatch.setattr(pipeline.verify, "outline_scores", scores)
    report = pipeline.reconstruct(SceneObs(scene), tmp_path / "out",
                                  pipeline.ReconConfig(grid=110, coarse_grid=140, hull_width=SIZE[0]))
    check = report["stereo"]["outline_iou"]
    assert check["with_stereo"] > check["hull"]
    assert check["paired_loss_p90"] == pytest.approx(0.24)
    assert not report["stereo"]["used"]
    assert report["surface"]["support_vertex_fraction"]["stereo"] == 0
    assert any("contradicted the outlines" in warning for warning in report["warnings"])


def test_sensor_check_scales_with_distance_and_says_when_it_cannot_be_made(scene, tmp_path, monkeypatch):
    """The sensor's error grows with range: an object twice as far away may miss the sensor by
    twice as much before the alarm sounds. Without usable depth the report says the check is missing."""
    from scanforge_server.handheld.recon import mvs, pipeline

    vertices, faces, poses, depth, labels = scene
    sfm, _ = sparse_result(scene)

    def fake_sfm(obs, segment, work, **kwargs):
        sfm.stats = {"frames_used": len(poses), "frames_registered": len(poses)}
        return sfm

    monkeypatch.setattr(pipeline.F, "run_sfm", fake_sfm)
    monkeypatch.setattr(pipeline.M, "run_mvs", lambda *a, **k: [])
    config = pipeline.ReconConfig(grid=110, coarse_grid=140, hull_width=SIZE[0])
    report = pipeline.reconstruct(SceneObs(scene), tmp_path / "near", config)
    check = report["sensor_check"]
    assert 0.25 < check["distance_m"] < 0.31                    # the object is 0.3 m away, front surface nearer
    assert check["alarm_mm"] == pytest.approx(8.0 * check["distance_m"] / 0.2)
    assert check["refuse_mm"] == pytest.approx(20.0 * check["distance_m"] / 0.2)
    assert check["median_abs_mm"] < check["alarm_mm"]

    monkeypatch.setattr(pipeline.verify, "sensor_agreement",
                        lambda *a, **k: {"views": 0, "median_abs_mm": None, "distance_m": None})
    report = pipeline.reconstruct(SceneObs(scene), tmp_path / "blind", config)
    assert report["sensor_check"]["median_abs_mm"] is None
    assert any("could not be compared" in w for w in report["warnings"])


def test_sequential_pairs_need_the_vocabulary_tree_and_fall_back_to_all_pairs(tmp_path, monkeypatch):
    """Sequential pairs without loop closures split a full turn into several models, so they are
    only asked for when the retrieval tree that finds the loops is at hand; a job never downloads it."""
    from scanforge_server.handheld.recon import sfm as F

    tree = tmp_path / "tree.bin"
    monkeypatch.setenv("SCANFORGE_VOCAB_TREE", str(tree))
    assert F.vocabulary_tree() is None
    assert F._matcher("db", F.SfmConfig(pairs="sequential"))[0] == "exhaustive_matcher"
    tree.write_bytes(b"tree")
    command = F._matcher("db", F.SfmConfig(pairs="sequential", overlap=7))
    assert command[0] == "sequential_matcher" and command[command.index("--SequentialMatching.overlap") + 1] == "7"
    assert command[command.index("--SequentialMatching.loop_detection") + 1] == "1"
    assert command[command.index("--SequentialMatching.vocab_tree_path") + 1] == str(tree)
    # The default, and the recovery after too small a model, match every pair.
    assert F._matcher("db", F.SfmConfig())[0] == "exhaustive_matcher"
    assert F._matcher("db", F.SfmConfig(pairs="sequential"), exhaustive=True)[0] == "exhaustive_matcher"
    assert F._commands(tmp_path, np.eye(3), F.SfmConfig(pairs="sequential"))[1][2][0] == "sequential_matcher"


def test_uncertain_band_is_turned_back_into_the_outline_for_carving():
    """In a view without a tracked hand the segmenter marks a band inside and outside the outline as
    uncertain, and uncertain pixels abstain: the outline shape then stands a band's width outside the
    object. For carving the band is read by its own geometry: deeper than its width from the nearest
    definite background was object. A part thinner than the band comes back too."""
    from scanforge_server.handheld import labels as L
    from scanforge_server.handheld.recon.pipeline import carving_labels

    true = np.zeros((80, 120), np.uint8)
    true[20:60, 20:60] = 1                                          # a body
    true[37:43, 60:100] = 1                                         # with an arm 6 px wide: thinner than the band
    banded = L.widen_uncertain(true, 8.0)
    assert not (banded[37:43, 70:100] == 1).any()                   # the band swallowed the arm whole
    assert (banded == 1).sum() < 0.5 * (true == 1).sum()
    back = carving_labels(banded, 1, 8.0)
    assert not (back == 3).any()
    agreement = ((back == 1) & (true == 1)).sum() / ((back == 1) | (true == 1)).sum()
    assert agreement > 0.95
    assert (back[38:42, 62:96] == 1).all()                          # the arm is there, to its end
    assert not (back[:, 104:] == 1).any() and not (back[:30, 70:] == 1).any()
    # Splitting the band by the nearer side would have cut the arm off: its far end is nearer to the
    # background than to what is left of the body.
    nearer = cv2.distanceTransform((banded != 1).astype(np.uint8), cv2.DIST_L2, 5)         <= cv2.distanceTransform(((banded == 1) | (banded == 3)).astype(np.uint8), cv2.DIST_L2, 5)
    assert not nearer[40, 95]
    # A view with a tracked hand has no such band: uncertain means the hand may hide the object, and the
    # map is left exactly as it is.
    held = banded.copy()
    held[25:35, 62:80] = 2
    assert carving_labels(held, 1, 8.0) is held
    # Nothing to turn back, no object, or nothing but object and band: returned as it is.
    assert carving_labels(true, 1, 8.0) is true
    empty = np.full((60, 100), 3, np.uint8)
    assert carving_labels(empty, 1, 8.0) is empty
    # An uncertain region of another origin inside the object counts as the object (no carving, as before).
    inner = banded.copy()
    inner[35:45, 35:45] = 3
    assert (carving_labels(inner, 1, 8.0)[35:45, 35:45] == 1).all()


def test_stereo_partners_are_colmaps_choice_or_the_neighbours_in_time():
    from scanforge_server.handheld.recon import mvs

    names = [f"f_{i:06d}.png" for i in range(6)]
    auto = mvs.partner_list(names, mvs.MvsConfig()).splitlines()
    assert auto[0] == names[0] and auto[1] == "__auto__, 12" and len(auto) == 12
    timed = mvs.partner_list(names, mvs.MvsConfig(partners="time", each_side=2)).splitlines()
    assert timed[0::2] == names
    assert timed[1] == f"{names[1]}, {names[2]}"                      # the first view has neighbours on one side only
    assert timed[5] == f"{names[0]}, {names[1]}, {names[3]}, {names[4]}"
    assert timed[11] == f"{names[3]}, {names[4]}"
    with pytest.raises(ValueError):
        mvs.partner_list(names, mvs.MvsConfig(partners="nearest"))


def test_partners_in_time_see_the_object_from_another_direction():
    """Neighbours in time that look from (nearly) the same direction give stereo no baseline. Walking away in
    time, only views at least time_min_deg from the view and from each other are taken; a view without two
    such partners gets COLMAP's choice; a steadily turned object keeps its plain neighbours."""
    from scanforge_server.handheld.recon import mvs

    def ring(degrees):
        a = np.radians(np.asarray(degrees, float))
        return np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=1)

    config = mvs.MvsConfig(partners="time", each_side=3)
    names = [f"f_{i:06d}.png" for i in range(40)]
    steady = mvs.partner_list(names, config, ring(np.arange(40) * 8.0)).splitlines()   # 8 deg per frame
    assert steady == mvs.partner_list(names, config).splitlines()

    # The object rests for 30 frames (0.3 deg per frame), then turns 10 deg per frame.
    resting = np.r_[np.arange(30) * 0.3, 9.0 + np.arange(1, 11) * 10.0]
    lines = mvs.partner_list(names, config, ring(resting)).splitlines()
    partners = {lines[2 * k]: lines[2 * k + 1] for k in range(len(names))}
    first = partners[names[0]].split(", ")
    assert names[1] not in first and len(first) == 3                                   # not the frame next to it
    angles = sorted(resting[names.index(n)] for n in first)
    assert angles[0] >= 3.0 and min(np.diff(angles)) >= 3.0                            # spread, not bunched
    assert partners[names[15]].count(",") >= 1                                          # partners on both sides
    rest_only = mvs.partner_list(names[:30], mvs.MvsConfig(partners="time", each_side=3, time_window=5),
                                 ring(resting[:30])).splitlines()
    assert rest_only[1] == "__auto__, 12"                                               # nothing within reach: COLMAP


def test_stereo_may_carve_a_hidden_dent_but_not_the_outline():
    """volume.keep_outline: a dent in the top face keeps its rim in every view and stays carved; a carve that
    lowers the whole top takes the object out of the side views' outlines and is put back."""
    voxel, n = 0.001, 40
    lo = np.full(3, -n / 2 * voxel)
    occupied = np.zeros((n, n, n), bool)
    occupied[10:30, 10:30, 10:30] = True
    hull_sdf = V.hull_field(occupied, voxel, 0.003)
    points = np.argwhere(occupied) * voxel + lo
    K = np.array([[600.0, 0, 160], [0, 600.0, 120], [0, 0, 1]])
    views = []
    eyes = [(0.3 * np.cos(a), 0.3 * np.sin(a), 0.0) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    for k, eye in enumerate(eyes + [(0.05, 0.0, 0.3)]):
        T = look_at(np.array(eye), np.zeros(3))
        cover = V._splat(points @ T[:3, :3].T + T[:3, 3], K, (240, 320))
        views.append(H.HullView(k, K, T, np.where(cover, 1, 0).astype(np.uint8)))

    dent = hull_sdf.copy()
    dent[16:24, 16:24, 26:30] = 0.5                     # hidden by its rim from every view
    kept, stats = V.keep_outline(dent, hull_sdf, lo, voxel, views)
    assert (kept[16:24, 16:24, 26:30] >= 0).all() and stats["restored_share"] == 0

    lowered = hull_sdf.copy()
    lowered[10:30, 10:30, 26:30] = 0.5                  # the whole top 4 mm gone: side outlines lose a strip
    kept, stats = V.keep_outline(lowered, hull_sdf, lo, voxel, views)
    assert stats["outline_pixels_lost_before"] > 0
    assert (kept[10:30, 10:30, 26:30] < 0).mean() > 0.95


def test_stereo_keeps_the_outline_only_for_an_object_posed_from_itself():
    """Judged by eye on the real ducks (2026-11-16): the restore made the duck turned in the hand the best model,
    but left a standing duck rough and pitted, where the user preferred the clean outline shape."""
    from scanforge_server.handheld.recon import pipeline

    config = pipeline.ReconConfig()
    assert config.tight_outline and config.stereo_keep_outline
    assert pipeline.keeps_outline(config, {"used": "object"})
    assert not pipeline.keeps_outline(config, {"used": "scene"})
    assert not pipeline.keeps_outline(config, {"used": "board"})
    assert not pipeline.keeps_outline(pipeline.ReconConfig(stereo_keep_outline=False), {"used": "object"})
