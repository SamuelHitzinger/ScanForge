"""The static-scene path (segment "background") on an analytic scene, without COLMAP.

A tilted table top with a box on it is rendered from a ring of known camera poses. The box
is the focus object (label 1), everything else is the scene (label 0). The pose solve is
replaced by an exact stand-in in arbitrary units, so every expected value is known.
"""

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from scanforge_server.handheld.recon import align, gt_eval, pipeline, scene as SC, volume as V
from scanforge_server.handheld.recon.errors import NotReconstructable
from scanforge_server.handheld.recon.preview import look_at
from scanforge_server.handheld.recon.render import MeshRenderer
from scanforge_server.handheld.recon.sfm import SfmResult

SIZE = (160, 120)
K = np.array([[140.0, 0, 79.5], [0, 140.0, 59.5], [0, 0, 1]])
UNITS_PER_METRE = 7.3
NOISE = 0.002                                   # per-pixel depth noise of the stand-in sensor, metres
BOX = np.array([0.09, 0.07, 0.05])              # the object on the table
SETTINGS = SC.SceneConfig(min_voxel=0.008, check_every=6)


def tilt():
    """Table frame (top is z = 0, up is +z) -> scene frame: nothing is axis-aligned."""
    T = trimesh.transformations.rotation_matrix(np.radians(25), [1.0, 0.3, 0.1])
    T[:3, 3] = [0.05, -0.02, 0.03]
    return T


def make_scene():
    top = trimesh.Trimesh([[-0.45, -0.45, 0], [0.45, -0.45, 0], [0.45, 0.45, 0], [-0.45, 0.45, 0]],
                          [[0, 1, 2], [0, 2, 3]], process=False)
    box = trimesh.creation.box(extents=BOX)
    box.apply_translation([0.02, -0.01, BOX[2] / 2])
    T = tilt()
    top.apply_transform(T)
    box.apply_transform(T)
    return top, box


def ring(count=24, radius=0.33, height=0.34, wobble=0.0):
    """Cameras walking round the table looking at its middle; with ``radius`` near zero and no
    height change the phone stands still."""
    T, poses = tilt(), {}
    for k in range(count):
        a = 2 * np.pi * k / count
        eye = np.array([radius * np.cos(a), radius * np.sin(a), height + wobble * np.sin(3 * a)])
        target = np.array([0.0, 0.0, 0.0])
        poses[k] = look_at(T[:3, :3] @ eye + T[:3, 3], T[:3, :3] @ target + T[:3, 3], T[:3, :3] @ [0, 0, 1.0])
    return poses


class SceneObs:
    """Enough of the dataset interface for the scene path."""
    revision = "0123456789abcdef"
    size = SIZE
    K = K
    labels_hook = None

    def __init__(self, poses, shift=None, solved=None):
        self.solved = solved                        # the poses the stand-in solver returns (default: the true ones)
        top, box = make_scene()
        both = trimesh.util.concatenate([top, box])
        renderer = MeshRenderer(both.vertices, both.faces)
        self.top, self.poses, self.shift = top, poses, shift or {}
        self.true_depth, self.label = {}, {}
        for i, T in poses.items():
            z, face = renderer.depth(K, T, SIZE, with_ids=True)
            self.true_depth[i] = z
            self.label[i] = ((z > 0) & (face >= len(top.faces))).astype(np.uint8)     # the box is the focus object

    def K_for(self, size):
        assert tuple(size) == SIZE
        return K

    def depth(self, frame_id):
        d = self.true_depth[frame_id]
        rng = np.random.default_rng(frame_id)
        noisy = d + rng.normal(0, NOISE, d.shape) + self.shift.get(frame_id, 0.0)
        return {"depth": np.where(d > 0, noisy, 0).astype(np.float32), "K": K, "conf": None}

    def labels(self, frame_id, size=None):
        assert size is None or tuple(size) == SIZE
        return self.label[frame_id]

    def image(self, frame_id, prefer="working"):
        image = np.full((SIZE[1], SIZE[0], 3), (70, 150, 60), np.uint8)       # BGR: a green cloth
        image[self.label[frame_id] > 0] = (40, 90, 220)                       # an orange box
        return image, K

    def sfm(self):
        """The exact pose solve in arbitrary units: points on the table top, seen where the renderer sees them."""
        points = gt_eval.sample_surface(self.top.vertices, self.top.faces, 1500, seed=2)
        rng = np.random.default_rng(1)
        observations, scaled = {}, {}
        for i, T in self.poses.items():
            cam = points @ T[:3, :3].T + T[:3, 3]
            uv = cam @ K.T
            uv = uv[:, :2] / uv[:, 2:]
            px = np.rint(uv).astype(int)
            ok = (cam[:, 2] > 0) & (px[:, 0] >= 1) & (px[:, 0] < SIZE[0] - 1) & (px[:, 1] >= 1) & (px[:, 1] < SIZE[1] - 1)
            visible = ok.copy()
            visible[ok] = np.abs(self.true_depth[i][px[ok, 1], px[ok, 0]] - cam[ok, 2]) < 0.003
            index = np.flatnonzero(visible)
            observations[i] = (uv[index] + rng.normal(0, 0.2, (len(index), 2)), index)
            M = (self.solved or self.poses)[i].copy()
            M[:3, 3] *= UNITS_PER_METRE
            scaled[i] = M
        result = SfmResult(SIZE, K, scaled, points * UNITS_PER_METRE, np.full(len(points), 0.5), observations)
        result.stats = {"frames_used": len(self.poses), "frames_registered": len(self.poses)}
        return result


def patch_sfm(monkeypatch, obs):
    monkeypatch.setattr(SC.F, "run_sfm", lambda *args, **kwargs: obs.sfm())


def table_distance(points):
    """Signed height of scene-frame points above the table top."""
    T = np.linalg.inv(tilt())
    return (points @ T[:3, :3].T + T[:3, 3])[:, 2]


def test_scene_comes_back_open_and_metric(tmp_path, monkeypatch):
    from scanforge_server.handheld.recon import evaluate

    obs = SceneObs(ring())
    patch_sfm(monkeypatch, obs)
    out = tmp_path / "out"
    report = SC.reconstruct_scene(obs, out, pipeline.ReconConfig(segment="background"), settings=SETTINGS)

    assert report["schema"] == pipeline.SCHEMA and report["segment"] == "background"
    assert report["dataset_revision"] == SceneObs.revision and report["units"] == "m"
    assert abs(report["scale"]["metres_per_unit"] * UNITS_PER_METRE - 1) < 0.005
    assert report["motion"]["baseline_ratio"] > 1 and 0.6 < report["motion"]["travel_m"] < 0.7
    held = report["consensus"]["held_out"]
    assert held == 4 and report["consensus"]["trusted"] == 24 - held and report["consistency"]["views"] == held
    for name, record in report["files"].items():
        assert len((out / name).read_bytes()) == record["bytes"], name
    assert {"model.glb", "model_support.glb", "model.ply", "model.stl", "thumbnail.jpg", "preview.jpg",
            "registration.npz", "support.npz", "surface_object.ply"} <= set(report["files"])

    vertices, faces, poses, trusted, _, _ = evaluate.load_result(out)
    assert len(trusted) == 24 - held and len(poses) == 24
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    surface = report["surface"]
    assert surface["open"] and not mesh.is_watertight and surface["volume_cm3"] is None
    # An open sheet, not a slab: one skin, so its area is that of the seen table, not twice it.
    assert 0.25 < mesh.area < 0.81 and abs(mesh.area - surface["area_m2"]) < 1e-6
    # Metric and in place. 2 mm pixel noise averages over about twenty views and the 8 mm voxel
    # interpolates a plane exactly, so the sheet must sit within a millimetre or two of the table;
    # a second skin behind it would be a truncation (32 mm) away and a wrong scale centimetres.
    height = table_distance(gt_eval.sample_surface(vertices, faces, 20000))
    assert abs(np.median(height)) < 0.0015 and np.percentile(np.abs(height), 99) < 0.006
    extent = np.sort(surface["extent_mm"])
    assert extent[0] < 15 and 500 < extent[1] <= extent[2] < 1300          # flat, table-sized, display Z is up
    assert surface["extent_mm"][2] == extent[0]
    assert surface["main_plane"]["vertex_fraction"] > 0.95 and surface["main_plane"]["residual_mm"]["p90"] < 4
    # The focus object is not part of the scene: there is a hole where it stood.
    local = gt_eval.apply(np.linalg.inv(tilt()), vertices)
    assert not (np.linalg.norm(local[:, :2] - [0.02, -0.01], axis=1) < 0.03).any()
    assert (np.linalg.norm(local[:, :2] - [0.02, -0.01], axis=1) < 0.12).any()
    # The model agrees with depth images it was not built from, to about their noise.
    assert report["consistency"]["sensor_minus_model_mm"]["abs_median"] < 2.5
    assert report["consistency"]["covered_median"] > 0.9
    assert surface["support_vertex_fraction"] == {"unobserved": 0.0, "silhouette": 0.0, "stereo": 0.0, "depth": 1.0}
    with np.load(out / "support.npz") as saved:
        assert (saved["vertex_class"] == 3).all() and saved["colour_valid"].mean() > 0.9
    ply = trimesh.load(out / "model.ply", process=False)
    colours = np.asarray(ply.visual.vertex_colors)[:, :3].astype(float)
    assert np.median(colours[:, 1]) > 120 and np.percentile(colours[:, 0], 99) < 100    # cloth green, no box orange


def test_a_depth_offset_per_image_is_removed(tmp_path, monkeypatch):
    """Depth images that are each off as a whole by up to 12 mm (what the phone does at table-top
    range): the sheet is as flat as with exact depth, and the report says what was corrected."""
    rng = np.random.default_rng(5)
    poses = ring()
    obs = SceneObs(poses, shift={i: float(rng.uniform(-0.012, 0.012)) for i in poses})
    patch_sfm(monkeypatch, obs)
    config = pipeline.ReconConfig(segment="background")
    report = SC.reconstruct_scene(obs, tmp_path / "out", config, settings=SETTINGS)
    height = table_distance(np.asarray(trimesh.load(tmp_path / "out" / "surface_object.ply", process=False).vertices))
    # The sheet as a whole sits at the median of the offsets (a few millimetres); it is flat to the noise.
    assert abs(np.median(height)) < 0.006 and np.percentile(np.abs(height - np.median(height)), 99) < 0.004
    fix = report["depth_correction"]
    assert fix["corrected"] and fix["trusted"] == fix["views"] == 20 and not fix["dropped"]
    assert 3 < fix["offset_mm"]["abs_median"] < 9 and fix["rounds"][-1]["distance_mm"] < 2.5
    assert report["consistency"]["sensor_minus_model_mm"]["abs_median"] < 2.5
    with np.load(tmp_path / "out" / "registration.npz") as reg:
        found = dict(zip((int(i) for i in reg["frame_ids"]), reg["depth_offset_m"]))
    assert np.ptp([found[i] + obs.shift[i] for i in poses]) < 0.002        # correction + error is one constant


def tilted(poses, ids, degrees=20.0):
    """The given views with a wrong pose: no depth offset puts their image on the common surface."""
    wrong = np.eye(4)
    wrong[:3, :3] = Rotation.from_euler("x", degrees, degrees=True).as_matrix()
    return {i: (wrong @ T if i in ids else T) for i, T in poses.items()}


def test_views_off_the_common_surface_are_dropped_and_too_many_refuse(tmp_path, monkeypatch):
    poses = ring()
    held = set(sorted(poses)[SETTINGS.check_every // 2::SETTINGS.check_every])
    obs = SceneObs(poses, solved=tilted(poses, {2, 10}))
    patch_sfm(monkeypatch, obs)
    config = pipeline.ReconConfig(segment="background")
    report = SC.reconstruct_scene(obs, tmp_path / "out", config, settings=SETTINGS)
    assert report["depth_correction"]["dropped"] == [2, 10] and report["consensus"]["trusted"] == 18
    assert any("left out" in w for w in report["warnings"])
    with np.load(tmp_path / "out" / "registration.npz") as reg:
        assert [int(i) for i, ok in zip(reg["frame_ids"], reg["trusted"]) if not ok] == sorted(held | {2, 10})
    height = table_distance(np.asarray(trimesh.load(tmp_path / "out" / "surface_object.ply", process=False).vertices))
    assert np.percentile(np.abs(height), 99) < 0.006

    obs.solved = tilted(poses, {i for i in poses if i not in held and i % 3})
    with pytest.raises(NotReconstructable, match="one static scene"):       # by either of the two checks
        SC.reconstruct_scene(obs, tmp_path / "none", config, settings=SETTINGS)


def test_depth_offset_is_found_along_the_rays_and_only_where_the_view_touches_the_surface():
    poses = {i: look_at([0.12 * (i - 2), 0.08 * (i % 3 - 1), -0.5], [0, 0, 0], [0, 1.0, 0]) for i in range(5)}
    wall = trimesh.Trimesh([[-0.6, -0.6, 0], [0.6, -0.6, 0], [0.6, 0.6, 0], [-0.6, 0.6, 0]], [[0, 2, 1], [0, 3, 2]],
                           process=False)
    renderer = MeshRenderer(wall.vertices, wall.faces)
    views = []
    for i, T in poses.items():
        z = renderer.depth(K, T, SIZE)
        views.append(V.DepthView(i, K, T, z, z > 0))
    field = align.DistanceField(V.integrate(views, [-0.35, -0.3, -0.06], [0.35, 0.3, 0.06], voxel=0.01, truncation=0.04,
                                            device="cpu"), min_views=3)
    short = align.with_offset(views[3], -0.012)                   # this image reads 12 mm short
    assert (short.depth[views[3].depth == 0] == 0).all()
    offset, residual = align.depth_offset(short, field)
    assert abs(offset - 0.012) < 0.0005 and residual < 0.0005
    assert np.allclose(align.with_offset(short, offset).depth, views[3].depth, atol=0.0006)
    assert align.depth_offset(align.with_offset(views[3], 0.3), field) is None      # nowhere near the surface


def test_stereo_depth_can_be_fused_instead(tmp_path, monkeypatch):
    """The other depth source: stereo depth maps of the fused views (here exact), no depth correction;
    the held-out sensor images still check the result, and the surface is marked stereo-supported."""
    from scanforge_server.handheld.recon import mvs

    obs = SceneObs(ring())
    patch_sfm(monkeypatch, obs)
    asked = []

    def fake_mvs(o, sfm_m, poses, segment, work, **kwargs):
        asked.append((segment, sorted(poses)))
        return [mvs.StereoView(i, K, poses[i], obs.true_depth[i], obs.label[i] == 0) for i in sorted(poses)]

    monkeypatch.setattr(SC.M, "run_mvs", fake_mvs)
    settings = SC.SceneConfig(min_voxel=0.008, check_every=6, depth_source="stereo")
    report = SC.reconstruct_scene(obs, tmp_path / "out", pipeline.ReconConfig(segment="background"), settings=settings)
    assert asked[0][0] == 0 and len(asked[0][1]) == 20          # the scene label, the views that are not held out
    assert report["stereo"] == {"used": True, "views": 20} and not report["depth_correction"]["corrected"]
    assert report["surface"]["support_vertex_fraction"]["stereo"] == 1.0
    assert report["consistency"]["views"] == 4 and report["consistency"]["sensor_minus_model_mm"]["abs_median"] < 2.5
    height = table_distance(np.asarray(trimesh.load(tmp_path / "out" / "surface_object.ply", process=False).vertices))
    assert np.percentile(np.abs(height), 99) < 0.003


def test_a_phone_that_stands_still_is_refused(tmp_path, monkeypatch):
    """In-hand recordings: the views differ by millimetres. Whatever poses a solver returns for
    them (here even the true ones), the scene is not built."""
    obs = SceneObs(ring(radius=0.004, height=0.45))
    patch_sfm(monkeypatch, obs)
    motion = SC.camera_motion(obs.sfm())
    assert motion["baseline_ratio"] < 0.03
    with pytest.raises(NotReconstructable, match="hardly moved"):
        SC.reconstruct_scene(obs, tmp_path / "out", pipeline.ReconConfig(segment="background"), settings=SETTINGS)
    assert not (tmp_path / "out" / "report.json").exists()


def test_an_unsolved_pose_problem_explains_what_the_scene_needs(tmp_path, monkeypatch):
    def unsolved(*args, **kwargs):
        raise NotReconstructable("The camera poses could not be solved: too few views of the chosen segment connect (4 of 90)")

    monkeypatch.setattr(SC.F, "run_sfm", unsolved)
    with pytest.raises(NotReconstructable, match="too few views.*phone moves around"):
        SC.reconstruct_scene(SceneObs(ring(count=6)), tmp_path / "out", pipeline.ReconConfig(segment="background"))


def test_held_out_views_that_disagree_with_the_surface_refuse(tmp_path, monkeypatch):
    """The views kept back for checking do not show the surface the others built (here: their poses are
    wrong, as when the scene moved between them): no model."""
    poses = ring()
    held = set(sorted(poses)[SETTINGS.check_every // 2::SETTINGS.check_every])
    obs = SceneObs(poses, solved=tilted(poses, held))
    patch_sfm(monkeypatch, obs)
    with pytest.raises(NotReconstructable, match="do not agree on one static scene"):
        SC.reconstruct_scene(obs, tmp_path / "out", pipeline.ReconConfig(segment="background"), settings=SETTINGS)


def test_occluder_is_refused_and_focus_keeps_its_path(tmp_path, monkeypatch):
    class Reached(Exception):
        pass

    def object_path(obs, segment, work, **kwargs):
        assert segment == 1
        raise Reached()

    calls = []

    def scene_path(obs, out, config, **kwargs):
        calls.append((config.segment, sorted(kwargs)))
        return {"segment": config.segment}

    monkeypatch.setattr(pipeline.F, "run_sfm", object_path)
    # The dispatch imports the scene module when it runs; other test files reload the package, so
    # patch the module that import will find now, not the one this file imported at collection.
    import importlib

    monkeypatch.setattr(importlib.import_module(SC.__name__), "reconstruct_scene", scene_path)
    obs = SceneObs(ring(count=6))
    with pytest.raises(NotReconstructable, match="occluder.*rigid"):
        pipeline.reconstruct(obs, tmp_path / "occluder", pipeline.ReconConfig(segment="occluder"))
    assert not (tmp_path / "occluder").exists() and not calls
    with pytest.raises(Reached):                                 # focus still starts with its own pose solve
        pipeline.reconstruct(obs, tmp_path / "focus", pipeline.ReconConfig(segment="focus"))
    assert not calls
    report = pipeline.reconstruct(obs, tmp_path / "background", pipeline.ReconConfig(segment="background"))
    assert report == {"segment": "background"} and calls == [("background", ["cancel", "progress", "reuse_sfm"])]


def test_trusted_pixels_keep_clear_of_other_labels_edges_and_range():
    labels = np.zeros((60, 80), np.uint8)
    labels[20:40, 30:50] = 1                                     # the object
    labels[:, :4] = 255                                          # unavailable
    clear = SC.clear_of_other_labels(labels, margin=0.05)        # 4 px
    assert not clear[20:40, 30:50].any() and not clear[18, 40] and not clear[30, 52] and clear[14, 40]
    assert not clear[30, 6] and clear[30, 10] and clear[59, 79]  # the image border is not another label
    assert SC.clear_of_other_labels(np.zeros((6, 8), np.uint8), 0.05).all()

    depth = np.full((60, 80), 1.0, np.float32)
    depth[:, 60:] = 1.2                                          # a step: both sides of it are untrusted
    depth[50:, :] = 4.0                                          # beyond the range
    depth[5, 20] = 0                                             # a hole does not spoil its neighbours
    Kd = np.array([[50.0, 0, 39.5], [0, 50.0, 29.5], [0, 0, 1]])
    ok = SC.trusted_pixels(depth, Kd, clear, Kd, max_depth=3.0, max_relative_step=0.03)
    assert ok[10, 20] and ok[5, 21] and not ok[5, 20] and not ok[30, 40] and not ok[10, 59] and not ok[10, 60]
    assert ok[10, 70] and not ok[55, 20]
    # Labels at twice the resolution of the depth grid are looked up through the intrinsics.
    big = np.kron(clear.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    Kl = np.array([[100.0, 0, 79.5], [0, 100.0, 59.5], [0, 0, 1]])
    assert np.array_equal(SC.trusted_pixels(depth, Kd, big, Kl, max_depth=3.0, max_relative_step=0.03), ok)


def test_open_surface_has_one_skin_and_drops_crumbs():
    """A wall seen from one side: no second skin where measured solid meets unmeasured space,
    and a far-off speck is dropped."""
    poses = {i: look_at([0.1 * (i - 2), 0.05 * (i % 2), -0.5], [0, 0, 0], [0, 1.0, 0]) for i in range(5)}
    wall = trimesh.Trimesh([[-0.4, -0.4, 0], [0.4, -0.4, 0], [0.4, 0.4, 0], [-0.4, 0.4, 0]], [[0, 2, 1], [0, 3, 2]],
                           process=False)
    speck = trimesh.creation.box(extents=[0.012, 0.012, 0.002])
    speck.apply_translation([0.1, 0.1, -0.15])
    both = trimesh.util.concatenate([wall, speck])
    renderer = MeshRenderer(both.vertices, both.faces)
    views = []
    for i, T in poses.items():
        z = renderer.depth(K, T, SIZE)
        views.append(V.DepthView(i, K, T, z, z > 0))
    volume = V.integrate(views, [-0.3, -0.25, -0.2], [0.3, 0.25, 0.06], voxel=0.01, truncation=0.03, device="cpu")
    plain = V.extract_mesh(volume.tsdf, volume.origin, volume.voxel, keep_largest=False)[0]
    assert (plain[:, 2] > 0.02).any()                            # what the plain level set would add behind the wall
    vertices, faces = SC.open_surface(volume, min_views=3, min_piece_area=0.01)
    assert np.abs(vertices[:, 2]).max() < 0.004 and len(faces) > 500
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert not mesh.is_watertight and len(mesh.split(only_watertight=False)) == 1
    normals = mesh.face_normals[mesh.area_faces > 1e-9]
    assert (normals[:, 2] < -0.9).all()                          # the free side (towards the cameras) is outside


def test_main_plane_finds_the_table_among_other_things():
    rng = np.random.default_rng(0)
    table = np.c_[rng.uniform(-0.4, 0.4, (4000, 2)), rng.normal(0, 0.001, 4000)]
    wall = np.c_[rng.uniform(-0.4, 0.4, 1500), np.full(1500, 0.4), rng.uniform(0, 0.5, 1500)]
    T = tilt()
    points = gt_eval.apply(T, np.concatenate([table, wall]))
    n, d, inliers = SC.main_plane(points, tolerance=0.005)
    assert abs(abs(n @ T[:3, 2]) - 1) < 1e-4 and inliers[:4000].mean() > 0.99 and inliers[4000:].mean() < 0.05
