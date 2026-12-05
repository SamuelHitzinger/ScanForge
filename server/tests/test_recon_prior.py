"""The reconstruction's generative shape prior (recon/prior.py) without its GPU model: the strict merge on analytic
fields, the switch that keeps it from filling unseen surface, availability, and the pipeline hook end to end with the
generator replaced by a stand-in."""
from __future__ import annotations

import numpy as np
import pytest
import trimesh

from scanforge_server.handheld.recon import gt_eval, hull as H, prior as PR, volume as V
from scanforge_server.handheld.recon.preview import look_at
from scanforge_server.handheld.recon.render import MeshRenderer

from test_recon_core import K, SIZE, SceneObs, scene, sparse_result  # noqa: F401  (scene is a fixture)

VOX = 0.0005
LO = np.array([-0.04, -0.04, -0.04])


def grid():
    n = int(round(0.08 / VOX)) + 1
    idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    return idx * VOX + LO, (n, n, n)


def sphere_field(radius):
    pts, dims = grid()
    return (np.linalg.norm(pts, axis=1) - radius).reshape(dims).astype(np.float32)


def views_of_sphere(radius=0.03, count=12, elevations=(-30, 0, 30)):
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    r = MeshRenderer(mesh.vertices, mesh.faces)
    out = []
    for k in range(count):
        a, e = 2 * np.pi * k / count, np.radians(elevations[k % len(elevations)])
        T = look_at(0.3 * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]), np.zeros(3))
        out.append(H.HullView(k, K, T, (r.depth(K, T, SIZE) > 0).astype(np.uint8)))
    return out


def observed_of(field, measured_half=True):
    v, f = V.extract_mesh(field, LO, VOX, smooth=0.8)
    cls = np.ones(len(v), np.uint8)
    if measured_half:
        cls[v[:, 0] > 0] = 2                                  # +x half "stereo-measured", -x half outline-only
    return v, f, cls


def dented(depth, radius=0.03, at=(1, 0, 0)):
    """A sphere with a dent ``depth`` deep where ``at`` points (a concavity no outline shows)."""
    pts, dims = grid()
    base = np.linalg.norm(pts, axis=1) - radius
    c = np.asarray(at, float) * (radius + 0.008 - depth)
    dent = 0.008 - np.linalg.norm(pts - c, axis=1)            # inside the cutter: positive
    field = np.maximum(base, dent).reshape(dims)
    v, f = V.extract_mesh(field.astype(np.float32), LO, VOX, smooth=0.0)
    return v, f


def run_merge(field, gen, observed, seen=None, mode="strict", views=None):
    cv, cf = V.extract_mesh(field, LO, VOX, smooth=0.8)
    seen = np.ones(len(cf), bool) if seen is None else seen(cv, cf)
    return PR.merge(field, field.copy(), None, LO, VOX, views or views_of_sphere(), 1, gen[0], gen[1], observed, (cv, cf, seen),
                    cfg=PR.PriorConfig(), mode=mode, min_views=3, smooth=0.8)


def test_measured_surface_is_frozen_and_carving_is_bounded():
    field = sphere_field(0.03)
    observed = observed_of(field)
    # the prior has a 2 mm dent on the measured side and one on the outline-only side, and a 6 mm one at the top
    gv, gf = dented(0.002, at=(1, 0, 0))
    g2 = dented(0.002, at=(-1, 0, 0))
    g3 = dented(0.006, at=(0, 0, 1))
    pts, dims = grid()
    gsdf = np.maximum.reduce([PR.mesh_sdf(m[0], m[1], pts) for m in ((gv, gf), g2, g3)]).reshape(dims)
    gm = V.extract_mesh(gsdf.astype(np.float32), LO, VOX, smooth=0.0)
    merged, info, zone, frozen = run_merge(field, gm, observed)
    assert info["outline_guard"]["passed"]
    assert np.array_equal(merged[frozen], field[frozen])      # measured surface: exactly the pipeline's field
    v, f = V.extract_mesh(merged, LO, VOX, smooth=0.8)
    r = np.linalg.norm(v, axis=1)
    measured_side = v[:, 0] > 0.025
    assert r[measured_side].min() > 0.0295                    # the measured dent was not taken
    minus_x = (v[:, 0] < -0.025) & (np.abs(v[:, 1]) < 0.004) & (np.abs(v[:, 2]) < 0.004)
    assert 0.0275 < r[minus_x].min() < 0.0290                 # the outline-only dent was (about 2 mm)
    top = (v[:, 2] > 0.02) & (np.abs(v[:, 0]) < 0.004) & (np.abs(v[:, 1]) < 0.004)
    assert r[top].min() > 0.030 - 0.003 - 2 * VOX             # the 6 mm dent is held at the 3 mm cap


def test_unseen_fill_and_the_switch_that_turns_it_off():
    field = sphere_field(0.03)
    observed = observed_of(field, measured_half=False)
    pts, dims = grid()
    # the prior says: flat underside 2.5 mm above the sphere's bottom (within the merge's 3 mm reach of unseen faces)
    flat = np.maximum(np.linalg.norm(pts, axis=1) - 0.03, -(pts[:, 2] + 0.0275)).reshape(dims).astype(np.float32)
    gen = V.extract_mesh(flat, LO, VOX, smooth=0.0)

    def bottom_unseen(cv, cf):
        return ~(cv[cf][:, :, 2].mean(1) < -0.026)            # faces below -26 mm: no view saw them

    above = views_of_sphere(elevations=(35, 55))              # cameras above, as round a standing object: the
    filled, info, zone, _ = run_merge(field, gen, observed, seen=bottom_unseen, mode="strict", views=above)  # underside
    kept, info2, _, _ = run_merge(field, gen, observed, seen=bottom_unseen, mode="carve", views=above)       # is no
    cut, info3, _, _ = run_merge(field, gen, observed, seen=bottom_unseen, mode="intersect", views=above)    # outline
    zf = V.extract_mesh(filled, LO, VOX, smooth=0.8)[0][:, 2].min()
    zk = V.extract_mesh(kept, LO, VOX, smooth=0.8)[0][:, 2].min()
    zi = V.extract_mesh(cut, LO, VOX, smooth=0.8)[0][:, 2].min()
    assert (zone == 2).any() and (info["mode"], info2["mode"], info3["mode"]) == ("strict", "carve", "intersect")
    assert zi > -0.0287                                       # intersect keeps the prior's removal ...
    assert zf > -0.0287 and zk < -0.0295                      # from the prior / left as the views made it


def test_intersect_never_adds_material():
    """Whatever the prior holds, the intersect mode is solid only where the pipeline's own field is solid."""
    field = sphere_field(0.03)
    observed = observed_of(field)
    big = trimesh.creation.icosphere(subdivisions=4, radius=0.036)          # a prior larger than the object ...
    pts, dims = grid()
    big_dent = np.maximum(np.linalg.norm(pts, axis=1) - 0.036, -(np.linalg.norm(pts - [-0.03, 0, 0], axis=1) - 0.004))
    gen = V.extract_mesh(big_dent.reshape(dims).astype(np.float32), LO, VOX, smooth=0.0)  # ... with one dent
    merged, info, _, frozen = run_merge(field, gen, observed, mode="intersect")
    assert info["outline_guard"]["passed"] and np.all(merged >= field - 1e-6)            # nothing added anywhere
    assert np.array_equal(merged[frozen], field[frozen])


class _FullGridSdf(PR.GridSdf):
    """Every voxel exact from the start: what the merge computed before it went banded."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ensure(np.ones(self.values.size, bool))


def test_banded_grid_sdf_is_exact_where_it_is_read():
    gv, gf = dented(0.004, at=(0, 0, 1))
    pts, dims = grid()
    full = PR.mesh_sdf(gv, gf, pts)
    g = PR.GridSdf(gv, gf, LO, VOX, dims)
    near = g.near(0.006)
    assert near[np.abs(full) < 0.006].all() and near.mean() < 0.5         # a superset of the band, far from all of it
    assert np.array_equal(g.ensure(near)[near], full[near])               # and the same numbers there
    assert np.all(np.abs(full[~near]) >= 0.006)


def test_banded_grid_sdf_holds_far_from_the_origin():
    """Open3D measures from float32 positions; 1000 km from the origin a float32 step is 6 cm, and the band must
    still contain every voxel that measures inside it (Sol's review: 1e6 m, 1 cm voxels)."""
    box = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
    off = np.array([1e6, 0, 0])
    v = np.asarray(box.vertices) + off
    lo, voxel, dims = off - 0.15, 0.01, (31, 31, 31)
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in dims], indexing="ij"), -1).reshape(-1, 3)
    full = PR.mesh_sdf(v, box.faces, idx * voxel + lo)
    g = PR.GridSdf(v, box.faces, lo, voxel, dims)
    near = g.near(0.006)
    assert near[np.abs(full) < 0.006].all()
    assert np.array_equal(g.ensure(near)[near], full[near])


@pytest.mark.parametrize("mode", ["strict", "intersect", "carve"])
def test_banded_merge_equals_the_full_grid_merge(monkeypatch, mode):
    field = sphere_field(0.03)
    observed = observed_of(field)
    gen = dented(0.004, at=(-1, 0, 0))
    banded = run_merge(field, gen, observed, mode=mode)
    monkeypatch.setattr(PR, "GridSdf", _FullGridSdf)
    full = run_merge(field, gen, observed, mode=mode)
    for a, b in ((banded[0], full[0]), (banded[2], full[2]), (banded[3], full[3])):
        assert np.array_equal(a, b)
    assert banded[1] == full[1]


def test_unknown_mode_is_refused():
    field = sphere_field(0.03)
    with pytest.raises(ValueError, match="prior_mode"):
        run_merge(field, V.extract_mesh(field, LO, VOX), observed_of(field), mode="fill-everything")


def test_availability_reports_why(monkeypatch, tmp_path):
    assert PR.availability() == (False, "disabled by SCANFORGE_SHAPE_PRIOR")   # tests run without it (conftest)
    monkeypatch.setenv("SCANFORGE_SHAPE_PRIOR", "on")
    monkeypatch.setenv("SCANFORGE_SHAPE_PRIOR_ROOT", str(tmp_path / "nowhere"))
    ok, why = PR.availability()
    assert not ok and "not installed" in why


def test_stereo_vertices_are_never_relabelled():
    own = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.02, 0, 0]])
    placed = np.array([[0.0, 0, 0.001], [0.01, 0, 0.001], [0.02, 0, 0.0001]])   # moved 1 mm, 1 mm, 0.1 mm
    cls = np.array([2, 1, 1], np.uint8)
    assert PR.prior_vertices(placed, own, PR.PriorConfig(), cls).tolist() == [False, True, False]


def test_runtime_identity_follows_availability(monkeypatch):
    assert PR.runtime_identity() == {"available": False, "reason": "disabled"}           # (conftest)
    monkeypatch.setenv("SCANFORGE_SHAPE_PRIOR", "on")
    monkeypatch.setenv("SCANFORGE_SHAPE_PRIOR_ROOT", "/nowhere/at/all")
    assert PR.runtime_identity() == {"available": False, "reason": "not installed"}


def test_canonical_frame_round_trip():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(500, 3)) * [0.03, 0.01, 0.02] + [0.1, -0.2, 0.3]
    R = PR.canonical_rotation(pts, up=[0.2, 0.1, 0.97])
    P = pts @ R.T
    centre, k = PR.normalisation(P)
    Pn = (P - centre) * k
    assert np.isclose(np.abs(Pn).max(), 0.98) and np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.allclose((Pn / k + centre) @ R, pts)            # the inverse prior.apply uses
    up = R @ (np.array([0.2, 0.1, 0.97]) / np.linalg.norm([0.2, 0.1, 0.97]))
    assert np.allclose(up, [0, 1, 0], atol=1e-9)              # up -> +Y as in the model's examples


def _run_scene(scene, tmp_path, monkeypatch, *, mode, prior_mode="intersect", name="out"):
    """The analytic scene end to end; the generator is replaced (mode: none = prior unavailable, hull = the observed
    points' convex hull, fail = the generator dies)."""
    from scanforge_server.handheld.recon import mvs, pipeline

    vertices, faces, poses, depth, labels = scene
    sfm, _ = sparse_result(scene)

    def fake_sfm(obs, segment, work, **kwargs):
        sfm.stats = {"frames_used": len(poses), "frames_registered": len(poses)}
        return sfm

    def fake_mvs(obs, sfm_m, trusted, segment, work, **kwargs):     # stereo on the left half of each view only
        return [mvs.StereoView(i, K, trusted[i], np.where(np.arange(SIZE[0])[None] < SIZE[0] // 2, depth[i], 0),
                               labels[i] > 0) for i in trusted]

    def fake_generate(work, cfg, *, cancel=None):
        if mode == "fail":
            raise RuntimeError("generator exited with 1: CUDA out of memory")
        p = np.load(work / "points.npy")
        trimesh.convex.convex_hull(p).export(work / "gen_normalised.ply")
        return work / "gen_normalised.ply"

    monkeypatch.setattr(pipeline.F, "run_sfm", fake_sfm)
    monkeypatch.setattr(pipeline.M, "run_mvs", fake_mvs)
    monkeypatch.setattr(pipeline.PR, "generate", fake_generate)          # the module the pipeline holds (other tests reload)
    monkeypatch.setattr(pipeline.PR, "availability",
                        lambda: (False, "not installed (test)") if mode == "none" else (True, "test"))
    config = pipeline.ReconConfig(grid=110, coarse_grid=140, hull_width=SIZE[0], prior_mode=prior_mode)
    out = tmp_path / name
    report = pipeline.reconstruct(SceneObs(scene), out, config)
    with np.load(out / "support.npz") as s:
        cls = s["vertex_class"]
    return report, trimesh.load(out / "surface_object.ply", process=False), cls


def test_pipeline_without_the_prior_installed(scene, tmp_path, monkeypatch):  # noqa: F811
    report, _, cls = _run_scene(scene, tmp_path, monkeypatch, mode="none")
    sp = report["shape_prior"]
    assert sp["enabled"] and not sp["used"] and "not installed" in sp["reason"]
    assert any("shape prior did not run" in w for w in report["warnings"]) and not (cls == PR.PRIOR_CLASS).any()


def test_pipeline_survives_a_failing_generator(scene, tmp_path, monkeypatch):  # noqa: F811
    report, mesh, _ = _run_scene(scene, tmp_path, monkeypatch, mode="fail")
    assert not report["shape_prior"]["used"] and "CUDA out of memory" in report["shape_prior"]["reason"]
    assert any("shape prior failed" in w for w in report["warnings"]) and len(mesh.vertices) > 1000


@pytest.mark.parametrize("prior_mode", PR.MODES)
def test_pipeline_with_the_prior_keeps_measured_surface(scene, tmp_path, monkeypatch, prior_mode):  # noqa: F811
    """An accepted prior (the observed points' hull: it may close concavities, never measured ones) changes no
    stereo-measured vertex of the run without it, and only what it placed is class 4."""
    base, mesh0, cls0 = _run_scene(scene, tmp_path, monkeypatch, mode="none", name="without")
    report, mesh, cls = _run_scene(scene, tmp_path, monkeypatch, mode="hull", prior_mode=prior_mode, name="with")
    sp = report["shape_prior"]
    assert sp["used"], sp
    assert sp["mode"] == prior_mode and "registration" in sp and sp["outline_guard"]["passed"]
    measured = np.asarray(mesh0.vertices)[cls0 == 2]
    d = gt_eval.distance_to_mesh(measured, mesh.vertices, mesh.faces)
    assert np.percentile(d, 99) < 1e-4                     # measured surface: where it was
    from scipy.spatial import cKDTree
    moved = cKDTree(np.asarray(mesh0.vertices)).query(np.asarray(mesh.vertices))[0] > PR.PriorConfig().moved_m
    assert np.array_equal(cls == PR.PRIOR_CLASS, moved & (cls != 2))
    assert report["surface"]["unobserved_removed"] == (False if prior_mode == "strict" else base["surface"]["unobserved_removed"])
