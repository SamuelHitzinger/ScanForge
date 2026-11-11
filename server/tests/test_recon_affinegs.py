"""AffineGS adapter evidence gates; no network downloads during unit tests."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest
import trimesh

from scanforge_server.handheld.recon import affinegs as A, volume as V
from scanforge_server.handheld.recon.export import write_model
from scanforge_server.tools import Cancelled


def fixture_depth():
    y, x = np.indices((160, 192))
    z = .2 + .006 * np.sin(x / 19) + .005 * np.cos(y / 15)
    relative = (1 + .04 * np.sin(x / 90)) * z + .003 * np.cos(x / 80)
    anchors = np.where((x % 32 < 22) & (y % 32 < 24), z, 0)
    return 1 / relative, z, anchors, np.ones(z.shape, bool)


def test_spatial_rectification_beats_global_on_withheld_geometry():
    d, truth, anchors, mask = fixture_depth()
    predicted, report = A.rectify(d, anchors, mask, A.AffineGSConfig())
    row = report["components"][0]
    assert report["used"] and row["held_out_evaluated"] > 1000
    assert row["median_mm"] < .3 and row["median_mm"] < row["global_median_mm"] / 3
    unseen = (anchors == 0) & (predicted > 0)
    assert unseen.sum() > 1000
    assert np.median(np.abs(predicted[unseen] - truth[unseen])) * 1000 < .4


def test_large_gap_cannot_borrow_nearby_validation_to_extrapolate():
    d, _, anchors, mask = fixture_depth()
    anchors[:, 72:124] = 0
    d[:, 72:124] *= 1.4  # plausible-looking but unmeasured distortion in a deep gap
    output, report = A.rectify(d, anchors, mask, A.AffineGSConfig())
    assert not output[:, 96:100].any()
    for row in report["components"]:
        if row["used"]:
            assert row["validated_distance_px"] < 20
            assert row["validation_block_px"] >= 48


def test_masked_background_and_disconnected_components_cannot_seed_geometry():
    d, _, anchors, mask = fixture_depth()
    mask[:, 85:100] = False
    anchors[:, 100:] = 0
    baseline, _ = A.rectify(d, anchors, mask, A.AffineGSConfig())
    d[~mask], anchors[~mask] = 1e100, 1e90
    d[:, 100:] = np.nan
    changed, _ = A.rectify(d, anchors, mask, A.AffineGSConfig())
    assert np.array_equal(baseline[:, :85], changed[:, :85])
    assert not baseline[:, 85:].any() and not changed[:, 85:].any()


@pytest.mark.parametrize("failure", ["constant", "absent", "nonfinite", "sparse", "wrong"])
def test_unanchored_or_bad_predictions_abstain(failure):
    d, _, anchors, mask = fixture_depth()
    if failure == "constant":
        d[:] = 1
    elif failure == "absent":
        anchors[:] = 0
    elif failure == "nonfinite":
        d[:] = np.inf
    elif failure == "sparse":
        anchors[1::2] = 0
        anchors[:, 1::2] = 0
    else:
        d = np.random.default_rng(10).uniform(1, 5, d.shape)
    output, report = A.rectify(d, anchors, mask, A.AffineGSConfig())
    assert not report["used"] and not output.any() and np.isfinite(output).all()


def plane_views():
    K = np.array([[100., 0, 31.5], [0, 100., 31.5], [0, 0, 1]])
    result = []
    for i in range(4):
        T = np.eye(4)
        T[0, 3] = .005 * i
        depth = np.full((64, 64), .2, np.float32)
        result.append(V.DepthView(i, K, T, depth, depth > 0))
    return result


def test_consistency_uses_calibrated_axial_depth_distinct_views_and_masks():
    views = plane_views()
    views[-1].depth[:] = .21
    views[-1].surface[:, :32] = False
    filtered = A.consistent_views(views, A.AffineGSConfig())
    assert filtered[0].surface.mean() > .7
    assert not filtered[-1].surface.any()
    for view in views:
        view.T_CO[:] = np.eye(4)  # duplicate pose cannot certify learned geometry
    assert not any(v.surface.any() for v in A.consistent_views(views, A.AffineGSConfig()))


def test_multiple_frames_from_only_two_camera_centres_do_not_certify_a_surface():
    views = plane_views()
    views[2].T_CO[:] = views[0].T_CO
    views[3].T_CO[:] = views[1].T_CO
    assert not any(v.surface.any() for v in A.consistent_views(views, A.AffineGSConfig()))


def test_cancellation_is_never_a_fallback():
    event = Event()
    event.set()
    with pytest.raises(Cancelled):
        A.consistent_views(plane_views(), A.AffineGSConfig(), cancel=event)
    with pytest.raises(Cancelled):
        V.integrate(plane_views(), [-.01] * 3, [.01] * 3, voxel=.002, truncation=.003, cancel=event)


def test_learned_carving_is_bounded_and_stereo_wins():
    shape = (25, 25, 25)
    occupied = np.zeros(shape, bool)
    occupied[3:-3, 3:-3, 3:-3] = True
    baseline = V.hull_field(occupied, .001, .003)
    depth_field = np.ones(shape, np.float32)
    depth_field[:, :, 9:] = -1
    count = np.full(shape, 4, np.int16)
    near = np.zeros(shape, np.int16)
    near[:, :, 8:10] = 4
    vol = V.Volume(np.zeros(3), .001, depth_field, count.astype(float), .003, count, near)
    candidate, changed = A.carve(vol, baseline, None, A.AffineGSConfig())
    assert changed.any() and (candidate >= baseline).all()
    from scipy.ndimage import distance_transform_edt

    assert not changed[distance_transform_edt(baseline < 0) * .001 > .004].any()
    stereo = V.Volume(vol.origin, vol.voxel, baseline, vol.weight, vol.truncation, count, near)
    protected, changed = A.carve(vol, baseline, stereo, A.AffineGSConfig())
    assert np.array_equal(protected, baseline) and not changed.any()


def test_missing_prior_and_disabled_adapter_retain_baseline(monkeypatch):
    baseline = np.zeros((3, 3, 3), np.float32)
    empty = A.refine(None, [], [], baseline, None, 0, 1, .001, A.AffineGSConfig())
    assert empty[0] is baseline and not empty[-1]["used"]
    assert "anchors" in empty[-1]["reason"]
    def missing(*args, **kwargs):
        raise A.PriorUnavailable("pinned model absent")
    monkeypatch.setattr(A, "build_priors", missing)
    fallback = A.refine(None, [1, 2, 3], [], baseline, object(), 0, 1, .001, A.AffineGSConfig())
    assert fallback[0] is baseline and "pinned model absent" in fallback[-1]["reason"]
    def cancelled(*args, **kwargs):
        raise Cancelled()
    monkeypatch.setattr(A, "build_priors", cancelled)
    with pytest.raises(Cancelled):
        A.refine(None, [1, 2, 3], [], baseline, object(), 0, 1, .001, A.AffineGSConfig())
    disabled = A.refine(None, [1, 2, 3], [], baseline, object(), 0, 1, .001,
                        replace(A.AffineGSConfig(), enabled=False))
    assert disabled[0] is baseline and disabled[-1]["reason"] == "disabled"


def test_inference_failure_is_retryable_and_not_sealed_as_fallback(monkeypatch):
    def failing(*args, **kwargs):
        raise RuntimeError("CUDA inference failed")
    monkeypatch.setattr(A, "build_priors", failing)
    with pytest.raises(RuntimeError, match="CUDA inference failed"):
        A.refine(None, [1, 2, 3], [], np.zeros((3, 3, 3)), object(), 0, 1, .001, A.AffineGSConfig())


def test_thin_plate_is_never_removed_by_opposing_learned_depth():
    occupied = np.zeros((31, 31, 31), bool)
    occupied[3:-3, 3:-3, 14:17] = True
    baseline = V.hull_field(occupied, .001, .003)
    counts = np.full(occupied.shape, 4, np.int16)
    volume = V.Volume(np.zeros(3), .001, np.ones_like(baseline), counts.astype(float), .003, counts, counts)
    field, changed = A.carve(volume, baseline, None, A.AffineGSConfig())
    assert not changed.any() and np.array_equal(field, baseline)


def test_learned_class_survives_glb_and_ply_export(tmp_path):
    mesh = trimesh.creation.box(extents=[.03, .02, .01])
    classes = np.full(len(mesh.vertices), 4, np.uint8)
    report = write_model(tmp_path, mesh.vertices, mesh.faces, support=classes)
    assert report["checks"]["ok"]
    glb = next(iter(trimesh.load(tmp_path / "model.glb", process=False).geometry.values()))
    assert (np.asarray(glb.vertex_attributes["_SUPPORT"]).reshape(-1) == 4).all()
    assert glb.metadata["support_classes"]["4"] == "learned-affinegs"
    ply = trimesh.load(tmp_path / "model.ply", process=False)
    assert (ply.metadata["_ply_raw"]["vertex"]["data"]["support"] == 4).all()


@pytest.mark.parametrize("failure", ["outline", "sensor", "none"])
def test_proposal_guards_roll_back_transactionally(monkeypatch, failure):
    from scanforge_server.handheld.recon import verify

    shape, voxel = (25, 25, 25), .001
    occupied = np.zeros(shape, bool)
    occupied[3:-3, 3:-3, 3:-3] = True
    baseline = V.hull_field(occupied, voxel, .003)
    zeros = np.zeros(shape, np.int16)
    stereo = V.Volume(np.full(3, -.012), voxel, baseline, zeros.astype(float), .003, zeros, zeros)
    priors = plane_views()
    for view in priors:
        view.T_CO[2, 3] = .2
        view.depth[:] = .194
    monkeypatch.setattr(A, "build_priors", lambda *args, **kwargs: (priors, {"used": True}))
    calls = iter([.99, .9 if failure == "outline" else .99])
    monkeypatch.setattr(verify, "outline_scores", lambda *args: {0: {"iou": next(calls)}})
    sensor_calls = iter([1., 2. if failure == "sensor" else 1.])
    monkeypatch.setattr(verify, "sensor_agreement", lambda *args: {"median_abs_mm": next(sensor_calls)})
    field, volume, changed, report = A.refine(None, [1, 2, 3], priors, baseline, stereo, stereo.origin,
                                            stereo.origin + np.array(shape) * voxel - voxel,
                                            voxel, A.AffineGSConfig())
    if failure == "none":
        assert report["used"] and changed.any() and volume is not None and not np.array_equal(field, baseline)
    else:
        assert not report["used"] and volume is None and changed is None
        assert field is baseline and failure in report["reason"]


def test_stage_revision_includes_prior_readiness_and_settings(monkeypatch):
    from scanforge_server.handheld.recon import affinegs as active, stage
    from types import SimpleNamespace

    ctx = SimpleNamespace(job={"reconstruction": {"enabled": True, "segment": "focus"}})
    monkeypatch.setattr(active, "runtime_identity", lambda: {"cached": False})
    missing = stage._config(ctx)
    monkeypatch.setattr(active, "runtime_identity", lambda: {"cached": True})
    ready = stage._config(ctx)
    assert missing != ready and ready["reconstruction"]["affinegs"]["enabled"]
    assert stage.revision_id("a", missing, "c") != stage.revision_id("a", ready, "c")


def test_prior_crop_preserves_integer_centres_and_excludes_occluders(monkeypatch):
    y, x = np.indices((100, 100))
    image = np.stack([np.full_like(x, 5), y, x], -1).astype(np.uint8)
    labels = np.ones((100, 100), np.uint8)
    labels[:, :25] = 2
    K = np.array([[200., 0, 49.5], [0, 200., 49.5], [0, 0, 1]])
    crop_K = K.copy()
    crop_K[0, 0] *= .5
    crop_K[1, 1] *= .5
    crop_K[0, 2] = (49.5 - 10 + .5) * .5 - .5
    crop_K[1, 2] = (49.5 - 6 + .5) * .5 - .5
    depth = np.full((32, 32), .2, np.float32)
    from scanforge_server.handheld.recon.mvs import StereoView
    class Obs:
        def image(self, fid):
            return image, K
        def labels(self, fid, size):
            return labels
    seen = []
    def predictor(rgb):
        seen.append(rgb.copy())
        return np.ones((32, 32))
    def rectify(disparity, anchors, mask, config):
        assert not mask[:, :10].any() and mask[10, 12]
        assert np.array_equal(anchors, depth)
        return np.zeros_like(anchors), {"used": False}
    monkeypatch.setattr(A, "rectify", rectify)
    view = StereoView(0, crop_K, np.eye(4), depth, depth > 0)
    A.build_priors(Obs(), [view], A.AffineGSConfig(), predictor=predictor)
    # u=12 -> original x=34.5; v=10 -> y=26.5. No half-pixel drift.
    assert np.array_equal(seen[0][10, 12], [35, 27, 5])
    assert (seen[0][:, :10] == 127).all()


def test_smooth_concavity_ablation_runs_real_mesher(tmp_path):
    import importlib.util
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "scripts/recon/evaluate_affinegs.py"
    spec = importlib.util.spec_from_file_location("evaluate_affinegs_fixture", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    small = module.run(tmp_path / "gap5")["results"]
    assert small["affinegs_local"]["basin_median_mm"] <= small["no_prior"]["basin_median_mm"]
    results = module.run(tmp_path / "gap7", gap_radius=.007)["results"]
    local = results["affinegs_local"]
    assert local["basin_median_mm"] < results["no_prior"]["basin_median_mm"] - .5
    assert local["basin_median_mm"] < results["global_affine"]["basin_median_mm"] - .5
    assert local["learned_vertices"] > 0
