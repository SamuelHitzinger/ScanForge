"""Exercise learned support through the complete object meshing/export path."""

import numpy as np
import trimesh

from test_recon_core import K, SIZE, SceneObs, scene, sparse_result  # noqa: F401


def test_affinegs_prediction_support_end_to_end(scene, tmp_path, monkeypatch):
    from scanforge_server.handheld.recon import affinegs as A, mvs, pipeline

    _, _, poses, depth, labels = scene
    sfm, _ = sparse_result(scene)
    def fake_sfm(obs, segment, work, **kwargs):
        sfm.stats = {"frames_used": len(poses), "frames_registered": len(poses)}
        return sfm
    def fake_mvs(obs, sfm_m, trusted, segment, work, **kwargs):
        views = []
        for i in sorted(trusted):
            z = depth[i].copy()
            z[:SIZE[1] // 2] = 0  # upper surface has no measured texture
            views.append(mvs.StereoView(i, K, trusted[i], z, labels[i] > 0))
        return views
    sequence = iter(sorted(poses))
    class Prior:
        def __call__(self, rgb):
            z = depth[next(sequence)]
            return 1 / np.maximum(z, 1e-6)
    monkeypatch.setattr(pipeline.F, "run_sfm", fake_sfm)
    monkeypatch.setattr(pipeline.M, "run_mvs", fake_mvs)
    monkeypatch.setattr(A, "DepthAnythingPrior", lambda **kwargs: Prior())
    original_refine, proposal = A.refine, {}
    def refine(*args, **kwargs):
        result = original_refine(*args, **kwargs)
        proposal["volume"], proposal["changed"] = result[1:3]
        return result
    monkeypatch.setattr(A, "refine", refine)
    original_measured = pipeline.V.measured_vertices
    def measured(*args, **kwargs):
        mask = original_measured(*args, **kwargs)
        proposal["measured"] = mask
        return mask
    monkeypatch.setattr(pipeline.V, "measured_vertices", measured)
    config = pipeline.ReconConfig(grid=110, coarse_grid=140, hull_width=SIZE[0],
                                  affinegs=A.AffineGSConfig(min_anchors=64, min_gradients=16))
    report = pipeline.reconstruct(SceneObs(scene), tmp_path, config)
    assert report["affinegs"]["used"], report["affinegs"]
    assert report["stereo"]["used"]
    assert any("prediction" in note for note in report["warnings"])
    assert any("not its Gaussian optimizer" in note for note in report["limits"])
    with np.load(tmp_path / "support.npz") as data:
        classes = data["vertex_class"]
    assert (classes == 4).any() and (classes == 2).any()
    assert (classes[proposal["measured"] & (classes > 0)] == 2).all()
    vertices = trimesh.load(tmp_path / "surface_object.ply", process=False).vertices
    influenced = A.learned_vertices(proposal["volume"], proposal["changed"], vertices, smooth=config.smooth_voxels)
    assert influenced[classes == 4].all()
    glb = next(iter(trimesh.load(tmp_path / "model.glb", process=False).geometry.values()))
    assert np.array_equal(np.asarray(glb.vertex_attributes["_SUPPORT"]).reshape(-1), classes)
