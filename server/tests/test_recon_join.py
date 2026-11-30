"""Verified joining of a flip pass (docs/SCAN-MODES.md, milestone 4) on analytic passes.

Each pass is the object's surface as one recording measures it: a standing object is never seen from below, so each
pass lacks the faces it stood on (they are marked unobserved). The second pass is the object turned over, in its own
frame (an arbitrary rigid motion), with 0.2 mm noise."""

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from scanforge_server.handheld.recon import join as J
from scanforge_server.handheld.recon.errors import NotReconstructable


def asymmetric():
    """A 60 x 40 x 30 mm block with a 20 x 15 x 12 mm tab on one top corner: no symmetry."""
    body = trimesh.creation.box(extents=[0.06, 0.04, 0.03])
    tab = trimesh.creation.box(extents=[0.02, 0.015, 0.012])
    tab.apply_translation([0.018, 0.011, 0.021])
    return trimesh.util.concatenate([body, tab])


def symmetric():
    return trimesh.creation.box(extents=[0.06, 0.04, 0.03])


def as_pass(mesh, T_world_pass, seed, noise=0.0002):
    """The pass's model in its own frame: faces facing down in the world (the side it stood on) unobserved."""
    m = mesh.copy().subdivide_to_size(0.003)
    m.apply_transform(T_world_pass)                        # standing in the world
    down = m.face_normals[:, 2] < -0.9
    classes = np.full(len(m.vertices), 2, np.uint8)
    classes[np.unique(m.faces[down])] = 0                  # unobserved (never seen)
    keep_measured = np.unique(m.faces[~down])
    classes[keep_measured] = 2
    frame = _random_frame(seed)
    m.apply_transform(frame)
    rng = np.random.default_rng(seed)
    vertices = np.asarray(m.vertices) + rng.normal(0, noise, m.vertices.shape)
    # The outline shape contains the object; on these convex-ish shapes it is the object itself.
    hull = mesh.copy()
    hull.apply_transform(frame @ T_world_pass)
    return {"vertices": vertices, "faces": np.asarray(m.faces), "vertex_class": classes,
            "hull": {"vertices": np.asarray(hull.vertices), "faces": np.asarray(hull.faces)}}, frame


def _random_frame(seed):
    T = np.eye(4)
    T[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    T[:3, 3] = np.random.default_rng(seed).uniform(-0.1, 0.1, 3)
    return T


FLIP = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])


def test_an_asymmetric_object_and_its_flip_pass_are_joined_and_complete():
    mesh = asymmetric()
    first, F1 = as_pass(mesh, np.eye(4), seed=1)
    second, F2 = as_pass(mesh, FLIP, seed=2)
    out = J.join(first, second)
    # The recovered motion is the true one: second pass frame -> first pass frame = F1 @ inv(FLIP) @ inv(F2)... in the
    # object's own terms: a point x of the object is F1 x in pass 1 and F2 FLIP x in pass 2.
    truth = F1 @ np.linalg.inv(F2 @ FLIP)
    T = out["T_first_second"]
    scale = out["report"]["scale_ratio"]
    angle = np.degrees(np.arccos(np.clip((np.trace(truth[:3, :3].T @ T[:3, :3] / scale) - 1) / 2, -1, 1)))
    assert angle < 0.5 and np.linalg.norm(T[:3, 3] - truth[:3, 3]) < 0.001
    report = out["report"]
    assert report["overlap"] > 0.5 and report["residual_mm"] < 0.5 and abs(report["scale_ratio"] - 1) < 0.01
    # Complete: every side of the object is measured in the joined model (the first pass's bottom came from the second).
    merged = trimesh.Trimesh(out["vertices"], out["faces"], process=False)
    truth_pts = trimesh.sample.sample_surface(mesh.copy().apply_transform(F1), 20000, seed=3)[0]
    measured = np.isin(out["vertex_class"][out["faces"]], J.MEASURED).all(axis=1)
    dense = trimesh.sample.sample_surface(trimesh.Trimesh(out["vertices"], out["faces"][measured], process=False),
                                          200000, seed=4)[0]
    d = cKDTree(dense).query(truth_pts)[0]
    assert (d < 0.0015).mean() > 0.97
    assert report["merge"]["second_faces_added"] > 0 and report["merge"]["first_unmeasured_faces_replaced"] > 0
    assert not (out["vertex_class"] == 0).all() and merged.area > 0


def test_a_symmetric_object_is_refused_not_guessed():
    mesh = symmetric()
    first, _ = as_pass(mesh, np.eye(4), seed=5)
    second, _ = as_pass(mesh, FLIP, seed=6)
    with pytest.raises(NotReconstructable, match="unambiguously"):
        J.join(first, second)


def test_two_different_objects_are_not_joined():
    first, _ = as_pass(asymmetric(), np.eye(4), seed=7)
    other = trimesh.creation.icosphere(subdivisions=3, radius=0.03)
    second, _ = as_pass(other, np.eye(4), seed=8)
    with pytest.raises(NotReconstructable, match="could not be joined"):
        J.join(first, second)


def test_little_overlap_is_refused():
    """The second pass saw only the top of the tab and a sliver: too little in common to verify."""
    mesh = asymmetric()
    first, _ = as_pass(mesh, np.eye(4), seed=9)
    second, F = as_pass(mesh, FLIP, seed=10)
    pts = (second["vertices"] - F[:3, 3]) @ F[:3, :3]      # back in the flipped world
    hide = pts[:, 0] < 0.02                                # everything but one end unobserved
    second["vertex_class"] = np.where(hide, 0, second["vertex_class"]).astype(np.uint8)
    with pytest.raises(NotReconstructable):
        J.join(first, second, J.JoinConfig(min_overlap=0.5))


def _job(root, data, group="0a1b2c3d-0000-0000-0000-000000000001", colour=(200, 30, 30)):
    """A finished job folder as join_passes reads it."""
    import json
    rev = root / "reconstruction" / "0123456789abcdef"
    rev.mkdir(parents=True)
    (root / "reconstruction/current.json").write_text(json.dumps({"revision": rev.name}))
    (root / "job.json").write_text(json.dumps({"capture": {"capture_group_id": group}}))
    mesh = trimesh.Trimesh(data["vertices"], data["faces"], process=False)
    mesh.export(rev / "surface_object.ply")
    coloured = mesh.copy()
    coloured.visual.vertex_colors = np.tile([*colour, 255], (len(mesh.vertices), 1)).astype(np.uint8)
    coloured.export(rev / "model.ply")
    np.savez_compressed(rev / "support.npz", vertex_class=data["vertex_class"])
    np.savez_compressed(rev / "outline_shape.npz", vertices=data["hull"]["vertices"], faces=data["hull"]["faces"])
    return root


def test_the_cli_joins_two_finished_jobs_and_keeps_their_colours(tmp_path):
    from scanforge_server.handheld import join_passes
    # imported here, as join_passes does at call time: other tests reload the package, and a class imported at the
    # top of this file would then be another class than the one raised
    from scanforge_server.handheld.recon.errors import NotReconstructable

    mesh = asymmetric()
    first, _ = as_pass(mesh, np.eye(4), seed=1)
    second, _ = as_pass(mesh, FLIP, seed=2)
    a = _job(tmp_path / "a", first)
    b = _job(tmp_path / "b", second, colour=(30, 30, 200))
    report = join_passes.join_jobs(a, b, tmp_path / "out")
    assert report["join"]["overlap"] > 0.5 and report["colour"].startswith("each pass")
    for name, record in report["files"].items():
        assert (tmp_path / "out" / name).stat().st_size == record["bytes"]
    coloured = trimesh.load(tmp_path / "out" / "model.ply", process=False)
    rgb = np.asarray(coloured.visual.vertex_colors)[:, :3]
    assert (rgb[:, 0] > 150).any() and (rgb[:, 2] > 150).any()               # both passes' colours
    other = _job(tmp_path / "c", second, group="0a1b2c3d-0000-0000-0000-000000000002")
    with pytest.raises(NotReconstructable, match="capture group"):
        join_passes.join_jobs(a, other, tmp_path / "out2")
    symmetric_first, _ = as_pass(symmetric(), np.eye(4), seed=5)
    symmetric_second, _ = as_pass(symmetric(), FLIP, seed=6)
    with pytest.raises(NotReconstructable):
        join_passes.join_jobs(_job(tmp_path / "d", symmetric_first), _job(tmp_path / "e", symmetric_second),
                              tmp_path / "out3")
    assert (tmp_path / "out3" / "join_refused.json").is_file()
