"""Hand-checked surface evidence fixtures; no reconstruction executables needed."""
import base64
import hashlib
import json
import threading

import numpy as np
import pytest
import trimesh
from PIL import Image

from scanforge_server.handheld.poses.contract import (
    Component, FramePose, PoseResult, backend_block,
)
from scanforge_server.pipeline.stages import Context


def context(root):
    job = {"input_type": "handheld"}
    return Context(root, job, threading.Event(), lambda *a: None, job.update)


def triangle(z=0):
    # Centre at zero, outward normal +Z, area 0.06.
    return trimesh.Trimesh([[-.2, -.1, z], [.2, -.1, z], [0, .2, z]],
                           [[0, 1, 2]], process=False)


def camera(angle=0):
    a = np.deg2rad(angle)
    C = 3 * np.array([np.sin(a), 0, np.cos(a)])
    forward = -C / np.linalg.norm(C)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    R = np.array([right, np.cross(forward, right), forward])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ C
    return T


K = np.array([[100., 0, 32], [0, 100., 32], [0, 0, 1]])


def view(angle=0, label=1):
    return {"id": 0, "T_CO": camera(angle), "K": K,
            "validity": np.full((65, 65), label == 1)}


def dense_points():
    return np.array([[x, y, 0] for x in [-.01, 0, .01] for y in [-.01, 0, .01]])


def write_poses(ctx, angles=(0, 10, -10)):
    frames = [FramePose(i, 0, True, camera(a)) for i, a in enumerate(angles)]
    result = PoseResult(backend_block("colmap_masked", "fixture", {}), "model", "similarity",
                       {"width": 65, "height": 65, "K": K.ravel().tolist(), "model": "PINHOLE"},
                       [Component(0, len(frames), 9)], frames)
    result.write(ctx.job_dir / "poses/colmap_masked/poses.json")
    ctx.write_json("poses/selected.json", {"backend": "colmap_masked", "component": 0, "pass": 1})
    for f in frames:
        p = ctx.job_dir / f"hh/labels/f_{f.id:06d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.ones((65, 65), dtype=np.uint8)).save(p)
    return result


def decode(block):
    return np.frombuffer(base64.b64decode(block["data"]), dtype=np.dtype(block["dtype"]))


@pytest.mark.parametrize("angles,want", [([0, 10, -10], 0), ([0, 10], 1),
    ([0, 70, -70], 1), ([0, 60, 70], 0), ([], 2)])
def test_view_count_and_sixty_degree_rule(angles, want):
    from scanforge_server.handheld.evidence import evaluate_faces
    views = [{**view(a), "id": i} for i, a in enumerate(angles)]
    result = evaluate_faces(triangle(), views, dense_points())
    assert decode(result["labels"]).tolist() == [want]
    assert result["support_views"] == [len(angles)]


def test_self_occlusion_rejects_hidden_triangle():
    from scanforge_server.handheld.evidence import evaluate_faces
    mesh = trimesh.util.concatenate([triangle(), triangle(.5)])
    result = evaluate_faces(mesh, [{**view(), "id": i} for i in range(3)], dense_points())
    assert result["support_views"] == [0, 3]
    assert decode(result["labels"])[0] == 2


@pytest.mark.parametrize("bad_label", [0, 2, 3])
def test_non_surface_pixels_never_support_faces(tmp_path, bad_label):
    from scanforge_server.handheld.evidence import st_evidence
    ctx = setup_evidence_job(tmp_path)
    Image.fromarray(np.full((65, 65), bad_label, np.uint8)).save(tmp_path / "hh/labels/f_000002.png")
    st_evidence(ctx)
    side = ctx.read_json("evidence/evidence.json")
    assert side["support_views"] == [2]
    assert side["counts"] == {"observed": 0, "weak": 1, "inferred": 0}


def setup_evidence_job(root):
    ctx = context(root)
    write_poses(ctx)
    (root / "mvs").mkdir()
    triangle().export(root / "mvs/measured.obj")
    ctx.write_json("mesh.json", {"engine": "openmvs", "surface": "mvs/measured.obj",
                               "textured": "mvs/measured.obj", "notes": []})
    (root / "dense").mkdir()
    trimesh.points.PointCloud(dense_points()).export(root / "dense/fused.ply")
    return ctx


def test_residual_and_filled_faces_cannot_be_observed():
    from scanforge_server.handheld.evidence import evaluate_faces
    views = [{**view(), "id": i} for i in range(3)]
    bad = evaluate_faces(triangle(), views, dense_points() + [0, 0, 1])
    assert decode(bad["labels"]).tolist() == [1]
    filled = evaluate_faces(triangle(), views, dense_points(), filled_faces=[0])
    assert decode(filled["labels"]).tolist() == [2]


def test_evidence_hash_selected_component_and_scale_independence(tmp_path):
    from scanforge_server.handheld.evidence import st_evidence
    ctx = setup_evidence_job(tmp_path)
    poses = PoseResult.read(tmp_path / "poses/colmap_masked/poses.json")
    poses.frames[2].component = 1
    poses.components.append(Component(1, 1, 0))
    poses.recount()
    poses.write(tmp_path / "poses/colmap_masked/poses.json")
    st_evidence(ctx)
    side = ctx.read_json("evidence/evidence.json")
    assert side["mesh_sha256"] == hashlib.sha256((tmp_path / side["mesh_file"]).read_bytes()).hexdigest()
    assert side["support_views"] == [2]
    assert side["thresholds_version"] == "ev-1"
    assert side["areas"]["weak"] == pytest.approx(.06)
    ctx.job["manual_scale"] = {"meters_per_unit": .2}
    st_evidence(ctx)
    assert ctx.read_json("evidence/evidence.json") == side
    assert ctx.job["evidence"]["counts"] == side["counts"]


def test_dense_view_selection_and_missing_masks_are_not_support(tmp_path):
    from scanforge_server.handheld.evidence import st_evidence
    ctx = setup_evidence_job(tmp_path)
    images = tmp_path / "dense/images"
    images.mkdir()
    for i in [0, 1]:
        Image.new("RGB", (65, 65)).save(images / f"f_{i:06d}.jpg")
    (tmp_path / "hh/labels/f_000001.png").unlink()
    st_evidence(ctx)
    side = ctx.read_json("evidence/evidence.json")
    assert side["support_views"] == [1]
    assert side["missing_label_frames"] == [1]


def test_no_dense_points_means_no_observed_claim():
    from scanforge_server.handheld.evidence import evaluate_faces
    result = evaluate_faces(triangle(), [{**view(), "id": i} for i in range(3)], np.empty((0, 3)))
    assert decode(result["labels"]).tolist() == [1]
    assert result["thresholds"]["residual_max_model_units"] is None


def test_duplicate_views_and_back_facing_views_do_not_inflate_support():
    from scanforge_server.handheld.evidence import evaluate_faces
    views = [view(), view(), {**view(180), "id": 1}]
    result = evaluate_faces(triangle(), views, dense_points())
    assert result["support_views"] == [1]
    assert decode(result["labels"]).tolist() == [1]


@pytest.mark.parametrize("factor", [.001, 1000.])
def test_model_similarity_change_preserves_labels(factor):
    from scanforge_server.handheld.evidence import evaluate_faces
    mesh = triangle()
    mesh.apply_scale(factor)
    views = [{**view(a), "id": i} for i, a in enumerate([0, 60, 70])]
    for v in views:
        v["T_CO"][:3, 3] *= factor
    result = evaluate_faces(mesh, views, dense_points() * factor)
    assert decode(result["labels"]).tolist() == [0]
    assert result["thresholds"]["residual_max_model_units"] == pytest.approx(.03 * factor)


def test_evidence_resume_detects_changed_label_content(tmp_path):
    from scanforge_server.handheld.evidence import st_evidence
    from scanforge_server.handheld.provenance import StageProvenance
    ctx = setup_evidence_job(tmp_path)
    prov = StageProvenance(ctx, "evidence", st_evidence)
    st_evidence(ctx)
    prov.publish()
    assert StageProvenance(ctx, "evidence", st_evidence).valid()
    Image.fromarray(np.full((65, 65), 3, np.uint8)).save(tmp_path / "hh/labels/f_000000.png")
    assert not StageProvenance(ctx, "evidence", st_evidence).valid()
