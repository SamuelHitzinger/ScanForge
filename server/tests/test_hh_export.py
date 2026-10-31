"""Round-trip handheld artifacts; real exporters, synthetic mesh/pose contracts."""
import hashlib
import json
import zipfile

import numpy as np
import pytest
import trimesh
from PIL import Image

from test_hh_evidence import context, write_poses, decode


def export_fixture(root):
    from scanforge_server.handheld.evidence import st_evidence
    ctx = context(root)
    write_poses(ctx)
    # Three disjoint open triangles, differently sized, in three perpendicular planes.
    mesh = trimesh.Trimesh([[0, 0, 0], [2, 0, 0], [0, 1, 0],
                            [0, 0, 0], [0, 1, 0], [0, 0, 3],
                            [0, 0, 0], [0, 0, 3], [2, 0, 0]],
                           [[0, 1, 2], [3, 4, 5], [6, 7, 8]], process=False)
    (root / "mvs").mkdir()
    mesh.export(root / "mvs/measured.obj")
    ctx.write_json("mesh.json", {"engine": "openmvs", "surface": "mvs/measured.obj",
                               "textured": "mvs/measured.obj", "notes": ["open holes"]})
    ctx.write_json("scale.json", {"scale_source": "none", "scale_status": "unscaled",
                                "validation_status": "none", "note": "No scale reference"})
    ctx.write_json("orient.json", {"up": [0, 1, 0], "source": "fixture", "status": "ok"})
    ctx.write_json("hh/geomcheck/report.json", {"status": "accepted", "score": .8})
    (root / "images").mkdir()
    Image.new("RGB", (32, 32), "blue").save(root / "images/f_000000.jpg")
    st_evidence(ctx)
    # Artifact tests use deliberately distinct labels to detect colour bleeding/order changes.
    side = ctx.read_json("evidence/evidence.json")
    side["labels"]["data"] = "AAEC"
    side["support_views"] = [3, 1, 0]
    side["counts"] = {"observed": 1, "weak": 1, "inferred": 1}
    side["areas"] = {"observed": 1., "weak": 1.5, "inferred": 3.}
    ctx.write_json("evidence/evidence.json", side)
    return ctx


def run_export(ctx):
    from scanforge_server.handheld.export import st_export
    st_export(ctx)
    return ctx.read_json("output/report.json")


def test_unscaled_normalized_export_and_face_artifacts(tmp_path):
    ctx = export_fixture(tmp_path)
    rep = run_export(ctx)
    out = tmp_path / "output"
    mesh = trimesh.load(out / "model.ply", process=False)
    assert mesh.extents.max() == pytest.approx(1)
    assert mesh.bounds[0, 1] == pytest.approx(0)
    assert len(mesh.faces) == 3 and not mesh.is_watertight
    assert rep["scale"]["scale_status"] == "unscaled" and not rep["scaled"]
    assert rep.get("dimensions") is None
    assert rep["stl_units"] == "normalized"
    assert rep["output_units_per_model_unit"] == pytest.approx(1 / 3)
    original = trimesh.load(tmp_path / "mvs/measured.obj", force="mesh", process=False)
    original.apply_transform(rep["transform_model_to_output"])
    np.testing.assert_allclose(original.vertices, mesh.vertices, atol=1e-7)
    assert (out / "model.glb").read_bytes() == (out / "model_web.glb").read_bytes()
    side = ctx.read_json("output/evidence.json")
    assert side["mesh_file"] == "model.ply"
    assert side["mesh_sha256"] == hashlib.sha256((out / "model.ply").read_bytes()).hexdigest()
    assert rep["evidence"]["mesh_sha256"] == side["mesh_sha256"]
    raw = mesh.metadata["_ply_raw"]["face"]["data"]
    assert raw["evidence"].ravel().tolist() == [0, 1, 2]
    assert raw["support_views"].ravel().tolist() == [3, 1, 0]
    assert raw["evidence"].dtype == np.uint8
    coloured = trimesh.load(out / "model_evidence.glb", force="mesh", process=False)
    assert len(coloured.vertices) == 9
    for face, expected in zip(coloured.faces, [[60, 207, 122, 255], [255, 181, 71, 255], [255, 93, 93, 255]]):
        assert coloured.visual.vertex_colors[face].tolist() == [expected] * 3
    assert rep["capture_mode"] == "handheld"
    assert rep["identity_check"]["status"] == "accepted"
    assert rep["pose_backend"]["name"] == "colmap_masked"
    assert rep["components"][0]["id"] == 0
    assert {"report.json", "evidence.json", "thumbnail.jpg", "model_obj.zip"} <= set(rep["files"])
    assert ctx.job["result"]["files"] == rep["files"]
    with zipfile.ZipFile(out / "model_obj.zip") as z:
        assert "model.obj" in z.namelist()
    assert Image.open(out / "thumbnail.jpg").size == (32, 32)


def test_manual_scale_reexport_updates_hash_dimensions_report_together(tmp_path):
    ctx = export_fixture(tmp_path)
    unscaled = run_export(ctx)
    source = (tmp_path / "evidence/evidence.json").read_bytes()
    ctx.job["manual_scale"] = {"meters_per_unit": .1, "scale_source": "manual",
                               "scale_status": "metric", "validation_status": "manual_single_length"}
    manual = run_export(ctx)
    assert manual["scale"]["scale_source"] == "manual"
    assert manual["scale"]["validation_status"] == "manual_single_length"
    assert "one" in manual["scale"]["note"].lower()
    assert manual["dimensions"]["height_mm"] == pytest.approx(100)
    assert manual["output_units_per_model_unit"] == pytest.approx(.1)
    ctx.job["manual_scale"]["meters_per_unit"] = .2
    twice = run_export(ctx)
    assert twice["dimensions"]["height_mm"] == pytest.approx(200)
    assert len({r["evidence"]["mesh_sha256"] for r in [unscaled, manual, twice]}) == 3
    assert twice["evidence"]["areas"]["observed"] == pytest.approx(.04)
    side = ctx.read_json("output/evidence.json")
    assert side["mesh_sha256"] == twice["evidence"]["mesh_sha256"]
    assert (tmp_path / "evidence/evidence.json").read_bytes() == source
    assert ctx.job["result"]["dimensions"] == twice["dimensions"]


def test_metric_stl_is_mm_z_up_and_orientation_override_is_in_model_frame(tmp_path):
    ctx = export_fixture(tmp_path)
    ctx.write_json("scale.json", {"scale_source": "metric_depth", "scale_status": "metric",
                                "validation_status": "calibrated", "meters_per_unit": .1})
    ctx.job["orient_override"] = {"up": [0, 1, 0], "frame": "output", "up_model": [0, 0, 1]}
    rep = run_export(ctx)
    assert rep["dimensions"]["height_mm"] == pytest.approx(300)
    mesh = trimesh.load(tmp_path / "output/model.stl", process=False)
    assert mesh.extents.tolist() == pytest.approx([200, 100, 300])
    assert mesh.bounds[0, 2] == pytest.approx(0)
    assert rep["stl_units"] == "mm"
    T = np.array(rep["transform_model_to_output"])
    np.testing.assert_allclose(T[:3, :3] @ [0, 0, 1], [0, .1, 0], atol=1e-12)


def test_provisional_scale_estimate_does_not_become_metric(tmp_path):
    ctx = export_fixture(tmp_path)
    ctx.write_json("scale.json", {"scale_source": "similarity_fit", "scale_status": "unscaled",
                                "validation_status": "consistency_only", "meters_per_unit": .1,
                                "uncalibrated_estimate": {"meters_per_unit": .1}})
    rep = run_export(ctx)
    assert rep["scale"]["scale_status"] == "unscaled"
    assert rep.get("dimensions") is None
    assert rep["meters_per_unit"] is None


def test_mismatched_source_hash_rejected_before_replacing_output(tmp_path):
    ctx = export_fixture(tmp_path)
    rep = run_export(ctx)
    original = (tmp_path / "output/report.json").read_bytes()
    with (tmp_path / "mvs/measured.obj").open("a") as f:
        f.write("\n# changed\n")
    with pytest.raises(ValueError, match="hash"):
        run_export(ctx)
    assert (tmp_path / "output/report.json").read_bytes() == original


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_manual_scale_cannot_publish(tmp_path, value):
    ctx = export_fixture(tmp_path)
    ctx.job["manual_scale"] = {"meters_per_unit": value}
    with pytest.raises(ValueError, match="scale|meters_per_unit"):
        run_export(ctx)


def test_applied_manual_scale_in_scale_json_is_retained(tmp_path):
    ctx = export_fixture(tmp_path)
    ctx.write_json("scale.json", {"scale_source": "manual", "scale_status": "metric",
                                "validation_status": "manual_single_length", "meters_per_unit": .1})
    rep = run_export(ctx)
    assert rep["scale"]["scale_status"] == "metric"
    assert rep["dimensions"]["height_mm"] == pytest.approx(100)
    assert "one" in rep["scale"]["note"].lower()


def test_manual_export_clears_automatic_calibration_and_fit(tmp_path):
    ctx = export_fixture(tmp_path)
    ctx.write_json("scale.json", {"scale_source": "metric_depth", "scale_status": "metric",
                   "validation_status": "calibrated", "meters_per_unit": .1,
                   "component": 0, "pose_revision": "original", "object_frame": "object-0",
                   "calibration": {"device": "automatic"}, "fit": {"factor": .1},
                   "uncertainty": .001, "consistency": {"status": "evaluated", "residual": .002}})
    ctx.job["manual_scale"] = {"meters_per_unit": .5}
    rep = run_export(ctx)
    assert rep["scale"]["meters_per_unit"] == .5
    assert rep["scale"]["consistency"]["status"] == "not_evaluated"
    assert not {"calibration", "fit", "uncertainty"} & rep["scale"].keys()
    assert rep["scale"]["object_frame"] == "object-0"


def test_textured_obj_survives_export_with_same_face_order(tmp_path):
    from scanforge_server.handheld.evidence import st_evidence
    from scanforge_server.pipeline.export import _write_obj_zip
    ctx = export_fixture(tmp_path)
    source = tmp_path / "mvs/measured.obj"
    mesh = trimesh.load(source, force="mesh", process=False)
    uv = np.tile([[0, 0], [1, 0], [0, 1]], (3, 1))
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.new("RGB", (16, 16), "red"))
    _write_obj_zip(mesh, tmp_path / "mvs/texture.zip", "measured")
    with zipfile.ZipFile(tmp_path / "mvs/texture.zip") as z:
        z.extractall(tmp_path / "mvs")
    st_evidence(ctx)
    rep = run_export(ctx)
    normal = trimesh.load(tmp_path / "output/model.glb", force="mesh", process=False)
    colour = trimesh.load(tmp_path / "output/model_evidence.glb", force="mesh", process=False)
    assert normal.visual.kind == "texture"
    assert normal.visual.material.baseColorTexture is not None
    np.testing.assert_allclose(normal.triangles, colour.triangles)
    assert rep["faces"] == 3
    with zipfile.ZipFile(tmp_path / "output/model_obj.zip") as z:
        assert any(n.endswith(".mtl") for n in z.namelist())
        assert any(n.endswith(".png") for n in z.namelist())


def test_cancelled_export_leaves_last_complete_output(tmp_path):
    from scanforge_server.pipeline.tools import Cancelled
    ctx = export_fixture(tmp_path)
    run_export(ctx)
    before = {p.name: p.read_bytes() for p in (tmp_path / "output").iterdir()}
    ctx.cancel.set()
    with pytest.raises(Cancelled):
        run_export(ctx)
    assert {p.name: p.read_bytes() for p in (tmp_path / "output").iterdir()} == before


def test_output_orientation_fallback_is_stable_across_reexports(tmp_path):
    ctx = export_fixture(tmp_path)
    run_export(ctx)
    ctx.job["orient_override"] = {"up": [1, 0, 0], "frame": "output", "up_model": None}
    first = run_export(ctx)
    assert first["orientation"]["up"] == pytest.approx([1, 0, 0])
    second = run_export(ctx)
    assert second["transform_model_to_output"] == first["transform_model_to_output"]


def test_export_resume_detects_manual_scale_change(tmp_path):
    from scanforge_server.handheld.export import st_export
    from scanforge_server.handheld.provenance import StageProvenance
    ctx = export_fixture(tmp_path)
    prov = StageProvenance(ctx, "export", st_export)
    st_export(ctx)
    prov.publish()
    assert StageProvenance(ctx, "export", st_export).valid()
    ctx.job["manual_scale"] = {"meters_per_unit": .1}
    assert not StageProvenance(ctx, "export", st_export).valid()


def test_thumbnail_fallback_and_support_count_saturation(tmp_path):
    ctx = export_fixture(tmp_path)
    (tmp_path / "images/f_000000.jpg").unlink()
    side = ctx.read_json("evidence/evidence.json")
    side["support_views"] = [300, 1, 0]
    ctx.write_json("evidence/evidence.json", side)
    run_export(ctx)
    mesh = trimesh.load(tmp_path / "output/model.ply", process=False)
    assert mesh.metadata["_ply_raw"]["face"]["data"]["support_views"].ravel().tolist() == [255, 1, 0]
    assert ctx.read_json("output/evidence.json")["support_views"] == [300, 1, 0]
    assert Image.open(tmp_path / "output/thumbnail.jpg").size == (512, 512)


def test_missing_upright_evidence_still_exports_for_manual_orientation(tmp_path):
    ctx = export_fixture(tmp_path)
    ctx.write_json("orient.json", {"up": None, "source": "none", "status": "needs_manual"})
    rep = run_export(ctx)
    assert rep["orientation"]["status"] == "needs_manual"
    assert rep["orientation"]["source"] == "none"
    assert (tmp_path / "output/model.glb").is_file()
    ctx.job["orient_override"] = {"up_model": [0, 0, 1]}
    corrected = run_export(ctx)
    assert corrected["orientation"]["status"] == "ok"


def test_thumbnail_shows_the_tracked_frame_with_the_largest_object(tmp_path):
    """Not the first recorded frame, which can be a covered lens."""
    from scanforge_server.handheld.export import _thumbnail
    from scanforge_server.handheld.provenance import atomic_json
    for fid, shade in ((0, 10), (1, 200), (2, 120)):
        (tmp_path / "hh/track").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 20), (shade, shade, shade)).save(tmp_path / f"hh/track/f_{fid:06d}.jpg")
    revision = tmp_path / "hh/masks/0123456789abcdef"
    revision.mkdir(parents=True)
    atomic_json(tmp_path / "hh/masks/current.json", {"revision": "0123456789abcdef"})
    atomic_json(revision / "report.json", {"frames": [
        {"id": 0, "identity_status": "lost", "label_counts": {"object": 0}},
        {"id": 1, "identity_status": "tracking", "tracklet_id": "t1", "label_counts": {"object": 90}},
        {"id": 2, "identity_status": "tracking", "tracklet_id": "t1", "label_counts": {"object": 30}}]})
    atomic_json(tmp_path / "hh/frames.json", {"frames": [{"id": 1, "t": 0., "rotate_cw": 90}]})
    _thumbnail(tmp_path, tmp_path / "thumb.jpg", None)
    with Image.open(tmp_path / "thumb.jpg") as im:
        assert im.size == (20, 40) and abs(im.getpixel((10, 20))[0] - 200) < 8
