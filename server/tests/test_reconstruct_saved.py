import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from scanforge_server.handheld import reconstruct_saved as saved


def selected_job(tmp_path):
    job = tmp_path / "job"
    rev = job / "poses/bundlesdf/0123456789abcdef"
    rev.mkdir(parents=True)
    selection = {"backend": "bundlesdf", "component": 0, "revision": rev.name, "pass": 1, "manual": False}
    (job / "poses/selected.json").write_text(json.dumps(selection))
    native = {"route": "bundlesdf", "units": "m", "components": [{"id": 0, "frames": []}]}
    (rev / "native_result.json").write_text(json.dumps(native))
    for label, data in (("route-a", native), ("route-z", {**native, "different": True})):
        folder = job / "hh/bundlesdf_work" / label / "output"
        folder.mkdir(parents=True)
        (folder / "result.json").write_text(json.dumps(data, indent=2))
        (folder.parent / "input").mkdir()
        (folder.parent / "input/manifest.json").write_text('{}')
    return job, rev, selection


def test_resolves_selected_gauge_instead_of_newest_route(tmp_path):
    job, rev, selection = selected_job(tmp_path)
    route, found, chosen = saved.saved_route(job)
    assert route.name == "route-a"
    assert found == rev and chosen == selection
    (route / "output/result.json").write_text('{}')
    with pytest.raises(ValueError, match="No saved tracking inputs match"):
        saved.saved_route(job)


def test_export_keeps_geometry_and_explicit_units(tmp_path):
    job, rev, selection = selected_job(tmp_path)
    (job / "orient.json").write_text(json.dumps({"pose_revision": rev.name, "up": [0, 1, 0]}))
    original = trimesh.creation.box(extents=[.05, .07, .09])
    vertices = original.vertices.copy()
    report = saved._deliver(original, tmp_path / "deliverable", job, selection)
    exported = trimesh.load(tmp_path / "deliverable/model.glb", force="mesh")
    stl = trimesh.load(tmp_path / "deliverable/model.stl", force="mesh")
    np.testing.assert_allclose(exported.extents, [.05, .07, .09], atol=1e-8)
    np.testing.assert_allclose(stl.extents, [50, 90, 70], atol=1e-4)
    np.testing.assert_allclose(exported.bounds[0, 1], 0, atol=1e-8)
    np.testing.assert_array_equal(original.vertices, vertices)
    assert report["glb_ply_units"] == "m" and report["stl_units"] == "mm"


def test_failure_publishes_nothing_and_preserves_inputs(tmp_path, monkeypatch):
    from scanforge_server.handheld.poses import rgbd_fusion as fusion
    job, rev, _ = selected_job(tmp_path)
    original = {p.relative_to(job): p.read_bytes() for p in job.rglob('*') if p.is_file()}
    monkeypatch.setattr(fusion, 'load_saved_inputs', lambda *a, **k: SimpleNamespace(
        frame_ids=list(range(32)), poses={i: np.eye(4) for i in range(32)},
        provenance={"manifest_sha256": "manifest", "native_result_sha256": "result"}))
    def fail(*a, **k):
        raise RuntimeError("integration failed")
    monkeypatch.setattr(fusion, 'reconstruct', fail)
    with pytest.raises(RuntimeError, match="integration failed"):
        saved.reconstruct_job(job, tmp_path / "result")
    assert not (tmp_path / "result").exists()
    assert not list(tmp_path.glob('.saved-reconstruction-*'))
    assert original == {p.relative_to(job): p.read_bytes() for p in job.rglob('*') if p.is_file()}


def test_refuses_source_job_destination(tmp_path):
    job, _, _ = selected_job(tmp_path)
    with pytest.raises(ValueError, match="outside the source"):
        saved.reconstruct_job(job, job / "new_output")


def test_delivery_honours_manual_orientation(tmp_path):
    job, rev, selection = selected_job(tmp_path)
    (job / "orient.json").write_text(json.dumps({"pose_revision": rev.name, "up": [0, 1, 0]}))
    (job / "job.json").write_text(json.dumps({"orient_override": {"up_model": [1, 0, 0]}}))
    report = saved._deliver(trimesh.creation.box(extents=[.05, .07, .09]), tmp_path / "manual", job, selection)
    assert report['orientation']['source'] == 'manual'
    assert report['dimensions_mm'][1] == pytest.approx(50.)
