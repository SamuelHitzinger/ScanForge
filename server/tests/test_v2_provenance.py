"""Core retained provenance behavior, isolated from all real jobs and source files."""

from pathlib import Path
from types import SimpleNamespace
import pytest
from scanforge_server.handheld import provenance as p


def context(root, **job):
    root.mkdir(exist_ok=True)
    (root / "stages").mkdir(exist_ok=True)
    return SimpleNamespace(job_dir=root, job=job)


def stage():
    @p.tracked(
        inputs=["input.txt"],
        outputs=["output.txt"],
        config=lambda ctx: {"value": ctx.job.get("value")},
    )
    def run(ctx):
        (ctx.job_dir / "output.txt").write_text("derived")

    return run


def test_marker_input_output_and_config_all_bind_resume(tmp_path):
    ctx = context(tmp_path, value=1)
    fn = stage()
    (tmp_path / "input.txt").write_text("original")
    record = p.StageProvenance(ctx, "ingest", fn)
    fn(ctx)
    record.publish()
    assert p.StageProvenance(ctx, "ingest", fn).valid()
    ctx.job["value"] = 2
    assert not p.StageProvenance(ctx, "ingest", fn).valid()
    ctx.job["value"] = 1
    (tmp_path / "output.txt").write_text("tampered")
    assert not p.StageProvenance(ctx, "ingest", fn).valid()
    (tmp_path / "output.txt").write_text("derived")
    (tmp_path / "input.txt").write_text("new original")
    assert not p.StageProvenance(ctx, "ingest", fn).valid()


def test_publish_refuses_mid_stage_input_mutation(tmp_path):
    ctx = context(tmp_path)
    fn = stage()
    (tmp_path / "input.txt").write_text("original")
    record = p.StageProvenance(ctx, "ingest", fn)
    fn(ctx)
    (tmp_path / "input.txt").write_text("changed during work")
    with pytest.raises(RuntimeError, match="Inputs changed"):
        record.publish()
    assert not record.marker.exists()


def test_missing_output_never_gets_a_completion_marker(tmp_path):
    ctx = context(tmp_path)
    fn = stage()
    record = p.StageProvenance(ctx, "ingest", fn)
    with pytest.raises(FileNotFoundError):
        record.publish()
    assert not record.marker.exists()


def test_code_fingerprint_tracks_imported_code_but_not_unrelated_files(
    tmp_path, monkeypatch
):
    pkg = tmp_path / "scanforge_server"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "a.py").write_text("from . import shared\n")
    (pkg / "shared.py").write_text("VALUE=1\n")
    (pkg / "unrelated.py").write_text("VALUE=1\n")
    monkeypatch.setattr(p, "PACKAGE_DIR", pkg)
    monkeypatch.setattr(p, "_file_cache", {})
    monkeypatch.setattr(p, "_import_cache", {})
    first = p.stage_code_version(["scanforge_server.a"])
    (pkg / "unrelated.py").write_text("VALUE=1000\n")
    assert p.stage_code_version(["scanforge_server.a"]) == first
    (pkg / "shared.py").write_text("VALUE=2000\n")
    assert p.stage_code_version(["scanforge_server.a"]) != first


def test_mask_publication_retains_old_revisions_and_selected_binding(tmp_path):
    ctx = context(tmp_path)
    revisions = []
    for i in range(5):
        staging = tmp_path / f"mask-work-{i}"
        staging.mkdir()
        p.atomic_json(staging / "report.json", {"version": i})
        revisions.append(
            p.publish_masks(
                tmp_path,
                staging,
                {
                    "inputs": {},
                    "config": {"generation": i},
                    "model_revisions": {},
                    "code_version": "test",
                },
            )
        )
    assert p.current_mask_revision(tmp_path) == revisions[-1]
    assert all((tmp_path / "hh/masks" / r / "report.json").exists() for r in revisions)
    first = tmp_path / "hh/masks" / revisions[0] / "report.json"
    assert p._read(first) == {"version": 0}


def test_segmentation_resume_requires_its_own_selected_mask_revision(tmp_path):
    ctx = context(tmp_path)

    def run(ctx):
        pass

    record = p.StageProvenance(ctx, "segmentation", run)
    first = tmp_path / "first"
    first.mkdir()
    p.atomic_json(first / "report.json", {"id": 1})
    record.publish_masks(first)
    record.publish()
    assert p.StageProvenance(ctx, "segmentation", run).valid()
    second = tmp_path / "second"
    second.mkdir()
    p.atomic_json(second / "report.json", {"id": 2})
    p.publish_masks(
        tmp_path,
        second,
        {
            "inputs": {},
            "config": {"revision": 2},
            "model_revisions": {},
            "code_version": "test",
        },
    )
    assert not p.StageProvenance(ctx, "segmentation", run).valid()
