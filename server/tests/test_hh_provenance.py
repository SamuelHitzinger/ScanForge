"""Revision r2: provenance, immutable mask publications and safe resumption."""
from __future__ import annotations

import importlib
import json
import threading
from types import SimpleNamespace

import pytest


def _module():
    return importlib.import_module("scanforge_server.handheld.provenance")


def _ctx(tmp_path):
    return SimpleNamespace(job_dir=tmp_path, job={"quality": "high"}, cancel=threading.Event())


@pytest.mark.parametrize("change", ["input", "config", "model", "code", "missing", "output", "new_input"])
def test_resume_checks_every_fingerprint(tmp_path, change):
    p = _module()
    (tmp_path / "source").mkdir()
    (tmp_path / "source" / "a").write_text("input")
    (tmp_path / "result").write_text("output")
    ctx = _ctx(tmp_path)
    settings = {"threshold": 1}
    models = {"sam": "v1"}
    code = ["v1"]

    @p.tracked(inputs=["source"], outputs=["result"], config=lambda ctx: settings,
               model_revisions=lambda ctx: models, code_version=lambda ctx: code[0])
    def stage(ctx):
        pass

    record = p.StageProvenance(ctx, "test", stage)
    record.publish()
    assert p.StageProvenance(ctx, "test", stage).valid()
    saved = json.loads((tmp_path / "stages/test.json").read_text())
    assert len(saved["inputs"]["source/a"]) == 64
    assert len(saved["outputs"]["result"]) == 64
    if change == "input":
        (tmp_path / "source/a").write_text("changed")
    elif change == "new_input":
        (tmp_path / "source/b").write_text("added")
    elif change == "config":
        settings["threshold"] = 2
    elif change == "model":
        models["sam"] = "v2"
    elif change == "code":
        code[0] = "v2"
    elif change == "missing":
        (tmp_path / "result").unlink()
    else:
        (tmp_path / "result").write_text("corrupted")
    assert not p.StageProvenance(ctx, "test", stage).valid()


def test_mask_revisions_are_content_addressed_and_keep_three(tmp_path):
    p = _module()
    source = tmp_path / "working"
    source.mkdir()
    (source / "report.json").write_text('{"status":"ok"}')
    (source / "labels").mkdir()
    (source / "labels/a.png").write_bytes(b"labels")
    provenance = {"inputs": {"a": "a" * 64}, "config": {}, "model_revisions": {}, "code_version": "v1"}
    first = p.publish_masks(tmp_path, source, provenance)
    assert len(first) == 16
    assert p.publish_masks(tmp_path, source, provenance) == first
    assert p.current_mask_revision(tmp_path) == first
    original = (tmp_path / "hh/masks" / first / "report.json").read_bytes()
    revisions = [first]
    for i in range(1, 4):
        (source / "report.json").write_text(json.dumps({"status": "ok", "i": i}))
        revisions.append(p.publish_masks(tmp_path, source, provenance))
        if i < 3:
            assert (tmp_path / "hh/masks" / first / "report.json").read_bytes() == original
    root = tmp_path / "hh/masks"
    assert {d.name for d in root.iterdir() if d.is_dir()} == set(revisions[-3:])
    assert json.loads((root / "current.json").read_text())["revision"] == revisions[-1]


def test_declared_missing_output_cannot_publish_done(tmp_path):
    p = _module()

    @p.tracked(outputs=["missing"])
    def stage(ctx):
        pass

    with pytest.raises(FileNotFoundError):
        p.StageProvenance(_ctx(tmp_path), "test", stage).publish()
    assert not (tmp_path / "stages/test.done").exists()


def test_runtime_declarations_are_checked_on_resume(tmp_path):
    p = _module()
    (tmp_path / "input").write_text("a")
    (tmp_path / "output").write_text("b")
    ctx = _ctx(tmp_path)
    record = p.StageProvenance(ctx, "test")
    p.declare(ctx, inputs=["input"], outputs=["output"])
    record.publish()
    assert p.StageProvenance(_ctx(tmp_path), "test").valid()
    (tmp_path / "input").write_text("c")
    assert not p.StageProvenance(_ctx(tmp_path), "test").valid()


def test_added_output_in_declared_directory_invalidates(tmp_path):
    p = _module()
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs/a").write_text("a")
    @p.tracked(outputs=["outputs"])
    def stage(ctx):
        pass
    p.StageProvenance(_ctx(tmp_path), "test", stage).publish()
    (tmp_path / "outputs/b").write_text("unrecorded")
    assert not p.StageProvenance(_ctx(tmp_path), "test", stage).valid()


def test_mask_revision_changes_with_each_provenance_field(tmp_path):
    p = _module()
    source = tmp_path / "working"
    source.mkdir()
    (source / "report.json").write_text('{"status":"ok"}')
    base = {"inputs": {}, "config": {}, "model_revisions": {}, "code_version": "v1"}
    revisions = {p.publish_masks(tmp_path, source, base)}
    for field, value in (("inputs", {"clicks": "a" * 64}), ("config", {"threshold": 2}),
                         ("model_revisions", {"sam": "v2"}), ("code_version", "v2")):
        revisions.add(p.publish_masks(tmp_path, source, {**base, field: value}))
    assert len(revisions) == 5
