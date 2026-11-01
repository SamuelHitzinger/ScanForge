"""Per-stage code fingerprints (docs/PIPELINE-ROBUSTNESS-PLAN.md §3.1, revision 5)."""
from __future__ import annotations

import ast
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from scanforge_server.handheld import ingest, provenance as p, stages

H = "scanforge_server.handheld"


def _names(files):
    return {f.relative_to(p.PACKAGE_DIR).as_posix() for f in files}


def _stage(name, route=stages.CLASSIC):
    return stages.resolve(name, {"hh_route": route})


def _all_stages():
    """(label, fn) for every stage function of both routes, plus the review gates (fn=None)."""
    out = {f"{route}:{name}": _stage(name, route)
           for route, table in ((stages.CLASSIC, stages.STAGE_FUNCS), (stages.BUNDLESDF, stages.BUNDLESDF_FUNCS))
           for name in table}
    out.update({gate: None for gate in stages.REVIEW_GATES})
    return out


def test_ingest_closure_excludes_segmenters_poses_and_later_stages():
    names = _names(p.code_closure(p.code_roots(ingest.st_ingest)[0]))
    assert "handheld/ingest.py" in names and "handheld/adapter.py" in names and "handheld/bundle.py" in names
    for module in ("track_video", "segment_video", "identity", "bundlesdf_stage", "export", "masks"):
        assert f"handheld/{module}.py" not in names
    assert not any(n.startswith("handheld/poses/") for n in names)


def test_masks_closure_covers_segmenters_but_not_bundlesdf_or_later_stages():
    names = _names(p.code_closure(p.code_roots(_stage("masks"))[0]))
    assert {"handheld/masks.py", "handheld/segment_video.py", "handheld/track_video.py"} <= names
    for module in ("poses/bundlesdf_route", "poses/bundlesdf", "bundlesdf_stage", "export", "orient"):
        assert f"handheld/{module}.py" not in names


def test_bundlesdf_stage_covers_its_route_and_scripts():
    fn = _stage("bundlesdf", stages.BUNDLESDF)
    names = _names(p.code_closure(p.code_roots(fn)[0]))
    assert {"handheld/poses/bundlesdf_route.py", "handheld/poses/bundlesdf.py"} <= names
    # The container scripts enter through the stage's implementation digest (model revisions).
    from scanforge_server.handheld.poses import bundlesdf
    assert bundlesdf.implementation_files()
    assert set(bundlesdf.CODE_ROOTS) <= {f"{H}.poses.bundlesdf", f"{H}.poses.bundlesdf_route"}


# --- closure rules on a temporary package -------------------------------------------------

def _package(root: Path, files: dict[str, str]) -> Path:
    pkg = root / "scanforge_server"
    for rel, text in {"__init__.py": "", **files}.items():
        (pkg / rel).parent.mkdir(parents=True, exist_ok=True)
        (pkg / rel).write_text(text, encoding="utf-8")
    return pkg


def test_closure_rules_lazy_relative_packages_and_submodules(tmp_path, monkeypatch):
    pkg = _package(tmp_path, {
        "sub/__init__.py": "",
        "sub/stage.py": "import os\nfrom .helper import f\ndef run():\n    from ..lazy import g\n"
                        "    if True:\n        from . import leaf\n    from ..deep.inner import h\n",
        "sub/helper.py": "def f(): pass\n",
        "sub/leaf.py": "",
        "lazy.py": "def g():\n    import scanforge_server.absolute\n",
        "absolute.py": "",
        "deep/__init__.py": "",
        "deep/inner.py": "def h(): pass\n",
        "unrelated.py": "",
        "skipped.py": "",
        "sub/marked.py": "def run():\n    from ..skipped import x  # provenance: not stage code\n",
    })
    monkeypatch.setattr(p, "PACKAGE_DIR", pkg)
    names = {f.relative_to(pkg).as_posix() for f in p.code_closure(["scanforge_server.sub.stage"])}
    assert names == {"__init__.py", "sub/__init__.py", "sub/stage.py", "sub/helper.py", "sub/leaf.py",
                     "lazy.py", "absolute.py", "deep/__init__.py", "deep/inner.py"}
    marked = {f.relative_to(pkg).as_posix() for f in p.code_closure(["scanforge_server.sub.marked"])}
    assert "skipped.py" not in marked
    # A new lazy import is seen once the file changes (cache keyed by mtime and size).
    import os
    path = pkg / "sub/helper.py"
    path.write_text("def f():\n    from .. import unrelated\n", encoding="utf-8")
    os.utime(path, ns=(1, 1))
    assert "unrelated.py" in {f.relative_to(pkg).as_posix() for f in p.code_closure(["scanforge_server.sub.stage"])}


def test_extra_files_and_outside_modules(tmp_path):
    script = tmp_path / "run.sh"
    script.write_text("echo 1\n")
    before = p.stage_code_version([f"{H}.orient"], [script])
    assert p.stage_code_version([f"{H}.orient"]) != before
    script.write_text("echo 2 # changed\n")
    assert p.stage_code_version([f"{H}.orient"], [script]) != before
    # Modules outside the package (tests, stdlib) contribute nothing.
    assert p.code_closure(["json", "tests.helpers"]) == []


# --- audits -------------------------------------------------------------------------------

# Dynamic imports in shared modules that no handheld stage reaches: (file, target or None).
NOT_REACHED = {
    # Static-pipeline stages (handheld mesh/dense import only helpers from this module).
    ("pipeline/stages.py", "scanforge_server.pipeline.segment"),
    ("pipeline/stages.py", None),        # python_stage itself: [sys.executable, "-m", module]
    ("handheld/stages.py", None),        # resolve(): the stage function, i.e. the root itself
}


def _module_name(path: Path) -> str:
    rel = path.relative_to(p.PACKAGE_DIR.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _dynamic_imports(path: Path):
    """String-named package modules a file imports at run time; None for a non-literal name."""
    name = _module_name(path)
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        target = ...
        if isinstance(node, ast.Call):
            func = node.func
            called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            args = node.args
            if called in ("import_module", "__import__") and args:
                target = args[0].value if isinstance(args[0], ast.Constant) else None
                if isinstance(target, str) and target.startswith("."):
                    # import_module('.x', __package__)
                    level = len(target) - len(target.lstrip("."))
                    parts = package.split(".")
                    target = ".".join(parts[:len(parts) - level + 1] + [target.lstrip(".")])
            elif called == "python_stage" and len(args) > 1:
                target = args[1].value if isinstance(args[1], ast.Constant) else None
        elif isinstance(node, (ast.List, ast.Tuple)):
            for a, b in zip(node.elts, node.elts[1:]):
                if isinstance(a, ast.Constant) and a.value == "-m":
                    target = b.value if isinstance(b, ast.Constant) else None
                    if target is None or str(target).startswith(p.PACKAGE):
                        yield target
            continue
        if target is not ... and (target is None or str(target).startswith(p.PACKAGE)):
            yield target


def test_every_string_imported_module_is_declared_by_the_stages_reaching_it():
    missing = []
    for label, fn in _all_stages().items():
        roots, _ = p.code_roots(fn)
        closure = p.code_closure(roots)
        for path in closure:
            rel = path.relative_to(p.PACKAGE_DIR).as_posix()
            for target in _dynamic_imports(path):
                if (rel, target) in NOT_REACHED:
                    continue
                if target is None or p.module_file(target) not in closure:
                    missing.append(f"{label}: {rel} imports {target or '<non-literal name>'} at run time; "
                                   "declare it in tracked(code={'modules': [...]})")
    assert not missing, "\n".join(missing)


def test_audit_detects_the_masks_subprocess_module():
    # Guard the audit itself: the masks stage's `python -m` target is found.
    path = p.module_file(f"{H}.masks")
    assert f"{H}.segment_video" in set(_dynamic_imports(path))
    assert f"{H}.poses.bundlesdf" in set(_dynamic_imports(p.module_file(f"{H}.poses.runner")))


def test_ingest_fingerprints_every_setting_it_reads():
    read = set()
    for path in p.code_closure(p.code_roots(ingest.st_ingest)[0]):
        read |= {n.attr for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                 if isinstance(n, ast.Attribute) and n.attr.startswith("hh_")}
    assert read <= set(ingest.SETTINGS), read - set(ingest.SETTINGS)
    from scanforge_server.config import settings
    assert set(ingest._config(SimpleNamespace(job={}))) == set(ingest.SETTINGS)
    assert all(hasattr(settings, k) for k in ingest.SETTINGS)


# --- functional: real stage records on a tmp job ------------------------------------------

def _job(tmp_path):
    job = {"input_type": "handheld", "hh_route": "bundlesdf", "segmenter": "tracker"}
    (tmp_path / "job.json").write_text(json.dumps(job))
    (tmp_path / "bundle").mkdir()
    (tmp_path / "bundle/manifest.json").write_text("{}")
    for rel in ("hh/ingest.json", "hh/frames.json", "hh/camera.json", "hh/spaces.json", "image_meta.json",
                "hh/track/f_000000.jpg", "hh/depth/f_000000.npz", "images/f_000000.jpg",
                "hh/review/index.json", "hh/seg/thumbs/a.jpg"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(rel)
    return SimpleNamespace(job_dir=tmp_path, job=job, cancel=threading.Event())


def _edit(monkeypatch, module):
    """Pretend `module`'s source changed, without touching the file."""
    target = p.module_file(module).resolve()
    original = p._file_digest
    monkeypatch.setattr(p, "_file_digest",
                        lambda path: "0" * 64 if Path(path).resolve() == target else original(path))


@pytest.mark.parametrize("edited, ingest_valid, masks_valid", [
    (f"{H}.poses.bundlesdf_route", True, True),
    (f"{H}.bundlesdf_stage", True, True),
    (f"{H}.export", True, True),
    (f"{H}.track_video", True, False),       # declared subprocess side of masks
    (f"{H}.segment_video", True, False),
    (f"{H}.adapter", False, False),          # ingest's own code (masks imports it lazily)
    (f"{H}.ingest", False, True),
])
def test_edits_invalidate_exactly_the_stages_whose_code_they_are(tmp_path, monkeypatch,
                                                                 edited, ingest_valid, masks_valid):
    ctx = _job(tmp_path)
    fns = {"ingest": _stage("ingest", stages.BUNDLESDF), "masks": _stage("masks", stages.BUNDLESDF)}
    for name, fn in fns.items():
        p.StageProvenance(ctx, name, fn).publish()
        assert p.StageProvenance(ctx, name, fn).valid()
    bundlesdf = p.stage_fingerprint(_stage("bundlesdf", stages.BUNDLESDF))
    _edit(monkeypatch, edited)
    assert p.StageProvenance(ctx, "ingest", fns["ingest"]).valid() is ingest_valid
    assert p.StageProvenance(ctx, "masks", fns["masks"]).valid() is masks_valid
    if edited == f"{H}.poses.bundlesdf_route":
        assert p.stage_fingerprint(_stage("bundlesdf", stages.BUNDLESDF)) != bundlesdf


def test_stale_cli_reports_code_changes(tmp_path, monkeypatch, capsys):
    ctx = _job(tmp_path)
    p.StageProvenance(ctx, "ingest", _stage("ingest", stages.BUNDLESDF)).publish()
    p.StageProvenance(ctx, "masks", _stage("masks", stages.BUNDLESDF)).publish()
    p.StageProvenance(ctx, "review", None).publish()
    legacy = json.loads((tmp_path / "stages/masks.json").read_text())
    legacy["code_version"] = p.code_version()   # a record written before per-stage fingerprints
    (tmp_path / "stages/masks.json").write_text(json.dumps(legacy))
    (tmp_path / "stages/unknown.json").write_text("{}")
    assert p.stale(tmp_path) == [("ingest", True), ("masks", False), ("review", True), ("unknown", None)]
    _edit(monkeypatch, f"{H}.adapter")
    assert dict(p.stale(tmp_path))["ingest"] is False
    assert p.main(["stale", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "ingest" in out and "stale" in out and "review     current" in out


def test_settings_code_is_not_stage_code_but_the_values_a_stage_reads_are(monkeypatch):
    """Editing config.py (an unrelated default) reruns nothing; changing a settings value the
    stage reads changes its fingerprint (Sol review: config.py was in every closure)."""
    from scanforge_server.config import settings
    from scanforge_server.handheld import provenance as p
    roots = ['scanforge_server.handheld.ingest']
    assert not any(f.name == 'config.py' for f in p.code_closure(roots))
    before = p.stage_code_version(roots)
    real = p._file_digest
    monkeypatch.setattr(p, '_file_digest', lambda path: 'edited' if path.name == 'config.py' else real(path))
    assert p.stage_code_version(roots) == before
    assert 'hh_clock_bound_ms' in p.settings_read(p.code_closure(roots))
    monkeypatch.setattr(settings, 'hh_clock_bound_ms', settings.hh_clock_bound_ms + 1)
    assert p.stage_code_version(roots) != before


def test_fast_tier_stamp_certifies_only_the_current_code(tmp_path, monkeypatch):
    from scanforge_server.handheld import validation
    assert validation.missing(tmp_path) == ['masks', 'bundlesdf']
    validation.record('masks', data_dir=tmp_path)
    assert validation.missing(tmp_path) == ['bundlesdf']
    monkeypatch.setattr(validation, 'fingerprint', lambda part: 'changed code')
    assert validation.missing(tmp_path) == ['masks', 'bundlesdf']
