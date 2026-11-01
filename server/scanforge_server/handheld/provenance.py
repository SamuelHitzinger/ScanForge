"""Handheld r2 provenance and immutable mask publications.

Stage builders normally need only a decorator::

    @tracked(inputs=["hh/frames.json", "hh/review_clicks.json"],
             config=lambda ctx: {"threshold": ctx.job.get("threshold", .8)},
             model_revisions={"sam2": "<pinned commit>"})
    def st_masks(ctx):
        # First compute a complete report.json/events.jsonl/labels tree in hh/mask_work.
        ctx.provenance.publish_masks(ctx.job_dir / "hh/mask_work")

Paths are job-relative files, directories (recursive), or globs. Missing inputs are
allowed (e.g. clicks before the first review); their later appearance invalidates the
stage. Literal outputs must exist. Each decorator value may be a callable taking ctx;
these are evaluated BEFORE deciding whether to resume. Runtime-discovered paths may be
added with declare(ctx, inputs=[...], outputs=[...]) BEFORE reading/writing them. Their
declarations are persisted and rechecked on resume. Declare all external dependencies;
runtime declarations cannot discover a changed branch without a declared branch input.

The runner owns StageProvenance and publishes JSON before atomically publishing .done.
Builders must publish files atomically themselves (atomic_json is available), and must not
declare mutable selection pointers as outputs of an immutable revision. Inside a stage use
ctx.provenance.publish_masks(staging_dir): it copies a completed labels/report/events tree
into a revision, replaces current.json atomically and declares the immutable outputs.
Consumers use mask_directory/current_mask_revision. The standalone publish_masks(job_dir,
staging_dir, fingerprint) helper is available to non-runner callers.
The runner also publishes the legacy hh/seg + hh/labels layout for existing builders.

Code fingerprints are per stage (docs/PIPELINE-ROBUSTNESS-PLAN.md §3.1, revision 5): the digest
of the static import closure (code_closure) of the stage function's module plus the modules and
files it declares with ``tracked(code={"modules": [...], "files": [...]})``. Declare what static
imports cannot see: ``python -m`` / ``ctx.python_stage`` / ``importlib.import_module`` targets and
files outside the package (container scripts). An import marked ``# provenance: not stage code``
is runner bookkeeping and is not followed. A BundleSDF fix therefore no longer reruns ingest or
masks. Stage records written before this switch carry the old whole-package digest, so every
stored job reruns each stage once on its next start.
``python -m scanforge_server.handheld.provenance stale <job_dir>`` lists the stage records whose
code changed, i.e. what a restart would rerun for that reason.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def code_version() -> str:
    """Whole-package source digest (legacy: experiment gates). Stages use stage_code_version."""
    root = Path(__file__).resolve().parents[1]
    return hashlib.sha256(_canonical({p.relative_to(root).as_posix(): sha256(p)
                                     for p in sorted(root.rglob("*.py"))})).hexdigest()


PACKAGE = "scanforge_server"
PACKAGE_DIR = Path(__file__).resolve().parents[1]
SKIP_IMPORT = "provenance: not stage code"
# Implementation files of container backends (scripts/bundlesdf etc.); evidence JSON is not code.
SCRIPT_SUFFIXES = (".py", ".patch", ".ps1", ".sh")
SCRIPT_NAMES = ("Dockerfile", ".dockerignore")
_file_cache: dict = {}
_import_cache: dict = {}


def _stamp(path: Path):
    st = path.stat()
    return str(path), st.st_mtime_ns, st.st_size


def _file_digest(path: Path) -> str:
    """sha256 of a file, cached per process while its mtime and size are unchanged."""
    key = _stamp(path)
    if key not in _file_cache:
        _file_cache[key] = sha256(path)
    return _file_cache[key]


def module_file(name: str) -> Path | None:
    """The source file of a dotted module name inside the package, or None."""
    parts = name.split(".")
    if parts[0] != PACKAGE:
        return None
    base = PACKAGE_DIR.joinpath(*parts[1:])
    for path in ([base.with_suffix(".py")] if len(parts) > 1 else []) + [base / "__init__.py"]:
        if path.is_file():
            return path
    return None


def _imports(name: str, path: Path) -> frozenset[str]:
    """Dotted names every import statement of a module refers to (lazy, in-function ones too)."""
    key = _stamp(path)
    if key not in _import_cache:
        source = path.read_text(encoding="utf-8")
        lines = source.splitlines()
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        found = set()
        for node in ast.walk(ast.parse(source, str(path))):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if any(SKIP_IMPORT in line for line in lines[node.lineno - 1:node.end_lineno]):
                continue
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
                continue
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[:len(parts) - node.level + 1])
                module = f"{base}.{node.module}" if node.module else base
            else:
                module = node.module
            found.add(module)
            # "from pkg import name" imports the submodule pkg.name when one exists.
            found.update(f"{module}.{alias.name}" for alias in node.names if alias.name != "*")
        _import_cache[key] = frozenset(found)
    return _import_cache[key]


# The settings module is data (defaults, paths), not stage code: its file is left out of every
# closure, and each stage fingerprints instead the current VALUES of the settings attributes its
# closure reads (``settings.<name>``, found statically). Editing an unrelated default then reruns
# nothing; changing a value a stage reads reruns that stage.
SETTINGS_MODULE = f"{PACKAGE}.config"


def settings_read(files) -> list[str]:
    """Names of ``settings.<name>`` attributes the given source files read (static)."""
    names = set()
    for path in files:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "settings":
                names.add(node.attr)
    return sorted(names)


def code_closure(roots) -> list[Path]:
    """Static import closure of root modules (dotted names), restricted to package files.

    Every Import/ImportFrom anywhere in a module counts, relative imports are resolved, each
    parent package's __init__.py is included and ``from pkg import name`` follows a submodule
    `name`. Names that are not package modules (stdlib, third party, functions) are ignored.
    """
    seen, files, queue = set(), set(), list(roots)
    while queue:
        name = queue.pop()
        if name in seen or name == SETTINGS_MODULE or not (name == PACKAGE or name.startswith(PACKAGE + ".")):
            continue
        seen.add(name)
        parts = name.split(".")
        # Importing a.b.c executes a/__init__.py and a/b/__init__.py first.
        queue.extend(".".join(parts[:i]) for i in range(1, len(parts)))
        path = module_file(name)
        if path is not None:
            files.add(path)
            queue.extend(_imports(name, path))
    return sorted(files)


def script_files(directory: Path) -> list[Path]:
    """Implementation files of a container script directory; evidence snapshots are excluded."""
    return [p for p in sorted(Path(directory).rglob("*"))
            if p.is_file() and (p.suffix in SCRIPT_SUFFIXES or p.name in SCRIPT_NAMES)]


def _code_key(path: Path) -> str:
    path, server = Path(path).resolve(), PACKAGE_DIR.parent
    return path.relative_to(server).as_posix() if path.is_relative_to(server) else path.as_posix()


def stage_code_version(roots, extra_files=()) -> str:
    """sha256 over canonical {server-relative path: sha256} of code_closure(roots) + extra files,
    plus the values of the settings the closure reads (see SETTINGS_MODULE)."""
    from ..config import settings
    closure = code_closure(roots)
    files = [*closure, *map(Path, extra_files)]
    record = {_code_key(p): _file_digest(p) for p in files}
    record["settings"] = {name: str(getattr(settings, name, None)) for name in settings_read(closure)}
    return hashlib.sha256(_canonical(record)).hexdigest()


# Review gates (fn=None: jobs.Worker and app.py build their records) run the stage table's code.
GATE_ROOTS = ("scanforge_server.handheld.stages",)


def code_roots(fn) -> tuple[list[str], list[Path]]:
    """(root modules, extra files) the code fingerprint of a stage function covers."""
    if fn is None:
        return list(GATE_ROOTS), []
    code = getattr(fn, "__provenance__", {}).get("code") or {}
    files = code.get("files", ())
    files = files() if callable(files) else files
    return [fn.__module__, *code.get("modules", ())], [Path(p) for p in files]


def stage_fingerprint(fn) -> str:
    """Default code_version of a stage function; None is a review gate."""
    return stage_code_version(*code_roots(fn))


def tracked(*, inputs=(), outputs=(), config=None, model_revisions=None, code_version=None, code=None):
    """Declare dependencies without wrapping the function or changing its Context API.

    code = {"modules": [dotted names], "files": [paths] or a no-argument callable}: what the stage
    runs without a static import (``python -m`` / importlib modules, external scripts).
    """
    def decorate(fn):
        fn.__provenance__ = dict(inputs=inputs, outputs=outputs, config=config,
                                 model_revisions=model_revisions, code_version=code_version, code=code)
        return fn
    return decorate


def _paths(root: Path, specs, *, required=False) -> dict[str, str]:
    out = {}
    root = root.resolve()
    for spec in specs:
        spec = str(spec).replace("\\", "/")
        if Path(spec).is_absolute() or ".." in Path(spec).parts:
            raise ValueError("Provenance paths must stay inside the job directory")
        literal = not any(c in spec for c in "*?[")
        paths = [root / spec] if literal else sorted(root.glob(spec))
        if literal and required and not paths[0].exists():
            raise FileNotFoundError(paths[0])
        for path in paths:
            children = sorted(path.rglob("*")) if path.is_dir() else [path]
            for child in children:
                if not child.resolve().is_relative_to(root):
                    raise ValueError("Provenance paths must stay inside the job directory")
                if child.is_file():
                    out[child.relative_to(root).as_posix()] = sha256(child)
    return out


# Conservative defaults while stage builders adopt tracked(). Globs allow stages that
# legitimately omit optional products. Explicit declarations enforce required outputs.
DEFAULT_INPUTS = {
    "ingest": ["bundle"],
    "masks": ["hh/frames.json", "hh/camera.json", "hh/spaces.json", "hh/track", "hh/review_clicks.json"],
    "review": ["stages/masks.json"],
    "poses": ["hh/frames.json", "hh/camera.json", "images", "stages/masks.json"],
    "identity": ["hh/frames.json", "hh/depth", "stages/poses.json"],
    "review2": ["hh/geomcheck/report.json", "stages/identity.json"],
    "scale": ["hh/depth", "hh/camera.json"],
    "orient": ["hh/frames.json"],
    "dense": ["images", "scale.json", "stages/identity.json"], "mesh": ["dense"],
    "evidence": ["mesh.json", "scale.json", "stages/mesh.json"],
    "export": ["evidence", "orient.json", "scale.json", "mesh.json"],
}
DEFAULT_OUTPUTS = {
    "ingest": ["hh/ingest.json", "hh/frames.json", "hh/camera.json", "hh/spaces.json", "hh/track", "hh/depth", "images"],
    "identity": ["hh/geomcheck"], "scale": ["scale.json"], "orient": ["orient.json"],
    "dense": ["dense"], "mesh": ["mesh.json"], "evidence": ["evidence"], "export": ["output"],
}


def _config(job, name):
    result = {k: v for k, v in job.items() if k.startswith("hh_") or k in ("quality", "prompt")}
    result["stage_config"] = job.get("stage_config", {}).get(name, {})
    if name in ("evidence", "export"):
        result["manual_scale"] = job.get("manual_scale")
    if name == "export":
        result["orient_override"] = job.get("orient_override")
    return result


def pass1_mask_revision(job_dir: Path) -> str | None:
    """The masks stage's immutable publication, independent of pass-2 selection.

    A new masks-stage record (including one produced by review edits) changes this
    dependency. Identity may select a candidate without changing the pass-1 input.
    """
    record = _read(Path(job_dir) / "stages/masks.json")
    outputs = record.get("outputs", {}) if isinstance(record, dict) else {}
    revisions = {p.split("/")[2] for p in outputs
                 if re.match(r"^hh/masks/[0-9a-f]{16}/", p)}
    return next(iter(revisions)) if len(revisions) == 1 else None


class StageProvenance:
    def __init__(self, ctx, name: str, fn=None):
        self.ctx, self.name, self.root = ctx, name, Path(ctx.job_dir)
        self.path = self.root / "stages" / f"{name}.json"
        self.marker = self.path.with_suffix(".done")
        self.previous = _read(self.path)
        spec = getattr(fn, "__provenance__", {})
        def value(key, default):
            v = spec.get(key)
            v = default if v is None else v
            return v(ctx) if callable(v) else v
        self.inputs = list(value("inputs", DEFAULT_INPUTS.get(name, [])))
        if name == "poses":
            revision = pass1_mask_revision(self.root)
            if revision:
                # The runner's input callback uses the current pointer. Pin its
                # mask paths to the actual pass-1 producer instead; the worker
                # selects that same publication before recomputing this stage.
                self.inputs = [re.sub(r"^hh/masks/[0-9a-f]{16}(?=/|$)", f"hh/masks/{revision}",
                                      str(p).replace("\\", "/"))
                               for p in self.inputs if str(p).replace("\\", "/") != "hh/masks/current.json"]
                if "stages/masks.json" not in self.inputs:
                    self.inputs.append("stages/masks.json")
        self.outputs = list(value("outputs", []))
        self.optional_outputs = DEFAULT_OUTPUTS.get(name, []) if not spec else []
        self.dynamic_inputs, self.dynamic_outputs = [], []
        self.mask_published = False
        self.fingerprint = json.loads(_canonical({
            "inputs": _paths(self.root, self.inputs),
            "config": value("config", _config(ctx.job, name)),
            "model_revisions": value("model_revisions", ctx.job.get("model_revisions", {})),
            "code_version": value("code_version", lambda ctx: stage_fingerprint(fn)),
        }))
        ctx.provenance = self

    def valid(self) -> bool:
        old = self.previous
        if not self.marker.exists() or not isinstance(old, dict):
            return False
        try:
            declarations = old["declarations"]
            if declarations["inputs"] != self.inputs or declarations["outputs"] != self.outputs:
                return False
            now = dict(self.fingerprint, inputs=_paths(
                self.root, self.inputs + declarations["dynamic_inputs"]))
            if any(now[k] != old[k] for k in now):
                return False
            if self.name == "masks" and any(p.startswith("hh/masks/") for p in old["outputs"]):
                directory = mask_directory(self.root)
                if directory is None or not directory.is_dir():
                    return False
            if self.name == "poses" and any(p.startswith("poses/") for p in old["outputs"]):
                from .poses import contract  # provenance: not stage code
                try:
                    pending = contract.read_selection_required(self.root / "poses")
                    if pending:
                        path = contract.revision_path(self.root / "poses", pending["backend"], pending["revision"])
                        if path.relative_to(self.root).as_posix() not in old["outputs"]:
                            return False
                    else:
                        selection = contract.read_selected(self.root / "poses")
                        contract.resolve_selected(self.root / "poses")
                        if not selection["revision"]:
                            return False
                except contract.PoseContractError:
                    return False
            outputs = _paths(self.root, self.outputs + declarations["dynamic_outputs"], required=True)
            outputs.update(_paths(self.root, self.optional_outputs))
            return outputs == old["outputs"]
        except (OSError, KeyError, TypeError, ValueError):
            return False

    def declare(self, *, inputs=(), outputs=()):
        self.dynamic_inputs.extend(str(p) for p in inputs)
        self.dynamic_outputs.extend(str(p) for p in outputs)
        self.fingerprint["inputs"].update(_paths(self.root, inputs))

    def publish_masks(self, source: Path, *, labels: Path | None = None) -> str:
        """Stage convenience: publish masks and register the immutable outputs in one call."""
        revision = publish_masks(self.root, source, self.fingerprint, labels=labels)
        self.mask_published = True
        self.declare(outputs=[f"hh/masks/{revision}"])
        return revision

    def publish(self):
        # Input mutation during computation is never certified as a completed stage.
        if _paths(self.root, self.inputs + self.dynamic_inputs) != self.fingerprint["inputs"]:
            raise RuntimeError(f"Inputs changed while running {self.name}")
        outputs = _paths(self.root, self.outputs + self.dynamic_outputs, required=True)
        outputs.update(_paths(self.root, self.optional_outputs))
        data = {**self.fingerprint, "outputs": outputs, "declarations": {
            "inputs": self.inputs, "outputs": self.outputs,
            "dynamic_inputs": self.dynamic_inputs, "dynamic_outputs": self.dynamic_outputs}}
        atomic_json(self.path, data)
        # .done is a commit marker: if the process dies before this replace, rerun safely.
        atomic_json(self.marker, {})
        return data


def declare(ctx, *, inputs=(), outputs=()):
    """Add runtime paths to the runner-owned record; call before consuming the inputs."""
    ctx.provenance.declare(inputs=inputs, outputs=outputs)


def revision_id(provenance: dict, outputs: dict) -> str:
    parts = [provenance[k] for k in ("inputs", "config", "model_revisions", "code_version")]
    # Canonical JSON with separators prevents ambiguous concatenations.
    digest = hashlib.sha256(_canonical(outputs)).hexdigest()
    return hashlib.sha256(_canonical([*parts, digest])).hexdigest()[:16]


def current_mask_revision(job_dir: Path) -> str | None:
    pointer = _read(Path(job_dir) / "hh/masks/current.json")
    revision = pointer.get("revision") if isinstance(pointer, dict) else None
    return revision if isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{16}", revision) else None


def mask_directory(job_dir: Path) -> Path | None:
    revision = current_mask_revision(job_dir)
    return Path(job_dir) / "hh/masks" / revision if revision else None


def publish_masks(job_dir: Path, source: Path, provenance: dict, *, labels: Path | None = None) -> str:
    """Publish a completed tree (report.json, events.jsonl, labels/); keep last 3 revisions.

    source is a staging directory, never an existing revision. Optional labels supports the
    legacy hh/labels directory. Publication is atomic on one filesystem. Same content reuses
    the immutable directory. Call under the job transaction when publishing outside a stage.
    """
    job_dir = Path(job_dir).resolve()
    source = Path(source).resolve()
    if not source.is_relative_to(job_dir) or (labels is not None and not labels.resolve().is_relative_to(job_dir)):
        raise ValueError("Mask staging files must stay inside the job directory")
    root = job_dir / "hh/masks"
    if source.is_relative_to(root):
        raise ValueError("Use a staging directory outside hh/masks")
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".publish-", dir=root))
    try:
        shutil.copytree(source, staging, dirs_exist_ok=True)
        if labels is not None and labels.exists():
            shutil.copytree(labels, staging / "labels", dirs_exist_ok=True)
        outputs = _paths(staging, ["."])
        revision = revision_id(provenance, outputs)
        target = root / revision
        if target.exists():
            if _paths(target, ["."]) != outputs:
                raise RuntimeError("An immutable mask revision was modified")
        else:
            os.replace(staging, target)
        atomic_json(root / "current.json", {"revision": revision})
        # Publication order, with the selected revision always retained (also on reuse).
        target.touch()
        revisions = sorted((p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"[0-9a-f]{16}", p.name)),
                           key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
        for old in revisions[3:]:
            if old != target:
                if old.is_symlink() or old.resolve().parent != root.resolve():
                    raise ValueError("Refusing to prune an external mask revision directory")
                shutil.rmtree(old)
        return revision
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def stale(job_dir: Path) -> list[tuple[str, bool | None]]:
    """(stage, code current?) per stage record; None when the stage has no function here.

    Only the code fingerprint is compared: inputs, config and model revisions are checked by
    the worker as usual. No job store is needed; the route comes from job.json when present.
    """
    from . import stages
    job_dir = Path(job_dir)
    job = _read(job_dir / "job.json")
    funcs = stages.stage_funcs(job if isinstance(job, dict) else None)
    result = []
    for path in sorted((job_dir / "stages").glob("*.json")):
        record, name = _read(path), path.stem
        if name in stages.REVIEW_GATES:
            current = stage_fingerprint(None)
        elif name in funcs or name in stages.BUNDLESDF_FUNCS:
            fn = stages.resolve(name, job if name in funcs else {"hh_route": stages.BUNDLESDF})
            spec = getattr(fn, "__provenance__", {})
            current = None if spec.get("code_version") is not None else stage_fingerprint(fn)
        else:
            current = None
        stored = record.get("code_version") if isinstance(record, dict) else None
        result.append((name, None if current is None else stored == current))
    return result


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="python -m scanforge_server.handheld.provenance")
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("stale", help="which stage records a restart reruns because their code changed")
    command.add_argument("job_dir", type=Path)
    args = parser.parse_args(argv)
    if not (args.job_dir / "stages").is_dir():
        parser.error(f"{args.job_dir} has no stages/ directory")
    rows = stale(args.job_dir)
    for name, current in rows:
        state = {True: "current", False: "stale (code changed: reruns)", None: "unknown (no stage function)"}[current]
        print(f"{name:<10} {state}")
    if not rows:
        print("No stage records.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
