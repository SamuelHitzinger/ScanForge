"""v2 stage fingerprints and immutable segmentation revisions.

Stage decorators declare inputs, outputs, configuration and code dependencies.
The worker writes provenance first and its .done commit marker last. Legacy jobs
never enter this machinery. Mask revisions are retained because reviewed datasets
can reference them; publication only replaces an explicit selection pointer.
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
DEFAULT_INPUTS = {'ingest':['bundle'], 'segmentation':['hh/frames.json','hh/track'],
                  'review':['hh/masks/current.json']}
DEFAULT_OUTPUTS = {'ingest':['hh/ingest.json','hh/frames.json','hh/camera.json','hh/spaces.json','hh/track','hh/depth','images']}

def _config(job, name):
    return {'prompt':job.get('prompt'), 'stage_config':job.get('stage_config',{}).get(name,{})}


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
            if self.name == "segmentation" and any(p.startswith("hh/masks/") for p in old["outputs"]):
                directory = mask_directory(self.root)
                if directory is None or not directory.is_dir():
                    return False
                selected_prefix = directory.relative_to(self.root).as_posix() + '/'
                if not any(path.startswith(selected_prefix) for path in old['outputs']):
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
    """Publish a completed tree (report.json, events.jsonl, labels/); retain immutable revisions.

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
        # Retain revisions referenced by prepared datasets.
        return revision
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def stale(job_dir):
    from . import stages
    job_dir = Path(job_dir)
    job = _read(job_dir/'job.json') or {}
    if not stages.is_active(job):
        return [(p.stem, None) for p in sorted((job_dir/'stages').glob('*.json'))]
    funcs = stages.stage_funcs(job)
    return [(p.stem, (_read(p) or {}).get('code_version') == stage_fingerprint(stages.resolve(p.stem,job)) if p.stem in funcs else None)
            for p in sorted((job_dir/'stages').glob('*.json'))]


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
