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
"""
from __future__ import annotations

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
    """Source digest, including uncommitted edits; no git process or mutable version label."""
    root = Path(__file__).resolve().parents[1]
    return hashlib.sha256(_canonical({p.relative_to(root).as_posix(): sha256(p)
                                     for p in sorted(root.rglob("*.py"))})).hexdigest()


def tracked(*, inputs=(), outputs=(), config=None, model_revisions=None, code_version=None):
    """Declare dependencies without wrapping the function or changing its Context API."""
    def decorate(fn):
        fn.__provenance__ = dict(inputs=inputs, outputs=outputs, config=config,
                                 model_revisions=model_revisions, code_version=code_version)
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
            "code_version": value("code_version", lambda ctx: code_version()),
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
                from .poses import contract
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
