"""Pose back-end output contract v1.1 (plan §3, IMPL §6/§11; v1 files remain readable).

Canonical runs live at ``poses/<backend>/<revision>/poses.json``:

  {"format": "scanforge-poses", "version": "1.1", "revision": "<16 hex>" | null,
   "backend": {"name", "version", "config", "config_hash"},       config_hash = config_hash(config)
   "units": "model" | "m", "scale_status": "metric" | "similarity" | "unknown",
   "intrinsics": {"width", "height", "K": [9], "model": "PINHOLE"},  the camera actually used
   "components": [{"id", "frames", "points", "object_frame": "object/0", "units": "model" | "m",
                   "geometry": {"file", "units"} | null, "revision": "<16 hex>" | null,
                   "scale": {"status": "metric" | "similarity" | "unknown",
                             "provisional_meters_per_unit": positive number | null,
                             "uncertainty": nonnegative number | null},
                   "diagnostics": {"transitions": {"events": [], "verified_connections": [], "splits": []}}}],
   "frames": [{"id", "component": int | null, "valid": bool, "T_CO": [16] | null, "diagnostics": {}}],
   "geometry": {"file", "units"} | null,                         deprecated v1 component-0 alias
   "joins": [{"from": component id, "to": component id, "T": [16],
              "method": string, "checks": {}, "accepted": bool}]}

Component units/scale/geometry are authoritative; the top-level units/scale_status are
legacy defaults. Scale uncertainty is absolute metres per model unit (same unit as the
estimate), not a relative percentage; null means unmeasured. Backend metric status does NOT
certify export calibration. Object-frame names are scoped to a backend and pose revision.
Join T is a positive similarity mapping x_to = T x_from; joins never silently merge gauges.
Transition schemas/validation are documented in _transition_problems. An absent transitions
block means diagnostics were not supplied (it does not assert verification).

``write_revision`` publishes an immutable directory including artifacts and revision.json
provenance, then ``<backend>/current.json = {revision}`` and a compatibility ``poses.json``.
``selected.json = {backend, revision, component, pass: 1|2, manual: bool}`` pins a run.
Drafts and migrated v1 results may have null revisions; publication assigns them all.

Conventions (IMPL header): T_CO maps object points into the OpenCV camera, x_C = R x_O + t,
stored row-major. Pixel (0, 0) is the centre of the top-left pixel. COLMAP puts the pixel
*corner* there, so the exporter adds 0.5 to the principal point and to observations and the
importer subtracts it. Each component has its own object frame (poses of different components
are not comparable). A valid frame has a pose and a component; ``Component.frames`` counts the
valid frames of that component. Invalid frames may keep a (rigid) pose and a component for
diagnostics.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

import numpy as np

from ...pipeline.colmap_model import Camera, Image, Model, read_model

FORMAT = "scanforge-poses"
VERSION = "1.1"
UNITS = ("model", "m")
SCALE_STATUS = ("metric", "similarity", "unknown")
CAMERA_MODEL = "PINHOLE"
RIGID_TOL = 1e-6           # max |R^T R - I| and |det R - 1| for a pose to count as rigid
INTRINSICS_TOL = 1e-6      # px; COLMAP cameras of one result must agree to this
COLMAP_OFFSET = 0.5        # ours: (0, 0) = centre of the top-left pixel; COLMAP: its corner
_NAME = re.compile(r"(?:^|[/\\])f_(\d+)\.[A-Za-z0-9]+$")
_REVISION = re.compile(r"[0-9a-f]{16}\Z")
TRANSITION_TYPES = ("regrip", "setdown", "exit", "occlusion")


class PoseContractError(ValueError):
    pass


# ----------------------------------------------------------------------------- small helpers

def frame_name(frame_id: int) -> str:
    """Working image name of a frame: ``images/<name>``, and the COLMAP image name."""
    return f"f_{int(frame_id):06d}.jpg"


def parse_frame_name(name: str) -> int | None:
    """``f_000012.jpg`` (optionally with a folder) -> 12; anything else -> None."""
    m = _NAME.search(name)
    return int(m.group(1)) if m else None


def _plain(v):
    """json.dumps default: numpy scalars/arrays and paths -> JSON types."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Path):
        return str(v)
    raise TypeError(f"{type(v).__name__} is not JSON serialisable")


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
                      default=_plain)


def config_hash(config: Mapping) -> str:
    """sha256 of the canonical JSON (sorted keys, compact, ASCII, no NaN) of a back-end config."""
    return hashlib.sha256(canonical_json(config).encode("ascii")).hexdigest()


def backend_block(name: str, version: str, config: Mapping) -> dict:
    """The ``backend`` entry; the config is stored exactly as it was hashed."""
    config = json.loads(canonical_json(config))
    return {"name": name, "version": version, "config": config, "config_hash": config_hash(config)}


def rigid(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def orthonormalize(T) -> np.ndarray:
    """Nearest proper rigid transform (for back-ends that store float32 poses)."""
    T = np.asarray(T, dtype=float)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    return rigid(R, T[:3, 3])


def rigid_problem(T) -> str | None:
    """Why T is not a proper rigid transform (4x4, finite, orthonormal R with det +1, last row
    0 0 0 1), or None."""
    try:
        T = np.asarray(T, dtype=float)
    except (TypeError, ValueError):
        return "not a numeric matrix"
    if T.shape != (4, 4):
        return f"shape {T.shape} is not 4x4"
    if not np.isfinite(T).all():
        return "non-finite values"
    if np.abs(T[3] - [0.0, 0.0, 0.0, 1.0]).max() > 1e-12:
        return "last row is not 0 0 0 1"
    R = T[:3, :3]
    if np.abs(R.T @ R - np.eye(3)).max() > RIGID_TOL:
        return "rotation is not orthonormal"
    if abs(np.linalg.det(R) - 1.0) > RIGID_TOL:
        return "rotation has det -1 (a reflection)"
    return None


def rotmat_to_qvec(R) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0 (COLMAP's order; Shepperd)."""
    R = np.asarray(R, dtype=float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    k = int(np.argmax([tr, R[0, 0], R[1, 1], R[2, 2]]))
    if k == 0:
        s = 2.0 * math.sqrt(max(1.0 + tr, 0.0))
        q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif k == 1:
        s = 2.0 * math.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 0.0))
        q = [(R[2, 1] - R[1, 2]) / s, s / 4, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif k == 2:
        s = 2.0 * math.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 0.0))
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, s / 4, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 0.0))
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def _finite(v):
    """Diagnostics -> strict JSON: non-finite floats become null."""
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    if isinstance(v, np.ndarray):
        return _finite(v.tolist())
    if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
        return None
    return v


def _f(v) -> str:
    """Plain float text for COLMAP files (repr round-trips exactly)."""
    return repr(float(v))


# ----------------------------------------------------------------------------- data classes

@dataclass(eq=False)
class FramePose:
    id: int
    component: int | None = None
    valid: bool = False
    T_CO: np.ndarray | None = None      # 4x4 float64, object -> camera
    diagnostics: dict = field(default_factory=dict)

    @property
    def R(self) -> np.ndarray:
        return self.T_CO[:3, :3]

    @property
    def t(self) -> np.ndarray:
        return self.T_CO[:3, 3]


@dataclass
class Component:
    id: int
    frames: int = 0      # valid frames in this component
    points: int = 0      # 3D points of the back-end's model (0 if it has none)
    object_frame: str | None = None  # scoped by (backend, result revision)
    geometry: dict | None = None    # file relative to poses.json; never another component's model
    scale: dict | None = None       # provisional_meters_per_unit, uncertainty (same units), status
    revision: str | None = None     # None for an unpublished result
    diagnostics: dict = field(default_factory=dict)
    units: str | None = None        # None in legacy constructors means inherit result.units

    def __post_init__(self):
        if self.object_frame is None:
            self.object_frame = f"object/{self.id}"


@dataclass(eq=False)
class Points:
    """3D points in one component's object frame with their observations, for COLMAP export."""
    xyz: np.ndarray                                # (N, 3), component units
    tracks: list[list[tuple[int, float, float]]]   # per point: (frame id, x, y), our pixel convention
    rgb: np.ndarray | None = None                  # (N, 3) uint8
    error: np.ndarray | None = None                # (N,) mean reprojection error px


@dataclass(eq=False)
class PoseResult:
    backend: dict                      # backend_block(name, version, config)
    units: str                         # "model" | "m"
    scale_status: str                  # "metric" | "similarity" | "unknown"
    intrinsics: dict                   # {"width", "height", "K": [9], "model": "PINHOLE"}
    components: list[Component] = field(default_factory=list)
    frames: list[FramePose] = field(default_factory=list)
    geometry: dict | None = None       # {"file": "points.ply", "units": ...} relative to poses.json
    revision: str | None = None        # populated by write_revision, never inferred from config alone
    joins: list[dict] = field(default_factory=list)  # T maps from-component points to to-component

    def __post_init__(self):
        if self.geometry is not None:
            for c in self.components:
                if c.id == 0 and c.geometry is None:
                    c.geometry = copy.deepcopy(self.geometry)

    # --- access -----------------------------------------------------------------------------
    @property
    def K(self) -> np.ndarray:
        return np.asarray(self.intrinsics["K"], dtype=float).reshape(3, 3)

    def frame(self, frame_id: int) -> FramePose | None:
        for f in self.frames:
            if f.id == frame_id:
                return f
        return None

    def component_frames(self, c: int) -> list[FramePose]:
        """Valid frames of component c, by frame id."""
        return sorted((f for f in self.frames if f.valid and f.component == c), key=lambda f: f.id)

    def poses(self, c: int) -> dict[int, np.ndarray]:
        return {f.id: f.T_CO for f in self.component_frames(c)}

    def component(self, component: int) -> Component:
        for c in self.components:
            if c.id == component:
                return c
        raise PoseContractError(f"unknown component {component}")

    def component_units(self, component: int) -> str:
        c = self.component(component)
        return self.units if c.units is None else c.units

    def component_scale(self, component: int) -> dict:
        c = self.component(component)
        if c.scale is not None:
            return c.scale
        return {"status": self.scale_status,
                "provisional_meters_per_unit": 1.0 if self.scale_status == "metric" else None,
                "uncertainty": None}

    def recount(self) -> None:
        """Sets every Component.frames from the frames (for back-ends building a result)."""
        for comp in self.components:
            comp.frames = len(self.component_frames(comp.id))

    # --- (de)serialisation ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format": FORMAT, "version": VERSION,
            "backend": self.backend,
            "units": self.units, "scale_status": self.scale_status,
            "intrinsics": self.intrinsics,
            "components": [{"id": c.id, "frames": c.frames, "points": c.points,
                            "object_frame": c.object_frame, "geometry": c.geometry,
                            "units": self.component_units(c.id), "scale": self.component_scale(c.id),
                            "revision": c.revision, "diagnostics": _finite(c.diagnostics)}
                           for c in sorted(self.components, key=lambda c: c.id)],
            "frames": [{"id": f.id, "component": f.component, "valid": bool(f.valid),
                        "T_CO": None if f.T_CO is None else [float(v) for v in np.asarray(f.T_CO).reshape(-1)],
                        "diagnostics": _finite(f.diagnostics)}
                       for f in sorted(self.frames, key=lambda f: f.id)],
            "geometry": self.geometry,
            "revision": self.revision,
            "joins": [{**j, "T": np.asarray(j["T"], dtype=float).reshape(-1).tolist()} for j in self.joins],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PoseResult":
        if not isinstance(d, dict):
            raise PoseContractError(f"not a {FORMAT} file")
        if d.get("format") != FORMAT:
            raise PoseContractError(f"not a {FORMAT} file (format {d.get('format')!r})")
        if isinstance(d.get("version"), bool) or d.get("version") not in (1, VERSION):
            raise PoseContractError(f"unsupported {FORMAT} version {d.get('version')!r}")
        try:
            frames = []
            for fr in d["frames"]:
                T = fr.get("T_CO")
                if T is not None:
                    T = np.asarray(T, dtype=float)
                    T = T.reshape(4, 4) if T.size == 16 else T
                frames.append(FramePose(fr["id"], fr.get("component"), fr["valid"], T, fr.get("diagnostics", {})))
            legacy = d["version"] == 1
            components = []
            for c in d["components"]:
                if legacy:
                    # v1's optional geometry referred to component 0 only; never clone it into
                    # unrelated gauges. Keep the top-level entry for old consumers as well.
                    components.append(Component(c["id"], c["frames"], c.get("points", 0),
                                                geometry=d.get("geometry") if c["id"] == 0 else None))
                else:
                    for key in ("object_frame", "units", "scale", "diagnostics"):
                        if c.get(key) is None:
                            raise PoseContractError(f"component {c['id']}: {key} must not be null/missing in v1.1")
                    components.append(Component(c["id"], c["frames"], c.get("points", 0),
                                                c["object_frame"], c["geometry"], c["scale"],
                                                c["revision"], c["diagnostics"], c["units"]))
            return cls(d.get("backend"), d.get("units"), d.get("scale_status"), d.get("intrinsics"),
                       components, frames, d.get("geometry"),
                       None if legacy else d["revision"], [] if legacy else d["joins"])
        except (KeyError, TypeError, ValueError) as e:
            raise PoseContractError(f"malformed {FORMAT} data ({type(e).__name__}: {e})") from e

    @classmethod
    def read(cls, path: Path) -> "PoseResult":
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise PoseContractError(f"{path}: cannot read ({e})") from e
        try:
            result = cls.from_dict(data)
            result.validate()
        except PoseContractError as e:
            raise PoseContractError(f"{path}: {e}") from e
        return result

    def write(self, path: Path) -> Path:
        """Validates, then writes atomically."""
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=1, allow_nan=False, default=_plain)
        _atomic_text(path, text + "\n")
        return path

    # --- validation -------------------------------------------------------------------------
    def problems(self) -> list[str]:
        """Every way this result breaks the contract (empty list = valid)."""
        p: list[str] = []
        b = self.backend
        if not isinstance(b, dict):
            p.append("backend missing")
        else:
            if not isinstance(b.get("name"), str) or not b.get("name"):
                p.append("backend.name missing")
            if not isinstance(b.get("version"), str):
                p.append("backend.version missing")
            if not isinstance(b.get("config"), dict):
                p.append("backend.config must be an object")
            else:
                try:
                    if b.get("config_hash") != config_hash(b["config"]):
                        p.append("backend.config_hash does not match the config")
                except (TypeError, ValueError) as e:
                    p.append(f"backend.config is not canonical JSON ({e})")
        if self.units not in UNITS:
            p.append(f"units {self.units!r} not in {UNITS}")
        if self.scale_status not in SCALE_STATUS:
            p.append(f"scale_status {self.scale_status!r} not in {SCALE_STATUS}")
        if self.scale_status == "metric" and self.units != "m":
            p.append("scale_status 'metric' needs units 'm'")
        p += _intrinsics_problems(self.intrinsics)

        comp_ids = [c.id for c in self.components if _is_int(c.id) and c.id >= 0]
        if len(set(comp_ids)) != len(comp_ids):
            p.append("duplicate component ids")
        for c in self.components:
            if not _is_int(c.id) or c.id < 0:
                p.append(f"component id {c.id!r} is not a non-negative integer")
            if not _is_int(c.frames) or c.frames < 0 or not _is_int(c.points) or c.points < 0:
                p.append(f"component {c.id}: frames/points must be non-negative integers")
        known = set(comp_ids)
        object_frames = [c.object_frame for c in self.components]
        if any(not isinstance(x, str) or not x for x in object_frames):
            p.append("component object_frame must be a nonempty string")
        elif len(set(object_frames)) != len(object_frames):
            p.append("duplicate component object_frame ids")
        if self.revision is not None and not _valid_revision(self.revision):
            p.append("revision must be 16 lowercase hex characters or null (unpublished)")
        for c in self.components:
            prefix = f"component {c.id}: "
            if c.revision is not None and not _valid_revision(c.revision):
                p.append(prefix + "revision must be 16 lowercase hex characters or null")
            units = self.component_units(c.id)
            if units not in UNITS:
                p.append(prefix + f"units {units!r} not in {UNITS}")
            p += [prefix + s for s in _geometry_problems(c.geometry)]
            if isinstance(c.geometry, dict) and c.geometry.get("units") != units:
                p.append(prefix + "geometry.units must match component units")
            p += [prefix + s for s in _scale_problems(self.component_scale(c.id), units)]
            p += [prefix + s for s in _transition_problems(c, self.frames)]
        p += _join_problems(self.joins, known)

        seen: set = set()
        counts: dict = {}
        for f in self.frames:
            if not _is_int(f.id) or f.id < 0:
                p.append(f"frame id {f.id!r} is not a non-negative integer")
                continue
            if f.id in seen:
                p.append(f"duplicate frame id {f.id}")
            seen.add(f.id)
            if not isinstance(f.valid, bool):
                p.append(f"frame {f.id}: valid must be true/false")
            if f.component is not None and (not _is_int(f.component) or f.component not in known):
                p.append(f"frame {f.id}: unknown component {f.component!r}")
            if f.valid and f.component is None:
                p.append(f"frame {f.id}: valid frame without a component")
            if f.valid and f.T_CO is None:
                p.append(f"frame {f.id}: valid frame without T_CO")
            if f.T_CO is not None:
                why = rigid_problem(f.T_CO)
                if why:
                    p.append(f"frame {f.id}: T_CO is not a rigid transform ({why})")
            if not isinstance(f.diagnostics, dict):
                p.append(f"frame {f.id}: diagnostics must be an object")
            if f.valid is True and _is_int(f.component) and f.component in known:
                counts[f.component] = counts.get(f.component, 0) + 1
        for c in self.components:
            if not _is_int(c.id):
                continue
            if c.frames != counts.get(c.id, 0):
                p.append(f"component {c.id}: frames {c.frames} but {counts.get(c.id, 0)} valid frames")

        p += _geometry_problems(self.geometry)
        return p

    def validate(self, *, expected_frame_ids: Iterable[int] | None = None) -> None:
        """Validate schema and membership. Supply the input frame ids to detect omitted rows;
        unregistered inputs must still have explicit invalid FramePose entries."""
        p = self.problems()
        if expected_frame_ids is not None:
            expected, actual = set(expected_frame_ids), {f.id for f in self.frames}
            if expected - actual:
                p.append(f"missing frames: {sorted(expected - actual)}")
            if actual - expected:
                p.append(f"unexpected frames: {sorted(actual - expected)}")
        if p:
            raise PoseContractError("; ".join(p))

    # --- COLMAP -----------------------------------------------------------------------------
    def to_colmap(self, component: int, out_dir: Path, points: Points | None = None) -> Path:
        return to_colmap(self, component, out_dir, points)

    def reprojection_check(self, points_O, component: int, **kw) -> dict:
        return reprojection_check(self, points_O, component, **kw)


def _is_int(v) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _valid_revision(v) -> bool:
    return isinstance(v, str) and _REVISION.fullmatch(v) is not None


def _atomic_text(path: Path, text: str) -> None:
    """Unique same-directory temporary file, then atomic replace (also safe on Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _relative_file(v) -> bool:
    if not isinstance(v, str) or not v or "\x00" in v or ":" in v:
        return False
    p = PureWindowsPath(v)  # both separators, even when tests run on Linux
    return not (p.drive or p.root or ".." in p.parts) and bool(p.name) and p.name != "."


def _geometry_problems(g) -> list[str]:
    if g is None:
        return []
    p = []
    if not isinstance(g, dict) or not isinstance(g.get("file"), str) or not g["file"]:
        return ["geometry.file missing"]
    if not _relative_file(g["file"]):
        p.append("geometry.file must be a relative path inside the back-end folder")
    if g.get("units") not in UNITS:
        p.append(f"geometry.units {g.get('units')!r} not in {UNITS}")
    return p


def _number(v) -> bool:
    return isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_)) and math.isfinite(v)


def _scale_problems(scale, units) -> list[str]:
    if not isinstance(scale, dict) or not {"status", "provisional_meters_per_unit", "uncertainty"} <= scale.keys():
        return ["scale needs status, provisional_meters_per_unit and uncertainty"]
    p = []
    status, estimate, uncertainty = (scale[k] for k in ("status", "provisional_meters_per_unit", "uncertainty"))
    if status not in SCALE_STATUS:
        p.append(f"scale.status must be one of {SCALE_STATUS}")
    if estimate is not None and (not _number(estimate) or estimate <= 0):
        p.append("scale.provisional_meters_per_unit must be positive finite or null")
    if uncertainty is not None and (not _number(uncertainty) or uncertainty < 0 or estimate is None):
        p.append("scale.uncertainty must be non-negative finite with an estimate, or null")
    if status == "metric" and (units != "m" or estimate != 1.0):
        p.append("scale.status 'metric' needs units 'm' and provisional_meters_per_unit 1")
    return p


def _frame_pair(v, known) -> bool:
    return (isinstance(v, (list, tuple)) and len(v) == 2 and
            all(_is_int(i) and i in known for i in v) and v[0] != v[1])


def _transition_problems(c: Component, frames: list[FramePose]) -> list[str]:
    """Per-component diagnostics.transitions schema (frame ranges are inclusive):
    events: [{type: regrip|setdown|exit|occlusion, frame_range: [first, last]}]
    verified_connections: [{frames: [i,j], inliers: positive int}]
    splits: [{frames: [i,j], reason: nonempty str}].
    Events may span missing/invalid poses; endpoints must exist in the input frame table.
    Connections require two valid poses in this component; splits require valid endpoints
    in distinct components, one of which is this component. Extra diagnostic keys survive.
    """
    if not isinstance(c.diagnostics, dict):
        return ["diagnostics must be an object"]
    if "transitions" not in c.diagnostics:
        return []
    tr = c.diagnostics["transitions"]
    keys = ("events", "verified_connections", "splits")
    if not isinstance(tr, dict) or any(not isinstance(tr.get(k), list) for k in keys):
        return ["diagnostics.transitions needs events, verified_connections and splits lists"]
    p = []
    known = {f.id: f for f in frames if _is_int(f.id)}
    for ev in tr["events"]:
        if not isinstance(ev, dict):
            p.append("transition event must be an object")
            continue
        if ev.get("type") not in TRANSITION_TYPES:
            p.append(f"transition event type must be one of {TRANSITION_TYPES}")
        r = ev.get("frame_range")
        if not (isinstance(r, (list, tuple)) and len(r) == 2 and
                all(_is_int(i) and i in known for i in r) and r[0] <= r[1]):
            p.append("transition event frame_range must be ordered known frame ids")
    for conn in tr["verified_connections"]:
        pair = conn.get("frames") if isinstance(conn, dict) else None
        if not _frame_pair(pair, known) or any(not known[i].valid or known[i].component != c.id for i in pair):
            p.append("verified connection frames must be distinct valid frames in this component")
        n = conn.get("inliers") if isinstance(conn, dict) else None
        if not _is_int(n) or n <= 0:
            p.append("verified connection inliers must be a positive integer")
    for split in tr["splits"]:
        pair = split.get("frames") if isinstance(split, dict) else None
        if (not _frame_pair(pair, known) or any(not known[i].valid for i in pair) or
                known[pair[0]].component == known[pair[1]].component or
                c.id not in [known[i].component for i in pair]):
            p.append("split frames must be valid endpoints in distinct components, including this component")
        if not isinstance(split, dict) or not isinstance(split.get("reason"), str) or not split["reason"]:
            p.append("split reason must be a nonempty string")
    return p


def similarity_problem(T) -> str | None:
    """4x4 positive, uniform-scale similarity, with a proper rotation and homogeneous row."""
    try:
        T = np.asarray(T, dtype=float)
        if T.size == 16:
            T = T.reshape(4, 4)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            return "expected 16 finite numbers"
        s = float(np.linalg.norm(T[:3, 0]))
        if s <= 0:
            return "scale must be positive"
        normalized = T.copy()
        normalized[:3, :3] /= s
        return rigid_problem(normalized)
    except (TypeError, ValueError):
        return "not a numeric similarity"


def _join_problems(joins, known) -> list[str]:
    if not isinstance(joins, list):
        return ["joins must be a list"]
    p = []
    for j in joins:
        if not isinstance(j, dict):
            p.append("join must be an object")
            continue
        if (not _is_int(j.get("from")) or not _is_int(j.get("to")) or
                j["from"] not in known or j["to"] not in known or j["from"] == j["to"]):
            p.append("join from/to must be distinct known components")
        why = similarity_problem(j.get("T"))
        if why:
            p.append(f"join T is not a proper similarity ({why})")
        if not isinstance(j.get("method"), str) or not j["method"]:
            p.append("join method must be a nonempty string")
        if not isinstance(j.get("checks"), dict):
            p.append("join checks must be an object")
        if not isinstance(j.get("accepted"), bool):
            p.append("join accepted must be true/false")
    return p


def change_gauge(result: PoseResult, component: int, points: Points | np.ndarray, *,
                 scale: float = 1.0, R=None, t=None, object_frame: str | None = None,
                 units: str | None = None) -> tuple[PoseResult, Points | np.ndarray]:
    """Copy one component to x_new = scale R x_old + t, transforming points AND poses.

    R_CO_new = R_CO_old R^T; t_CO_new = scale t_CO_old - R_CO_new t. Camera distances
    scale too, so T_CO stays rigid and pixel projections stay identical. All poses in the
    component (including invalid diagnostic poses) and incident joins are updated. Tracks
    stay in pixels. Scale estimates/uncertainties divide by scale. A non-unit scale defaults
    to model units and similarity status; explicit units='m' requires a consistent estimate.
    Clears the run/changed-component revision and its geometry reference: callers must save
    returned geometry and set a new file reference before publishing. Never edits inputs/files.
    """
    result.validate()
    result.component(component)
    R = np.eye(3) if R is None else np.asarray(R, dtype=float)
    t = np.zeros(3) if t is None else np.asarray(t, dtype=float)
    if not _number(scale) or scale <= 0 or R.shape != (3, 3) or t.shape != (3,):
        raise PoseContractError("gauge change needs positive scale, 3x3 R and 3-vector t")
    why = rigid_problem(rigid(R, t))
    if why:
        raise PoseContractError(f"invalid gauge similarity ({why})")
    xyz = np.asarray(points.xyz if isinstance(points, Points) else points, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise PoseContractError("gauge points must be finite Nx3")
    out = copy.deepcopy(result)
    c = out.component(component)
    c.scale = copy.deepcopy(result.component_scale(component))
    c.units = units or (result.component_units(component) if scale == 1.0 else "model")
    for key in ("provisional_meters_per_unit", "uncertainty"):
        if c.scale[key] is not None:
            c.scale[key] /= scale
    if scale != 1.0 and c.scale["status"] == "metric":
        c.scale["status"] = "similarity"
    c.object_frame = object_frame if object_frame is not None else c.object_frame
    c.geometry, c.revision, out.revision = None, None, None
    if component == 0:
        out.geometry = None
    for f in out.frames:
        if f.component == component and f.T_CO is not None:
            new_R = f.R @ R.T
            f.T_CO = rigid(new_R, scale * f.t - new_R @ t)
    S = rigid(scale * R, t)
    for j in out.joins:
        T = np.asarray(j["T"], dtype=float).reshape(4, 4)
        if j["from"] == component:
            T = T @ np.linalg.inv(S)
        if j["to"] == component:
            T = S @ T
        j["T"] = T.reshape(-1).tolist()
    transformed = scale * xyz @ R.T + t
    if isinstance(points, Points):
        transformed = Points(transformed, copy.deepcopy(points.tracks),
                             copy.deepcopy(points.rgb), copy.deepcopy(points.error))
    out.validate()
    return out, transformed


def _intrinsics_problems(k) -> list[str]:
    if not isinstance(k, dict):
        return ["intrinsics missing"]
    p = []
    for key in ("width", "height"):
        if not _is_int(k.get(key)) or k[key] <= 0:
            p.append(f"intrinsics.{key} must be a positive integer")
    if k.get("model") != CAMERA_MODEL:
        p.append(f"intrinsics.model must be {CAMERA_MODEL!r}")
    try:
        K = np.asarray(k.get("K"), dtype=float)
    except (TypeError, ValueError):
        K = np.zeros(0)
    if K.shape != (9,) or not np.isfinite(K).all():
        p.append("intrinsics.K must be 9 finite numbers")
    elif K[0] <= 0 or K[4] <= 0 or K[1] != 0 or K[3] != 0 or K[6] != 0 or K[7] != 0 or K[8] != 1:
        p.append("intrinsics.K must be [fx, 0, cx, 0, fy, cy, 0, 0, 1] with fx, fy > 0")
    return p


# ----------------------------------------------------------------------------- revision storage

# Revision layout helpers take the job's *poses directory*, not the job directory.
# A backend's current.json is authoritative; poses.json is a compatibility copy whose
# geometry paths include the revision prefix. Published revision directories are immutable.


def revision_id(input_fingerprint, config: Mapping, model_revisions: Mapping,
                code_version: str, output_digest: str) -> str:
    """sha256 of canonical JSON [input_fingerprint, config, model_revisions, code_version,
    output_digest], first 16 lowercase hex digits. The JSON array defines unambiguous field
    boundaries for the specification's concatenation. Fingerprint may be a string or a
    path->sha256 mapping. No timestamps/randomness enter the identifier."""
    return hashlib.sha256(canonical_json([input_fingerprint, config, model_revisions,
                                          code_version, output_digest]).encode("ascii")).hexdigest()[:16]


def pose_output_digest(result: PoseResult, artifacts: Mapping[str, str] | None = None) -> str:
    """Hash canonical {poses: result JSON without run/component revisions, artifacts: path->
    sha256}. Excluding only revision fields avoids a circular hash; geometry bytes must be
    represented by artifact hashes. write_revision computes these from the copied files."""
    d = copy.deepcopy(result.to_dict())
    d.pop("revision")
    for c in d["components"]:
        c.pop("revision")
    return config_hash({"poses": d, "artifacts": dict(artifacts or {})})


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _inside(root: Path, relative: str) -> Path:
    if not _relative_file(relative):
        raise PoseContractError(f"invalid relative artifact path {relative!r}")
    path = root.joinpath(*PureWindowsPath(relative).parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise PoseContractError(f"artifact path escapes its directory: {relative!r}")
    return path


def _backend_dir(poses_dir: Path, backend: str) -> Path:
    if not isinstance(backend, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", backend):
        raise PoseContractError(f"invalid backend directory name {backend!r}")
    return _inside(Path(poses_dir), backend)


def revision_path(poses_dir: Path, backend: str, revision: str) -> Path:
    """poses/<backend>/<revision>/poses.json (does not require it to exist)."""
    if not _valid_revision(revision):
        raise PoseContractError("revision must be 16 lowercase hex characters")
    return _inside(_backend_dir(poses_dir, backend), f"{revision}/poses.json")


def _read_json(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(d, dict):
            raise ValueError("expected a JSON object")
        return d
    except (OSError, ValueError) as e:
        raise PoseContractError(f"{path}: cannot read ({e})") from e


@contextmanager
def _revision_lock(poses_dir: Path):
    """Cross-process, non-blocking publication/selection lock; released even on process death.
    Readers use atomic files and need no lock. A busy writer is an explicit retryable error."""
    poses_dir.mkdir(parents=True, exist_ok=True)
    with (poses_dir / ".publish.lock").open("a+b") as f:
        if f.seek(0, os.SEEK_END) == 0:
            f.write(b"\0")
            f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise PoseContractError("pose publication/selection is busy; retry") from e
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def write_revision(result: PoseResult, poses_dir: Path, *, input_fingerprint,
                   model_revisions: Mapping, code_version: str,
                   artifacts: Mapping[str, Path] | None = None, keep: int = 3) -> Path:
    """Publish an immutable pose run, then current.json and the legacy poses.json copy.

    artifacts maps revision-relative file names to existing source files (include COLMAP
    cameras/images/points3D.txt here). Every geometry file must be included; for legacy
    producers only, a missing mapping is loaded from poses/<backend>/<geometry.file>.
    Files are copied before hashing, so later source edits cannot alter a revision.

    Returns the immutable poses.json path; sets result.revision and each component.revision
    on success. Identical inputs/config/models/code/outputs reuse the identical revision;
    corrupted existing revisions fail rather than being overwritten. Keeps the latest
    `keep` runs (default 3), plus an older selected run if pinned. Selection is NEVER changed.
    Provenance is in <revision>/revision.json. Publication and selection serialize on a
    job-local OS lock. The current pointer is authoritative if interrupted while refreshing
    the legacy copy; retrying publication repairs that copy.
    """
    result.validate()
    if not _is_int(keep) or keep < 1:
        raise PoseContractError("keep must be a positive integer")
    if not isinstance(model_revisions, Mapping) or not isinstance(code_version, str) or not code_version:
        raise PoseContractError("model_revisions must be a mapping and code_version a nonempty string")
    poses_dir = Path(poses_dir)
    backend = result.backend["name"]
    folder = _backend_dir(poses_dir, backend)
    with _revision_lock(poses_dir):
        folder.mkdir(parents=True, exist_ok=True)
        sources = {}
        for name, source in (artifacts or {}).items():
            _inside(folder, name)
            normalized = PureWindowsPath(name).as_posix()
            if normalized.lower() in ("poses.json", "revision.json", "current.json"):
                raise PoseContractError(f"reserved artifact path {name!r}")
            if normalized.casefold() in {n.casefold() for n in sources}:
                raise PoseContractError(f"duplicate artifact path {name!r}")
            sources[normalized] = Path(source)
        geometries = [result.geometry] + [c.geometry for c in result.components]
        for g in geometries:
            if g is not None:
                name = PureWindowsPath(g["file"]).as_posix()
                sources.setdefault(name, _inside(folder, name))
        for name, source in sources.items():
            if not source.is_file():
                raise PoseContractError(f"missing geometry/artifact {name!r}: {source}")
        with tempfile.TemporaryDirectory(prefix=".publish-", dir=folder) as temp:
            staging = Path(temp) / "run"
            staging.mkdir()
            hashes = {}
            for name, source in sources.items():
                dest = _inside(staging, name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
                hashes[name] = _sha256_file(dest)
            published = copy.deepcopy(result)
            digest = pose_output_digest(published, hashes)
            rev = revision_id(input_fingerprint, published.backend["config"], model_revisions, code_version, digest)
            published.revision = rev
            for c in published.components:
                c.revision = rev
            published.write(staging / "poses.json")
            manifest = {"input_fingerprint": input_fingerprint, "config": published.backend["config"],
                        "model_revisions": dict(model_revisions), "code_version": code_version,
                        "output_digest": digest,
                        "outputs": {**hashes, "poses.json": _sha256_file(staging / "poses.json")}}
            _atomic_text(staging / "revision.json", canonical_json(manifest) + "\n")
            dest = revision_path(poses_dir, backend, rev)
            if dest.parent.exists():
                read_revision(poses_dir, backend, rev)  # detects corrupted/colliding runs
                if _read_json(dest.parent / "revision.json") != json.loads(canonical_json(manifest)):
                    raise PoseContractError(f"revision collision at {rev}")
            else:
                os.rename(staging, dest.parent)  # entire directory becomes visible at once
        _atomic_text(folder / "current.json", canonical_json({"revision": rev}) + "\n")
        compatibility = copy.deepcopy(published)
        prefixed = set()
        for g in [compatibility.geometry] + [c.geometry for c in compatibility.components]:
            if g is not None and id(g) not in prefixed:
                g["file"] = f"{rev}/{PureWindowsPath(g['file']).as_posix()}"
                prefixed.add(id(g))
        compatibility.write(folder / "poses.json")
        _prune_revisions(poses_dir, backend, keep, rev)
        result.revision = rev
        for c in result.components:
            c.revision = rev
        return dest


def read_revision(poses_dir: Path, backend: str, revision: str | None = None) -> PoseResult:
    """Read/verify an exact revision, or current.json if revision is None. Only when no
    current pointer exists does the latter read the legacy poses/<backend>/poses.json.
    Explicit missing revisions never fall back. Checks the pose file, every artifact hash,
    config, output digest and full revision-id recipe before returning."""
    folder = _backend_dir(poses_dir, backend)
    if revision is None:
        current = folder / "current.json"
        if not current.exists():
            result = PoseResult.read(folder / "poses.json")
            if result.backend["name"] != backend:
                raise PoseContractError("legacy pose backend does not match its directory")
            return result
        revision = _read_json(current).get("revision")
    path = revision_path(poses_dir, backend, revision)
    manifest = _read_json(path.parent / "revision.json")
    try:
        outputs = manifest["outputs"]
        if not isinstance(outputs, dict) or "poses.json" not in outputs:
            raise PoseContractError("revision outputs must include poses.json")
        for name, expected in outputs.items():
            file = _inside(path.parent, name)
            if not file.is_file() or _sha256_file(file) != expected:
                raise PoseContractError(f"revision output hash mismatch: {name}")
        result = PoseResult.read(path)
        if result.backend["name"] != backend or result.revision != revision:
            raise PoseContractError("pose backend/revision does not match directory")
        if any(c.revision != revision for c in result.components):
            raise PoseContractError("component revision does not match published run")
        for g in [result.geometry] + [c.geometry for c in result.components]:
            if g is not None and PureWindowsPath(g["file"]).as_posix() not in outputs:
                raise PoseContractError("geometry is missing from revision output hashes")
        artifacts = {k: v for k, v in outputs.items() if k != "poses.json"}
        digest = pose_output_digest(result, artifacts)
        if digest != manifest["output_digest"] or manifest["config"] != result.backend["config"]:
            raise PoseContractError("pose output digest/config mismatch")
        actual = revision_id(manifest["input_fingerprint"], manifest["config"], manifest["model_revisions"],
                             manifest["code_version"], digest)
        if actual != revision:
            raise PoseContractError("revision hash does not match provenance")
        return result
    except (KeyError, TypeError, OSError) as e:
        raise PoseContractError(f"malformed revision manifest: {e}") from e


def _selection(d: dict) -> dict:
    _backend_dir(Path("."), d.get("backend"))
    rev = d.get("revision")
    if rev is not None and not _valid_revision(rev):
        raise PoseContractError("selected revision must be 16 lowercase hex characters or null for legacy")
    if not _is_int(d.get("component")) or d["component"] < 0:
        raise PoseContractError("selected component must be a non-negative integer")
    if not _is_int(d.get("pass")) or d["pass"] not in (1, 2):
        raise PoseContractError("selected pass must be 1 or 2")
    if not isinstance(d.get("manual", False), bool):
        raise PoseContractError("selected manual must be true/false")
    return {"backend": d["backend"], "revision": rev, "component": d["component"],
            "pass": d["pass"], "manual": d.get("manual", False)}


def read_selected(poses_dir: Path) -> dict:
    """Read normalized {backend, revision, component, pass, manual}. Legacy pointers default
    revision=None/manual=False. Use resolve_selected to also verify the referenced result."""
    return _selection(_read_json(Path(poses_dir) / "selected.json"))


def read_selection_required(poses_dir: Path) -> dict | None:
    """Resolve the pinned candidate awaiting an explicit component choice.

    Components come from the verified immutable revision, never a cached list or
    the backend's mutable current pointer. Invalid pending state fails closed.
    """
    path = Path(poses_dir) / "selection_required.json"
    if not path.exists():
        return None
    data = _read_json(path)
    pointer = _selection({**data, "component": 0})
    if not pointer["revision"] or not isinstance(data.get("reason"), str):
        raise PoseContractError("pending component selection requires a revision and reason")
    result = read_revision(poses_dir, pointer["backend"], pointer["revision"])
    return {key: pointer[key] for key in ("backend", "revision", "pass")} | {
        "reason": data["reason"], "components": result.to_dict()["components"]}


def _resolve_selection(poses_dir: Path, selected: dict) -> PoseResult:
    result = read_revision(poses_dir, selected["backend"], selected["revision"])
    if not result.component_frames(selected["component"]):
        raise PoseContractError("selected component has no valid poses")
    return result


def resolve_selected(poses_dir: Path) -> PoseResult:
    """Resolve selected.json -> the full PoseResult, including all components. The caller
    obtains the selected component/pass/manual via read_selected, never from largest_component.
    Legacy revision-less pointers resolve the current/legacy run; new pointers always pin it."""
    return _resolve_selection(poses_dir, read_selected(poses_dir))


def write_selected(poses_dir: Path, backend: str, revision: str, component: int, *,
                   pass_number: int = 1, manual: bool = False) -> Path:
    """Validate an existing revision and nonempty component, then atomically write selection.
    New pointers require an explicit revision. Does not change any poses or current pointer."""
    if not _valid_revision(revision):
        raise PoseContractError("new selected pointers require an explicit revision")
    d = _selection({"backend": backend, "revision": revision, "component": component,
                    "pass": pass_number, "manual": manual})
    poses_dir = Path(poses_dir)
    with _revision_lock(poses_dir):
        _resolve_selection(poses_dir, d)
        path = poses_dir / "selected.json"
        _atomic_text(path, canonical_json(d) + "\n")
    return path


def _prune_revisions(poses_dir: Path, backend: str, keep: int, current: str) -> None:
    folder = _backend_dir(poses_dir, backend)
    pinned = {current}
    if (poses_dir / "selected.json").exists():
        selected = read_selected(poses_dir)
        if selected["backend"] == backend:
            pinned.add(selected["revision"])
    runs = [p for p in folder.iterdir() if _valid_revision(p.name) and p.is_dir()
            and (p / "revision.json").is_file()]
    runs.sort(key=lambda p: ((p / "revision.json").stat().st_mtime_ns, p.name), reverse=True)
    for p in runs[keep:]:
        if p.name not in pinned:
            # Verify the resolved recursive-delete target is a direct child of this backend.
            if p.is_symlink() or p.resolve().parent != folder.resolve():
                raise PoseContractError(f"refusing to prune external revision directory: {p}")
            shutil.rmtree(p)


# ----------------------------------------------------------------------------- COLMAP export

def to_colmap(result: PoseResult, component: int, out_dir: Path, points: Points | None = None) -> Path:
    """Writes one component as a COLMAP TXT model: cameras.txt (one PINHOLE camera, principal
    point + 0.5), images.txt (image id = frame id + 1, name f_{id:06d}.jpg, relative to the
    job's images/), points3D.txt (the given points with their tracks, else empty).
    Observations outside the component's valid frames are dropped, and so are points left
    without any."""
    frames = result.component_frames(component)
    if not frames:
        raise PoseContractError(f"component {component} has no valid frames")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    K = result.K
    w, h = result.intrinsics["width"], result.intrinsics["height"]
    by_id = {f.id: f for f in frames}
    image_id = {f.id: f.id + 1 for f in frames}       # COLMAP image ids start at 1
    obs: dict[int, list[tuple[float, float, int]]] = {f.id: [] for f in frames}

    point_lines = []
    if points is not None:
        xyz = np.asarray(points.xyz, dtype=float).reshape(-1, 3)
        if len(points.tracks) != len(xyz):
            raise PoseContractError("points: one track per point needed")
        rgb = (np.full((len(xyz), 3), 128, dtype=int) if points.rgb is None
               else np.asarray(points.rgb).reshape(-1, 3).astype(int))
        err = None if points.error is None else np.asarray(points.error, dtype=float).reshape(-1)
        if err is None:
            err = _track_errors(xyz, points.tracks, by_id, K)
        for j, track in enumerate(points.tracks):
            entries = []
            for fid, x, y in track:
                if fid in obs:
                    entries.append(f"{image_id[fid]} {len(obs[fid])}")
                    obs[fid].append((float(x) + COLMAP_OFFSET, float(y) + COLMAP_OFFSET, j + 1))
            if entries:
                X = xyz[j]
                e = err[j] if math.isfinite(err[j]) else 0.0
                point_lines.append(f"{j + 1} {_f(X[0])} {_f(X[1])} {_f(X[2])} {rgb[j, 0]} {rgb[j, 1]} {rgb[j, 2]} "
                                   f"{_f(e)} {' '.join(entries)}\n")

    with open(out / "cameras.txt", "w", encoding="utf-8") as f:
        f.write("# Camera list with one line of data per camera:\n"
                "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n# Number of cameras: 1\n")
        f.write(f"1 PINHOLE {int(w)} {int(h)} {_f(K[0, 0])} {_f(K[1, 1])} "
                f"{_f(K[0, 2] + COLMAP_OFFSET)} {_f(K[1, 2] + COLMAP_OFFSET)}\n")
    n_obs = sum(len(v) for v in obs.values())
    with open(out / "images.txt", "w", encoding="utf-8") as f:
        f.write("# Image list with two lines of data per image:\n"
                "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
                f"# Number of images: {len(frames)}, mean observations per image: {n_obs / len(frames)}\n")
        for fr in frames:
            q, t = rotmat_to_qvec(fr.R), fr.t
            f.write(f"{image_id[fr.id]} {' '.join(_f(v) for v in q)} {' '.join(_f(v) for v in t)} 1 "
                    f"{frame_name(fr.id)}\n")
            f.write(" ".join(f"{_f(x)} {_f(y)} {pid}" for x, y, pid in obs[fr.id]) + "\n")
    with open(out / "points3D.txt", "w", encoding="utf-8") as f:
        f.write("# 3D point list with one line of data per point:\n"
                "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
                f"# Number of points: {len(point_lines)}\n")
        f.writelines(point_lines)
    return out


def _track_errors(xyz: np.ndarray, tracks, frames: dict[int, FramePose], K: np.ndarray) -> np.ndarray:
    """Mean reprojection error per point (px) through the native poses; NaN without observations."""
    rows = [(j, fid, x, y) for j, track in enumerate(tracks) for fid, x, y in track if fid in frames]
    err = np.full(len(xyz), np.nan)
    if not rows:
        return err
    arr = np.array([(j, fid, x, y) for j, fid, x, y in rows], dtype=float)
    pj, fids = arr[:, 0].astype(int), arr[:, 1].astype(int)
    d = np.zeros(len(arr))
    for fid in np.unique(fids):
        sel = fids == fid
        uv, _ = _project_native(frames[int(fid)].T_CO, K, xyz[pj[sel]])
        d[sel] = np.linalg.norm(uv - arr[sel, 2:4], axis=1)
    total = np.bincount(pj, weights=d, minlength=len(xyz))
    n = np.bincount(pj, minlength=len(xyz))
    np.divide(total, n, out=err, where=n > 0)
    return err


# ----------------------------------------------------------------------------- COLMAP import

FrameLookup = Callable[[str], "int | None"] | Mapping[str, int] | None


def _lookup(frame_id_of_name: FrameLookup) -> Callable[[str], int | None]:
    if frame_id_of_name is None:
        return parse_frame_name
    if isinstance(frame_id_of_name, Mapping):
        return frame_id_of_name.get
    return frame_id_of_name


def _pinhole(cam: Camera) -> tuple[int, int, float, float, float, float]:
    """COLMAP camera -> (w, h, fx, fy, cx, cy) in our pixel convention."""
    p = cam.params
    if cam.model == "PINHOLE":
        fx, fy, cx, cy = p[:4]
    elif cam.model == "SIMPLE_PINHOLE":
        fx = fy = p[0]
        cx, cy = p[1:3]
    else:
        raise PoseContractError(f"COLMAP camera model {cam.model} has distortion; the contract needs rectified "
                                "PINHOLE frames")
    return cam.width, cam.height, float(fx), float(fy), float(cx) - COLMAP_OFFSET, float(cy) - COLMAP_OFFSET


def _same_camera(a, b) -> bool:
    return a[:2] == b[:2] and all(abs(x - y) <= INTRINSICS_TOL for x, y in zip(a[2:], b[2:]))


def _image_diagnostics(model: Model, im: Image) -> dict:
    ids = im.point3D_ids
    keep = [k for k, pid in enumerate(ids) if pid >= 0 and int(pid) in model.points]
    diag = {"inliers": len(keep), "reproj_px": None, "colmap_image_id": im.id}
    if keep:
        P = np.array([model.points[int(ids[k])].xyz for k in keep])
        px, _ = model.project(im, P)
        diag["reproj_px"] = float(np.linalg.norm(px - im.xys[keep], axis=1).mean())
    return diag


def from_colmap(model_dirs, frame_id_of_name: FrameLookup, backend_info: Mapping, *,
                frame_ids: Iterable[int] | None = None, intrinsics: dict | None = None,
                units: str = "model", scale_status: str = "similarity") -> PoseResult:
    """COLMAP TXT models -> PoseResult; model_dirs[i] becomes component i.

    frame_id_of_name maps an image name to its frame id (callable or dict; None parses
    f_{id:06d}.jpg). backend_info: {"name", "version", "config"}. frame_ids: every frame the
    back-end was given (the unregistered ones are listed as invalid). intrinsics: the camera the
    back-end was given; every COLMAP camera must equal it (all models must share one camera).
    A frame COLMAP registered in several models (Mapper.max_model_overlap) is assigned to the
    largest of them; its diagnostics list the others under "also_in"."""
    if isinstance(model_dirs, (str, Path)):
        model_dirs = [model_dirs]
    model_dirs = [Path(d) for d in model_dirs]
    lookup = _lookup(frame_id_of_name)
    models = [read_model(d) for d in model_dirs]

    cam = None
    if intrinsics is not None:
        if _intrinsics_problems(intrinsics):
            raise PoseContractError("; ".join(_intrinsics_problems(intrinsics)))
        k = intrinsics["K"]
        cam = (int(intrinsics["width"]), int(intrinsics["height"]), float(k[0]), float(k[4]), float(k[2]), float(k[5]))
    registered: dict[int, list[tuple[int, Image]]] = {}
    for c, model in enumerate(models):
        for im in model.images.values():
            fid = lookup(im.name)
            if fid is None:
                raise PoseContractError(f"{model_dirs[c]}: image {im.name!r} is not a known frame")
            this = _pinhole(model.cameras[im.camera_id])
            if cam is None:
                cam = this
            elif not _same_camera(cam, this):
                raise PoseContractError(f"{model_dirs[c]}: camera of {im.name} {this} differs from {cam}; the "
                                        "contract has one camera (keep the intrinsics fixed in the mapper)")
            registered.setdefault(int(fid), []).append((c, im))
    if cam is None:
        raise PoseContractError("no registered images and no intrinsics given")
    w, h, fx, fy, cx, cy = cam
    intr = {"width": int(w), "height": int(h), "K": [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0], "model": CAMERA_MODEL}

    ids = set(registered)
    if frame_ids is not None:
        given = {int(i) for i in frame_ids}
        extra = sorted(ids - given)
        if extra:
            raise PoseContractError(f"COLMAP registered frames the back-end was not given: {extra[:10]}")
        ids |= given
    sizes = [len(m.images) for m in models]
    frames = []
    for fid in sorted(ids):
        regs = registered.get(fid)
        if not regs:
            frames.append(FramePose(fid))
            continue
        c, im = max(regs, key=lambda r: (sizes[r[0]], -r[0]))
        diag = _image_diagnostics(models[c], im)
        if len(regs) > 1:
            diag["also_in"] = sorted(r[0] for r in regs if r[0] != c)
        frames.append(FramePose(fid, c, True, rigid(im.R, im.tvec), diag))

    info = dict(backend_info)
    block = backend_block(info["name"], info.get("version", ""), info.get("config", {}))
    if info.get("config_hash") not in (None, block["config_hash"]):
        raise PoseContractError("backend_info.config_hash does not match its config")
    result = PoseResult(block, units, scale_status, intr,
                        [Component(c, 0, len(m.points)) for c, m in enumerate(models)], frames)
    result.recount()
    result.validate()
    return result


def colmap_points(model_dir: Path | Model, frame_id_of_name: FrameLookup = None) -> Points:
    """A COLMAP model's 3D points with tracks in our pixel convention (for to_colmap / geometry)."""
    model = model_dir if isinstance(model_dir, Model) else read_model(Path(model_dir))
    lookup = _lookup(frame_id_of_name)
    fid_of = {iid: lookup(im.name) for iid, im in model.images.items()}
    pts = sorted(model.points.values(), key=lambda p: p.id)
    tracks = []
    for p in pts:
        track = []
        for iid, idx in zip(p.image_ids, p.point2D_idxs):
            im = model.images.get(int(iid))
            if im is None or fid_of[int(iid)] is None:
                continue
            x, y = im.xys[int(idx)]
            track.append((int(fid_of[int(iid)]), float(x) - COLMAP_OFFSET, float(y) - COLMAP_OFFSET))
        tracks.append(track)
    return Points(np.array([p.xyz for p in pts], dtype=float).reshape(-1, 3), tracks,
                  np.array([p.rgb for p in pts], dtype=np.uint8).reshape(-1, 3),
                  np.array([p.error for p in pts], dtype=float))


# ----------------------------------------------------------------------------- reprojection check

def _project_native(T_CO: np.ndarray, K: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Object points (N,3) -> pixels (N,2) (our convention) and camera z, via T_CO and K."""
    Xc = P @ T_CO[:3, :3].T + T_CO[:3, 3]
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = Xc[:, 0] / z, Xc[:, 1] / z
    return np.stack([K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2]], axis=1), z


def reprojection_check(result: PoseResult, points_O, component: int, *, colmap_dir: Path | None = None,
                       tol_px: float = 1e-6) -> dict:
    """Object points must reproject identically (<= tol_px) through the native T_CO + K and
    through the exported COLMAP model, which is read back from text and projected with COLMAP's
    conventions (quaternion, PINHOLE params, corner pixel origin) by colmap_model. colmap_dir:
    check an existing export instead of writing a fresh one. Raises PoseContractError on any
    mismatch; returns {"frames", "points", "compared", "max_px", "tol_px"}."""
    P = np.asarray(points_O, dtype=float).reshape(-1, 3)
    K = result.K
    native = {f.id: _project_native(f.T_CO, K, P) for f in result.component_frames(component)}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(colmap_dir) if colmap_dir is not None else to_colmap(result, component, Path(tmp) / "model")
        model = read_model(folder)
    exported = {}
    for im in model.images.values():
        px, z = model.project(im, P)
        exported[parse_frame_name(im.name)] = (px - COLMAP_OFFSET, z)
    if set(native) != set(exported):
        missing = sorted(set(native) ^ set(exported), key=str)
        raise PoseContractError(f"COLMAP export frames differ from component {component}: {missing[:10]}")
    worst, compared = 0.0, 0
    for fid, (uv, z) in native.items():
        uv2, z2 = exported[fid]
        front = z > 1e-9
        if (z2[front] <= 0).any() or (z2[~front] > 1e-9).any():
            raise PoseContractError(f"frame {fid}: points change side of the camera in the COLMAP export")
        if front.any():
            worst = max(worst, float(np.abs(uv[front] - uv2[front]).max()))
            compared += int(front.sum())
    if compared == 0:
        raise PoseContractError("no point is in front of any camera; nothing to compare")
    report = {"frames": len(native), "points": len(P), "compared": compared, "max_px": worst, "tol_px": tol_px}
    if not worst <= tol_px:
        raise PoseContractError(f"native and COLMAP projections differ by {worst:.3g} px (> {tol_px} px)")
    return report
