"""Pose back-end output contract (plan §3 "Back-end contracts", IMPL §6).

Every back-end writes ``poses/<backend>/poses.json``:

  {"format": "scanforge-poses", "version": 1,
   "backend": {"name", "version", "config", "config_hash"},       config_hash = config_hash(config)
   "units": "model" | "m", "scale_status": "metric" | "similarity" | "unknown",
   "intrinsics": {"width", "height", "K": [9], "model": "PINHOLE"},  the camera actually used
   "components": [{"id", "frames", "points"}],
   "frames": [{"id", "component": int | null, "valid": bool, "T_CO": [16] | null, "diagnostics": {}}],
   "geometry": {"file": "points.ply", "units": "model"} | null}

Conventions (IMPL header): T_CO maps object points into the OpenCV camera, x_C = R x_O + t,
stored row-major. Pixel (0, 0) is the centre of the top-left pixel. COLMAP puts the pixel
*corner* there, so the exporter adds 0.5 to the principal point and to observations and the
importer subtracts it. Each component has its own object frame (poses of different components
are not comparable). A valid frame has a pose and a component; ``Component.frames`` counts the
valid frames of that component. Invalid frames may keep a (rigid) pose and a component for
diagnostics.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

import numpy as np

from ...pipeline.colmap_model import Camera, Image, Model, read_model

FORMAT = "scanforge-poses"
VERSION = 1
UNITS = ("model", "m")
SCALE_STATUS = ("metric", "similarity", "unknown")
CAMERA_MODEL = "PINHOLE"
RIGID_TOL = 1e-6           # max |R^T R - I| and |det R - 1| for a pose to count as rigid
INTRINSICS_TOL = 1e-6      # px; COLMAP cameras of one result must agree to this
COLMAP_OFFSET = 0.5        # ours: (0, 0) = centre of the top-left pixel; COLMAP: its corner
_NAME = re.compile(r"(?:^|[/\\])f_(\d+)\.[A-Za-z0-9]+$")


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
    T = np.asarray(T, dtype=float)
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


@dataclass(eq=False)
class Points:
    """3D points in one component's object frame with their observations, for COLMAP export."""
    xyz: np.ndarray                                # (N, 3), result units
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
            "components": [{"id": c.id, "frames": c.frames, "points": c.points}
                           for c in sorted(self.components, key=lambda c: c.id)],
            "frames": [{"id": f.id, "component": f.component, "valid": bool(f.valid),
                        "T_CO": None if f.T_CO is None else [float(v) for v in np.asarray(f.T_CO).reshape(-1)],
                        "diagnostics": _finite(f.diagnostics)}
                       for f in sorted(self.frames, key=lambda f: f.id)],
            "geometry": self.geometry,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PoseResult":
        if not isinstance(d, dict):
            raise PoseContractError(f"not a {FORMAT} file")
        if d.get("format") != FORMAT:
            raise PoseContractError(f"not a {FORMAT} file (format {d.get('format')!r})")
        if d.get("version") != VERSION:
            raise PoseContractError(f"unsupported {FORMAT} version {d.get('version')!r}")
        try:
            frames = []
            for fr in d["frames"]:
                T = fr.get("T_CO")
                if T is not None:
                    T = np.asarray(T, dtype=float)
                    T = T.reshape(4, 4) if T.size == 16 else T
                frames.append(FramePose(fr["id"], fr.get("component"), fr["valid"], T, fr.get("diagnostics") or {}))
            components = [Component(c["id"], c["frames"], c.get("points", 0)) for c in d["components"]]
            return cls(d.get("backend"), d.get("units"), d.get("scale_status"), d.get("intrinsics"),
                       components, frames, d.get("geometry"))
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
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text + "\n", encoding="utf-8")
        os.replace(tmp, path)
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

        comp_ids = [c.id for c in self.components]
        if len(set(comp_ids)) != len(comp_ids):
            p.append("duplicate component ids")
        for c in self.components:
            if not _is_int(c.id) or c.id < 0:
                p.append(f"component id {c.id!r} is not a non-negative integer")
            if not _is_int(c.frames) or c.frames < 0 or not _is_int(c.points) or c.points < 0:
                p.append(f"component {c.id}: frames/points must be non-negative integers")
        known = set(comp_ids)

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
            if f.valid is True and f.component in known:
                counts[f.component] = counts.get(f.component, 0) + 1
        for c in self.components:
            if c.frames != counts.get(c.id, 0):
                p.append(f"component {c.id}: frames {c.frames} but {counts.get(c.id, 0)} valid frames")

        g = self.geometry
        if g is not None:
            if not isinstance(g, dict) or not isinstance(g.get("file"), str) or not g["file"]:
                p.append("geometry.file missing")
            else:
                gp = PureWindowsPath(g["file"])     # treats both / and \ as separators
                if gp.drive or gp.root or ".." in gp.parts:
                    p.append("geometry.file must be a relative path inside the back-end folder")
                if g.get("units") not in UNITS:
                    p.append(f"geometry.units {g.get('units')!r} not in {UNITS}")
        return p

    def validate(self) -> None:
        p = self.problems()
        if p:
            raise PoseContractError("; ".join(p))

    # --- COLMAP -----------------------------------------------------------------------------
    def to_colmap(self, component: int, out_dir: Path, points: Points | None = None) -> Path:
        return to_colmap(self, component, out_dir, points)

    def reprojection_check(self, points_O, component: int, **kw) -> dict:
        return reprojection_check(self, points_O, component, **kw)


def _is_int(v) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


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
