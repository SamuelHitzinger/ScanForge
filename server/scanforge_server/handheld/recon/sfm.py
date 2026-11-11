"""Segment-only structure from motion: camera poses relative to the chosen rigid segment.

Only pixels of the chosen category give features, so the recovered "world" is the
segment's own frame: the result is object -> camera for a hand-held object and
scene -> camera for the static background alike. Intrinsics are the dataset's and stay
fixed. The scale of the result is arbitrary until ``scale.py`` ties it to the depth
sensor.

COLMAP does the geometry (learned ALIKED features + LightGlue matching, incremental
mapping, bundle adjustment). COLMAP puts pixel (0, 0) at the corner of the first pixel;
the dataset uses integer pixel centres, so 0.5 is added on the way in and removed on
the way out.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ...config import settings
from ...pipeline.colmap_model import read_model
from ...tools import ToolError, run
from .dataset import Observations, segment_value
from .errors import NotReconstructable


@dataclass(frozen=True)
class SfmConfig:
    feature: str = "ALIKED_N16ROT"
    matcher: str = "ALIKED_LIGHTGLUE"
    max_features: int = 8192          # detected over the whole image; the mask keeps the segment's share
    min_score: float = 0.1
    erode: float = 0.004              # mask erosion as a fraction of the image width (silhouette features are not surface points)
    min_mask_fraction: float = 0.004  # frames whose segment covers less of the image are left out
    max_frames: int = 320
    min_num_matches: int = 15
    init_min_tri_angle: float = 8.0
    min_model_fraction: float = 0.3   # a reconstruction must register at least this share of the frames
    seed: int = 1


@dataclass
class SfmResult:
    size: tuple[int, int]
    K: np.ndarray
    poses: dict[int, np.ndarray]                    # frame id -> T_CO (segment -> camera), SfM units
    points: np.ndarray                              # [N, 3] segment frame, SfM units
    point_error_px: np.ndarray                      # [N] mean reprojection error
    observations: dict[int, tuple[np.ndarray, np.ndarray]]   # frame id -> (xy [M, 2] pixel centres, point index [M])
    stats: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        ids = sorted(self.poses)
        np.savez_compressed(
            path, size=np.asarray(self.size), K=self.K, frame_ids=np.asarray(ids),
            poses=np.stack([self.poses[i] for i in ids]) if ids else np.zeros((0, 4, 4)),
            points=self.points, point_error_px=self.point_error_px,
            obs_frame=np.concatenate([np.full(len(self.observations[i][1]), i) for i in ids]) if ids else np.zeros(0, int),
            obs_xy=np.concatenate([self.observations[i][0] for i in ids]) if ids else np.zeros((0, 2)),
            obs_point=np.concatenate([self.observations[i][1] for i in ids]) if ids else np.zeros(0, int),
            stats=json.dumps(self.stats))

    @classmethod
    def load(cls, path: Path) -> "SfmResult":
        with np.load(path, allow_pickle=False) as d:
            ids = [int(i) for i in d["frame_ids"]]
            frame = d["obs_frame"]
            obs = {i: (d["obs_xy"][frame == i], d["obs_point"][frame == i]) for i in ids}
            return cls(tuple(int(v) for v in d["size"]), d["K"], {i: T for i, T in zip(ids, d["poses"])},
                       d["points"], d["point_error_px"], obs, json.loads(str(d["stats"])))


def colmap_executable() -> Path:
    override = os.environ.get("SCANFORGE_COLMAP")
    path = Path(override) if override else settings.home / "tools/colmap/bin/colmap.exe"
    if not path.is_file():
        found = shutil.which("colmap")
        if not found:
            raise ToolError("COLMAP is not installed (expected tools/colmap/bin/colmap.exe or SCANFORGE_COLMAP)")
        path = Path(found)
    return path


def tool_identity() -> tuple:
    """Enough to notice a replaced COLMAP: path, size and modification time of the executable."""
    path = colmap_executable()
    stat = path.stat()
    return (str(path), stat.st_size, stat.st_mtime_ns)


def tool_env() -> dict:
    """COLMAP's ONNX GPU provider needs the CUDA runtime DLLs; PyTorch ships them."""
    env = dict(os.environ)
    try:
        import torch

        lib = Path(torch.__file__).parent / "lib"
        if lib.is_dir():
            env["PATH"] = f"{lib}{os.pathsep}{env.get('PATH', '')}"
    except ImportError:  # pragma: no cover - torch is a server requirement
        pass
    return env


def segment_labels(segment) -> tuple[int, ...]:
    """The label values of a pose problem. Usually one; several when they move as one rigid body
    (a stationary object and the scene it stands in: ``("background", "focus")``)."""
    if isinstance(segment, (tuple, list, set, frozenset)):
        return tuple(sorted({segment_value(s) for s in segment}))
    return (segment_value(segment),)


def segment_mask(labels: np.ndarray, segment, erode: float) -> np.ndarray:
    """Where features may be detected: the label, or each of several labels, eroded. Every label is
    eroded on its own, so the outline between two of them stays excluded: where the object ends
    against the table the image shows an occluding contour, which is no more a surface point when
    both sides belong to the solve than when one does."""
    values = (int(segment),) if np.isscalar(segment) else tuple(segment)
    radius = int(round(erode * labels.shape[1]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2) if radius > 0 else None
    mask = np.zeros(labels.shape, np.uint8)
    for value in values:
        part = (labels == value).astype(np.uint8)
        mask |= cv2.erode(part, kernel) if kernel is not None else part
    return mask


def select_frames(obs: Observations, segment, config: SfmConfig) -> list[int]:
    """Frames with the largest RGB available, evenly thinned to the budget. With several labels
    a frame must be usable for each of them."""
    labels = segment_labels(segment)
    allowed = [{f.id for f in obs.usable(value)} for value in labels[1:]]
    usable = [f for f in obs.usable(labels[0]) if all(f.id in ids for ids in allowed)]
    working = [f for f in usable if f.rgb_working is not None]
    pool = working if len(working) >= 20 else usable
    ids = [f.id for f in pool]
    if len(ids) > config.max_frames:
        pick = np.unique(np.linspace(0, len(ids) - 1, config.max_frames).round().astype(int))
        ids = [ids[i] for i in pick]
    return ids


def prepare(obs: Observations, frame_ids, segment, work: Path, config: SfmConfig):
    """Write images/ and masks/ for COLMAP. Returns (kept frame ids, image size)."""
    images, masks = work / "images", work / "masks"
    for folder in (images, masks):                       # COLMAP reads whatever lies here: no leftovers
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
    kept, size = [], None
    for fid in frame_ids:
        frame = obs.by_id[fid]
        source = frame.rgb_working or frame.rgb_tracking
        image = cv2.imread(str(source), cv2.IMREAD_COLOR) if source is not None else None
        if image is None or source is None:
            raise ToolError(f"Unreadable RGB for frame {fid}")
        if size is None:
            size = image.shape[1::-1]
        if image.shape[1::-1] != size:
            continue                                   # one camera per reconstruction
        mask = segment_mask(obs.labels(fid, size), segment, config.erode)
        if mask.mean() < config.min_mask_fraction:
            continue
        name = f"f_{fid:06d}{Path(source).suffix}"
        target = images / name
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        cv2.imwrite(str(masks / f"{name}.png"), mask * 255)
        kept.append(fid)
    if size is None or len(kept) < 3:
        raise NotReconstructable("Too few frames show the chosen segment for a reconstruction")
    return kept, size


def _read(text_dir: Path, K: np.ndarray, size) -> SfmResult:
    model = read_model(text_dir)
    index = {pid: i for i, pid in enumerate(sorted(model.points))}
    points = np.array([model.points[p].xyz for p in sorted(model.points)], float).reshape(-1, 3)
    errors = np.array([model.points[p].error for p in sorted(model.points)], float)
    poses, observations = {}, {}
    for image in model.images.values():
        fid = int(Path(image.name).stem.split("_")[1])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = image.R, image.tvec
        poses[fid] = T
        seen = image.point3D_ids >= 0
        observations[fid] = (image.xys[seen] - 0.5, np.array([index[p] for p in image.point3D_ids[seen]], int))
    return SfmResult(tuple(size), np.asarray(K, float), poses, points, errors, observations)


def _commands(work: Path, K, config: SfmConfig) -> list[tuple[float, str, list[str]]]:
    """(progress, text, COLMAP arguments) of the pose solve, in order."""
    database, seed = str(work / "database.db"), str(config.seed)
    params = f"{K[0, 0]},{K[1, 1]},{K[0, 2] + 0.5},{K[1, 2] + 0.5}"
    return [
        (0.05, "Finding surface features",
         ["feature_extractor", "--database_path", database, "--image_path", str(work / "images"),
          "--ImageReader.mask_path", str(work / "masks"), "--ImageReader.camera_model", "PINHOLE",
          "--ImageReader.single_camera", "1", "--ImageReader.camera_params", params,
          "--FeatureExtraction.type", config.feature, "--AlikedExtraction.max_num_features", str(config.max_features),
          "--AlikedExtraction.min_score", str(config.min_score), "--default_random_seed", seed]),
        (0.2, "Matching views",
         ["exhaustive_matcher", "--database_path", database, "--FeatureMatching.type", config.matcher,
          "--default_random_seed", seed]),
        (0.7, "Solving camera poses",
         ["mapper", "--database_path", database, "--image_path", str(work / "images"),
          "--output_path", str(work / "sparse"), "--Mapper.ba_refine_focal_length", "0",
          "--Mapper.ba_refine_principal_point", "0", "--Mapper.ba_refine_extra_params", "0",
          "--Mapper.min_num_matches", str(config.min_num_matches),
          "--Mapper.init_min_tri_angle", str(config.init_min_tri_angle), "--Mapper.multiple_models", "1",
          "--default_random_seed", seed]),
    ]


def command_identity(work: Path, commands) -> list:
    """The commands without the folder they run in: what was asked of the tool, wherever it ran."""
    return [[a.replace(str(work), "<work>") for a in args] for _, _, args in commands]


def _fingerprint(work: Path, kept, size, K, segment, config: SfmConfig, revision: str, commands) -> str:
    """Identity of one pose problem: dataset, frames, intrinsics, settings and the masks actually
    and images actually written (masks differ when labels are overridden), the tool, and the exact
    commands it is given (a changed option must not reuse an old solve)."""
    digest = hashlib.sha256(repr((revision, segment, asdict(config), list(kept), tuple(size),
                                  np.asarray(K, float).round(9).tolist())).encode())
    digest.update(repr((tool_identity(), command_identity(work, commands))).encode())
    for folder in ("images", "masks"):
        for path in sorted((work / folder).iterdir()):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def run_sfm(obs: Observations, segment, work: Path, *, config: SfmConfig | None = None, frame_ids=None,
            cancel=None, progress=None, reuse: bool = False) -> SfmResult:
    """Poses of the chosen segment for the selected frames. ``work`` keeps COLMAP's files.

    With ``reuse`` an earlier result in ``work`` is returned when it solved exactly this
    problem (same dataset, frames, masks and settings); anything else is solved again.

    ``segment`` may be a tuple of labels that stand still relative to each other; features of all
    of them then enter one solve and the result's frame is their common one."""
    config = config or SfmConfig()
    labels = segment_labels(segment)
    segment = labels[0] if len(labels) == 1 else labels     # one label stays an int: same cache identity as before
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    ids = list(frame_ids) if frame_ids is not None else select_frames(obs, segment, config)
    kept, size = prepare(obs, ids, segment, work, config)
    K = obs.K_for(size)
    commands = _commands(work, K, config)
    stamp = work / "inputs.sha256"
    fingerprint = _fingerprint(work, kept, size, K, segment, config, obs.revision, commands)
    if reuse and (work / "sfm.npz").is_file() and stamp.is_file() and stamp.read_text() == fingerprint:
        if progress:
            progress(1.0, "Camera poses solved (reused)")
        return SfmResult.load(work / "sfm.npz")
    stamp.unlink(missing_ok=True)
    colmap, env, log = str(colmap_executable()), tool_env(), work / "colmap.log"
    (work / "database.db").unlink(missing_ok=True)
    shutil.rmtree(work / "sparse", ignore_errors=True)
    (work / "sparse").mkdir()

    for fraction, text, args in commands:
        if progress:
            progress(fraction, text)
        run([colmap, *args], log, env=env, cancel=cancel)
    best, models = None, []
    for folder in sorted(p for p in (work / "sparse").iterdir() if p.is_dir()):
        text = work / "text" / folder.name
        shutil.rmtree(text, ignore_errors=True)
        text.mkdir(parents=True)
        run([colmap, "model_converter", "--input_path", str(folder), "--output_path", str(text),
             "--output_type", "TXT"], log, env=env, cancel=cancel)
        result = _read(text, K, size)
        models.append({"model": folder.name, "frames": len(result.poses), "points": int(len(result.points))})
        if best is None or len(result.poses) > len(best.poses):
            best = result
    if best is None or len(best.poses) < max(3, config.min_model_fraction * len(kept)):
        raise NotReconstructable("The camera poses could not be solved: too few views of the chosen segment "
                                 f"connect ({0 if best is None else len(best.poses)} of {len(kept)})")
    best.stats = {
        "config": asdict(config), "segment": segment, "frames_selected": len(ids), "frames_used": len(kept),
        "frames_registered": len(best.poses), "unregistered": sorted(set(kept) - set(best.poses)),
        "points": int(len(best.points)), "models": models,
        "mean_reprojection_px": float(best.point_error_px.mean()) if len(best.points) else None,
        "observations_per_frame": float(np.mean([len(v[1]) for v in best.observations.values()])),
    }
    best.save(work / "sfm.npz")
    stamp.write_text(fingerprint)
    if progress:
        progress(1.0, "Camera poses solved")
    return best
