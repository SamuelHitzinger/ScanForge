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
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from ...config import settings
from ...pipeline.colmap_model import read_model
from ...tools import ToolError, run
from . import attitude as A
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
    # Which pairs of views are matched. "exhaustive": all of them (45,000 for 300 views, 7 to 33 minutes).
    # "sequential": each view with the ``overlap`` views after it and with views 2, 4, 8 ... further on, plus
    # loop closures found by image retrieval (COLMAP's vocabulary tree for these features); about 3,300
    # pairs and one minute for the same 300 views. A solve from those pairs that registers less than
    # ``recover_fraction`` of the views is not trusted to be the best possible: all pairs are matched after all.
    # "gyro": every pair of views whose viewing directions, read from the phone's attitude, lie less than
    # ``gyro_max_angle_deg`` apart, each view's ``gyro_nearest`` nearest in any case, and ``gyro_neighbours`` views on
    # either side in time (``gyro_pairs``). Only where the phone's rotation is the camera's rotation in the solved
    # frame: the scene solve of an object standing still (stationary.scene_poses; an object turned in the hand turns
    # against the phone). Measured 2026-12-10 on the two standing duck recordings (RECONSTRUCTION.md, "The phone's
    # gyro as a pose input"): under 45 deg is 28-32 % of the pairs and keeps 98-100 % of those with 100 or more
    # inliers; poses and model scores as with all pairs. Each view's 30 nearest instead (16 %) drops most pairs at
    # 30-45 deg, the wide ones, and the held-out duck's model came out up to 1.41 % small. A view without attitude
    # is matched with all others; every pair is matched after a solve that registers less than ``recover_fraction``.
    # "anchors": pairs chosen from time and from the matches themselves, no attitude needed (``anchor_pairs``):
    # ``anchor_count`` views evenly spaced in time matched with each other; every view with the next one in time, and
    # every other view with the ``anchor_links`` anchors before and after it; then, once those are matched, each with
    # the ``anchor_expand`` anchors that share the most verified matches with its best-matched anchor. For the object
    # solve of an object turned in the hand (stationary.object_poses). Measured 2026-12-11 on the saved all-pairs
    # databases of fixture_b, turn_a and the duck turned in the hand (IPHONE-PIPELINE-PLAN.md 7.1, arm "CX"): 6-8 % of
    # the pairs (about 2,000 for 233-264 views), every view registered, poses as close to truth as with all pairs, in
    # three runs of three. Pairs by time alone misplaced 7 views of the duck; the expansion links a stretch of the
    # recording to an earlier pass over the same side.
    # When ``direction_count`` is not 0 (off by default), the views are solved once from those pairs and matched by the
    # direction they look from (``direction_pairs``): ``direction_count`` views spread over the directions matched
    # with each other, every view with its ``direction_links`` nearest of them and its ``direction_neighbours``
    # nearest views, and the views solved again from all pairs. Measured 2026-12-11 (RECONSTRUCTION.md, "Anchor and
    # direction pairs"): the anchor pairs alone doubled the pose error of the partial turn fixture_b_smoke (ADD
    # median 0.25-0.28 against 0.12-0.16 mm with all pairs, three runs each; two suite rebuilds failed on surface)
    # and gave the hand-turned duck one bad solve in three; with the direction pairs 0.12-0.17 mm and no bad solve,
    # equal on fixture_b and turn_a, for about 1,500 more pairs and a second mapper run.
    # With ``anchor_min_views`` views or fewer every pair is matched. In the pipeline the direction pairs did not
    # carry over to fixture_b_smoke (100 views, a partial turn): its solve stayed at ADD 0.24 mm against truth
    # (all pairs 0.13-0.17), 0.19-0.31 in five more mapper runs on that database, and the case failed again; all
    # pairs cost about 30 s more there. The saving is on the long scans (230-260 views: 7 -> 1.5 minutes).
    # The direction step is off: in one pipeline build each, fixture_b passed with it (pose solve 148 s against 87 s)
    # and the duck failed (reference-to-model p90 3.99 mm), where both passed on anchor pairs alone; the mapper
    # differs from run to run, and no reliable gain was seen for the second solve's cost.
    pairs: str = "exhaustive"
    overlap: int = 10
    recover_fraction: float = 0.9
    gyro_max_angle_deg: float = 45.0
    gyro_nearest: int = 10
    gyro_neighbours: int = 10
    anchor_count: int = 40
    anchor_links: int = 2
    anchor_expand: int = 3
    anchor_min_views: int = 150
    direction_count: int = 0                    # 40 with the step on
    direction_links: int = 4
    direction_neighbours: int = 4
    # Longest image side the feature network sees. None leaves COLMAP's own default, which reduces every image to
    # 1600 px for ALIKED (measured 2026-11-18 with COLMAP 4.2.1: a 1920 px frame gives the same 789 features with
    # the default and with 1600, 997 at 1920; a 4032 px frame 802 with the default, 2262 at 4032). Every solve
    # before 2026-11-18 ran with None. Full-resolution recordings set it to their width (pipeline.full_resolution).
    max_image_side: int | None = None
    # Who runs LightGlue on all pairs. "colmap": COLMAP's exhaustive_matcher, one pair per call. "batched": this
    # process, many pairs at a time on the GPU, with the network and weights COLMAP itself uses (``lightglue.py``),
    # then COLMAP's own geometric verification: 300 views 7.6 min -> 78 s, 98.2 % of the raw matches identical to
    # COLMAP's and 99.8 % of the pairs agreeing on matched or not (float noise at the score threshold). Not the
    # default (2026-12-03): the mapper turns that 0.1 % of verified pairs into another solve. On fixture_b three
    # mapper runs on the batched database all gave the same solve, 0.8 deg from COLMAP's, with pose ADD p90 5.05
    # instead of 2.70 mm (suite bound 3.50). Sequential matching always runs in COLMAP.
    match_engine: str = "colmap"


def config_identity(config: SfmConfig) -> dict:
    """The settings as fingerprints read them: a setting added later is left out while it has its old meaning
    (None), so every earlier solve keeps matching its stamp."""
    settings = asdict(config)
    if settings.get("max_image_side") is None:
        settings.pop("max_image_side", None)
    settings.pop("match_engine", None)            # the commands say which matcher ran (and with which network)
    if settings.get("pairs") != "gyro":           # added 2026-12-10; they mean nothing for other pairs
        settings.pop("gyro_max_angle_deg", None)
        settings.pop("gyro_nearest", None)
        settings.pop("gyro_neighbours", None)
    if settings.get("pairs") != "anchors":        # added 2026-12-11; likewise
        for name in ("anchor_count", "anchor_links", "anchor_expand", "anchor_min_views", "direction_count",
                     "direction_links", "direction_neighbours"):
            settings.pop(name, None)
    return settings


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


MERGED_CLI = "tools/colmap-461a92f2/bin/colmap.exe"
STOCK_CLI = "tools/colmap/bin/colmap.exe"


def colmap_executable() -> Path:
    override = os.environ.get("SCANFORGE_COLMAP")
    if override:
        path = Path(override)
        if not path.is_file():
            raise ToolError(f"SCANFORGE_COLMAP does not point to a file: {path}")
        return path.resolve()
    # The merged CLI includes the CUDA feature matcher and batched PatchMatch.
    # Keep the stock installation available for rollback and other machines.
    fast = settings.home / MERGED_CLI
    if fast.is_file():
        return fast
    path = settings.home / STOCK_CLI
    if not path.is_file():
        found = shutil.which("colmap")
        if not found:
            raise ToolError("COLMAP is not installed (expected tools/colmap/bin/colmap.exe or SCANFORGE_COLMAP)")
        path = Path(found)
    return path


def _small_image_cli(primary: Path) -> Path:
    stock = settings.home / STOCK_CLI
    if not os.environ.get("SCANFORGE_COLMAP") and primary == settings.home / MERGED_CLI and stock.is_file():
        return stock
    return primary


def pose_executable(size) -> Path:
    """Keep stock pose estimation for sub-tracking-resolution inputs when installed.

    The merged pose solve changed the sparse geometry enough to lose surface
    accuracy on a 640 px test. Dense stereo still uses the merged CLI.
    An explicit override always selects one executable for the entire pipeline.
    """
    primary = colmap_executable()
    return _small_image_cli(primary) if max(size) < settings.hh_track_side else primary


def tool_identity(path: Path | None = None) -> tuple:
    """Enough to notice a replaced COLMAP: path, size and modification time of the executable."""
    path = path or colmap_executable()
    stat = path.stat()
    return (str(path), stat.st_size, stat.st_mtime_ns)


def runtime_identity() -> dict:
    """Fingerprint the CLI for published revisions without exposing local paths."""
    try:
        path = colmap_executable()
    except ToolError:
        return {"available": False}
    result = {"available": True, "binary": model_identity(path)}
    small = _small_image_cli(path)
    if small != path:
        result.update(small_pose_binary=model_identity(small), small_pose_below_px=settings.hh_track_side)
    return result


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


def scan_frames(frames: list) -> list:
    """The frames of the scan itself. A recording starts before the tap: while the phone is still
    being aimed, before focus and exposure are locked and during the countdown. Those frames show
    another motion (the phone, not the object) at another focus; measured on a real capture they were
    62 of 292 pose frames and lifted the phone's turn from 26 to 54 deg. Recordings without phases,
    or with too few scan frames to work from, keep every frame."""
    scan = [f for f in frames if getattr(f, "phase", None) == "scan"]
    return scan if len(scan) >= 20 else frames


def select_frames(obs: Observations, segment, config: SfmConfig) -> list[int]:
    """Frames of the scan phase with the largest RGB available, evenly thinned to the budget. With
    several labels a frame must be usable for each of them."""
    labels = segment_labels(segment)
    allowed = [{f.id for f in obs.usable(value)} for value in labels[1:]]
    # The scan phase first, then the image size: a full-size image of the tap before the scan must not
    # bring the pre-scan frames back when few full-size scan frames remain.
    usable = scan_frames([f for f in obs.usable(labels[0]) if all(f.id in ids for ids in allowed)])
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


def vocabulary_tree() -> Path | None:
    """COLMAP's vocabulary tree for ALIKED features, which finds the loop closures of sequential
    matching. Like the feature and matcher networks it lies in COLMAP's cache after its first use;
    a job never downloads it (``SCANFORGE_VOCAB_TREE`` names another file). None when it is absent."""
    override = os.environ.get("SCANFORGE_VOCAB_TREE")
    if override:
        return Path(override) if Path(override).is_file() else None
    cache = Path.home() / ".cache" / "colmap"
    found = sorted(cache.glob("*vocab_tree_faiss_flickr100K_words64K_aliked_n16rot.bin")) if cache.is_dir() else []
    return found[0] if found else None


BATCHED = "@batched_lightglue"                           # marks the in-process matcher in a command list


def lightglue_model() -> Path | None:
    """The ALIKED LightGlue network COLMAP downloads on its first match (``SCANFORGE_LIGHTGLUE_ONNX`` names another
    file). The file name starts with the SHA-256 COLMAP checked it against. None when absent."""
    override = os.environ.get("SCANFORGE_LIGHTGLUE_ONNX")
    if override:
        return Path(override) if Path(override).is_file() else None
    cache = Path.home() / ".cache" / "colmap"
    found = sorted(cache.glob("*-aliked-lightglue.onnx")) if cache.is_dir() else []
    return found[0] if found else None


_MODEL_DIGESTS: dict = {}


def model_identity(model: Path) -> str:
    """Name and content hash of the network file: weights replaced under the same name are another matcher."""
    stat = model.stat()
    key = (str(model.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _MODEL_DIGESTS:
        _MODEL_DIGESTS[key] = hashlib.sha256(model.read_bytes()).hexdigest()[:16]
    return f"{model.name}@{_MODEL_DIGESTS[key]}"


def _batched(config: SfmConfig) -> bool:
    """Whether all-pairs matching runs in this process: asked for, ALIKED + LightGlue, the network on disk and a
    GPU (on the CPU COLMAP's own matcher is the faster)."""
    if config.match_engine != "batched" or config.matcher != "ALIKED_LIGHTGLUE" or lightglue_model() is None:
        return False
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:  # pragma: no cover - torch is a server requirement
        return False


def _exhaustive(database: str, config: SfmConfig) -> list[list[str]]:
    """The commands that match all pairs: COLMAP's matcher, or the batched one plus COLMAP's verification."""
    seed = str(config.seed)
    if _batched(config):
        model = lightglue_model()
        return [[BATCHED, "--database_path", database, "--model", model_identity(model) if model else "",
                 "--min_score", "0.1", "--min_matches", "15"],
                ["geometric_verifier", "--database_path", database, "--default_random_seed", seed]]
    return [["exhaustive_matcher", "--database_path", database, "--FeatureMatching.type", config.matcher,
             "--default_random_seed", seed]]


def run_batched(args: list[str], log: Path, cancel=None) -> dict:
    """The in-process matcher of a command list (``BATCHED``): all pairs of the database, raw matches stored."""
    from . import lightglue

    options = dict(zip(args[1::2], args[2::2]))
    database = Path(options["--database_path"])
    model = lightglue_model()
    if model is None:
        raise ToolError("COLMAP's LightGlue network is missing from its cache")

    def progress(fraction):
        if cancel is not None and cancel.is_set():
            from ...tools import Cancelled

            raise Cancelled()

    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(args)}\n")
    record = lightglue.match_database(database, model_path=model, min_score=float(options["--min_score"]),
                                      min_matches=int(options["--min_matches"]), progress=progress)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"batched LightGlue: {json.dumps(record)}\n")
    return record


PAIRS_FILE = "pairs.txt"                   # the pair list of "gyro" and "anchors" pairs, beside the database
MORE_PAIRS_FILE = "pairs_more.txt"         # "anchors": the pairs its expansion adds once the first list is matched
EXPAND = "@anchor_expansion"               # marks that step in a command list
DIRECTION_PAIRS_FILE = "pairs_direction.txt"   # "anchors": the pairs chosen by direction after the first solve
DIRECTIONS = "@direction_pairs"            # marks that step: the first solve's model is read and pairs chosen
REDUCED = ("gyro", "anchors")              # pair modes matched from a list


def gyro_pairs(obs, frame_ids, max_angle_deg: float, nearest: int, neighbours: int) -> list[tuple[int, int]] | None:
    """Frame pairs worth matching for a scene solve, from the phone's attitude alone: every pair whose viewing
    directions lie less than ``max_angle_deg`` apart (views that look at the same side of the object, also across
    a loop; the wide ones among them pin the geometry), each view's ``nearest`` nearest whatever their angle (a
    view far from all others still gets pairs), and ``neighbours`` views on either side in time. A view without attitude
    (a dropped sample) is matched with every other view: the gyro cannot vouch for it. None when fewer than
    two views carry one: then all pairs are matched. The heading of the attitude drifts slowly (about 0.5 deg
    a minute, measured), far below the spacing that decides which views are near."""
    ids = sorted(int(i) for i in frame_ids)
    rotations = A.camera_rotations(obs, ids)
    known = [r for r, i in enumerate(ids) if i in rotations]
    if len(known) < 2:
        return None
    axes = np.stack([np.asarray(rotations[ids[r]], float)[:3, 2] for r in known])   # camera z, reference frame
    cosine = axes @ axes.T
    np.fill_diagonal(cosine, -np.inf)
    pairs = set()
    close = np.cos(np.radians(max_angle_deg))
    for row, r in enumerate(known):
        for c in np.nonzero(cosine[row] > close)[0]:
            pairs.add((min(r, known[c]), max(r, known[c])))
        for c in np.argsort(-cosine[row], kind="stable")[:min(nearest, len(known) - 1)]:   # never the view itself
            pairs.add((min(r, known[c]), max(r, known[c])))
    for r in set(range(len(ids))) - set(known):
        pairs.update((min(r, c), max(r, c)) for c in range(len(ids)) if c != r)
    for r in range(len(ids)):
        pairs.update((r, c) for c in range(r + 1, min(r + neighbours + 1, len(ids))))
    return sorted((ids[a], ids[b]) for a, b in pairs)


def anchor_pairs(frame_ids, count: int, links: int) -> tuple[list[tuple[int, int]], list[int], dict] | None:
    """(pairs, anchors, each other view's linked anchors) of the "anchors" rule before its expansion: ``count``
    views evenly spaced in time, all pairs among them; every view with the next one in time; every other view with
    the ``links`` anchors before and the ``links`` after it. None when there are no more views than anchors: then
    every pair is matched."""
    ids = sorted(int(i) for i in frame_ids)
    n = len(ids)
    if n <= count:
        return None
    pos = sorted(set(np.round(np.linspace(0, n - 1, count)).astype(int).tolist()))
    anchors = [ids[p] for p in pos]
    pairs = {(a, b) for x, a in enumerate(anchors) for b in anchors[x + 1:]}
    pairs.update((ids[t], ids[t + 1]) for t in range(n - 1))
    linked, at = {}, set(pos)
    for t, i in enumerate(ids):
        if t in at:
            continue
        near = [p for p in pos if p < t][-links:] + [p for p in pos if p > t][:links]
        linked[i] = [ids[p] for p in near]
        pairs.update((min(i, a), max(i, a)) for a in linked[i])
    return sorted(pairs), anchors, linked


MAX_IMAGE_ID = 2147483647                  # COLMAP's pair_id: smaller image id * this + larger image id


def verified_matches(database: Path) -> tuple[dict, dict]:
    """(frame id -> image id, pair_id -> verified inlier count) of a COLMAP database."""
    import sqlite3

    con = sqlite3.connect(f"file:{Path(database).as_posix()}?mode=ro", uri=True)
    try:
        images = {int(Path(name).stem.split("_")[1]): int(i)
                  for i, name in con.execute("select image_id, name from images")}
        inliers = {int(p): int(r) for p, r in con.execute("select pair_id, rows from two_view_geometries")}
    finally:
        con.close()
    return images, inliers


def _pair_id(a: int, b: int) -> int:
    return min(a, b) * MAX_IMAGE_ID + max(a, b)


def anchor_expansion(database: Path, anchors: list[int], linked: dict, expand: int, listed) -> list[tuple[int, int]]:
    """The expansion of the "anchors" rule, from the verified matches of the first list: each non-anchor view with
    the ``expand`` anchors that share the most inliers with its best-matched linked anchor. Pairs already listed are
    left out."""
    images, inliers = verified_matches(database)

    def count(a, b):
        return inliers.get(_pair_id(images[a], images[b]), 0) if a in images and b in images else 0

    done, pairs = {(min(a, b), max(a, b)) for a, b in listed}, set()
    for view, near in linked.items():
        best = max(near, key=lambda a: count(view, a))                 # the first of equals: deterministic
        for other in sorted((b for b in anchors if b != best), key=lambda b: -count(best, b))[:expand]:
            pair = (min(view, other), max(view, other))
            if pair not in done:
                pairs.add(pair)
    return sorted(pairs)


def direction_pairs(poses: dict, count: int, links: int, neighbours: int, listed) -> list[tuple[int, int]]:
    """Pairs by the direction each solved view looks from (its optical axis in the solve's frame): ``count`` views
    spread over the directions by farthest-point sampling, all pairs among them; every view with its ``links``
    nearest of them and its ``neighbours`` nearest views. Pairs already listed are left out."""
    ids = sorted(int(i) for i in poses)
    if len(ids) < 2 or count <= 0:
        return []
    dirs = np.array([np.asarray(poses[i], float)[:3, :3].T @ np.array([0.0, 0.0, 1.0]) for i in ids])
    angle = np.arccos(np.clip(dirs @ dirs.T, -1.0, 1.0))
    chosen, dist = [0], angle[0].copy()
    while len(chosen) < min(count, len(ids)):
        j = int(np.argmax(dist))
        if dist[j] <= 0:                                   # every other view looks from a chosen direction
            break
        chosen.append(j)
        dist = np.minimum(dist, angle[j])
    pairs = {(ids[a], ids[b]) for x, a in enumerate(chosen) for b in chosen[x + 1:]}
    for v in range(len(ids)):
        near = sorted((a for a in chosen if a != v), key=lambda a: (angle[v, a], a))[:links]
        close = [int(u) for u in np.argsort(angle[v], kind="stable") if u != v][:neighbours]
        pairs.update((ids[min(v, u)], ids[max(v, u)]) for u in [*near, *close])
    done = {(min(a, b), max(a, b)) for a, b in listed}
    return sorted(p for p in pairs if p not in done)


def _write_pairs(path: Path, pairs, names: dict) -> None:
    path.write_text("".join(f"{names[a]} {names[b]}\n" for a, b in pairs), encoding="utf-8")


def _importer(database: str, config: SfmConfig, pair_file: str) -> list[str]:
    return ["matches_importer", "--database_path", database,
            "--match_list_path", str(Path(database).parent / pair_file), "--match_type", "pairs",
            "--FeatureMatching.type", config.matcher, "--default_random_seed", str(config.seed)]


def _matcher(database: str, config: SfmConfig, *, exhaustive: bool = False) -> list[list[str]]:
    """The matching commands. Sequential pairs without loop closures split a full turn into several
    models (measured), so without the vocabulary tree all pairs are matched. "gyro" pairs are matched
    from the list ``run_sfm`` writes beside the database; "anchors" pairs from that list, then from the
    list its expansion writes."""
    common = ["--database_path", database, "--FeatureMatching.type", config.matcher,
              "--default_random_seed", str(config.seed)]
    if config.pairs == "gyro" and not exhaustive:
        return [_importer(database, config, PAIRS_FILE)]
    if config.pairs == "anchors" and not exhaustive:
        return [_importer(database, config, PAIRS_FILE), [EXPAND, database],
                _importer(database, config, MORE_PAIRS_FILE)]
    tree = vocabulary_tree() if config.pairs == "sequential" and not exhaustive else None
    if tree is None:
        return _exhaustive(database, config)
    return [["sequential_matcher", *common, "--SequentialMatching.overlap", str(config.overlap),
             "--SequentialMatching.quadratic_overlap", "1", "--SequentialMatching.loop_detection", "1",
             "--SequentialMatching.vocab_tree_path", str(tree)]]


def _commands(work: Path, K, config: SfmConfig) -> list[tuple[float, str, list[str]]]:
    """(progress, text, COLMAP arguments) of the pose solve, in order. The last is always the mapper."""
    database, seed = str(work / "database.db"), str(config.seed)
    params = f"{K[0, 0]},{K[1, 1]},{K[0, 2] + 0.5},{K[1, 2] + 0.5}"
    mapper = ["mapper", "--database_path", database, "--image_path", str(work / "images"),
              "--output_path", str(work / "sparse"), "--Mapper.ba_refine_focal_length", "0",
              "--Mapper.ba_refine_principal_point", "0", "--Mapper.ba_refine_extra_params", "0",
              "--Mapper.min_num_matches", str(config.min_num_matches),
              "--Mapper.init_min_tri_angle", str(config.init_min_tri_angle), "--Mapper.multiple_models", "1",
              "--default_random_seed", seed]
    directions = []
    if config.pairs == "anchors" and config.direction_count > 0:
        directions = [(0.55, "Choosing views by direction",
                       [DIRECTIONS, database, str(config.direction_count), str(config.direction_links),
                        str(config.direction_neighbours)]),
                      (0.6, "Matching views by direction", _importer(database, config, DIRECTION_PAIRS_FILE))]
    return [
        (0.05, "Finding surface features",
         ["feature_extractor", "--database_path", database, "--image_path", str(work / "images"),
          "--ImageReader.mask_path", str(work / "masks"), "--ImageReader.camera_model", "PINHOLE",
          "--ImageReader.single_camera", "1", "--ImageReader.camera_params", params,
          "--FeatureExtraction.type", config.feature, "--AlikedExtraction.max_num_features", str(config.max_features),
          "--AlikedExtraction.min_score", str(config.min_score), "--default_random_seed", seed,
          *(["--FeatureExtraction.max_image_size", str(config.max_image_side)] if config.max_image_side else [])]),
        *[(0.2 if n == 0 else (0.3 if directions else 0.6), "Matching views" if n == 0 else "Checking matches", args)
          for n, args in enumerate(_matcher(database, config))],
        *([(0.4, "Solving camera poses from the first pairs", mapper)] if directions else []),
        *directions,
        (0.7, "Solving camera poses" if not directions else "Solving camera poses again", mapper),
    ]


def command_identity(work: Path, commands) -> list:
    """The commands without the folder they run in: what was asked of the tool, wherever it ran."""
    def strip(args):
        return [strip(a) if isinstance(a, list) else a.replace(str(work), "<work>") for a in args]

    return [strip(args) for _, _, args in commands]


def _fingerprint(work: Path, kept, size, K, segment, config: SfmConfig, revision: str, commands) -> str:
    """Identity of one pose problem: dataset, frames, intrinsics, settings and the masks actually
    and images actually written (masks differ when labels are overridden), the tool, and the exact
    commands it is given (a changed option must not reuse an old solve)."""
    digest = hashlib.sha256(repr((revision, segment, config_identity(config), list(kept), tuple(size),
                                  np.asarray(K, float).round(9).tolist())).encode())
    digest.update(repr((tool_identity(pose_executable(size)), command_identity(work, commands))).encode())
    if any("--SequentialMatching.vocab_tree_path" in args for _, _, args in commands):
        tree = vocabulary_tree()                         # a replaced tree finds other loops: not the same solve
        stat = tree.stat() if tree is not None else None
        digest.update(repr(None if stat is None else (stat.st_size, stat.st_mtime_ns)).encode())
    for folder in ("images", "masks"):
        for path in sorted((work / folder).iterdir()):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    if config.pairs in REDUCED:
        digest.update((work / PAIRS_FILE).read_bytes())
    return digest.hexdigest()


def database_summary(database: Path, min_matches: int = 15) -> dict | None:
    """What a pose solve had to work with, read from COLMAP's database: features per image, verified
    pairs, and how the images hang together at the mapper's threshold. This is what tells "the segment
    shows no detail" (hardly any features) from "the views do not overlap" (features, no pairs) from
    "the mapper could not start" (one large component, small model). None if the file cannot be read."""
    import sqlite3

    try:
        con = sqlite3.connect(f"file:{Path(database).as_posix()}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        images = [row[0] for row in con.execute("select image_id from images order by name")]
        features = dict(con.execute("select image_id, rows from keypoints"))
        pairs = con.execute("select pair_id, rows from two_view_geometries").fetchall()
    except sqlite3.Error:
        return None
    finally:
        con.close()
    if not images:
        return {"images": 0}
    index = {image: k for k, image in enumerate(images)}
    counts = np.array([features.get(image, 0) for image in images], float)
    parent = list(range(len(images)))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    connected, neighbours = 0, {}
    for pair, inliers in pairs:
        a, b = index.get(pair // 2147483647), index.get(pair % 2147483647)
        if a is None or b is None:
            continue
        if abs(a - b) == 1:
            neighbours[min(a, b)] = int(inliers)
        if inliers >= min_matches:
            connected += 1
            parent[root(a)] = root(b)
    sizes = sorted(np.bincount([root(k) for k in range(len(images))]).tolist(), reverse=True)
    sizes = [s for s in sizes if s]
    adjacent = np.array([neighbours.get(k, 0) for k in range(len(images) - 1)], float)
    return {
        "images": len(images),
        "features_per_image": {"min": int(counts.min()), "p10": float(np.percentile(counts, 10)),
                               "median": float(np.median(counts)), "p90": float(np.percentile(counts, 90)),
                               "max": int(counts.max())},
        "images_without_features": int((counts == 0).sum()),
        "images_under_50_features": int((counts < 50).sum()),
        "pairs_matched": len(pairs),
        "pairs_connected": connected,                       # verified inliers >= the mapper's minimum
        "consecutive_inliers_median": float(np.median(adjacent)) if len(adjacent) else None,
        "consecutive_pairs_connected": int((adjacent >= min_matches).sum()),
        "components": {"count": len(sizes), "largest": sizes[:5], "single_images": int(sum(s == 1 for s in sizes))},
    }


def explain_refusal(summary: dict | None) -> str:
    """One sentence on why too few views connected, from the database summary ('' if it does not say)."""
    if not summary or not summary.get("images"):
        return ""
    features = summary["features_per_image"]["median"]
    if features < 50:
        return (f" The chosen segment shows almost no surface detail (a median of {features:.0f} image features per "
                "view): it is either a plain surface or not the object that was meant")
    share = summary["consecutive_pairs_connected"] / max(1, summary["images"] - 1)
    if share < 0.5:
        return (f" Only {100 * share:.0f} % of consecutive views share enough detail: the object turned too fast "
                "between views, or was blurred or hidden")
    return ""


def _again_fingerprint(work: Path, source: Path, keep, remove, names: dict, config: SfmConfig, commands, executable) -> str:
    """Identity of a second pass: the first pass's own stamp (dataset, frames, masks, images, settings and tool, i.e.
    everything its database was built from), the bytes of the model it continues, which views stay and which are
    taken out, the settings and the exact commands. Not the database file: COLMAP's mapper writes to it on every
    run (its modification time moves), so its bytes are no identity of the matches in it."""
    digest = hashlib.sha256()
    first_stamp = work / "inputs.sha256"
    digest.update(repr(("second-pass-v1", first_stamp.read_text() if first_stamp.is_file() else None)).encode())
    for path in sorted(source.iterdir()):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    digest.update(repr((sorted(int(i) for i in keep), sorted(int(i) for i in remove),
                        sorted((int(k), v) for k, v in names.items()), config_identity(config))).encode())
    args = [[a.replace(str(work), "<work>") for a in cmd] for cmd in commands]
    digest.update(repr((tool_identity(executable), args)).encode())
    return digest.hexdigest()


def continue_solve(work: Path, first: SfmResult, keep, *, config: SfmConfig | None = None, cancel=None,
                   progress=None) -> SfmResult | None:
    """A second pass of the pose solve in ``work``: the model of the views in ``keep`` (those the
    outline consensus trusts) stays as it is, every other view is taken out of it, and the mapper
    continues from there, registering the removed views again against the clean model. No feature
    is detected or matched again, so it costs under a minute.

    Why: the incremental mapper can attach a whole run of views wrongly (measured on the printed
    fixture: the 98 views after the third regrip, 125 deg and 51 mm off, all with normal
    reprojection error), and their wrong points then keep them there. Against the trusted model
    alone the same views register at 0.9 deg and 4 mm. They are not as good as the trusted views
    (0.3 deg, 1.5 mm), which is why the caller lets the outline consensus judge them again.

    None when ``work`` does not hold the first pass's database and model (a solve read from a
    cache made elsewhere), or when nothing was removed."""
    config = config or SfmConfig()
    work = Path(work)
    database, sparse, images = work / "database.db", work / "sparse", work / "images"
    folders = [p for p in sparse.iterdir() if (p / "images.bin").is_file()] if sparse.is_dir() else []
    remove = sorted(set(first.poses) - set(keep))
    if not database.is_file() or not folders or not remove or not images.is_dir():
        return None
    # The model the first pass returned: the one with the most views, the first of them by name, as run_sfm chose.
    listed = first.stats.get("models") or []
    chosen = max(listed, key=lambda m: m["frames"])["model"] if listed else None
    source = next((p for p in sorted(folders) if p.name == chosen), None)
    if source is None:
        return None
    names = {int(p.stem.split("_")[1]): p.name for p in images.iterdir()}
    again = work / "again"
    executable = pose_executable(first.size)
    colmap, env, log = str(executable), tool_env(), work / "colmap.log"
    # A first pass from "anchors" pairs matched each view with a few anchors only. The views taken out are matched
    # with every anchor before they are registered again, so that each can attach to any side of the trusted model.
    anchors = first.stats.get("anchors") if first.stats.get("pairs") == "anchors" else None
    extra = [_importer(str(database), config, "again/pairs.txt")] if anchors else []
    commands = [
        *extra,
        ["image_deleter", "--input_path", str(source), "--output_path", str(again / "kept"),
         "--image_names_path", str(again / "remove.txt")],
        ["mapper", "--database_path", str(database), "--image_path", str(images),
         "--input_path", str(again / "kept"), "--output_path", str(again / "model"),
         "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0",
         "--Mapper.ba_refine_extra_params", "0", "--Mapper.min_num_matches", str(config.min_num_matches),
         "--Mapper.fix_existing_frames", "1", "--default_random_seed", str(config.seed)],
        ["model_converter", "--input_path", str(again / "model"), "--output_path", str(again / "text"),
         "--output_type", "TXT"]]
    # COLMAP's mapper is not repeatable (multi-threaded bundle adjustment): solved again, the same views come out a
    # little elsewhere, and every later step that hashes the poses (stereo: ~30 min on the hand-turned duck scan2) is
    # computed again and the model moves by tenths of a mm. So the second pass is kept with the identity of
    # everything it read and reused while that is unchanged (2026-11-18): an unchanged rerun gives the same model.
    fingerprint = _again_fingerprint(work, source, keep, remove, names, config, commands, executable)
    stamp = again / "inputs.json"
    try:
        stored = json.loads(stamp.read_text(encoding="utf-8")) if stamp.is_file() else None
    except (OSError, ValueError):
        stored = None
    if isinstance(stored, dict) and stored.get("fingerprint") == fingerprint:
        if stored.get("continuation") is False:
            return None
        if (again / "sfm.npz").is_file():
            if progress:
                progress(1.0, "Views registered again (reused)")
            return SfmResult.load(again / "sfm.npz")
    shutil.rmtree(again, ignore_errors=True)
    for folder in ("kept", "model", "text"):
        (again / folder).mkdir(parents=True)
    (again / "remove.txt").write_text("\n".join(names[i] for i in remove) + "\n", encoding="utf-8")
    if anchors:
        images, inliers = verified_matches(database)
        more = sorted({(min(v, a), max(v, a)) for v in remove for a in anchors
                       if v != a and v in images and a in images and _pair_id(images[v], images[a]) not in inliers})
        _write_pairs(again / "pairs.txt", more, names)
    if progress:
        progress(0.2, "Registering the views that did not fit again")
    for args in commands:
        if args[0] == "matches_importer" and not (again / "pairs.txt").read_text().strip():
            continue
        run([colmap, *args], log, env=env, cancel=cancel)
    result = _read(again / "text", first.K, first.size)
    if not set(keep) <= set(result.poses):                 # not a continuation of the trusted model: nothing to offer
        stamp.write_text(json.dumps({"fingerprint": fingerprint, "continuation": False}), encoding="utf-8")
        return None
    back = sorted(set(remove) & set(result.poses))
    result.stats = {**first.stats, "frames_registered": len(result.poses),
                    "unregistered": sorted(set(names) - set(result.poses)), "points": int(len(result.points)),
                    "mean_reprojection_px": float(result.point_error_px.mean()) if len(result.points) else None,
                    "observations_per_frame": float(np.mean([len(v[1]) for v in result.observations.values()])),
                    "models": [{"model": "again", "frames": len(result.poses), "points": int(len(result.points))}],
                    "second_pass": {"kept": len(set(keep) & set(result.poses)), "removed": len(remove),
                                    "registered_again": len(back), "first_pass_models": listed}}
    result.save(again / "sfm.npz")                         # beside the first pass's sfm.npz, which stays what it was
    stamp.write_text(json.dumps({"fingerprint": fingerprint, "continuation": True}), encoding="utf-8")
    if progress:
        progress(1.0, "Views registered again")
    return result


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
    pair_list, requested, plan, expanded, by_direction, first_models = None, config.pairs, None, None, None, None
    (work / PAIRS_FILE).unlink(missing_ok=True)
    (work / MORE_PAIRS_FILE).unlink(missing_ok=True)
    (work / DIRECTION_PAIRS_FILE).unlink(missing_ok=True)
    names = {int(p.stem.split("_")[1]): p.name for p in (work / "images").iterdir()}      # as prepare wrote them
    if config.pairs == "gyro":
        pair_list = gyro_pairs(obs, kept, config.gyro_max_angle_deg, config.gyro_nearest, config.gyro_neighbours)
    elif config.pairs == "anchors":
        plan = anchor_pairs(kept, config.anchor_count, config.anchor_links) if len(kept) > config.anchor_min_views else None
        pair_list = None if plan is None else plan[0]
    if config.pairs in REDUCED:
        if pair_list is None:
            config = replace(config, pairs="exhaustive")          # nothing to choose by, or few views: every pair
        else:
            _write_pairs(work / PAIRS_FILE, pair_list, names)
    commands = _commands(work, K, config)
    stamp = work / "inputs.sha256"
    reduced = {"sequential_matcher": "sequential", "matches_importer": config.pairs}.get(commands[1][2][0])
    recover = _matcher(str(work / "database.db"), config, exhaustive=True) if reduced else []
    # A sequential solve may fall back on all pairs: when that fallback is the batched matcher (its network and
    # weights), it belongs to the identity; COLMAP's own fallback was always implied, so older stamps stay valid.
    fingerprint = _fingerprint(work, kept, size, K, segment, config, obs.revision,
                               commands + [(None, None, args) for args in recover if args[0] == BATCHED])
    if reuse and (work / "sfm.npz").is_file() and stamp.is_file() and stamp.read_text() == fingerprint:
        if progress:
            progress(1.0, "Camera poses solved (reused)")
        return SfmResult.load(work / "sfm.npz")
    stamp.unlink(missing_ok=True)
    colmap, env, log = str(pose_executable(size)), tool_env(), work / "colmap.log"
    (work / "database.db").unlink(missing_ok=True)
    shutil.rmtree(work / "sparse", ignore_errors=True)
    (work / "sparse").mkdir()

    def colmap_run(args):
        """One COLMAP step. The mapper of COLMAP 4 exits with an error when it builds no model at all
        ("Failed to create any sparse model"; measured 2026-11-14 on suite case feature_covered, where it
        stopped the run); that is a result here, no model, and the refusal below says why."""
        nonlocal expanded
        if args[0] == BATCHED:
            run_batched(args, log, cancel)
            return
        if args[0] == EXPAND:
            expanded = anchor_expansion(Path(args[1]), plan[1], plan[2], config.anchor_expand, pair_list)
            _write_pairs(work / MORE_PAIRS_FILE, expanded, names)
            return
        if args[0] == "matches_importer" and not Path(args[args.index("--match_list_path") + 1]).read_text().strip():
            return                                           # an empty list: nothing to match
        if args[0] == "mapper":                              # each mapper run starts from no model
            shutil.rmtree(work / "sparse", ignore_errors=True)
            (work / "sparse").mkdir()
        try:
            run([colmap, *args], log, env=env, cancel=cancel)
        except ToolError as exc:
            if args[0] != "mapper" or "Failed to create any sparse model" not in str(exc):
                raise

    def models_solved():
        """(the largest model | None, a record of all of them) of the mapper run just made."""
        best, models = None, []
        shutil.rmtree(work / "text", ignore_errors=True)
        for folder in sorted(p for p in (work / "sparse").iterdir() if p.is_dir()):
            text = work / "text" / folder.name
            text.mkdir(parents=True)
            run([colmap, "model_converter", "--input_path", str(folder), "--output_path", str(text),
                 "--output_type", "TXT"], log, env=env, cancel=cancel)
            result = _read(text, K, size)
            models.append({"model": folder.name, "frames": len(result.poses), "points": int(len(result.points))})
            if best is None or len(result.poses) > len(best.poses):
                best = result
        return best, models

    kept_first = None
    for fraction, text, args in commands:
        if args[0] == DIRECTIONS:
            # The first solve places the views; a poor one goes to the recovery below as it is, and a solve the
            # direction pairs add nothing to is kept.
            best, first_models = models_solved()
            if best is None or len(best.poses) < config.recover_fraction * len(kept):
                kept_first = best, first_models
                break
            by_direction = direction_pairs(best.poses, int(args[2]), int(args[3]), int(args[4]),
                                           [*pair_list, *(expanded or [])])
            if not by_direction:
                kept_first = best, first_models
                break
            _write_pairs(work / DIRECTION_PAIRS_FILE, by_direction, names)
            continue
        if progress:
            progress(fraction, text)
        colmap_run(args)
    best, models = kept_first or models_solved()
    matched = reduced or "exhaustive"
    if reduced and (best is None or len(best.poses) < config.recover_fraction * len(kept)):
        # Fewer pairs were not enough here (or the capture is a hard one): the pairs already matched stay
        # in the database, the rest are added, and the views are mapped again from all of them.
        first = models
        if progress:
            progress(0.75, "Matching all views")
        for args in recover:
            colmap_run(args)
        shutil.rmtree(work / "sparse", ignore_errors=True)
        (work / "sparse").mkdir()
        if progress:
            progress(0.9, "Solving camera poses again")
        colmap_run(commands[-1][2])
        best, models = models_solved()
        matched = {"first": reduced, "then": "exhaustive", f"models_from_{reduced}_pairs": first}
    if best is None or len(best.poses) < max(3, config.min_model_fraction * len(kept)):
        summary = database_summary(work / "database.db", config.min_num_matches)
        (work / "diagnosis.json").write_text(json.dumps(
            {"segment": segment, "frames_used": len(kept), "models": models, "database": summary}, indent=1),
            encoding="utf-8")
        raise NotReconstructable("The camera poses could not be solved: too few views of the chosen segment "
                                 f"connect ({0 if best is None else len(best.poses)} of {len(kept)})"
                                 f"{explain_refusal(summary)}")
    best.stats = {
        "config": asdict(config), "segment": segment, "frames_selected": len(ids), "frames_used": len(kept),
        "frames_registered": len(best.poses), "unregistered": sorted(set(kept) - set(best.poses)),
        "points": int(len(best.points)), "models": models, "pairs": matched,
        "pairs_requested": requested,
        "pairs_listed": None if pair_list is None else len(pair_list) + len(expanded or []) + len(by_direction or []),
        **({"pairs_by_direction": len(by_direction or []), "first_solve_models": first_models}
           if first_models is not None else {}),
        **({"anchors": list(plan[1])} if plan is not None else {}),
        "matching": "batched" if any(args[0] == BATCHED for _, _, args in commands)
        or (isinstance(matched, dict) and any(args[0] == BATCHED for args in recover)) else "colmap",
        "mean_reprojection_px": float(best.point_error_px.mean()) if len(best.points) else None,
        "observations_per_frame": float(np.mean([len(v[1]) for v in best.observations.values()])),
    }
    best.save(work / "sfm.npz")
    stamp.write_text(fingerprint)
    if progress:
        progress(1.0, "Camera poses solved")
    return best
