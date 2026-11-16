"""Chosen-segment reconstruction: observation dataset -> registered views -> metric model.

Steps, each leaving its artefacts in the output folder:

1. ``sfm``      camera poses relative to the chosen segment (segment-only SfM, RGB); for an object that
                stood still while the phone walked round it, poses of the whole static scene (stationary.py)
2. ``scale``    metres per SfM unit from the depth sensor (the only use of sensor depth)
3. ``verify``   silhouette consensus: which registered views agree; coarse visual hull
4. ``hull``     fine visual hull of the trusted views: the outline evidence, an outer bound
5. ``stereo``   photo-consistent depth from the RGB views carves the hull where it is measured
6. ``mesh``     surface extraction, support of every vertex, removal of never-seen surface
7. ``colour``   robust per-vertex colour from the views that see each vertex
8. ``export``   GLB (metres, Y-up), PLY (metres), STL (millimetres), previews, report

Why this split of the sensors: RGB at 1920 px resolves about 0.15 mm on an object 20 cm
away, the depth sensor is 320 px wide and several millimetres off per pixel there. So RGB
decides shape (poses, outlines, stereo) and the depth sensor decides the unit.
docs/RECONSTRUCTION.md has the measurements behind each choice.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from ...tools import Cancelled
from . import color as C, export as X, hull as H, mvs as M, preview, scale as S, sfm as F
from . import affinegs, attitude, board as B, room as R, silhouette, stationary, support, verify, volume as V
from .dataset import Observations, segment_value
from .errors import NotReconstructable

SCHEMA = "scanforge-reconstruction-v1"
SUPPORT_CLASSES = {"unobserved": 0, "silhouette": 1, "stereo": 2, "learned": 4}


@dataclass(frozen=True)
class ReconConfig:
    segment: str = "focus"
    sfm: F.SfmConfig = field(default_factory=F.SfmConfig)
    mvs: M.MvsConfig = field(default_factory=M.MvsConfig)
    affinegs: affinegs.AffineGSConfig = field(default_factory=affinegs.AffineGSConfig)
    board: B.BoardConfig = field(default_factory=B.BoardConfig)      # a printed board in view (board.py)
    # pose source (stationary.py): the phone's gyro decides and checks. Measured: the phone turns 0-8 deg while an
    # object is turned in the hand and 155-161 deg on a walk round one; sound scene poses differ from the gyro by
    # 0.2-0.3 deg between frames and 1.5-2.3 deg in tilt (1-2 deg of that a fixed camera-to-sensor rotation), wrong
    # ones by 5 and 49.
    walk_min_turn_deg: float = 30.0     # phone rotation from which the capture may be a walk round a standing object
    gyro_max_step_deg: float = 1.0      # scene poses against the gyro, consecutive frames (median), above which they are not used
    gyro_max_tilt_deg: float = 8.0      # ... and in tilt over the whole recording (median)
    gyro_min_coverage: float = 0.8      # share of the working frames, and of the scene's poses, that must carry an attitude
    # A solve of scene and object together that the gyro rejects is not always a wrong solve: when the object was
    # turned in the hand it is the object's own solve with a few points of the room attached while the object lay
    # still (measured on a real capture: 287 of 292 views, 10,630 of 12,259 points on the object, rotations 0.2 deg
    # off the gyro while it lay there and 8.7 deg once it was turned). With at least this share of its points on the
    # object, its views that were posed from the object (not from the room alone) can be handed on as the object's
    # solve instead of solving the same frames a second time; the outlines judge it like any other, and only if they
    # refuse is the object solved from its own pixels alone. Off (0) until a ground-truth comparison of the two
    # routes exists: it saves a pose solve, and a wrong model is too high a price for ten minutes.
    scene_object_share: float = 0.0     # e.g. 0.5 to reuse; 0 switches the reuse off
    # A scene solve that agrees with the gyro shows where the camera was, not that the object stood still. Its own
    # tracks show that: points on a standing object are followed over as many views as the room's (measured 3.5 and
    # 3.6 times as many), points on an object turned in the hand over far fewer (0.19 times). Below this ratio of the
    # median track spans the object is taken to have moved and is posed from its own pixels.
    scene_min_track_ratio: float = 0.5
    # When the object moved in a room whose solve is sound, points of that solve that were followed through most
    # of the recording and lie on the focus label are the room, not the object; they can be taken out of the label
    # before the object is posed from its own pixels (stationary.StaticOnFocus). Off: measured against true labels
    # it removes only part of an identical neighbour (focus pixels on other things: 26 % -> 16 % at the 90th
    # percentile), and on a capture where the object itself lay still for most of the recording the same rule
    # would erase the object (89 % of it), which only the track test above keeps from happening.
    clean_static_focus: bool = False
    # The same aim by another test, which needs the object's own solve as well: stretch by stretch, do the room's
    # cameras or the object's explain a point that the room's solve followed on the focus label? What is the
    # room's is taken out of the label and the object is solved once more (stationary.RoomOnFocus, clean_focus).
    # Detection measured on ground truth (91 % of an absorbed look-alike's pixels at 98 % precision, controls
    # untouched); off until the model that results has been measured.
    room_on_focus: bool = False
    # Views that the outline consensus drops are registered a second time against the model of the views it
    # trusts (sfm.continue_solve), and are kept if the consensus then trusts more views than before. Measured
    # against truth on the printed fixture whose last hold had been attached 125 deg off: 166 -> 264 views
    # trusted, pose error 1.52 -> 0.66 mm, F-score at 1 mm 0.686 -> 0.756. From this many dropped views.
    second_pass: bool = True
    # In views without a tracked hand the uncertain band round the object is turned back into the outline it was
    # made from, for carving, instead of abstaining (carving_labels has the measurement: an outline-only model
    # 4.33 -> 2.0 mm from truth; the two real standing ducks 1.70 -> 0.59 and 1.50 -> 0.60 mm from the reference).
    split_outline_band: bool = True
    # For an object posed from its own pixels: place the camera in the room as well, from whatever stands still
    # behind and around the object (a sparse solve of the background label, checked against the gyro; room.py),
    # and record what the two solves say together: when the object lay still and when it was turned, by rotation
    # and by position, the scale the room gives, and views whose pose jumps against the object's path in the room.
    # A record for now: nothing is taken from it yet, and a failure of this step is noted, never the scan's.
    background_reference: bool = True
    outline_band_px: float = 8.0        # the tracker's no_hand_band_px: the band's half-width in tracking pixels
    second_pass_min_views: int = 10
    # view consensus (coarse)
    coarse_grid: int = 200              # voxels across the search cube while checking views
    hull_width: int = 960               # label maps are reduced to this width for carving
    # Scene poses are refused for the object when its surface points' box is more than this many times the size
    # the views show (check_views). A compact object's box is 1.5 to 2 times its size by construction
    # (verify.object_bounds: 1.5 times the 98 % radius, both ways).
    scene_max_spread: float = 4.0
    hull_tolerance: float = 0.1         # share of views allowed to contradict a voxel, first round
    hull_final_tolerance: float = 0.04  # ... among the trusted views
    # The outline shape that becomes the model (step 4) gets a vote of its own. The consensus's allowance (4 % of
    # the views may see a voxel outside the outline, and only more than 1 px outside counts) is made for judging
    # views; as the model's shape it stands outside the object: against truth the voxels 1 to 2 mm outside the
    # object are contradicted by a median of 3 to 4 % of the views, by 2 to 3 px, and so survive. Measured
    # 2026-11-14 with 2 % and no margin, outline shape alone: three ground-truth runs 1.94 / 1.54 / 2.23 mm ->
    # 0.68 / 0.66 / 1.10 mm outside truth in the median and F-score at 1 mm 0.29 / 0.21 / 0.20 -> 0.61 / 0.41 /
    # 0.50, with more of the surface cut more than 0.3 mm into truth (0.5 -> 6.9 %, 21.7 -> 25.3 %, 0 -> 1.5 %);
    # the two real ducks +3.3 % and +3.7 % of the reference duck's size -> +0.9 % and +0.5 %, reference to model
    # 0.69 / 2.68 mm -> 0.55 / 2.25 mm and 0.91 / 2.92 -> 0.54 / 1.96 mm (median / 90 %). With 1 % the real
    # ducks are carved too small (-0.4 %, -1.2 %). The views trusted do not change: the consensus keeps its own
    # vote. On since 2026-11-16: the reference duck was ruled out as ground truth (a phone scan built from the same
    # standing recordings), so the user judged the real ducks' models by eye; with this the standing duck was the
    # cleanest and best overall (outline shape, stereo refused), and with stereo_keep_outline the in-hand duck was
    # the best of five methods. The ground-truth suites were about neutral (regression-v4t, generality-v4t-*).
    tight_outline: bool = True
    tight_outline_tolerance: float = 0.02
    tight_outline_margin_px: int = 0
    min_view_iou: float = 0.8
    refine_outlines: bool = False       # resection of each view on its outline (silhouette.py)
    low_coverage: float = 0.35          # share of viewing directions below which the views cannot vouch for each other
    sensor_alarm_mm: float = 8.0        # median |sensor depth - model| per view that sound models stay below
    sensor_refuse_mm: float = 20.0      # ... and a distance that no sensor noise explains
    sensor_reference_m: float = 0.2     # object distance at which those two were measured; they scale beyond it
    # surface
    grid: int = 320                     # voxels across the object's own box
    min_voxel: float = 0.00025
    max_voxel: float = 0.002
    use_stereo: bool = True
    stereo_truncation: float = 0.003
    stereo_behind: float = 0.001        # how far behind a measured surface a view still claims solid (thin parts)
    stereo_min_views: int = 3           # views that must agree before stereo moves or certifies the surface
    stereo_sampling: str = "inverse_depth"  # edge-aware subpixel depth; "nearest" for controlled comparisons
    stereo_max_outline_loss: float = 0.05   # bound on median loss and p90 of paired per-view losses
    # Dense stereo for an object turned in the hand: every trusted view (up to ``stereo_dense_views``) instead of
    # 120 spread as far apart as possible, each compared with its neighbours in time (MvsConfig.partners). On
    # the first real hand-turned duck the spread views were 15 deg apart, 90 % of their depth was noise and 10 %
    # of each view was kept; with this, 18 %, and the model went from 0.66 / 2.17 mm to 0.53 / 1.58 mm
    # (reference -> model, median / p90) and from 2.0 % too large to 0.3 % too small, for twice the stereo time
    # (59 instead of 30 minutes). The denser depth needs a view to claim solid space further behind its surface
    # (``stereo_dense_behind``): with 1 mm the merge carved the pose solve's own surface points out of the model
    # (41 % of them more than 0.5 mm outside; 29 % with 3 mm, 12 % for the outline shape alone) and the outline
    # guard refused it. Off until the ground-truth suite has run with it.
    stereo_dense: bool = False
    stereo_dense_views: int = 300
    stereo_dense_behind: float = 0.003
    stereo_dense_min_views: int = 3
    # Keep stereo where it keeps the outlines, instead of all-or-nothing. Since the uncertain band became outline
    # again (2026-11-12) the guard above refused stereo on every real standing duck: a group of farther views read
    # 2-3 mm too deep between the solve's points (they agree with those points to 0.3 mm, so the poses are sound),
    # neighbouring views agree on that wrong surface, and the merge lowered the duck's head by 6.6 mm. No vote
    # can tell such errors from a true concavity; the outlines can: a concavity keeps its rim in every view.
    # With this, removed hull voxels that take a pixel of the object's label out of any non-guard trusted view's
    # outline are put back (volume.keep_outline), views claim solid space as far behind their surface as in front
    # (3 mm: with 1 mm and depth noise the merge leans to free space), the guard then judges the kept result on
    # its own views, and the guard's verdict BEFORE the restore still counts as "stereo contradicts the outlines"
    # for the pose refusal. CPU replay on saved depth (anyobject-20261112/fusion/CONCLUSION.md): standing duck
    # accepted, height kept (108.1 vs hull 108.5 mm; plain stereo 101.9), 14 % of the hull removed (unverified);
    # in-hand duck 0.55 -> 0.51 mm to the reference; a synthetic block's hidden well, slot and dent still carved
    # and its 2 mm fin kept. Judged by eye on 2026-11-16 (no valid ground truth for the real ducks): for the duck
    # turned in the hand (object poses) it gave the best model of five methods; for the standing ducks (scene
    # poses) it gave the most correct overall shape but a rough, pitted surface, and the user preferred the clean
    # outline shape. Four CPU attempts to clean it (anyobject-20261112/fusion/clean/) stayed between the two: the
    # far views' 2-3 mm error is in the depth itself. So it applies to object poses only; standing objects keep
    # the guard's all-or-nothing verdict. Ground-truth suites: about neutral (generality-v6k-key, regression-v6k).
    stereo_keep_outline: bool = True
    smooth_voxels: float = 0.8          # blur of the field before meshing (removes voxel stairs, not detail)
    min_support_views: int = 2          # a face needs this many views that see it as the segment
    max_unobserved_fraction: float = 0.02   # above this the never-seen surface is cut away instead of delivered


def keeps_outline(config: ReconConfig, pose_source: dict) -> bool:
    """Whether stereo is kept where it keeps the outlines (``stereo_keep_outline``): only for an object posed from
    its own pixels (turned in the hand). A standing object posed from the room keeps the all-or-nothing guard."""
    return bool(config.stereo_keep_outline) and pose_source.get("used") == "object"


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")


def carving_labels(labels: np.ndarray, segment: int, band_px: float) -> np.ndarray:
    """The label map as the outline shape should read it: in a view without a tracked hand, the
    uncertain band round the segment turned back into the outline it was made from.

    In a frame in which no hand is tracked, segmentation marks every pixel within 8 tracking
    pixels of the object's outline, inside and outside, as uncertain (``labels.widen_uncertain``,
    called exactly when the frame's hand mask is empty), and uncertain pixels abstain from
    carving. The outline shape then stands that far outside the object in every such view: 16 to
    17 px at 960 px width, measured, which is 4 mm at 30 cm. On a ground-truth recording posed
    exactly by a printed board the outline-only model was 4.33 mm from truth with the band
    abstaining, 2.01 mm with this function, and 2.08 mm with the true labels (what remains is
    what outlines seen from above cannot carve).

    The band's own geometry says where the outline was: every background pixel within the band's
    width of the object became uncertain, so an uncertain pixel farther than ``band_px`` from the
    nearest definite other pixel was object, and one nearer was not. That holds for a part
    thinner than the band too, which the band swallowed whole: its middle is still deeper than
    the band's width. (Splitting the band by which side is nearer would cut such a part off.)
    Against true labels this gives the tracked outline back: agreement 0.991.

    Left as they are: views with any occluder label (there the band was not made, and uncertain
    means that a hand may hide the object), and views without the segment or without anything
    else. Uncertain regions of another origin in a hand-free view (pixels where passes disagree)
    are read by the same rule: their rim next to definite background counts as background, the
    rest as the segment, which for carving is what abstaining did."""
    if (labels == 2).any():
        return labels
    band, mine = labels == 3, labels == segment
    other = ~(band | mine)
    if not band.any() or not mine.any() or not other.any():
        return labels
    depth = cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, 5)
    out = labels.copy()
    out[band & (depth > band_px)] = segment
    out[band & (depth <= band_px)] = 0
    return out


def tracking_width(obs: Observations) -> int:
    """Width of the images segmentation ran on (the band's 8 px are pixels of those), or the
    dataset's own width when it cannot be read."""
    for frame in getattr(obs, "frames", []):
        path = getattr(frame, "labels_tracking", None)
        if path is not None:
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                return int(image.shape[1])
    return int(obs.size[0])


def hull_views(obs: Observations, poses: dict, width: int, split_segment: int | None = None,
               band_px: float = 8.0) -> list[H.HullView]:
    """``band_px`` is the uncertain band's half-width in tracking pixels (the tracker's ``no_hand_band_px``)."""
    w, h = obs.size
    size = (w, h) if w <= width else (width, int(round(width * h / w)))
    K = obs.K_for(size)
    if split_segment is None:
        return [H.HullView(i, K, T, obs.labels(i, size)) for i, T in sorted(poses.items())]
    reach = band_px * size[0] / tracking_width(obs)
    hook = getattr(obs, "labels_hook", None)

    def read(i):
        # A hook that took pixels out of the segment (stationary.RoomOnFocus) made them uncertain; the band rule
        # would read them as a band and make them background or object again. The band is turned back on the
        # labels as they were, and what the hook took out stays uncertain.
        gone = hook.removed_pixels(i, size) if hasattr(hook, "removed_pixels") else None
        if gone is None:
            return carving_labels(obs.labels(i, size), split_segment, reach)
        labels = carving_labels(hook.plain(i, size), split_segment, reach).copy()
        labels[gone] = 3
        return labels

    return [H.HullView(i, K, T, read(i)) for i, T in sorted(poses.items())]


def guess_up(vertices: np.ndarray) -> np.ndarray:
    """A display orientation only: the longest principal axis, pointing away from the broader end
    (things usually stand on their broad side). A hand-held object has no measured up."""
    centred = vertices - vertices.mean(axis=0)
    _, _, axes = np.linalg.svd(centred[:: max(1, len(centred) // 20000)], full_matrices=False)
    axis = axes[0]
    along = centred @ axis
    across = np.linalg.norm(centred - along[:, None] * axis, axis=1)
    low, high = along < np.percentile(along, 25), along > np.percentile(along, 75)
    return axis if across[low].mean() >= across[high].mean() else -axis


def reconstruct(obs: Observations, out: Path, config: ReconConfig | None = None, *, progress=None,
                cancel=None, reuse_sfm: bool = True) -> dict:
    """Run every step; returns the report (also written to ``out/report.json``).

    A capture posed from the whole static scene that is refused at ANY later step (not only by the
    outline consensus: also when the depth sensor or stereo object) is given its second chance:
    the object is solved from its own pixels and everything is built again. Measured on a
    ground-truth capture of an object turned in the hand while the phone moved 30 deg: the scene's
    poses passed the gyro and the outline consensus, and the model was 84 mm from the depth sensor."""
    state: dict = {}
    began = time.monotonic()
    try:
        return _reconstruct(obs, out, config, progress=progress, cancel=cancel, reuse_sfm=reuse_sfm, state=state)
    except NotReconstructable as exc:
        source = state.get("pose_source") or {}
        if source.get("used") != "scene":
            raise
        retry = stationary.outlines_rejected(source, exc)
        retry["scene"]["attempt_s"] = round(time.monotonic() - began, 1)      # the report's timings are the second attempt's
        try:
            return _reconstruct(obs, out, config, progress=progress, cancel=cancel, reuse_sfm=reuse_sfm, state={},
                                forced=retry)
        except NotReconstructable as second:
            raise stationary.refused(second, retry) from second


def _reconstruct(obs: Observations, out: Path, config: ReconConfig | None = None, *, progress=None,
                 cancel=None, reuse_sfm: bool = True, state: dict | None = None, forced: dict | None = None) -> dict:
    """One attempt. ``state`` receives the pose source that was used; ``forced`` is the pose-source
    record of a second attempt, which solves the object from its own pixels without asking again."""
    config = config or ReconConfig()
    state = {} if state is None else state
    segment = segment_value(config.segment)
    if segment == 0:        # the static scene is open, not an object with an outline: its own method
        from . import scene

        return scene.reconstruct_scene(obs, out, config, progress=progress, cancel=cancel, reuse_sfm=reuse_sfm)
    if segment == 2:
        raise NotReconstructable("The occluder (usually a hand) changes its shape while it moves, so its views do not "
                                 "show one rigid shape and no model can be built from them. Choose the focus object, "
                                 "or the background for a scene the phone walked around.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    timings, started = {}, time.monotonic()

    def tick(fraction, text):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if progress:
            progress(fraction, text)

    def timed(name):
        timings[name] = round(timings.get(name, 0.0) + time.monotonic() - started - sum(timings.values()), 2)

    # 1. poses ---------------------------------------------------------------------------
    # Turned in the hand, the object is posed from its own pixels. Standing still while the phone
    # walks round it, it is one rigid body with the room and is posed from both; the phone's gyro
    # says which to try and checks the scene's poses (stationary.py).
    solve = dict(cancel=cancel, reuse=reuse_sfm, progress=lambda f, t: tick(0.5 * f, t))
    # A printed board in view poses the camera on its own (board.py). It is looked for first, because
    # it also serves an object whose own pixels cannot pose it.
    found = None
    if config.board.enabled and all(hasattr(obs, name) for name in ("usable", "image")):    # a dataset with images to look at
        tick(0.0, "Looking for a printed board")
        found = B.find(obs, F.select_frames(obs, segment, config.sfm), attitude.camera_rotations(obs), config.board,
                       cancel=cancel)
    try:
        if forced is not None:
            try:
                sfm, pose_source = stationary.object_poses(obs, segment, out / "sfm", config, **solve), forced
                sfm = stationary.clean_focus(obs, segment, sfm, out / "sfm", config, pose_source, **solve)
            except NotReconstructable as exc:
                raise stationary.refused(exc, forced) from exc
        else:
            sfm, pose_source = stationary.solve_poses(obs, segment, out / "sfm", config, **solve)
    except NotReconstructable as exc:
        if found is None:
            raise
        sfm, pose_source = B.without_object(obs, segment, found, config.board, str(exc))
    else:
        if found is not None:
            sfm, taken = B.with_object(obs, sfm, found, config.board)
            pose_source = {**pose_source, "board": taken}
    state["pose_source"] = pose_source
    timed("sfm")

    split = segment if config.split_outline_band else None

    def check_views(sfm, own_pixels: bool):
        """Scale (step 2) and outline consensus (step 3) of one pose solve."""
        tick(0.5, "Measuring the scale")
        from_board = (pose_source.get("board") or {}).get("metres_per_unit")
        if from_board:
            # The board's printed size is the unit; the depth sensor's figure is kept beside it as a check.
            try:
                sensor = S.metric_scale(obs, sfm)["metres_per_unit"] if pose_source["used"] != "board" else None
            except NotReconstructable:
                sensor = None
            metric = {"metres_per_unit": float(from_board), "relative_mad": None,
                      "source": "the printed board's known size (similarity between the board's and the object's cameras)",
                      "depth_sensor_metres_per_unit": sensor,
                      "ratio_to_depth_sensor": float(from_board) / sensor if sensor else None}
        else:
            metric = S.metric_scale(obs, sfm)
        sfm_m = S.apply_scale(sfm, metric["metres_per_unit"])
        timed("scale")
        tick(0.52, "Checking the views against each other")
        lo, hi = verify.object_bounds(sfm_m.points)
        views = hull_views(obs, sfm_m.poses, config.hull_width, split, config.outline_band_px)
        if pose_source["used"] == "scene" and len(sfm_m.points):
            # Poses of the room hold the object's surface points together only if the object stood in the room.
            # Points of an object that was carried about are triangulated wherever their short tracks happen to
            # meet: on the suite's set-down recording (turned in the hand, put down, picked up again; the track
            # test let it pass with 0.6 against a limit of 0.5) they were spread over 3.2 m for an object 0.1 m
            # across, and carving a box of that size stopped the run. The views themselves say how large the
            # object is.
            shown = verify.apparent_size(views, np.median(sfm_m.points, axis=0), segment)
            spread = float((hi - lo).max())
            pose_source["object_spread"] = {"points_box_m": spread, "shown_size_m": shown}
            if shown is not None and spread > config.scene_max_spread * shown:
                raise NotReconstructable(
                    f"under the scene's poses the object's surface points are spread over {spread:.2f} m, and the views "
                    f"show an object about {shown:.2f} m across: it did not stand still in the room")
        # The box is never carved finer than the grid allows (hull.carve refuses above 6e8 voxels).
        coarse = max(float(np.clip((hi - lo).max() / config.coarse_grid, config.min_voxel, config.max_voxel)),
                     float((hi - lo).max()) / 800)
        kwargs = dict(voxel=coarse, segment=segment, tolerance=config.hull_tolerance,
                      final_tolerance=config.hull_final_tolerance, min_iou=config.min_view_iou)
        try:
            agreed = verify.consensus(views, lo, hi, **kwargs)
        except NotReconstructable as exc:
            if not own_pixels:
                raise
            # Measured on a ground-truth fixture: views of a smooth, shiny or symmetric object can all
            # register and still be wrong, because its only image features slide along rings and outlines.
            raise NotReconstructable(
                f"{exc}. This happens when the object shows too little stable surface detail (smooth, shiny or "
                "symmetric shapes). A few removable, irregular marks on all sides (stickers, tape with pen "
                "strokes) and a full turn of the object make it scannable.") from exc
        return metric, sfm_m, lo, hi, coarse, views, kwargs, agreed

    try:
        checked = check_views(sfm, pose_source["used"] == "object")
    except NotReconstructable as exc:
        if pose_source["used"] != "scene" and not pose_source.get("reused_scene"):
            raise
        # The scene's poses agree with the gyro, and the object's outlines (or its depth) do not fit
        # them: the object moved in the room after all. Its own pixels are the only pose source left.
        pose_source = state["pose_source"] = stationary.outlines_rejected(pose_source, exc)
        try:
            sfm = stationary.object_poses(obs, segment, out / "sfm", config, **solve)
            sfm = stationary.clean_focus(obs, segment, sfm, out / "sfm", config, pose_source, **solve)
            pose_source.pop("board", None)                  # the board's relation and scale belonged to the other solve
            if found is not None:
                sfm, taken = B.with_object(obs, sfm, found, config.board)
                pose_source["board"] = taken
            state["pose_source"] = pose_source
            timed("sfm")
            checked = check_views(sfm, True)
        except NotReconstructable as second:
            raise stationary.refused(second, pose_source) from second
    metric, sfm_m, lo, hi, coarse, views, kwargs, agreed = checked
    lost = len(sfm.poses) - len(agreed.trusted)
    board_poses = bool((pose_source.get("board") or {}).get("used"))
    if config.second_pass and pose_source["used"] == "object" and not board_poses \
            and lost >= config.second_pass_min_views:
        # A run of views attached wrongly (typically after a regrip) is registered again against the trusted
        # views' model; the consensus judges the result. It is taken only if every view that was trusted is
        # still trusted and more are: views won at the price of others are another shape, not a better one.
        timed("verify")
        record = {"trusted_before": len(agreed.trusted), "dropped": lost, "adopted": False}
        try:
            again = F.continue_solve(out / "sfm", sfm, agreed.trusted, config=config.sfm, cancel=cancel,
                                     progress=lambda f, t: tick(0.52 + 0.04 * f, t))
            timed("sfm")
            if again is not None:
                record.update(again.stats["second_pass"])
                rechecked = check_views(again, True)
                after = set(rechecked[-1].trusted)
                record["trusted_after"] = len(after)
                record["trusted_lost"] = len(set(agreed.trusted) - after)
                if not record["trusted_lost"] and len(after) > len(agreed.trusted):
                    sfm, record["adopted"] = again, True
                    metric, sfm_m, lo, hi, coarse, views, kwargs, agreed = rechecked
        except NotReconstructable as exc:
            record["refused"] = str(exc)
        pose_source = state["pose_source"] = {**pose_source, "second_pass": record}
        timed("verify")
    if config.background_reference and pose_source["used"] == "object" and hasattr(obs, "by_id"):
        tick(0.57, "Placing the camera in the room")
        entry = {}
        try:
            track, entry["track"] = R.background_track(obs, sorted(sfm.poses), attitude.camera_rotations(obs),
                                                       out / "sfm" / "room", cancel=cancel, reuse=reuse_sfm)
            if track is not None:
                stamps = {f.id: getattr(f, "t", None) for f in obs.frames}
                entry["relation"] = R.relate(sfm.poses, track, stamps, object_metres_per_unit=metric["metres_per_unit"],
                                             object_centre=np.median(sfm.points, axis=0))["summary"]
        except Cancelled:
            raise
        except Exception as exc:                             # a record only: it must not cost the model
            entry["failed"] = f"{type(exc).__name__}: {exc}"
        pose_source = state["pose_source"] = {**pose_source, "background": entry}
        timed("room")
    poses = dict(sfm_m.poses)
    standing = pose_source["used"] == "scene"               # the model's frame is the room's
    outline = None
    if config.refine_outlines:
        tick(0.58, "Aligning the views to the outline")
        good = sfm_m.point_error_px <= 2.0
        features = {i: (sfm_m.points[idx[good[idx]]], xy[good[idx]]) for i, (xy, idx) in sfm_m.observations.items()}
        shape_v, shape_f = agreed.hull.mesh(agreed.tolerance)
        refined = silhouette.refine_poses(views, shape_v, shape_f, segment=segment, features=features,
                                          feature_K=sfm_m.K)
        poses = refined["poses"]
        views = hull_views(obs, poses, config.hull_width, split, config.outline_band_px)
        before = agreed.summary()
        agreed = verify.consensus(views, lo, hi, **kwargs)
        moved = np.array(list(refined["rotation_deg"].values()) or [0.0])
        outline = {"views_moved": int(len(refined["rotation_deg"])), "rotation_deg_median": float(np.median(moved)),
                   "rotation_deg_p90": float(np.percentile(moved, 90)),
                   "trusted_before": before["trusted"], "trusted_iou_before": before["trusted_iou"]}
    trusted = {i: poses[i] for i in agreed.trusted}
    trusted_views = [v for v in views if v.id in trusted]
    # Directions are measured about the object's middle, not the SfM origin.
    middle = np.median(sfm_m.points, axis=0)
    shift = np.eye(4)
    shift[:3, 3] = middle
    coverage = verify.view_coverage({i: T @ shift for i, T in trusted.items()})
    timed("verify")

    # 4. fine hull -----------------------------------------------------------------------
    tick(0.62, "Carving the outline shape")
    occupied = agreed.hull.occupied(agreed.tolerance)
    cells = np.argwhere(occupied)
    pad = 4 * coarse
    lo = agreed.hull.origin + cells.min(axis=0) * coarse - pad
    hi = agreed.hull.origin + cells.max(axis=0) * coarse + pad
    voxel = max(float(np.clip((hi - lo).max() / config.grid, config.min_voxel, config.max_voxel)), float((hi - lo).max()) / 800)
    if config.tight_outline:
        fine = H.carve(trusted_views, lo, hi, voxel=voxel, segment=segment, margin_px=config.tight_outline_margin_px)
        occupied = fine.occupied(min(config.tight_outline_tolerance, agreed.tolerance))
    else:
        fine = H.carve(trusted_views, lo, hi, voxel=voxel, segment=segment)
        occupied = fine.occupied(agreed.tolerance)
    timed("hull")

    # 5. stereo --------------------------------------------------------------------------
    # Stereo picks its views and its depth range from the solve's surface points; a solve made by the
    # board alone has none (and an object that could not be posed from its own pixels has little for
    # stereo to match anyway).
    use_stereo = config.use_stereo and pose_source["used"] != "board"
    dense = config.stereo_dense and pose_source["used"] == "object"
    mvs_config = replace(config.mvs, max_views=config.stereo_dense_views, partners="time") if dense else config.mvs
    behind = config.stereo_dense_behind if dense else config.stereo_behind
    min_views = config.stereo_dense_min_views if dense else config.stereo_min_views
    truncation = config.stereo_truncation if use_stereo else 6 * voxel
    keep_outline = keeps_outline(config, pose_source)
    if keep_outline:
        behind = max(behind, truncation)
    field_ = hull_sdf = V.hull_field(occupied, voxel, truncation)
    fused, stereo, notes = None, {"used": False}, []
    stereo_views = []
    if pose_source["used"] == "board":
        notes.append("The object was posed by the printed board alone, on the assumption that it is rigid to the board; "
                     "its surface is bounded by outlines only, so flat and hollow parts can bulge.")
    if use_stereo:
        # Stereo refines the outline shape; without it the model is still valid, only less exact.
        try:
            stereo_views = M.run_mvs(obs, sfm_m, trusted, segment, out / "mvs", config=mvs_config, cancel=cancel,
                                     progress=lambda f, t: tick(0.64 + 0.2 * f, t))
        except NotReconstructable as exc:
            stereo_views = []
            notes.append(f"No stereo depth ({exc}); the surface is bounded by outlines only.")
        stereo_views = [v for v in stereo_views if (v.depth > 0).any()]
        if stereo_views:
            dviews = [V.DepthView(v.id, v.K, v.T_CO, v.depth, v.depth > 0) for v in stereo_views]
            fused = V.integrate(dviews, lo, hi, voxel=voxel, truncation=truncation, behind=behind,
                                sampling=config.stereo_sampling)
            field_, _ = V.carve_with(fused, hull_sdf, min_views=min_views)
            fill = [float((v.depth > 0).sum() / max(1, v.mask.sum())) for v in stereo_views]
            stereo = {"used": True, "views": len(stereo_views), "fill_median": float(np.median(fill)),
                      "fill_p10": float(np.percentile(fill, 10)), "truncation_m": truncation,
                      "sampling": config.stereo_sampling, "partners": mvs_config.partners, "behind_m": behind,
                      "min_views": min_views}
        else:
            stereo = {"used": False, "views": 0}
            if not notes:
                notes.append("Stereo found no consistent depth; the surface is bounded by outlines only.")
    if fused is not None:
        # Stereo may only refine the outline shape. Depth maps of views whose poses are a little off
        # each other vote free space where the object is; on a stationary capture that carved an
        # 80 mm object down to a 12 mm flake although the views agreed on its outline.
        hull_v, hull_f = V.extract_mesh(hull_sdf, lo, voxel, smooth=config.smooth_voxels)
        before_scores = verify.outline_scores(hull_v, hull_f, trusted_views, segment)
        before = float(np.nanmedian([s["iou"] for s in before_scores.values()]))
        try:
            carved_v, carved_f = V.extract_mesh(field_, lo, voxel, smooth=config.smooth_voxels)
            after_scores = verify.outline_scores(carved_v, carved_f, trusted_views, segment)
            after = float(np.nanmedian([s["iou"] for s in after_scores.values()]))
            losses = np.array([s["iou"] - after_scores[i]["iou"] for i, s in before_scores.items()])
            p90_loss = float(np.percentile(losses, 90)) if len(losses) and np.isfinite(losses).all() else 1.0
        except NotReconstructable:
            after, p90_loss = 0.0, 1.0
        # A median alone hides damage confined to one side: most views may improve
        # while stereo erases a feature visible from a smaller group of viewpoints.
        stereo["outline_iou"] = {"hull": before, "with_stereo": after, "paired_loss_p90": p90_loss,
                                 "views": len(before_scores)}
        guard_ids = set(before_scores)
        others = [v for v in trusted_views if v.id not in guard_ids]
        if config.stereo_keep_outline and not keep_outline:
            stereo["kept_outline"] = {"skipped": "standing object (scene poses): stereo is used whole or not at all"}
        elif keep_outline and not others:
            # Every trusted view is a guard view (short captures): nothing would judge the restore independently.
            stereo["kept_outline"] = {"skipped": "every trusted view is one of the guard's views"}
        elif keep_outline:
            # The unrestored verdict stays the pose alarm: poses a few degrees off still pass once the outline is
            # restored (replayed: 3 deg, 2 mm), but plain stereo contradicts the outlines there.
            stereo["contradicted"] = not (after >= before - config.stereo_max_outline_loss
                                          and p90_loss <= config.stereo_max_outline_loss)
            field_, kept = V.keep_outline(field_, hull_sdf, lo, voxel, others, segment, cancel=cancel)
            try:
                kept_v, kept_f = V.extract_mesh(field_, lo, voxel, smooth=config.smooth_voxels)
                kept_scores = verify.outline_scores(kept_v, kept_f, trusted_views, segment)
                after = float(np.nanmedian([s["iou"] for s in kept_scores.values()]))
                losses = np.array([s["iou"] - kept_scores[i]["iou"] for i, s in before_scores.items()])
                p90_loss = float(np.percentile(losses, 90)) if len(losses) and np.isfinite(losses).all() else 1.0
            except NotReconstructable:
                after, p90_loss = 0.0, 1.0
            kept.update(with_stereo=after, paired_loss_p90=p90_loss)
            stereo["kept_outline"] = kept
            stereo["behind_m"] = behind
        if not (after >= before - config.stereo_max_outline_loss
                and p90_loss <= config.stereo_max_outline_loss):
            field_, fused = hull_sdf, None
            stereo["used"] = False
            notes.append(f"Stereo depth contradicted the outlines (agreement {before:.2f} -> {after:.2f}, "
                         f"per-view loss p90 {p90_loss:.2f}) and was not "
                         "used; the camera poses are probably less exact than the outline check alone shows. The "
                         "surface is bounded by outlines only.")
    timed("stereo")

    # Keep the AffineGS proposal separate from measured stereo until its guards pass.
    field_, learned_volume, learned_changed, learned = affinegs.refine(
        obs, stereo_views, trusted_views, field_, fused, lo, hi, voxel, config.affinegs,
        segment=segment, smooth=config.smooth_voxels, cancel=cancel,
        stereo_min_views=min_views,
        progress=lambda f, t: tick(0.84 + 0.015 * f, t))
    if config.affinegs.enabled:
        if learned["used"]:
            notes.append("AffineGS spatial rectification added learned surface support; it is a prediction, "
                         "not a stereo measurement or a guarantee of physical accuracy.")
        else:
            notes.append(f"AffineGS was not used ({learned.get('reason', 'no validated prior')}); "
                         "the accepted stereo/outline surface was retained.")
    timed("affinegs")

    # 6. mesh and support ----------------------------------------------------------------
    tick(0.86, "Building the surface")
    closed_v, closed_f = V.extract_mesh(field_, lo, voxel, smooth=config.smooth_voxels)
    counts = support.face_support(closed_v, closed_f, trusted_views, segment)
    seen = support.supported_faces(closed_v, closed_f, counts["seen"], min_views=config.min_support_views)
    import trimesh

    closed = trimesh.Trimesh(closed_v, closed_f, process=False)
    unobserved = float(closed.area_faces[~seen].sum() / closed.area)
    trimmed = unobserved > config.max_unobserved_fraction
    if trimmed:
        vertices, faces, _ = support.trim(closed_v, closed_f, seen)
        face_seen = np.ones(len(faces), bool)
    else:
        vertices, faces, face_seen = closed_v, closed_f, seen
    vertex_class = np.zeros(len(vertices), np.uint8)
    vertex_class[np.unique(faces[face_seen])] = SUPPORT_CLASSES["silhouette"]
    if learned_volume is not None:
        predicted = affinegs.learned_vertices(learned_volume, learned_changed, vertices, smooth=config.smooth_voxels)
        vertex_class[predicted & (vertex_class > 0)] = SUPPORT_CLASSES["learned"]
    if fused is not None:
        # "stereo": several views measured a surface at this vertex, not merely free space in front of it.
        measured = V.measured_vertices(fused, lo, voxel, vertices, min_views=min_views)
        vertex_class[measured & (vertex_class > 0)] = SUPPORT_CLASSES["stereo"]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.export(out / "surface_object.ply")                     # object frame, for evaluation and tools
    timed("mesh")

    # A model from wrong poses can pass the outline consensus when all views look from one side.
    # The depth sensor, useless for shape, still notices: such a model misses it by more than its noise.
    sensor = verify.sensor_agreement(obs, vertices, faces, trusted, segment)
    off = sensor["median_abs_mm"]
    # The sensor's error grows with distance; the limits were measured at about 0.2 m (sound models
    # 5-6 mm, wrong ones 11 and 52 mm) and are therefore a share of the distance, with that floor.
    far = max(1.0, (sensor["distance_m"] or 0.0) / config.sensor_reference_m)
    alarm_mm, refuse_mm = config.sensor_alarm_mm * far, config.sensor_refuse_mm * far
    sensor.update(alarm_mm=alarm_mm, refuse_mm=refuse_mm)
    alarm = off is not None and off > alarm_mm
    one_sided = coverage["sphere_fraction"] < config.low_coverage
    # With stereo_keep_outline, the verdict before the restore counts too (a restored shape can pass for poses that
    # are a few degrees off); a refusal after it counts as well.
    contradicted = stereo.get("contradicted", False) or ("outline_iou" in stereo and not stereo["used"])
    if off is None:
        notes.append("The depth sensor could not be compared with the model (too few usable depth pixels on the "
                     "object); the poses are checked by the outlines only.")
    # One objection is a warning. Two independent ones, or a sensor distance no noise explains, mean
    # the poses are wrong: measured cases are a feature-poor partial turn (11 mm, one-sided) and an
    # object-only solve of a stationary capture (52 mm, stereo contradicting the outlines).
    if alarm and (one_sided or contradicted or off > refuse_mm):
        reasons = [f"the depth sensor is a median {off:.0f} mm away from the reconstructed shape"]
        if contradicted:
            reasons.append("stereo depth contradicts the outlines")
        if one_sided:
            reasons.append(f"the views show the object from only {coverage['sphere_fraction']:.0%} of the directions "
                           "around it and cannot vouch for each other")
        advice = ("Walk all the way round the object at more than one height and keep it still; a patterned "
                  "surface under it gives the camera poses more to hold on to." if standing else
                  "Turn the object all the way round in the hand; if its surface is smooth, shiny or symmetric, add "
                  "a few removable irregular marks.")
        raise stationary.refused(NotReconstructable("The object could not be posed reliably: " + "; ".join(reasons)
                                                    + ". " + advice), pose_source)
    if alarm:
        notes.append(f"The depth sensor disagrees with the model by a median {sensor['median_abs_mm']:.0f} mm per view, "
                     "more than its noise usually explains; poses or shape may be wrong.")
    if standing:
        # Nobody looks at the side an object stands on. That is the capture style, not a fault of it.
        if not stereo["used"]:
            # The gyro checks the camera, the outlines the object. An object that turned about an axis of
            # symmetry while the phone walked passes both, and stereo finding nothing is its only trace.
            notes.append("The object is posed from the room it stood in, and stereo depth did not confirm its surface: "
                         "only its outlines say that it kept still while the phone moved. If it was turned during the "
                         "recording, parts that stand off its axis are missing and the colour is smeared.")
        notes.append(f"The object was posed as standing still while the phone moved round it: its underside and where it touched "
                     f"the surface below were never seen ({unobserved:.0%} of the outline shape's area) and are "
                     + ("left open in the model." if trimmed else "marked unobserved in the model.")
                     + " For the underside, record the object again lying on another side, or turned in the hand.")
    elif coverage["sphere_fraction"] < 0.6:
        notes.append(f"The views cover {coverage['sphere_fraction']:.0%} of the directions around the object (widest "
                     f"unseen cone {coverage['largest_gap_deg']:.0f} deg): sides nobody looked at are missing, and views "
                     "from one side check each other less well. Turn the object all the way round, including top and bottom.")

    # 7. colour --------------------------------------------------------------------------
    tick(0.9, "Colouring the model")
    colour = C.vertex_colors(obs, vertices, faces, trusted, segment=segment)
    timed("colour")

    # 8. export --------------------------------------------------------------------------
    tick(0.96, "Writing the model")
    # A standing object has a measured up: against gravity, which the phone's motion sensor knows in
    # every frame and the scene's poses carry into the model's frame.
    measured_up = attitude.up_direction(trusted, attitude.camera_rotations(obs, trusted)) if standing else None
    T_display = X.display_transform(vertices, up=guess_up(vertices) if measured_up is None else measured_up)
    exported = X.write_model(out, vertices, faces, colors=colour["rgb"], color_valid=colour["valid"],
                             support=vertex_class, T_display=T_display)
    shown = (vertices @ T_display[:3, :3].T) + T_display[:3, 3]
    cv2.imwrite(str(out / "preview.jpg"), preview.contact_sheet(shown, faces, size=320))
    ids = sorted(poses)
    np.savez_compressed(out / "registration.npz", frame_ids=np.array(ids), T_CO=np.stack([poses[i] for i in ids]),
                        trusted=np.array([i in trusted for i in ids]), K=sfm_m.K, size=np.array(sfm_m.size),
                        T_display=T_display)
    np.savez_compressed(out / "support.npz", vertex_class=vertex_class, colour_valid=colour["valid"],
                        colour_views=colour["views"])
    # Every deliverable with its size and hash, one flat table: the stage serves exactly these.
    files = dict(exported["files"])
    for name in ("preview.jpg", "surface_object.ply", "registration.npz", "support.npz"):
        data = (out / name).read_bytes()
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    timed("export")

    # A record of how the object and the phone moved against each other (rotation only): it tells an
    # object that lay still while the phone walked from one turned in the hand, per stretch of time.
    times = {f.id: getattr(f, "t", None) for f in getattr(obs, "frames", [])}
    pose_source = {**pose_source, "motion": attitude.motion_windows(poses, attitude.camera_rotations(obs, poses), times)}
    extent = np.ptp(shown, axis=0) * 1000
    report = {
        "schema": SCHEMA, "dataset_revision": obs.revision, "segment": config.segment,
        "config": asdict(config), "units": "m",
        "frames": {"object": ("the static scene's frame, in which the object is taken to have stood still (SfM gauge of scene and object "
                              "together, metres); poses in registration.npz map it to each camera" if standing else
                              "the segment's own frame (SfM gauge, metres); poses in registration.npz map it to each camera"),
                   "display": "object frame moved by registration.npz T_display (rigid); PLY/STL Z-up, GLB Y-up; "
                              + ("up is against gravity as the phone's motion sensor measured it" if measured_up is not None
                                 else "the up direction is a guess for display, not a measurement")},
        "pose_source": pose_source,
        "registration": {k: v for k, v in sfm.stats.items() if k != "config"},
        "scale": {k: v for k, v in metric.items() if k != "per_frame"},
        "consensus": agreed.summary(),
        "coverage": coverage,
        "outline_refinement": outline,
        "stereo": stereo,
        "affinegs": learned,
        "surface": {"voxel_m": voxel, "vertices": int(len(vertices)), "faces": int(len(faces)),
                    "extent_mm": extent.round(2).tolist(),
                    "unobserved_area_fraction": unobserved, "unobserved_removed": bool(trimmed),
                    "support_vertex_fraction": {name: float((vertex_class == value).mean())
                                                for name, value in SUPPORT_CLASSES.items()},
                    "watertight": bool(mesh.is_watertight),
                    "volume_cm3": float(mesh.volume * 1e6) if mesh.is_watertight else None},
        "colour": {k: v for k, v in colour["stats"].items() if k != "per_frame"},
        "files": files,
        "export_checks": exported["checks"],
        "sensor_check": sensor,
        "warnings": notes,
        "limits": [
            "Scale and all dimensions inherit the phone depth sensor's absolute calibration; no physical reference was measured.",
            "Silhouette-supported surface is an outer bound: flat and concave areas without stereo support can bulge by millimetres.",
            "Agreement figures compare the model with this capture's own masks; they are consistency, not accuracy.",
            "Learned support uses an adaptation of AffineGS spatial rectification, not its Gaussian optimizer; "
            "multi-view agreement and stereo validation cannot establish accuracy on an unmeasured concavity.",
        ],
        "timings_s": timings,
    }
    _json(out / "report.json", report)
    tick(1.0, "Model ready")
    return report
