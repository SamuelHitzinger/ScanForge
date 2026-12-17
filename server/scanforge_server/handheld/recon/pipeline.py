"""Chosen-segment reconstruction: observation dataset -> registered views -> metric model.

Steps, each leaving its artefacts in the output folder:

1. ``sfm``      camera poses relative to the chosen segment (segment-only SfM, RGB), with the
                whole static scene available as a fallback on a walk (stationary.py)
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
from . import attitude, stationary, support, verify, volume as V
from . import prior as PR
from . import components as MT
from . import part as PART
from .dataset import Observations, segment_value
from .errors import NotReconstructable

SCHEMA = "scanforge-reconstruction-v1"
SUPPORT_CLASSES = {"unobserved": 0, "silhouette": 1, "stereo": 2, "prior": PR.PRIOR_CLASS}   # values as in export.py


@dataclass(frozen=True)
class ReconConfig:
    segment: str = "focus"
    sfm: F.SfmConfig = field(default_factory=F.SfmConfig)
    mvs: M.MvsConfig = field(default_factory=M.MvsConfig)
    # pose source (stationary.py): the phone's gyro decides and checks. Measured: the phone turns 0-8 deg while an
    # object is turned in the hand and 155-161 deg on a walk round one; sound scene poses differ from the gyro by
    # 0.2-0.3 deg between frames and 1.5-2.3 deg in tilt (1-2 deg of that a fixed camera-to-sensor rotation), wrong
    # ones by 5 and 49.
    walk_min_turn_deg: float = 30.0     # phone rotation from which the capture may be a walk round a standing object
    # A walk round a standing object is first posed from the object's own pixels (the in-hand solve, anchor pairs),
    # and taken when those poses agree with the gyro; the scene solve below runs only when they do not, or when the
    # build with them is refused (stationary.object_first has the measurements: stereo 0.57 -> 0.21 mm off the
    # solve's points, 32 -> 11 min of pose solve on print 01_control). False: the scene first, as until 2026-12-15.
    standing_object_first: bool = True
    # If two block standard errors span more than 1% on either side of the scale
    # estimate, try the independent scene solve before committing to this geometry.
    # Measures repeatability across the recording, not absolute sensor calibration.
    standing_scale_max_se: float = 0.005
    gyro_max_step_deg: float = 1.0      # scene poses against the gyro, consecutive frames (median), above which they are not used
    gyro_max_tilt_deg: float = 8.0      # ... and in tilt over the whole recording (median)
    gyro_min_coverage: float = 0.8      # share of the working frames, and of the scene's poses, that must carry an attitude
    # Pairs the scene solve matches (sfm.SfmConfig.pairs). "gyro": the pairs whose viewing directions, from the
    # phone's attitude, lie under 45 deg apart, 28-32 % of all; on the two standing duck recordings the same poses
    # and model scores as all pairs (measured 2026-12-10, RECONSTRUCTION.md). The object's own solve keeps
    # ``sfm.pairs``: there the phone's rotation is not the camera's against the object.
    scene_pairs: str = "gyro"
    # Pairs the object's own solve matches (an object turned in the hand, or one whose scene solve was refused).
    # "anchors" (sfm.SfmConfig.pairs): 6-8 % of all pairs, chosen from time and from the matches themselves; on the
    # saved databases of fixture_b, turn_a and the duck in the hand the same poses as all pairs (measured 2026-12-11,
    # RECONSTRUCTION.md). A capture refused after such a solve is built once more from all pairs (``reconstruct``):
    # a reduced pair set can give a wrong solve that the later checks refuse, and all pairs may not.
    object_pairs: str = "anchors"
    # A scene solve that agrees with the gyro shows where the camera was, not that the object stood still. Its own
    # tracks show that: points on a standing object are followed over as many views as the room's (measured 3.5 and
    # 3.6 times as many), points on an object turned in the hand over far fewer (0.19 times). Below this ratio of the
    # median track spans the object is taken to have moved and is posed from its own pixels.
    scene_min_track_ratio: float = 0.5
    # The same aim by another test, which needs the object's own solve as well: stretch by stretch, do the room's
    # cameras or the object's explain a point that the room's solve followed on the focus label? What is the
    # room's is taken out of the label and the object is solved once more (stationary.RoomOnFocus, clean_focus).
    # Detection measured on ground truth (91 % of an absorbed look-alike's pixels at 98 % precision, controls
    # untouched). On since 2026-11-16: it acts only where a room solve passed the gyro and the object was still
    # posed from its own pixels (of the 15 generality recordings: both, setdown, co_motion). On `both` (an
    # identical block beside the target) pose ADD 0.97 -> 0.36 mm, surface median 0.82 -> 0.43 mm, completeness
    # 0.73 -> 0.33 mm, trusted views 120 -> 156; setdown (rests 40 % of the time) identical; co_motion still a
    # correct refusal. Its rules were set on these same recordings; no third recording has confirmed them.
    room_on_focus: bool = True
    # Views that the outline consensus drops are registered a second time against the model of the views it
    # trusts (sfm.continue_solve), and are kept if the consensus then trusts more views than before. Measured
    # against truth on the printed fixture whose last hold had been attached 125 deg off: 166 -> 264 views
    # trusted, pose error 1.52 -> 0.66 mm, F-score at 1 mm 0.686 -> 0.756. From this many dropped views.
    second_pass: bool = True
    # In views without a tracked hand the uncertain band round the object is turned back into the outline it was
    # made from, for carving, instead of abstaining (carving_labels has the measurement: an outline-only model
    # 4.33 -> 2.0 mm from truth; the two real standing ducks 1.70 -> 0.59 and 1.50 -> 0.60 mm from the reference).
    split_outline_band: bool = True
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
    stereo_behind: float = 0.001        # how far behind its surface a view claims solid in the pose alarm's plain carve
                                        # (and in the merge when stereo_keep_outline is off; thin parts)
    stereo_min_views: int = 3           # views that must agree before stereo moves or certifies the surface
    stereo_sampling: str = "inverse_depth"  # edge-aware subpixel depth; "nearest" for controlled comparisons
    stereo_max_outline_loss: float = 0.05   # bound on median loss and p90 of paired per-view losses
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
    # far views' 2-3 mm error is in the depth itself. Until 2026-11-17 it therefore applied to object poses only;
    # since then it applies to every pose route, and the depth's own quality decides (stereo_max_point_gap_mm).
    # Off since 2026-12-15: with standing objects posed from their own
    # pixels (standing_object_first) and stereo partners by viewing direction (mvs.partners), the restore put back
    # 26 % of what stereo carved and left seams and a filled crack. Composite print 01 against its CAD (rigid F@1,
    # grip excluded): standing 0.679 with the restore -> 0.728 without (similarity 0.878 -> 0.907; crack open, no
    # seams by eye), in hand 0.620 -> 0.636 (0.748 -> 0.781). Shape prior on or off made no difference (0.728/0.730).
    # data/experiments/quality-20261215 has the runs.
    stereo_keep_outline: bool = False
    # Stereo is used only when it agrees with the pose solve's own surface points (mvs.point_agreement: median
    # |stereo depth - point depth| at the pixels where the points are seen), for every pose route; above the limit
    # the model is the outline shape and report.stereo.refused says why (2026-11-17, data/experiments/
    # unify-stereo-20261117). Measured on every case with stereo: the 14 ground-truth runs with sound poses and labels
    # 0.19-0.58 mm (the standing camera_orbit 0.26; turn_a at 640 px 0.51, with true labels 0.58), the real ducks in
    # the hand 0.24 and 0.24, the three real standing duck recordings 0.85 / 1.09 / 1.44 (dark, glossy; cap8, baseline,
    # scan1), refused
    # captures with wrong poses 0.81-1.74 (fixture_a, fixture_smoke, co_motion), a look-alike in the label
    # (same_depth_distractor) 0.66 and, in an older run with wrong poses, 1.24.
    # The limit sits in the empty gap between 0.58 and 0.85 and is NOT set by truth: against truth, stereo kept where
    # it keeps the outlines beat the outline shape on every case (F@1 +0.07 to +0.35), and with a view-consistent error
    # injected into the depth it still did up to a reading of about 2.3 mm (fixture_b F@1 0.686 vs 0.668; camera_orbit
    # 0.710 vs 0.446 at 1.41 mm). The limit encodes the user's judgement by eye of 2026-11-16 that the standing ducks'
    # stereo models are rough and pitted and the outline shape better; it is the only evidence for it, from one object
    # in one light. With a limit of about 2 mm the standing ducks would get stereo; None turns the gate off.
    stereo_max_point_gap_mm: float | None = 0.7
    stereo_min_agreement_points: int = 200   # fewer distinct points with a stereo depth measure nothing: depth is used
    smooth_voxels: float = 0.8          # blur of the field before meshing (removes voxel stairs, not detail)
    min_support_views: int = 2          # a face needs this many views that see it as the segment
    max_unobserved_fraction: float = 0.02   # above this the never-seen surface is cut away instead of delivered
    # When never-seen surface is cut, unseen patches smaller than this share of the area stay (marked unobserved):
    # slits on steep surface the views' pixels missed (support.small_unseen). 0: every unseen face is cut.
    keep_unseen_patch_fraction: float = 0.0
    # Generative shape prior (prior.py: Hunyuan3D-Omni conditioned on one photo and the observed surface, in its own
    # environment, scripts/recon/install_shape_prior.sh). Measured surface is frozen; outline-only surface may be carved
    # <= 3 mm; surface no view saw is filled from the prior and marked support class "prior". On since 2026-11-17 at
    # the user's choice (judged best by eye on the real ducks; held-out photo agreement up on both). Without an
    # installation, or when it fails, the model is built without it and the report says why. ~5 min per scan.
    shape_prior: bool = True
    # How the prior's shape is merged (prior.MODES; all keep measured surface exactly and are checked by the outlines):
    #   "intersect" (default): the strict merge, then only what both it and the pipeline's own field hold solid: every
    #       removal of the prior kept (outline junk such as rods and strings next to never-seen surface), every
    #       addition dropped; never-seen surface is cut as usual. Best of all modes on every truth case (2026-11-17):
    #       partial turn F@1 0.446 -> 0.470 and worst-10 % error 10.9 -> 4.95 mm, turn_a 0.645 -> 0.656, full turn
    #       0.765 -> 0.770; held-out photo agreement up on both real ducks.
    #   "carve": the prior may only carve outline-only surface (<= 3 mm); passed the regression suite 9/9.
    #   "strict": the prior also FILLS surface that no view saw, delivered as support class prior. The user's first
    #       choice; 6 of 9 regression cases failed with it (it invents what nobody saw: turn_a with true masks F@1 0.738
    #       -> 0.564, the hand-hidden face; partial turn 0.447 -> 0.351; both standing ducks' underside 7.5 mm from the
    #       earlier scan). Use it only to have unseen surface filled at that risk.
    prior_mode: str = "intersect"
    prior: PR.PriorConfig = field(default_factory=PR.PriorConfig)
    # Images wider than STANDARD_WIDTH (the 4032x3024 A/B recordings, 2026-11-18, EXISTING-PRODUCTS.md R2) are used
    # at their own resolution, not silently reduced: the feature network sees the full width (sfm.max_image_side; for
    # 1920 px images COLMAP's default of 1600 px stays) and stereo crops may be as many times larger than
    # mvs.max_side as the image is wider than 1920 px. Off: the same pixel budgets as a 1920 px recording.
    # Only explicit settings are left alone (a max_image_side already set, an mvs.max_side other than its default).
    # Off by default (2026-11-18): on the synthetic duck (100 views) full size took 78 min and 49.8 GB RAM of 61.5
    # against 29 min and 27 GB with the 1920 budgets, which kept most of the gain (RECONSTRUCTION.md).
    full_resolution: bool = False


STANDARD_WIDTH = 1920

# Settings of the object modes other than Normal (docs/SCAN-MODES.md, milestones 5 and 6). Starting points to be
# measured, NOT validated results: SCAN-MODES.md section 3 says today's defaults are unsuitable for Small unchanged
# (0.25 mm minimum voxel, 3 mm stereo band, 960 px outline maps) and that memory and crop limits must not cap a Large
# object. Normal object (and every legacy scan) keeps ReconConfig() exactly, so its stage revisions do not change.
PROFILES = {
    "small_object": {"grid": 400, "min_voxel": 0.0001, "max_voxel": 0.001, "stereo_truncation": 0.0012,
                     "stereo_behind": 0.0005, "hull_width": 1920, "full_resolution": True},
    # A bike or a chair: no generative prior (one photo does not condition it), a coarser floor and a wider stereo
    # band (its views are farther away), outline maps as wide as the images allow.
    "large_object": {"grid": 400, "min_voxel": 0.001, "max_voxel": 0.008, "stereo_truncation": 0.012,
                     "stereo_behind": 0.004, "hull_width": 1920, "shape_prior": False},
}


def config_for(mode: str | None, segment: str = "focus") -> "ReconConfig":
    """The reconstruction settings of a scan mode; Normal object and unknown modes get ReconConfig() unchanged."""
    from dataclasses import replace

    base = ReconConfig(segment=segment)
    profile = PROFILES.get(mode or "normal_object")
    return replace(base, **profile) if profile and segment == "focus" else base


def resolution_policy(config: ReconConfig, width: int) -> tuple[ReconConfig, dict]:
    """(the config for images ``width`` px wide, a record for the report). Below or at STANDARD_WIDTH, or with
    full_resolution off, the config is returned unchanged."""
    from dataclasses import replace

    record = {"image_width": int(width), "full_resolution": False,
              "feature_max_side": config.sfm.max_image_side or "COLMAP default (1600 px for ALIKED)",
              "stereo_max_side": config.mvs.max_side, "outline_width": config.hull_width}
    if not config.full_resolution or width <= STANDARD_WIDTH:
        return config, record
    sfm = config.sfm if config.sfm.max_image_side else replace(config.sfm, max_image_side=int(width))
    default_mvs = M.MvsConfig().max_side
    mvs = (replace(config.mvs, max_side=int(round(default_mvs * width / STANDARD_WIDTH)))
           if config.mvs.max_side == default_mvs else config.mvs)
    record.update(full_resolution=True, feature_max_side=sfm.max_image_side, stereo_max_side=mvs.max_side)
    return replace(config, sfm=sfm, mvs=mvs), record


def depth_verdict(config: ReconConfig, agreement: dict) -> tuple[bool, str | None]:
    """(stereo depth trusted, reason if not) from ``mvs.point_agreement``: the same rule for every pose route.

    Depth is trusted when the stereo depth at the pose solve's own surface points lies within
    ``stereo_max_point_gap_mm`` of them in the median. With fewer than ``stereo_min_agreement_points`` distinct
    points nothing is measured and the depth is trusted as before (the outline guard still judges it)."""
    limit = config.stereo_max_point_gap_mm
    gap = agreement.get("abs_median_mm")
    if limit is None or gap is None or agreement.get("points", 0) < config.stereo_min_agreement_points:
        return True, None
    if gap <= limit:
        return True, None
    return False, (f"at the pose solve's own surface points the stereo depth is a median {gap:.2f} mm off "
                   f"(limit {limit:.2f} mm; {agreement['points']} points, {agreement.get('observations', 0)} "
                   f"observations)")


def stereo_check(config: ReconConfig, agreement: dict) -> dict:
    """Whether the stereo depth was checked against the pose solve's own points (``depth_verdict``), for the report.

    ``checked`` is False when the depth went in unmeasured: fewer than ``stereo_min_agreement_points`` distinct points
    carry a stereo depth (``state`` "too_few_points"), or the gate is turned off ("gate_off"). Such depth is still
    judged by the outline guard, but nothing compared it with the solve's points: the gap that refused the real
    standing ducks (0.85-1.44 mm) would go unnoticed (docs/RECONSTRUCTION.md, "Stereo that was never checked")."""
    limit = config.stereo_max_point_gap_mm
    points = int(agreement.get("points") or 0)
    gap = agreement.get("abs_median_mm")
    record = {"points": points, "min_points": config.stereo_min_agreement_points, "abs_median_mm": gap,
              "limit_mm": limit}
    if limit is None:
        return {**record, "checked": False, "state": "gate_off",
                "reason": "the check against the pose solve's points is turned off (stereo_max_point_gap_mm=None)"}
    if gap is None or points < config.stereo_min_agreement_points:
        return {**record, "checked": False, "state": "too_few_points",
                "reason": (f"only {points} distinct pose-solve points carry a stereo depth, fewer than the "
                           f"{config.stereo_min_agreement_points} needed to measure its agreement")}
    return {**record, "checked": True, "state": "passed" if gap <= limit else "refused"}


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
    exactly (by a printed board, since removed) the outline-only model was 4.33 mm from truth with the band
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
    config = config or ReconConfig()
    seen: dict = {}
    began = time.monotonic()
    hook = getattr(obs, "labels_hook", None)               # the labels as they came, before any solve cleaned them
    try:
        return _with_scene_retry(obs, out, config, progress=progress, cancel=cancel, reuse_sfm=reuse_sfm, seen=seen)
    except NotReconstructable as exc:
        if not seen.get("reduced_pairs"):
            raise
        # The object's own solve came from a reduced pair set and something refused the capture. A reduced set can
        # give a wrong solve (measured 2026-12-11: one wholly wrong solve in three runs on fixture_b with slightly
        # more pairs than the default, every view registered) that all pairs would not: build once more from all.
        retry = {"pairs": config.object_pairs, "refused": str(exc), "attempt_s": round(time.monotonic() - began, 1)}
        if obs is not None:
            obs.labels_hook = hook                           # a cleaning judged with the refused solve goes with it
        return _with_scene_retry(obs, out, replace(config, object_pairs="exhaustive"), progress=progress,
                                 cancel=cancel, reuse_sfm=reuse_sfm, seen={}, pairs_retry=retry)


def _with_scene_retry(obs: Observations, out: Path, config: ReconConfig, *, progress=None, cancel=None,
                      reuse_sfm: bool = True, seen: dict, pairs_retry: dict | None = None,
                      object_first: dict | None = None) -> dict:
    """One build, and when the scene's poses were used and something refused, a second one from the object's own;
    when a standing object's own poses were used and something refused, a build from the scene's."""
    state: dict = {}
    began = time.monotonic()
    try:
        return _reconstruct(obs, out, config, progress=progress, cancel=cancel, reuse_sfm=reuse_sfm, state=state,
                            seen=seen, pairs_retry=pairs_retry, **({"object_first": object_first} if object_first else {}))
    except NotReconstructable as exc:
        source = state.get("pose_source") or {}
        if source.get("used") == "object" and source.get("standing"):
            # A standing object posed from its own pixels and refused at a later step: the scene's solve, as before
            # object-first existed (with its own retry from the object's pixels when that is refused too).
            first = {**(source.get("object_first") or {}), "refused": str(exc),
                     "attempt_s": round(time.monotonic() - began, 1)}
            return _with_scene_retry(obs, out, replace(config, standing_object_first=False), progress=progress,
                                     cancel=cancel, reuse_sfm=reuse_sfm, seen=seen, pairs_retry=pairs_retry,
                                     object_first=first)
        if source.get("used") != "scene":
            raise
        retry = stationary.outlines_rejected(source, exc)
        retry["scene"]["attempt_s"] = round(time.monotonic() - began, 1)      # the report's timings are the second attempt's
        try:
            return _reconstruct(obs, out, config, progress=progress, cancel=cancel, reuse_sfm=reuse_sfm, state={},
                                forced=retry, seen=seen, pairs_retry=pairs_retry)
        except NotReconstructable as second:
            raise stationary.refused(second, retry) from second


def _static_world(obs: Observations, out: Path, config: ReconConfig, static: dict, *, progress=None, cancel=None,
                  reuse_sfm: bool = True) -> dict:
    """The model of a static-world request (static_world.py publishes the request's block in the mask report)."""
    from . import surface

    if static.get("mode") == "scene":
        from . import scene_world

        return scene_world.reconstruct_world(obs, out, config, progress=progress, cancel=cancel, reuse_sfm=reuse_sfm)
    if static.get("mode") != "surface":
        raise NotReconstructable(f"{static.get('mode')} mode is not reconstructed by this server yet.")
    regions = static.get("regions") or []
    if len(regions) != 1:
        raise NotReconstructable("A surface scan needs exactly one selected region.")
    drawn = next((s for s in static.get("region") or [] if s.get("kind") == "rectangle"), None)
    hint = ((drawn or {}).get("geometry") or {}).get("plane")
    return surface.reconstruct_surface(obs, out, config, regions[0], progress=progress, cancel=cancel,
                                       reuse_sfm=reuse_sfm, plane_hint=hint)


def _reconstruct(obs: Observations, out: Path, config: ReconConfig | None = None, *, progress=None,
                 cancel=None, reuse_sfm: bool = True, state: dict | None = None, forced: dict | None = None,
                 seen: dict | None = None, pairs_retry: dict | None = None, object_first: dict | None = None) -> dict:
    """One attempt. ``state`` receives the pose source that was used; ``forced`` is the pose-source
    record of a second attempt, which solves the object from its own pixels without asking again.
    ``seen["reduced_pairs"]`` is set once the object's own solve came from a reduced pair set; ``pairs_retry``
    records why this attempt matches all pairs (``reconstruct``)."""
    seen = {} if seen is None else seen

    def note(solve, source):
        """Mark a solve from the object's own pixels made from a reduced pair set (its recovery was all pairs)."""
        if source.get("used") == "object" and solve.stats.get("pairs") in F.REDUCED:
            seen["reduced_pairs"] = True
        return solve

    config = config or ReconConfig()
    config, resolution = resolution_policy(config, int(obs.size[0]))
    state = {} if state is None else state
    segment = segment_value(config.segment)
    if segment == 1:        # a static-world mode (SCAN-MODES.md milestones 3, 7): its focus is the requested region
        from . import surface

        static = surface.static_request(obs)
        if static is not None:
            return _static_world(obs, out, config, static, progress=progress, cancel=cancel, reuse_sfm=reuse_sfm)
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
    # Several tapped objects, one rigid target (SCAN-MODES.md, milestone 2): only a dataset whose mask revision holds
    # component maps comes here. The shape prior is off for it (one photo cannot condition a group of objects).
    selected = MT.selections(obs) if segment == 1 else []
    components = sorted({s["component"] for s in selected})
    multi = len(components) > 1 or len(selected) > 1
    multi_report = None
    selection_report = {}
    if multi:
        from dataclasses import replace

        config = replace(config, shape_prior=False)
        selection_report = json.loads((MT.directory(obs) / "report.json").read_text(encoding="utf-8"))["multi_target"]

    def tick(fraction, text):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if progress:
            progress(fraction, text)

    def timed(name):
        timings[name] = round(timings.get(name, 0.0) + time.monotonic() - started - sum(timings.values()), 2)

    # 1. poses ---------------------------------------------------------------------------
    # Both modes try object pixels first. On a walk the gyro can check the result
    # and the room provides an independent fallback (stationary.py).
    solve = dict(cancel=cancel, reuse=reuse_sfm, progress=lambda f, t: tick(0.5 * f, t))
    if forced is not None:
        try:
            sfm, pose_source = stationary.object_poses(obs, segment, out / "sfm", config, **solve), forced
            sfm = stationary.clean_focus(obs, segment, sfm, out / "sfm", config, pose_source, **solve)
            note(sfm, pose_source)
        except NotReconstructable as exc:
            raise stationary.refused(exc, forced) from exc
    else:
        sfm, pose_source = stationary.solve_poses(obs, segment, out / "sfm", config, **solve)
    note(sfm, pose_source)
    if pairs_retry is not None:
        pose_source = {**pose_source, "all_pairs_retry": pairs_retry}
    if object_first is not None:                            # the standing object's own poses, refused in a first build
        pose_source = {**pose_source, "object_first": object_first}
    state["pose_source"] = pose_source
    timed("sfm")

    occlusion = selection_report.get("combined_target") and selection_report.get("disputed_seed")
    split = segment if config.split_outline_band and not occlusion else None

    def check_views(sfm, own_pixels: bool):
        """Scale (step 2) and outline consensus (step 3) of one pose solve."""
        tick(0.5, "Measuring the scale")
        metric = S.metric_scale(obs, sfm)
        sfm_m = S.apply_scale(sfm, metric["metres_per_unit"])
        timed("scale")
        tick(0.52, "Checking the views against each other")
        lo, hi = verify.object_bounds(sfm_m.points)
        views = hull_views(obs, sfm_m.poses, config.hull_width, split, config.outline_band_px)
        if occlusion:
            MT.limit_free_space(obs, views)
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
        if pose_source["used"] != "scene":
            raise
        # The scene's poses agree with the gyro, and the object's outlines (or its depth) do not fit
        # them: the object moved in the room after all. Its own pixels are the only pose source left.
        pose_source = stationary.outlines_rejected(pose_source, exc)
        if pairs_retry is not None:                          # the record of this whole attempt, not of the scene's
            pose_source["all_pairs_retry"] = pairs_retry
        state["pose_source"] = pose_source
        try:
            sfm = stationary.object_poses(obs, segment, out / "sfm", config, **solve)
            sfm = stationary.clean_focus(obs, segment, sfm, out / "sfm", config, pose_source, **solve)
            note(sfm, pose_source)
            state["pose_source"] = pose_source
            timed("sfm")
            checked = check_views(sfm, True)
        except NotReconstructable as second:
            raise stationary.refused(second, pose_source) from second
    metric, sfm_m, lo, hi, coarse, views, kwargs, agreed = checked
    lost = len(sfm.poses) - len(agreed.trusted)
    if config.second_pass and pose_source["used"] == "object" and lost >= config.second_pass_min_views:
        # A run of views attached wrongly (typically after a regrip) is registered again against the trusted
        # views' model; the consensus judges the result. It is taken only if every view that was trusted is
        # still trusted and more are: views won at the price of others are another shape, not a better one.
        timed("verify")
        record = {"trusted_before": len(agreed.trusted), "dropped": lost, "adopted": False}
        try:
            again = F.continue_solve(stationary.object_folder(out / "sfm", config), sfm, agreed.trusted,
                                     config=config.sfm, cancel=cancel,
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
    if pose_source.get("standing") and pose_source["used"] == "object" and config.standing_object_first:
        se = metric["relative_block_se"]
        pose_source["object_first"]["scale_relative_block_se"] = se
        if se > config.standing_scale_max_se:
            raise NotReconstructable(
                f"Unstable object scale across the walk (block standard error {se:.2%}, "
                f"limit {config.standing_scale_max_se:.2%}). Trying the scene's poses.")
    poses = dict(sfm_m.poses)
    standing = pose_source["used"] == "scene" or bool(pose_source.get("standing"))   # stood still in the room
    trusted = {i: poses[i] for i in agreed.trusted}
    trusted_views = [v for v in views if v.id in trusted]
    # Directions are measured about the object's middle, not the SfM origin.
    middle = np.median(sfm_m.points, axis=0)
    shift = np.eye(4)
    shift[:3, 3] = middle
    coverage = verify.view_coverage({i: T @ shift for i, T in trusted.items()})
    timed("verify")
    if multi:
        tick(0.6, "Checking that the selected objects moved together")
        regions = None
        if selection_report.get("combined_target") and len(components) > 1:
            regions = MT.SharedRegions(obs, sfm_m, selection_report["seed_frame"], components)
        verdict = MT.rigidity(obs, agreed.hull.mesh(agreed.tolerance), views, agreed.trusted, sfm_m, components,
                              regions=regions)
        if selection_report.get("combined_target"):
            audit = MT.audit_shared_pose(obs, sfm_m, components, regions=regions)
            verdict["shared_pose"] = audit
            verdict["lacking"] = sorted(set(verdict["lacking"]) | set(audit["lacking"]))
            if verdict["lacking"] and verdict["verdict"] == "rigid":
                verdict["verdict"] = "not_enough_evidence"
        multi_report = {"selections": selected, "rigidity": verdict}
        _json(out / "selections.json", multi_report)
        MT.refuse_if_needed(verdict, {s["component"]: s["id"] for s in selected})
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
    # One rule for every pose route (since 2026-11-17): stereo is measured against the pose solve's own surface
    # points (mvs.point_agreement); depth that is off there is not used at all, and depth that agrees carves the
    # outline shape where it keeps the outlines (stereo_keep_outline). ReconConfig has the measurements.
    use_stereo = config.use_stereo
    min_views = config.stereo_min_views
    truncation = config.stereo_truncation if use_stereo else 6 * voxel
    keep_outline = bool(config.stereo_keep_outline)
    behind = max(config.stereo_behind, truncation) if keep_outline else config.stereo_behind
    field_ = hull_sdf = V.hull_field(occupied, voxel, truncation)
    fused, stereo, notes = None, {"used": False}, []
    stereo_views = []
    depth_ok, depth_why = True, None
    probe_record: dict = {}

    def stop_early(first):
        """Stereo of the first views (mvs.MvsConfig.probe_views) is judged as all of it would be: refused depth is
        not computed for the other views. Too few points to judge, or depth that agrees, and stereo goes on."""
        ok, why = depth_verdict(config, M.point_agreement(first, sfm_m))
        probe_record.update(views=len(first), stopped=not ok)
        return not ok

    if use_stereo:
        # Stereo refines the outline shape; without it the model is still valid, only less exact.
        try:
            stereo_views = M.run_mvs(obs, sfm_m, trusted, segment, out / "mvs", config=config.mvs, cancel=cancel,
                                     progress=lambda f, t: tick(0.64 + 0.2 * f, t), stop_early=stop_early)
        except NotReconstructable as exc:
            stereo_views = []
            notes.append(f"No stereo depth ({exc}); the surface is bounded by outlines only.")
        stereo_views = [v for v in stereo_views if (v.depth > 0).any()]
        if stereo_views:
            agreement = M.point_agreement(stereo_views, sfm_m)
            _json(out / "stereo_agreement.json", agreement)
            depth_ok, depth_why = depth_verdict(config, agreement)
            dviews = [V.DepthView(v.id, v.K, v.T_CO, v.depth, v.depth > 0) for v in stereo_views]
            fused = V.integrate(dviews, lo, hi, voxel=voxel, truncation=truncation, behind=behind,
                                sampling=config.stereo_sampling)
            field_, _ = V.carve_with(fused, hull_sdf, min_views=min_views)
            fill = [float((v.depth > 0).sum() / max(1, v.mask.sum())) for v in stereo_views]
            stereo = {"used": True, "views": len(stereo_views), "fill_median": float(np.median(fill)),
                      "fill_p10": float(np.percentile(fill, 10)), "truncation_m": truncation,
                      "sampling": config.stereo_sampling, "behind_m": behind,
                      "min_views": min_views,
                      "point_agreement": {k: v for k, v in agreement.items() if k != "per_view"},
                      "depth_trusted": depth_ok, "point_gap_limit_mm": config.stereo_max_point_gap_mm,
                      "check": stereo_check(config, agreement),
                      **({"first_views": dict(probe_record)} if probe_record else {})}
        else:
            stereo = {"used": False, "views": 0}
            if not notes:
                notes.append("Stereo found no consistent depth; the surface is bounded by outlines only.")
    if fused is not None:
        # Stereo may only refine the outline shape. Depth maps of views whose poses are a little off
        # each other vote free space where the object is; on a stationary capture that carved an
        # 80 mm object down to a 12 mm flake although the views agreed on its outline.
        hull_v, hull_f = V.extract_mesh(hull_sdf, lo, voxel, smooth=config.smooth_voxels, keep_largest=not multi)
        before_scores = verify.outline_scores(hull_v, hull_f, trusted_views, segment)
        before = float(np.nanmedian([s["iou"] for s in before_scores.values()]))

        def against_hull(field_in):
            """(median outline agreement, p90 of the paired per-view losses) of a field's mesh."""
            try:
                v_, f_ = V.extract_mesh(field_in, lo, voxel, smooth=config.smooth_voxels, keep_largest=not multi)
                scores = verify.outline_scores(v_, f_, trusted_views, segment)
                losses = np.array([s["iou"] - scores[i]["iou"] for i, s in before_scores.items()])
                return (float(np.nanmedian([s["iou"] for s in scores.values()])),
                        float(np.percentile(losses, 90)) if len(losses) and np.isfinite(losses).all() else 1.0)
            except NotReconstructable:
                return 0.0, 1.0

        def passes(after_, p90_):
            return after_ >= before - config.stereo_max_outline_loss and p90_ <= config.stereo_max_outline_loss

        after, p90_loss = against_hull(field_)
        # A median alone hides damage confined to one side: most views may improve
        # while stereo erases a feature visible from a smaller group of viewpoints.
        stereo["outline_iou"] = {"hull": before, "with_stereo": after, "paired_loss_p90": p90_loss,
                                 "views": len(before_scores)}
        guard_ids = set(before_scores)
        others = [v for v in trusted_views if v.id not in guard_ids]
        if True:                    # every route, restore or not (without it the plain carve below IS the verdict)
            # The pose alarm ("stereo contradicts the outlines") is the verdict on a plain, unrestored carve, whatever
            # is then done with the depth: poses a few degrees off still pass once the outline is restored (replayed:
            # 3 deg, 2 mm), but plain stereo contradicts the outlines there. It is judged with views claiming solid
            # only stereo_behind (1 mm) behind their surface, on every route: the merge's 3 mm leans to solid and
            # hides contradictions (the standing ducks cap8 and baseline: paired loss p90 0.061 -> 0.042 and 0.055
            # -> 0.034 against a limit of 0.05). Measured 2026-11-17: every ground-truth case with sound poses and the
            # duck turned in the hand pass this check, the three real standing ducks fail it (as before).
            alarm_after, alarm_p90 = after, p90_loss
            if behind != config.stereo_behind:
                plain = V.integrate(dviews, lo, hi, voxel=voxel, truncation=truncation, behind=config.stereo_behind,
                                    sampling=config.stereo_sampling)
                alarm_after, alarm_p90 = against_hull(V.carve_with(plain, hull_sdf, min_views=min_views)[0])
                del plain
            stereo["alarm_outline_iou"] = {"with_stereo": alarm_after, "paired_loss_p90": alarm_p90,
                                           "behind_m": config.stereo_behind}
            stereo["contradicted"] = not passes(alarm_after, alarm_p90)
        if not depth_ok:
            field_, fused = hull_sdf, None
            stereo.update(used=False, refused=depth_why)
            notes.append(f"Stereo depth was not used: {depth_why}. The surface is bounded by outlines only. Dark, "
                         "glossy or distant surface gives depth that is off between its features; more light on the "
                         "object and closer views help.")
        elif keep_outline and not others:
            # Every trusted view is a guard view (short captures): nothing would judge the restore independently.
            stereo["kept_outline"] = {"skipped": "every trusted view is one of the guard's views"}
        elif keep_outline:
            field_, kept = V.keep_outline(field_, hull_sdf, lo, voxel, others, segment, cancel=cancel)
            after, p90_loss = against_hull(field_)
            kept.update(with_stereo=after, paired_loss_p90=p90_loss)
            stereo["kept_outline"] = kept
        if fused is not None and not passes(after, p90_loss):
            field_, fused = hull_sdf, None
            stereo["used"] = False
            stereo["refused_by_outlines"] = True
            notes.append(f"Stereo depth contradicted the outlines (agreement {before:.2f} -> {after:.2f}, "
                         f"per-view loss p90 {p90_loss:.2f}) and was not "
                         "used; the camera poses are probably less exact than the outline check alone shows. The "
                         "surface is bounded by outlines only.")
    # Depth that shapes the model without having been compared with the solve's points is said so, in the report
    # and as a warning: "stereo not checked" (EXISTING-PRODUCTS.md R11).
    check = stereo.get("check") or {}
    stereo["not_checked"] = bool(stereo.get("used") and check.get("checked") is False)
    if stereo["not_checked"]:
        notes.append(f"Stereo not checked: {check['reason']}. The depth shapes the model with only the outline "
                     "guard to judge it; its accuracy against the pose solve is unknown.")
    timed("stereo")

    def surface(field_in, trim: bool = True):
        """Step 6's surface of a field: the closed mesh, which faces the views saw, the delivered mesh (never-seen
        surface cut when it is more than max_unobserved_fraction of the area and ``trim``) and its vertex classes."""
        import trimesh

        cv_, cf_ = V.extract_mesh(field_in, lo, voxel, smooth=config.smooth_voxels, keep_largest=not multi)
        counts = support.face_support(cv_, cf_, trusted_views, segment)
        seen_ = support.supported_faces(cv_, cf_, counts["seen"], min_views=config.min_support_views)
        closed_ = trimesh.Trimesh(cv_, cf_, process=False)
        unobserved_ = float(closed_.area_faces[~seen_].sum() / closed_.area)
        trimmed_ = trim and unobserved_ > config.max_unobserved_fraction
        if trimmed_:
            keep_ = seen_ | support.small_unseen(cv_, cf_, seen_, config.keep_unseen_patch_fraction)
            v_, f_, kept_ = (support.trim(cv_, cf_, keep_, min_component_fraction=0.0) if multi
                             else support.trim(cv_, cf_, keep_))
            face_seen_ = seen_[kept_]
        else:
            v_, f_, face_seen_ = cv_, cf_, seen_
        cls_ = np.zeros(len(v_), np.uint8)
        cls_[np.unique(f_[face_seen_])] = SUPPORT_CLASSES["silhouette"]
        if fused is not None:
            # "stereo": several views measured a surface at this vertex, not merely free space in front of it.
            measured_ = V.measured_vertices(fused, lo, voxel, v_, min_views=min_views)
            cls_[measured_ & (cls_ > 0)] = SUPPORT_CLASSES["stereo"]
        return (cv_, cf_, seen_), v_, f_, cls_, unobserved_, trimmed_

    # 5b. shape prior ---------------------------------------------------------------------
    # Completes and refines what the views could not measure (prior.py has the method and the measurements).
    prior_report: dict = {"enabled": bool(config.shape_prior), "used": False}
    if multi:
        prior_report["reason"] = "off for several tapped objects (SCAN-MODES.md, milestone 2)"
    prior_zone = own_vertices = None
    if config.shape_prior:
        available, why = PR.availability()
        if not available:
            prior_report["reason"] = why
            if "disabled" not in why:
                notes.append(f"The shape prior did not run ({why}); the model is built from the views alone.")
        else:
            tick(0.85, "Completing the shape with the shape prior")
            try:
                closed_seen, own_v, own_f, own_cls, _, _ = surface(field_)
                up = (attitude.up_direction(trusted, attitude.camera_rotations(obs, trusted)) if standing
                      else guess_up(own_v))
                merged, prior_report, prior_zone = PR.apply(
                    obs, out / "prior", field=field_, hull_sdf=hull_sdf, fused=fused, lo=lo, voxel=voxel,
                    views=trusted_views, trusted=trusted, segment=segment, up=up, observed=(own_v, own_f, own_cls),
                    closed_seen=closed_seen, cfg=config.prior, mode=config.prior_mode,
                    min_views=min_views, smooth=config.smooth_voxels, cancel=cancel)
                prior_report["enabled"] = True
                if prior_report["used"]:
                    field_, own_vertices = merged, own_v
                else:
                    notes.append("The shape prior's result contradicted the outlines and was not used.")
            except Cancelled:
                raise
            except Exception as exc:                        # never let the prior stop a reconstruction
                prior_report = {"enabled": True, "used": False, "reason": f"{type(exc).__name__}: {exc}"}
                notes.append(f"The shape prior failed ({type(exc).__name__}); the model is built from the views alone.")
        timed("prior")

    # 6. mesh and support ----------------------------------------------------------------
    tick(0.86, "Building the surface")
    prior_used = bool(prior_report.get("used"))
    # When the prior fills, never-seen surface is the prior's (or the outline shape's where it left none) and is
    # delivered marked, not cut; carve-only and without the prior, the pipeline's own trim rule applies.
    fills = prior_used and config.prior_mode == "strict"
    (closed_v, closed_f, seen), vertices, faces, vertex_class, unobserved, trimmed = surface(field_, trim=not fills)
    if prior_used:
        placed = PR.prior_vertices(vertices, own_vertices, config.prior, vertex_class)
        vertex_class[placed] = SUPPORT_CLASSES["prior"]
        prior_report["vertex_fraction"] = float(placed.mean())
    if multi:
        # Every part on the selected objects' pixels is delivered; a selected object without one refuses the model.
        try:
            vertices, faces, kept, multi_report["parts"] = MT.select_parts(obs, vertices, faces, trusted_views, segment,
                                                                           components, regions=regions)
        finally:
            _json(out / "selections.json", multi_report)
        vertex_class = vertex_class[kept]
    import trimesh

    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.export(out / "surface_object.ply")                     # object frame, for evaluation and tools
    # The closed outline shape, object frame: the space not seen empty. Joining passes checks free space with it.
    np.savez_compressed(out / "outline_shape.npz", vertices=np.asarray(closed_v, np.float32),
                        faces=np.asarray(closed_f, np.int32))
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
    # Depth refused for its disagreement with the solve's points (stereo["refused"]) is no objection to the poses.
    contradicted = stereo.get("contradicted", False) or bool(stereo.get("refused_by_outlines"))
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
            notes.append(f"The object is posed {'from the room it stood in' if pose_source['used'] == 'scene' else 'as standing in the room'}, and stereo depth did not confirm its surface: "
                         "only its outlines say that it kept still while the phone moved. If it was turned during the "
                         "recording, parts that stand off its axis are missing and the colour is smeared.")
        notes.append(f"The object was posed as standing still while the phone moved round it: its underside and where it touched "
                     f"the surface below were never seen ({unobserved:.0%} of the outline shape's area) and are "
                     + ("left open in the model." if trimmed else
                        "completed by the shape prior and marked as such in the model (support class prior), not measured."
                        if fills else "marked unobserved in the model.")
                     + " For the underside, record the object again lying on another side, or turned in the hand.")
    elif coverage["sphere_fraction"] < 0.6:
        notes.append(f"The views cover {coverage['sphere_fraction']:.0%} of the directions around the object (widest "
                     f"unseen cone {coverage['largest_gap_deg']:.0f} deg): sides nobody looked at are missing, and views "
                     "from one side check each other less well. Turn the object all the way round, including top and bottom.")

    # 6b. a lassoed part (SCAN-MODES.md milestone 3): the whole object was built and checked above; the delivered
    # model is the part of it inside the lasso's viewing cone. Scans without a lasso never come here.
    part_report = None
    lassoed = PART.requested(obs) if segment == 1 and not multi else None
    if lassoed is not None:
        whole = {"vertices": int(len(vertices)), "faces": int(len(faces)), "area_m2": float(mesh.area)}
        outlines = [PART.transfer(outline, obs, poses) for outline in lassoed["outlines"]]
        vertices, faces, vertex_class, part_report = PART.cut(vertices, faces, vertex_class, outlines, poses,
                                                              obs.K_for)
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        mesh.export(out / "surface_object.ply")
        part_report = {**part_report, "whole_object": whole, "area_m2": float(mesh.area)}
        notes.append("Only the lassoed part is delivered: the whole object was reconstructed and checked, then cut to "
                     "the lasso's outline as seen from the frame it was drawn on (the cut is left open).")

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
        "config": asdict(config), "units": "m", "colmap_runtime": F.runtime_identity(),
        "frames": {"object": ("the static scene's frame, in which the object is taken to have stood still (SfM gauge of scene and object "
                              "together, metres); poses in registration.npz map it to each camera" if pose_source["used"] == "scene" else
                              "the segment's own frame (SfM gauge, metres); poses in registration.npz map it to each camera"),
                   "display": "object frame moved by registration.npz T_display (rigid); PLY/STL Z-up, GLB Y-up; "
                              + ("up is against gravity as the phone's motion sensor measured it" if measured_up is not None
                                 else "the up direction is a guess for display, not a measurement")},
        "pose_source": pose_source,
        "resolution": resolution,
        "registration": {k: v for k, v in sfm.stats.items() if k != "config"},
        "scale": {k: v for k, v in metric.items() if k != "per_frame"},
        "consensus": agreed.summary(),
        "coverage": coverage,
        "stereo": stereo,
        "shape_prior": prior_report,
        **({"selections": multi_report} if multi else {}),
        **({"part": part_report} if part_report is not None else {}),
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
        ],
        "timings_s": timings,
    }
    _json(out / "report.json", report)
    tick(1.0, "Model ready")
    return report
