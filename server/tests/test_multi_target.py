"""Several tapped objects as one rigid target (docs/SCAN-MODES.md, milestone 2), without models or COLMAP.

Fusion of per-tap segmentation runs (handheld/multi_target.py) on label arrays, and the reconstruction's component
checks (handheld/recon/components.py) on an analytic two-object scene with exact poses: the second object either
moves with the first (rigid), moves on its own (not rigid) or is barely seen (not enough evidence)."""

import json

import cv2
import numpy as np
import pytest
import trimesh

from scanforge_server.handheld import labels as L
from scanforge_server.handheld import multi_target as MTG
from scanforge_server.handheld.recon import components as MT, hull as H, verify
from scanforge_server.handheld.recon.errors import NotReconstructable
from scanforge_server.handheld.recon.preview import look_at
from scanforge_server.handheld.recon.render import MeshRenderer
from scanforge_server.handheld.recon.sfm import SfmResult

B, O, OCC, U = L.BACKGROUND, L.OBJECT, L.OCCLUDER, L.UNCERTAIN


# --------------------------------------------------------------------------- fusion of the tracker runs

def test_fusion_owns_each_object_once():
    a = np.array([[O, O, B, B, B], [O, O, B, OCC, B]], np.uint8)
    b = np.array([[B, B, B, O, O], [B, B, B, OCC, O]], np.uint8)
    fused, inst = MTG.fuse_labels([a, b], [1, 2])
    assert fused.tolist() == [[O, O, B, O, O], [O, O, B, OCC, O]]
    assert inst.tolist() == [[1, 1, 0, 2, 2], [1, 1, 0, 0, 2]]


def test_double_ownership_and_contact_bands_are_uncertain():
    a = np.array([[O, O, O, B]], np.uint8)
    b = np.array([[B, B, O, O]], np.uint8)                   # both claim pixel 2
    fused, inst = MTG.fuse_labels([a, b], [1, 2])
    assert fused.tolist() == [[O, O, U, O]] and inst.tolist() == [[1, 1, 0, 2]]
    banded = np.array([[B, U, B, O]], np.uint8)             # b's run is uncertain on a's pixel 1
    fused, _ = MTG.fuse_labels([a, banded], [1, 2])
    assert fused.tolist() == [[O, U, O, O]]


def test_taps_on_one_object_do_not_contradict_each_other():
    a = np.array([[O, O, O, B]], np.uint8)
    fused, inst = MTG.fuse_labels([a, a.copy()], [1, 1])
    assert fused.tolist() == [[O, O, O, B]] and inst.tolist() == [[1, 1, 1, 0]]


def _row(status, *, unexplained=False, excluded=False, tracklet=7):
    return {"id": 3, "identity_status": status, "tracklet_id": tracklet if status == "tracking" else None,
            "excluded": excluded, "scores": {"unexplained": unexplained}}


@pytest.mark.parametrize("rows, usable", [
    ([_row("tracking"), _row("tracking")], True),
    ([_row("tracking"), _row("lost")], True),                         # the other object left the view
    ([_row("tracking"), _row("lost", unexplained=True)], False),      # it may be there, unlabelled: no carving
    ([_row("tracking"), _row("uncertain")], False),
    ([_row("tracking"), _row("lost", excluded=True)], False),
    ([_row("lost"), _row("lost")], False),
])
def test_a_frame_is_usable_only_when_every_object_is_accounted_for(rows, usable):
    from scanforge_server.handheld.masks import reconstruction_usable
    row = MTG.fuse_row(rows, ["s1", "s2"])
    assert reconstruction_usable(row) is usable
    assert [c["selection"] for c in row["components"]] == ["s1", "s2"]
    assert (row["tracklet_id"] is not None) is usable


def test_duplicate_taps_share_one_component(tmp_path):
    mask = np.zeros((20, 20), np.uint8)
    mask[5:15, 5:15] = O
    other = np.zeros((20, 20), np.uint8)
    other[2:6, 14:19] = O
    stages = []
    for k, m in enumerate([mask, mask, other]):
        stage = tmp_path / f"s{k}"
        L.save(stage / "labels_track/f_000004.png", m)
        stages.append(stage)
    component_of, duplicates = MTG.components_of(stages, 4)
    assert component_of == [1, 1, 2] and duplicates == [{"runs": [0, 1], "seed_iou": 1.0}]


def test_selections_come_only_from_an_accepted_multi_tap_request():
    tap = {"kind": "tap", "operation": "include", "frame_id": 4}
    job = {"scan_request": {"status": "accepted", "request": {"selections": [
        {**tap, "id": "s1", "geometry": {"point": [0.2, 0.3]}}, {**tap, "id": "s2", "geometry": {"point": [0.6, 0.5]}}]}}}
    taps = MTG.selections(job)
    assert [t["id"] for t in taps] == ["s1", "s2"]
    seeds = MTG.seeds(taps, {"frame_id": 4, "x": 0.2, "y": 0.3, "prompt": "duck", "roi": [0, 0, 1, 1], "t": 9.0})
    assert seeds[0]["prompt"] == "duck" and seeds[1]["x"] == 0.6 and seeds[1]["roi"] is None
    assert MTG.selections({**job, "scan_request": {**job["scan_request"], "status": "refused"}}) is None
    one = {"scan_request": {"status": "accepted", "request": {"selections": job["scan_request"]["request"]["selections"][:1]}}}
    assert MTG.selections(one) is None and MTG.selections({}) is None


# --------------------------------------------------------------------------- the reconstruction's checks

SIZE = (160, 120)
K = np.array([[300.0, 0, 79.5], [0, 300.0, 59.5], [0, 0, 1]])
OFFSET = np.array([0.075, 0.0, 0.0])


def _poses(count=30, distance=0.4):
    poses = {}
    for k in range(count):
        a, e = 2 * np.pi * k / count, np.radians([-30.0, 0.0, 30.0][k % 3])
        eye = distance * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]) + OFFSET / 2
        poses[k] = look_at(eye, OFFSET / 2)
    return poses


def _objects():
    a = trimesh.creation.icosphere(subdivisions=3, radius=0.03)
    a.apply_scale([1.0, 0.8, 1.2])
    b = trimesh.creation.box(extents=[0.03, 0.04, 0.05])
    b.apply_translation(OFFSET)
    return a, b


def _moved(k, mode):
    """Where the second object is in view ``k``: with the first (rigid) or turned and slid on its own."""
    if mode == "brief":                                     # moved for three views, then back (review, 2026-11-19)
        if not 14 <= k <= 16:
            return np.eye(4)
        R = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(60.0)]))[0]
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = OFFSET - R @ OFFSET + [0.0, 0.03, 0.0]
        return T
    if mode != "independent":
        return np.eye(4)
    angle = np.radians(120.0 * k / 29)
    R = cv2.Rodrigues(np.array([0.0, 0.0, angle]))[0]
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = OFFSET - R @ OFFSET + [0.0, 0.03 * np.sin(np.pi * k / 29), 0.0]
    return T


class InstanceObs:
    """The parts of an observation dataset the component checks read: the mask revision's component maps."""

    def __init__(self, root, instance_maps, selected=(("s1", 1), ("s2", 2))):
        self.job_dir = root
        self.manifest = {"mask_revision": "0123456789abcdef"}
        folder = root / "hh/masks/0123456789abcdef"
        (folder / "instances_track").mkdir(parents=True)
        for fid, inst in instance_maps.items():
            cv2.imwrite(str(folder / f"instances_track/f_{fid:06d}.png"), inst)
        (folder / "report.json").write_text(json.dumps({"multi_target": {"selections": [
            {"id": sid, "component": c} for sid, c in selected]}}))


def _scene(tmp_path, mode="rigid", hide_second_after=None):
    a, b = _objects()
    poses = _poses()
    views, maps, observations, points, owner = [], {}, {}, [], []
    rng = np.random.default_rng(3)
    pa, _ = trimesh.sample.sample_surface(a, 300, seed=1)
    pb, _ = trimesh.sample.sample_surface(b, 200, seed=2)
    for k, T in poses.items():
        moved = b.copy()
        moved.apply_transform(_moved(k, mode))
        both = trimesh.util.concatenate([a, moved])
        depth, ids = MeshRenderer(both.vertices, both.faces).depth(K, T, SIZE, with_ids=True)
        hit = depth > 0
        inst = np.where(hit, np.where(ids < len(a.faces), 1, 2), 0).astype(np.uint8)
        if hide_second_after is not None and k >= hide_second_after:
            inst[inst == 2] = 0                               # the second object is not seen any more
            hit = inst > 0
        maps[k] = inst
        views.append(H.HullView(k, K, T, hit.astype(np.uint8)))
    allp = np.vstack([pa, pb])
    for k, T in poses.items():
        cam = allp @ T[:3, :3].T + T[:3, 3]
        uv = cam @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        px = np.rint(uv).astype(int)
        ok = (px[:, 0] >= 0) & (px[:, 0] < SIZE[0]) & (px[:, 1] >= 0) & (px[:, 1] < SIZE[1])
        index = np.flatnonzero(ok)
        index = index[maps[k][px[index, 1], px[index, 0]] > 0]
        observations[k] = (uv[index] + rng.normal(0, 0.1, (len(index), 2)), index)
    sfm = SfmResult(SIZE, K, poses, allp, np.full(len(allp), 0.5), observations)
    obs = InstanceObs(tmp_path, maps)
    return obs, views, sfm, (a, b)


def _verdict(obs, views, sfm):
    lo, hi = np.array([-0.06, -0.08, -0.08]), np.array([0.13, 0.08, 0.08])
    agreed = verify.consensus(views, lo, hi, voxel=0.002, min_trusted_fraction=0.3)
    return MT.rigidity(obs, agreed.hull.mesh(agreed.tolerance), views, agreed.trusted, sfm, [1, 2]), agreed


def test_objects_moving_together_are_rigid(tmp_path):
    obs, views, sfm, _ = _scene(tmp_path)
    verdict, _ = _verdict(obs, views, sfm)
    assert verdict["verdict"] == "rigid", verdict
    for c in ("1", "2"):
        assert verdict["components"][c]["coverage_median"] > 0.9 and verdict["components"][c]["points"] >= 20
    MT.refuse_if_needed(verdict, {1: "s1", 2: "s2"})


def test_an_object_that_moved_on_its_own_is_not_rigid(tmp_path):
    obs, views, sfm, _ = _scene(tmp_path, "independent")
    verdict, _ = _verdict(obs, views, sfm)
    assert verdict["verdict"] == "not_rigid" and verdict["moved"] == [2], verdict
    assert verdict["components"]["1"]["coverage_median"] > 0.9
    with pytest.raises(NotReconstructable, match="moved relative to each other"):
        MT.refuse_if_needed(verdict, {1: "s1", 2: "s2"})


def test_an_object_seen_too_little_is_not_enough_evidence(tmp_path):
    obs, views, sfm, _ = _scene(tmp_path, hide_second_after=5)
    verdict, _ = _verdict(obs, views, sfm)
    assert verdict["verdict"] == "not_enough_evidence" and verdict["lacking"] == [2], verdict
    with pytest.raises(NotReconstructable, match="could not be verified"):
        MT.refuse_if_needed(verdict, {1: "s1", 2: "s2"})


def test_every_selected_part_is_kept_and_debris_is_dropped(tmp_path):
    obs, views, sfm, (a, b) = _scene(tmp_path)
    debris = trimesh.creation.icosphere(subdivisions=1, radius=0.004)
    debris.apply_translation([0.03, 0.07, 0.06])          # floats where no view labels the object
    mesh = trimesh.util.concatenate([a, b, debris])
    v, f, kept, report = MT.select_parts(obs, np.asarray(mesh.vertices), np.asarray(mesh.faces), views, 1, [1, 2])
    parts = {p["component"]: p for p in report["parts"] if p["kept"]}
    assert set(parts) == {1, 2} and len(v) == len(a.vertices) + len(b.vertices)
    assert sum(not p["kept"] for p in report["parts"]) == 1 and report["lost"] == []
    assert len(kept) == len(v)


def test_a_selected_object_without_surface_refuses_the_model(tmp_path):
    obs, views, sfm, (a, b) = _scene(tmp_path)
    with pytest.raises(NotReconstructable, match="largely missing"):
        MT.select_parts(obs, np.asarray(a.vertices), np.asarray(a.faces), views, 1, [1, 2])


def test_a_single_tap_dataset_has_no_components(tmp_path):
    class Plain:
        job_dir, manifest = tmp_path, {"mask_revision": "0123456789abcdef"}
    assert MT.directory(Plain()) is None and MT.selections(Plain()) == []
    assert MT.directory(object()) is None


# --------------------------------------------------------------------------- the whole pipeline, COLMAP replaced

class TwoObjectObs(InstanceObs):
    """The dataset interface the pipeline reads, on the analytic two-object scene."""
    revision = "fedcba9876543210"
    size = SIZE
    K = K
    labels_hook = None

    def __init__(self, root, maps, depth):
        super().__init__(root, maps)
        self.maps, self.depths = maps, depth

    def K_for(self, size):
        assert tuple(size) == SIZE
        return K

    def image(self, frame_id, prefer="working"):
        image = np.full((SIZE[1], SIZE[0], 3), 230, np.uint8)
        image[self.maps[frame_id] == 1] = (40, 90, 200)
        image[self.maps[frame_id] == 2] = (200, 120, 40)
        return image, K

    def labels(self, frame_id, size=None):
        assert size is None or tuple(size) == SIZE
        return (self.maps[frame_id] > 0).astype(np.uint8)

    def depth(self, frame_id):
        return {"depth": self.depths[frame_id], "K": K, "conf": None}


@pytest.mark.parametrize("mode", ["rigid", "independent"])
def test_pipeline_keeps_both_objects_or_refuses_a_moved_one(tmp_path, monkeypatch, mode):
    from scanforge_server.handheld.recon import mvs, pipeline

    obs_, views, sfm, (a, b) = _scene(tmp_path / "data", mode)
    depth = {}
    for k, T in sfm.poses.items():
        moved = b.copy()
        moved.apply_transform(_moved(k, mode))
        both = trimesh.util.concatenate([a, moved])
        depth[k] = MeshRenderer(both.vertices, both.faces).depth(K, T, SIZE)
    obs = TwoObjectObs(tmp_path / "job", obs_.maps if hasattr(obs_, "maps") else {
        k: cv2.imread(str(tmp_path / "data/hh/masks/0123456789abcdef/instances_track" / f"f_{k:06d}.png"),
                      cv2.IMREAD_UNCHANGED) for k in sfm.poses}, depth)

    def fake_sfm(obs, segment, work, **kwargs):
        sfm.stats = {"frames_used": len(sfm.poses), "frames_registered": len(sfm.poses)}
        return sfm

    def fake_mvs(obs, sfm_m, trusted, segment, work, **kwargs):
        return [mvs.StereoView(i, K, trusted[i], depth[i], obs.labels(i) > 0) for i in trusted]

    monkeypatch.setattr(pipeline.F, "run_sfm", fake_sfm)
    monkeypatch.setattr(pipeline.M, "run_mvs", fake_mvs)
    config = pipeline.ReconConfig(grid=120, coarse_grid=140, hull_width=SIZE[0])
    if mode == "independent":
        # the pipeline's own class: other test files reload the package
        with pytest.raises(pipeline.NotReconstructable, match="moved relative to each other"):
            pipeline.reconstruct(obs, tmp_path / "out", config)
        saved = json.loads((tmp_path / "out/selections.json").read_text())
        assert saved["rigidity"]["verdict"] == "not_rigid" and saved["rigidity"]["moved"] == [2]
        return
    report = pipeline.reconstruct(obs, tmp_path / "out", config)
    multi = report["selections"]
    assert multi["rigidity"]["verdict"] == "rigid"
    assert [s["id"] for s in multi["selections"]] == ["s1", "s2"]
    kept = {p["component"] for p in multi["parts"]["parts"] if p["kept"]}
    assert kept == {1, 2} and multi["parts"]["lost"] == []
    assert report["shape_prior"]["enabled"] is False and "several tapped objects" in report["shape_prior"]["reason"]
    mesh = trimesh.load(tmp_path / "out/surface_object.ply", process=False)
    parts = mesh.split(only_watertight=False)
    assert len(parts) >= 2                                   # two separate objects, both delivered
    centres = sorted(float(p.bounds.mean(axis=0)[0]) for p in parts if p.area > 1e-4)
    assert centres[0] < 0.02 and centres[-1] > 0.055          # one near the origin, one at the offset (x 0.075)


# --------------------------------------------------------------------------- after the cross-provider review

def test_a_brief_move_and_return_is_not_rigid(tmp_path):
    obs, views, sfm, _ = _scene(tmp_path, "brief")
    verdict, _ = _verdict(obs, views, sfm)
    assert verdict["verdict"] == "not_rigid" and verdict["moved"] == [2], verdict
    assert verdict["components"]["2"]["longest_lag_run"] >= 3
    assert verdict["components"]["1"]["longest_lag_run"] == 0


def test_a_selected_object_reduced_to_a_crumb_refuses_the_model(tmp_path):
    obs, views, sfm, (a, b) = _scene(tmp_path)
    crumb = trimesh.creation.icosphere(subdivisions=2, radius=0.004)
    crumb.apply_translation(OFFSET)                         # inside the second object's outline in every view
    mesh = trimesh.util.concatenate([a, crumb])
    with pytest.raises(NotReconstructable, match="largely missing"):
        MT.select_parts(obs, np.asarray(mesh.vertices), np.asarray(mesh.faces), views, 1, [1, 2])


def test_crumbs_are_dropped_without_rendering(tmp_path):
    obs, views, sfm, (a, b) = _scene(tmp_path)
    crumb = trimesh.Trimesh([[0.2, 0.2, 0.2], [0.21, 0.2, 0.2], [0.2, 0.21, 0.2]], [[0, 1, 2]], process=False)
    mesh = trimesh.util.concatenate([a, b, crumb])
    _, _, _, report = MT.select_parts(obs, np.asarray(mesh.vertices), np.asarray(mesh.faces), views, 1, [1, 2])
    assert report["crumbs_dropped"] == 1 and report["lost"] == []
    assert all(v > 0.9 for v in report["kept_coverage_median"].values())


# --------------------------------------------------------------------------- segmentation fusion through its staging

class FakeCtx:
    """The parts of a stage context multi_target.segment uses; each "tracker run" writes the layout run_tracker
    writes, with the object the seed points at (left box for x < 0.5, right box otherwise)."""

    def __init__(self, root, lose_right_after=None):
        self.root, self.calls, self.lose_right_after = root, [], lose_right_after

    def progress(self, fraction, text):
        pass

    def python_stage(self, stage, module, *args):
        from scanforge_server.handheld.provenance import atomic_json
        request = json.loads((self.root / "hh/mask_request.json").read_text())
        out = self.root / request["staging"]
        right = request["seed"]["x"] >= 0.5
        self.calls.append(request["seed"]["x"])
        rows = []
        for fid in range(6):
            lab = np.zeros((40, 60), np.uint8)
            lost = right and self.lose_right_after is not None and fid > self.lose_right_after
            if not lost:
                if right:
                    lab[10:30, 36:52] = O
                else:
                    lab[10:30, 6:22] = O
            L.save(out / f"labels_track/f_{fid:06d}.png", lab)
            L.save(out / f"labels/f_{fid:06d}.png", lab)
            rows.append({"id": fid, "identity_status": "lost" if lost else "tracking",
                         "tracklet_id": None if lost else 1, "excluded": False,
                         "scores": {"unexplained": False}, "label_counts": L.label_counts(lab)})
        (out / "review").mkdir(parents=True, exist_ok=True)
        atomic_json(out / "review/index.json", [])
        (out / "events.jsonl").write_text(json.dumps({"event": "seed", "id": 0}) + "\n")
        from collections import Counter
        atomic_json(out / "report.json", {"version": 1, "segmenter": "tracker", "status": "ok", "review_reasons": [],
                                          "identity_config": {}, "frames": rows,
                                          "counts": dict(Counter(r["identity_status"] for r in rows)),
                                          "warnings": [], "corrections": {}, "resources": {"seconds": 1.0}})


def _job_dir(root):
    from PIL import Image
    (root / "hh/track").mkdir(parents=True)
    for fid in range(6):
        Image.fromarray(np.full((40, 60, 3), 128, np.uint8)).save(root / f"hh/track/f_{fid:06d}.jpg")
    (root / "hh/frames.json").write_text(json.dumps({"frames": [{"id": fid, "t": float(fid)} for fid in range(6)]}))
    (root / "hh/spaces.json").write_text(json.dumps({}))
    return root


@pytest.mark.parametrize("lose", [None, 2])
def test_segment_runs_one_tracker_per_tap_and_publishes_fused_maps(tmp_path, lose):
    root = _job_dir(tmp_path / "job")
    staging = root / "hh/mask_work"
    staging.mkdir(parents=True)
    taps = [{"id": "s1", "frame_id": 0, "point": [0.25, 0.5]}, {"id": "s2", "frame_id": 0, "point": [0.75, 0.5]}]
    request = {"seed": {"frame_id": 0, "x": 0.25, "y": 0.5, "prompt": "left"}, "staging": "hh/mask_work"}
    ctx = FakeCtx(root, lose)
    report = MTG.segment_per_tap(ctx, root, request, taps, staging)
    assert ctx.calls == [0.25, 0.75]                       # one run per tap, the seed first
    assert sorted(p.name for p in staging.iterdir()) == ["events.jsonl", "instances", "instances_track", "labels",
                                                        "labels_track", "report.json", "review", "thumbs"]
    inst = cv2.imread(str(staging / "instances_track/f_000001.png"), cv2.IMREAD_UNCHANGED)
    assert set(np.unique(inst)) == {0, 1, 2}
    assert report["multi_target"]["components"] == [1, 2] and report["multi_target"]["duplicates"] == []
    late = cv2.imread(str(staging / "instances_track/f_000004.png"), cv2.IMREAD_UNCHANGED)
    if lose is None:
        assert report["counts"] == {"tracking": 6} and set(np.unique(late)) == {0, 1, 2}
    else:
        # the right box is lost, confidently (no unexplained blob): the frames stay usable with the left box only
        assert report["counts"] == {"tracking": 6} and set(np.unique(late)) == {0, 1}
    events = (staging / "events.jsonl").read_text().splitlines()
    assert [json.loads(e)["selection"] for e in events] == ["s1", "s2"]


def test_two_trackers_on_one_object_reject_both_tracklets_everywhere():
    """Measured on the synthetic independent variant 1: after both lost their objects, both trackers re-acquired the
    first box. Every frame of both tracklets becomes unusable, also the frames before they met."""
    left = np.zeros((10, 10), bool)
    left[2:6, 2:6] = True
    right = np.zeros((10, 10), bool)
    right[2:6, 6:9] = True
    def row(fid, tracklet):
        return {"id": fid, "identity_status": "tracking" if tracklet else "lost", "tracklet_id": tracklet}
    rows = [{0: row(0, "a1"), 1: row(1, "a1"), 2: row(2, "a2"), 3: row(3, "a2")},
            {0: row(0, "b1"), 1: row(1, "b2"), 2: row(2, "b2"), 3: row(3, "b2")}]
    masks = {0: [left, right], 1: [left, left], 2: [left, left], 3: [left, left | right]}
    rejected = MTG.identity_conflicts(masks, rows, [1, 2])
    assert rejected == {0: {"a1", "a2"}, 1: {"b2"}}
    assert MTG.reject_tracklets(rows, rejected) == 7
    assert [rows[1][f]["identity_status"] for f in range(4)] == ["tracking", "uncertain", "uncertain", "uncertain"]
    assert all(rows[0][f]["identity_status"] == "uncertain" for f in range(4))
    assert MTG.identity_conflicts(masks, rows, [1, 1]) == {}          # taps on one object never conflict


def test_segment_runs_the_joint_tracker_once_with_every_tap(tmp_path):
    root = _job_dir(tmp_path / "job")
    staging = root / "hh/mask_work"
    staging.mkdir(parents=True)
    taps = [{"id": "s1", "frame_id": 0, "point": [0.25, 0.5]}, {"id": "s2", "frame_id": 0, "point": [0.75, 0.5]}]
    request = {"seed": {"frame_id": 0, "x": 0.25, "y": 0.5}, "staging": "hh/mask_work"}
    calls = []
    from scanforge_server.handheld.provenance import atomic_json

    class Ctx:
        def progress(self, *a):
            pass

        def python_stage(self, name, module, *args):
            calls.append((name, module, args))
            sent = json.loads((root / "hh/mask_request.json").read_text())
            assert sent["taps"] == taps and sent["staging"] == "hh/mask_work"
            atomic_json(staging / "report.json", {"version": 1, "segmenter": "tracker", "status": "ok",
                                                  "identity_config": {}, "frames": [], "counts": {}})

    MTG.segment(Ctx(), root, request, taps, staging)
    assert calls == [("masks", "scanforge_server.handheld.joint_track", ("masks", str(root)))]
