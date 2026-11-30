"""Joint multi-object tracker (handheld/joint_track.py) with a deterministic fake SAM: identity decisions,
exclusivity, memory admission and the published outputs."""

import numpy as np
import pytest
from PIL import Image

from scanforge_server.handheld import joint_track as J
from scanforge_server.handheld import labels
from scanforge_server.handheld.masks import validate_report
from scanforge_server.handheld.track_video import tracker_config

from test_hh_masks import fake_job

WHITE, PURPLE, ORANGE = (235, 235, 230), (110, 40, 90), (230, 120, 20)
SHAPE = (80, 100)


def square(r0, r1, c0, c1):
    m = np.zeros(SHAPE, bool)
    m[r0:r1, c0:c1] = True
    return m


A, B = square(20, 60, 10, 35), square(20, 60, 60, 85)


def job(root, count=7, seed=2, twins=False, without_b=()):
    req = fake_job(root, count)
    for fid in range(count):
        image = np.full((*SHAPE, 3), WHITE, np.uint8)
        image[A] = PURPLE
        if fid not in without_b:
            image[B] = PURPLE if twins else ORANGE
        image[0, 0] = fid
        Image.fromarray(image).save(root / f"hh/track/f_{fid:06d}.jpg", quality=98)
    req["seed"] = {"frame_id": seed, "x": .2, "y": .5}
    req["taps"] = [{"id": "s1", "frame_id": seed, "point": [.2, .5]}, {"id": "s2", "frame_id": seed, "point": [.72, .5]}]
    req["tracker"] = tracker_config({"no_hand_band_px": 1.})
    req["segmenter"] = "tracker"
    return req


class FakeJoint:
    """``script[fid][k]`` overrides object k's proposal (mask, logit) on frame fid; else the truth square."""

    def __init__(self, script=None, rescue=True):
        self.script, self.rescue = script or {}, rescue
        self.truth = {1: A, 2: B}
        self.commits, self.rewinds, self.conditioned, self.prompts = [], [], [], []
        self.config = {}

    def seed_mask(self, image, *, points, point_labels, hand_mask, **kwargs):
        x, y = points[0]
        for m in self.truth.values():
            if m[int(round(y)), int(round(x))]:
                return m & ~hand_mask, .95
        return np.zeros(SHAPE, bool), .1

    def image_mask(self, image, **kwargs):
        return np.zeros(image.shape[:2], bool), .1

    def hands(self, image):
        return []

    def start(self, image_size, *, reverse=False):
        return {"reverse": reverse, "objects": set()}

    def prompt(self, session, index, masks, image_size):
        session["objects"] |= set(masks)
        self.prompts.append((session["reverse"], index, sorted(masks)))

    def step(self, session, image, index):
        fid = index                     # every frame is observable here: the compact SAM index is the frame id
        session["fid"] = fid
        out = {}
        for k in sorted(session["objects"]):
            if k == J.HAND:
                out[k] = (np.zeros(SHAPE, bool), -5.)
                continue
            out[k] = self.script.get(fid, {}).get(k, (self.truth[k].copy(), 4.))
        return out

    def commit(self, session, index, decisions):
        self.commits.append((session["reverse"], session["fid"], {k: (v if not isinstance(v, np.ndarray) else v.copy())
                                                                   for k, v in decisions.items()}))

    def box_mask(self, session, index, image, points, box, negatives=()):
        if not points or not self.rescue:
            return np.zeros(SHAPE, bool)
        x, y = points[0]
        for m in self.truth.values():
            if m[min(SHAPE[0] - 1, int(round(y))), min(SHAPE[1] - 1, int(round(x)))]:
                return m.copy()
        return np.zeros(SHAPE, bool)

    def condition_object(self, session, index, image, obj_id, mask):
        self.conditioned.append((session["reverse"], session["fid"], obj_id))
        return True

    def rewind(self, session, obj_id, indices):
        self.rewinds.append((session["reverse"], obj_id, list(indices)))

    def resources(self):
        return {"peak_vram_bytes": 0, "device": "fake"}


def run(tmp_path, script=None, rescue=True, **kw):
    req = job(tmp_path, **kw)
    models = FakeJoint(script, rescue)
    report = J.run_joint(tmp_path, req, models)
    return report, models, tmp_path / req["staging"]


def obj_rows(report, k):
    return {r["id"]: r["objects"][k - 1] for r in report["frames"]}


def test_two_still_objects_are_tracked_exclusively_in_both_directions(tmp_path):
    report, models, stage = run(tmp_path)
    validate_report(report)
    assert report["counts"] == {"tracking": 7}
    for fid in range(7):
        inst = labels.load_instances(stage / f"instances_track/f_{fid:06d}.png") \
            if hasattr(labels, "load_instances") else np.array(Image.open(stage / f"instances_track/f_{fid:06d}.png"))
        assert (inst == 1).sum() > .8 * A.sum() and (inst == 2).sum() > .8 * B.sum()
        assert not (inst == 1)[B].any() and not (inst == 2)[A].any()
        for k in (1, 2):
            code = np.array(Image.open(stage / f"objects/{k}/f_{fid:06d}.png"))
            assert set(np.unique(code)) <= {0, 1, 2, 3} and (code == 1).any()
    # every object's memory admitted on every frame, the hand too, both directions
    assert all(d[1] is not None and d[2] is not None for _, _, d in models.commits)
    assert {r for r, _, _ in models.commits} == {False, True}
    assert report["multi_target"]["version"] == J.VERSION


def test_a_mask_that_jumps_to_the_other_object_is_put_back_by_its_own_prior(tmp_path):
    jump = {fid: {2: (A | square(20, 60, 35, 40), 4.)} for fid in (4, 5)}
    report, models, stage = run(tmp_path, jump)
    o2 = obj_rows(report, 2)
    assert all(o2[f]["identity_status"] == "tracking" and o2[f]["source"] == "prior" for f in (4, 5))
    inst = np.array(Image.open(stage / "instances_track/f_000004.png"))
    assert (inst == 2)[B].mean() > .8 and not (inst == 2)[A].any()


def test_a_twin_that_jumps_onto_the_other_is_not_accepted_and_never_remembered(tmp_path):
    jump = {fid: {2: (A | square(20, 60, 35, 40), 4.)} for fid in (4, 5)}
    report, models, stage = run(tmp_path, jump, rescue=False, twins=True)
    o1, o2 = obj_rows(report, 1), obj_rows(report, 2)
    assert all(o1[f]["identity_status"] == "tracking" for f in range(7))
    for f in (4, 5):
        assert o2[f]["identity_status"] == "uncertain"
        assert o2[f]["reason"] in ("identity_conflict", "identity_ambiguous")
        assert o2[f]["memory"] is False
    forward = {fid: d for r, fid, d in models.commits if not r}
    assert forward[4][2] is None and forward[5][2] is None and forward[4][1] is not None
    # object 1 keeps its pixels; object 2's expected place is uncertain (not background), and it is back on frame 6
    inst = np.array(Image.open(stage / "instances_track/f_000004.png"))
    lab = labels.load(stage / "labels_track/f_000004.png")
    assert not (inst == 2).any() and (inst == 1).sum() > .8 * A.sum() * .8
    assert (lab[B] == labels.UNCERTAIN).mean() > .9
    assert o2[6]["identity_status"] == "tracking"


def test_slightly_overlapping_masks_keep_both_objects_but_neither_remembers_the_shared_pixels(tmp_path):
    bleed = {3: {2: (B | square(20, 60, 30, 60), 4.)}}            # object 2 grows left, 6 columns into object 1
    report, models, stage = run(tmp_path, bleed, rescue=False)
    assert obj_rows(report, 2)[3]["identity_status"] == "tracking"
    forward = {fid: d for r, fid, d in models.commits if not r}
    for k, other in ((1, square(20, 60, 30, 60)), (2, A)):
        remembered = forward[3][k]
        assert isinstance(remembered, np.ndarray) and not (remembered & other & A).any()
    lab = labels.load(stage / "labels_track/f_000003.png")
    assert (lab[A & square(20, 60, 30, 36)] != labels.OBJECT).all()


def test_an_absent_object_is_lost_and_does_not_block_the_frame(tmp_path):
    gone = {fid: {2: (np.zeros(SHAPE, bool), -5.)} for fid in (5, 6)}
    report, models, stage = run(tmp_path, gone, rescue=False, without_b=(5, 6))
    o2 = obj_rows(report, 2)
    assert o2[5]["identity_status"] == "lost"
    frame = {r["id"]: r for r in report["frames"]}[5]
    assert frame["identity_status"] in ("tracking", "uncertain")
    forward = {fid: d for r, fid, d in models.commits if not r}
    assert forward[5][2] is True          # SAM keeps modelling the disappearance


def test_two_taps_on_one_object_keep_it_once(tmp_path):
    req = job(tmp_path)
    req["taps"][1]["point"] = [.25, .45]
    report = J.run_joint(tmp_path, req, FakeJoint())
    assert len(report["multi_target"]["objects"]) == 1 and report["multi_target"]["duplicates"]
    assert [s["component"] for s in report["multi_target"]["selections"]] == [1, 1]
    assert any("same object" in w for w in report["warnings"])


def test_fuse_frame_blocks_a_frame_with_an_unlocated_unknown_object():
    cfg = tracker_config({"no_hand_band_px": 1.})
    shape = SHAPE
    none = np.zeros(shape, bool)
    rows = {1: {"identity_status": "tracking"}, 2: {"identity_status": "uncertain"}}
    lab, inst, status = J.fuse_frame({1: (A, A, A), 2: (none, none, none)}, none, none, rows, cfg, shape)
    assert status == "uncertain"
    assert not (lab == labels.OBJECT).any() and not inst.any()
    lab, inst, status = J.fuse_frame({1: (A, A, A), 2: (none, B, none)}, none, none, rows, cfg, shape)
    assert status == "tracking" and (lab[B] == labels.UNCERTAIN).all() and not (inst == 2).any()
    # a refused claim on object 1 does not take object 1's pixels; the expected place becomes uncertain
    lab, inst, status = J.fuse_frame({1: (A, A, A), 2: (none, A, B)}, none, none, rows, cfg, shape)
    assert status == "tracking" and (inst[A] == 1).mean() > .8 and (lab[B] == labels.UNCERTAIN).all()
    rows[2] = {"identity_status": "lost", "unexplained": False}
    assert J.fuse_frame({1: (A, A, A), 2: (none, none, none)}, none, none, rows, cfg, shape)[2] == "tracking"


def test_joint_config_refuses_unknown_settings():
    with pytest.raises(ValueError):
        J.joint_config({"nope": 1})


def test_combined_target_uses_one_memory_in_both_directions(tmp_path):
    req = job(tmp_path)
    models = FakeJoint({i: {1: (A | B, 4.)} for i in range(7)})
    report = J.run_joint(tmp_path, req, models, combined=True)
    assert report["counts"] == {"tracking": 7}
    assert models.prompts == [(False, 2, [1]), (True, 2, [1])]
    for row in report["frames"]:
        lab = labels.load(tmp_path / req["staging"] / f"labels_track/f_{row['id']:06d}.png")
        assert (lab[A] == labels.OBJECT).mean() > .8 and (lab[B] == labels.OBJECT).mean() > .8
        assert not (lab[:, 40:55] == labels.OBJECT).any()
        assert all(count > 0 for count in row["component_pixels"].values())


def test_empty_neighbour_does_not_request_an_interior_point():
    assert J.neighbour_negative(np.zeros(SHAPE, bool), 1., 1.) == []


def test_combined_seed_discards_proposal_that_ignores_negative_tap():
    class Oversized(FakeJoint):
        def seed_mask(self, image, **kwargs):
            return A | B, .99

        def image_mask(self, image, *, points, **kwargs):
            correct = A if points[0][0] < 50 else B
            return A | B, .99, [(A | B, .99), (correct, .9)]

    masks, _ = J.resolve_seeds(np.zeros((*SHAPE, 3), np.uint8), {}, [(20, 40), (70, 40)],
                               "", Oversized(), tracker_config(), check_negatives=True)
    assert np.array_equal(masks[0], A) and np.array_equal(masks[1], B)


def test_seed_with_hole_at_negative_click_still_checks_neighbour_extent():
    class Hollow(FakeJoint):
        def seed_mask(self, image, *, points, **kwargs):
            if points[0][0] < 50:
                return A, .95
            oversized = A | B
            oversized[37:44, 17:24] = False
            return oversized, .95

        def image_mask(self, image, **kwargs):
            return B, .9, [(B, .9)]

    masks, notes = J.resolve_seeds(np.zeros((*SHAPE, 3), np.uint8), {}, [(20, 40), (70, 40)],
                                   "", Hollow(), tracker_config(), check_negatives=True)
    assert np.array_equal(masks[0], A) and np.array_equal(masks[1], B)
    assert notes[1]["disputed_mask"][25, 20]


def test_rejected_foreground_region_abstains_from_carving(tmp_path):
    extra = square(40, 58, 36, 48)
    class WithOccluder(FakeJoint):
        def seed_mask(self, image, *, points, **kwargs):
            return (A if points[0][0] < 50 else A | B | extra), .95

        def image_mask(self, image, **kwargs):
            return B, .9, [(B, .9)]

    models = WithOccluder()
    models.truth[J.DISPUTED] = extra
    models.script = {i: {1: (A | B, 4.)} for i in range(7)}
    req = job(tmp_path)
    J.run_joint(tmp_path, req, models, combined=True)
    for fid in range(7):
        lab = labels.load(tmp_path / req["staging"] / f"labels_track/f_{fid:06d}.png")
        assert lab[50, 42] == labels.UNCERTAIN
        assert lab[50, 52] == labels.BACKGROUND


def test_a_doubted_seed_is_still_memory(tmp_path):
    """Measured on d_twin_rigid (2026-11-22): a seed that failed its guard was kept out of memory, and SAM then had
    no conditioning frame for that object (ValueError). The seed is always memory."""
    split = B.copy()
    split[38:42, :] = False                                      # the seed mask in two pieces: 'fragmented'
    report, models, stage = run(tmp_path, {2: {2: (split, 4.)}})
    seed_commits = [d for r, fid, d in models.commits if fid == 2]
    assert seed_commits and all(d[1] is True and d[2] is True for d in seed_commits)
