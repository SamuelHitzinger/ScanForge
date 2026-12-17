"""Tracker-first segmentation (track_video): colour completion, hand gating, guards, driver."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from scanforge_server.handheld import labels
from scanforge_server.handheld.masks import reconstruction_usable, stage_config, validate_report
from scanforge_server.handheld.track_video import (ColourModel, Guard, completion_candidate, depth_contrast,
                                                   hand_inside_seed, hand_is_occluder, hand_is_target, run_tracker,
                                                   tracker_config, verify_completion)

from test_hh_masks import fake_job

WHITE, PURPLE, BLACK, SKIN = (235, 235, 230), (110, 40, 90), (20, 20, 25), (220, 170, 140)


def duck(shape=(120, 160)):
    """White sheet; purple body (rows 40-80, cols 40-80) with a black hat (rows 40-80, cols 80-100)."""
    image = np.full((*shape, 3), WHITE, np.uint8)
    body = np.zeros(shape, bool)
    body[40:80, 40:80] = True
    hat = np.zeros(shape, bool)
    hat[40:80, 80:100] = True
    image[body], image[hat] = PURPLE, BLACK
    return image, body, hat


def test_colour_completion_finds_the_dropped_part_and_verification_rejects_a_spill():
    cfg = tracker_config()
    image, body, hat = duck()
    colour = ColourModel(image, body | hat, cfg)
    grown, points, box = completion_candidate(body, colour.log_ratio(image), cfg)
    assert grown[40:80, 83:100].all() and not grown[~(hat | body)].any()  # beyond a 2 px rim
    assert len(points) == 2 and box[0] <= 40 and box[2] >= 99
    assert verify_completion(body | hat, body, grown, cfg)[0]
    spill = body | hat
    spill[10:40, 40:100] = True  # beyond the grown extent: the box head took the sheet too
    assert not verify_completion(spill, body, grown, cfg)[0]
    assert not verify_completion(hat, body, grown, cfg)[0]  # lost the tracked part
    # A whole mask leaves nothing to complete.
    assert completion_candidate(body | hat, colour.log_ratio(image), cfg) is None


def test_completion_never_grows_into_the_hand_or_beyond_its_window():
    cfg = tracker_config()
    image, body, hat = duck()
    colour = ColourModel(image, body | hat, cfg)
    assert completion_candidate(body, colour.log_ratio(image), cfg, hand=hat) is None
    far = image.copy()
    far[100:118, 0:20] = PURPLE  # object-coloured, but not connected to the target
    far[40:80, 100:150] = BLACK    # connected, but the hat now reaches past the search window
    grown, _, _ = completion_candidate(body, colour.log_ratio(far), cfg)
    assert not grown[100:118, 0:20].any()
    assert grown[40:80, 83:100].all() and not grown[:, 101:].any()


def test_a_hand_detection_on_the_target_is_rejected_but_a_real_hand_is_kept():
    cfg = tracker_config()
    image, body, hat = duck()
    image[85:120, 30:90] = SKIN
    real = np.zeros(body.shape, bool)
    real[85:120, 30:90] = True
    ratio = ColourModel(image, body | hat, cfg).log_ratio(image)
    assert hand_is_target(hat, body, ratio, cfg)            # the black hat beside the body
    assert hand_is_target(hat, None, ratio, cfg)            # no target yet: it looks like the object
    assert not hand_is_target(real, body | hat, ratio, cfg)  # skin below the object
    assert hand_is_target(np.zeros_like(real), body, ratio, cfg)


def test_a_hand_swallowed_by_the_seed_mask_is_separated_but_a_part_of_the_object_is_not():
    """The tap's mask took the fingers holding the object along (seen on rendered recordings: 95 % of the hand).
    Such a hand is taken out at the seed; a distinct part of the object never is: the black hat is a minor part of
    a different colour standing out of the background as well, and only the skin test tells the two apart."""
    cfg = tracker_config()
    image, body, hat = duck()
    fingers = np.zeros(body.shape, bool)
    fingers[62:80, 40:56] = True
    image[fingers] = SKIN
    seed = body | hat                                       # the fingers lie inside the body's square
    depth = np.full(body.shape, .6)
    depth[seed] = .45
    depth[fingers] = .30
    tap = [(60., 50.)]
    assert hand_inside_seed(fingers, seed, tap, image, depth, None, cfg)
    assert not hand_inside_seed(hat, seed, tap, image, depth, None, cfg)           # not skin
    assert hand_inside_seed(hat, seed, tap, image, depth, None, {**cfg, 'hand_inside_seed_min_skin': 0.})
    assert not hand_inside_seed(fingers, seed, [(45., 70.)], image, depth, None, cfg)   # holds the tap
    assert not hand_inside_seed(fingers, seed, tap, image, None, None, cfg)         # no depth, no override
    # Depth cannot tell fingers from a part of the object (a hand gripping from below lies at the object's own
    # depth); it only rules out what lies flat in the scene, such as a print or a fold of the sheet.
    flat = np.full(body.shape, .6)
    assert not hand_inside_seed(fingers, seed, tap, image, flat, None, cfg)
    assert not hand_inside_seed(body, seed, [(90., 50.)], image, depth, None, cfg)   # most of the mask
    assert not hand_inside_seed(fingers, fingers, tap, image, depth, None, cfg)     # nothing else left


def test_guard_statuses_and_only_accepted_frames_move_its_references():
    cfg = tracker_config()
    image, body, hat = duck()
    obj = body | hat
    ratio = ColourModel(image, obj, cfg).log_ratio(image)
    no_hand = np.zeros_like(obj)
    guard = Guard(cfg)
    assert guard.judge(obj, 2., ratio, no_hand, 0.)[:2] == ('tracking', 'accepted')
    assert guard.judge(obj, -1., ratio, no_hand, .1)[:2] == ('lost', 'absent')
    sheet = np.zeros_like(obj)
    sheet[0:30, 0:100] = True  # white sheet: not object-coloured
    assert guard.judge(sheet, 3., ratio, no_hand, .1)[:2] == ('uncertain', 'colour')
    big = np.zeros_like(obj)
    big[5:115, 5:155] = True
    big_image = np.full_like(image, PURPLE)
    assert guard.judge(big, 3., ColourModel(image, obj, cfg).log_ratio(big_image), no_hand, .1)[:2] == ('uncertain', 'area_jump')
    split = np.zeros_like(obj)
    split[40:80, 40:60] = split[40:80, 90:110] = True
    image2 = image.copy()
    image2[40:80, 60:90] = WHITE
    image2[40:80, 90:110] = BLACK
    assert guard.judge(split, 3., ColourModel(image, obj, cfg).log_ratio(image2), no_hand, .1)[1] == 'fragmented'
    bridged = np.zeros_like(obj)
    bridged[40:80, 61:89] = True  # fingers across the object join its pieces
    assert guard.judge(split, 3., ColourModel(image, obj, cfg).log_ratio(image2), bridged, .1)[0] == 'tracking'
    assert list(guard.areas) == [obj.mean(), split.mean()]
    depth = np.full((120, 160), .3, np.float32)
    assert guard.judge(obj, 3., ratio, no_hand, .2, depth=depth)[0] == 'tracking'
    assert guard.judge(obj, 3., ratio, no_hand, .25, depth=depth + .5)[:2] == ('uncertain', 'depth_jump')


class FakeTracker:
    """Deterministic adapter. Propagation drops the right third of the target (the dark part
    SAM forgets) unless a whole mask was conditioned; box_mask returns the whole target."""

    def __init__(self, image, whole, *, absent=(), hand=None):
        self.image, self.whole, self.absent = image, whole, set(absent)
        self.hand = hand
        self.prompts, self.propagated, self.conditioned, self.starts, self.forgotten = [], [], [], [], []
        self.config = {}

    def seed_mask(self, image, *, points, point_labels, hand_mask, **kwargs):
        return self.whole & ~hand_mask, .95

    def image_mask(self, image, **kwargs):
        return self.hand if self.hand is not None else np.zeros(image.shape[:2], bool), .9

    def hands(self, image):
        return [self.hand] if self.hand is not None else []

    def start(self, image_size, *, reverse=False):
        self.starts.append(reverse)
        return {'reverse': reverse, 'whole': False}

    def prompt(self, session, index, masks, image_size):
        self.prompts.append((session['reverse'], index, sorted(masks)))
        if 1 in masks:
            session['whole'] = bool((masks[1] == self.whole).all())

    def propagate(self, session, image, index):
        self.propagated.append((session['reverse'], index))
        if index in self.absent:
            return np.zeros(image.shape[:2], bool), None, -5.
        obj = self.whole.copy()
        if not session['whole']:
            columns = np.nonzero(self.whole.any(0))[0]
            obj[:, columns[0] + 2 * (columns[-1] - columns[0] + 1) // 3:] = False
        hand = self.hand.copy() if self.hand is not None and session.get('hand') else None
        return obj, hand, 4.

    def box_mask(self, session, index, image, points, box):
        return self.whole.copy()

    def forget(self, session, index):
        self.forgotten.append((session['reverse'], index))

    def condition(self, session, index, image, mask):
        self.conditioned.append((session['reverse'], index))
        session['whole'] = bool((mask == self.whole).all())
        return True

    def resources(self):
        return {'peak_vram_bytes': 0, 'device': 'fake'}


def duck_job(root, count=5, seed=2):
    """The fake job's 80x100 frames: purple body (cols 20-50) and black hat (cols 50-80), rows 20-60."""
    req = fake_job(root, count)
    whole = np.zeros((80, 100), bool)
    whole[20:60, 20:80] = True
    image = np.full((80, 100, 3), WHITE, np.uint8)
    image[20:60, 20:50], image[20:60, 50:80] = PURPLE, BLACK
    from PIL import Image
    for fid in range(count):
        Image.fromarray(image).save(root / f'hh/track/f_{fid:06d}.jpg', quality=98)
    req['seed'] = {'frame_id': seed, 'x': .3, 'y': .5}
    req['tracker'] = tracker_config({'no_hand_band_px': 1.})
    req['segmenter'] = 'tracker'
    return req, image, whole


def empty_sheet(root, fids, shape=(80, 100)):
    """Frames that really show no target: a textured white sheet (observable, nothing on it)."""
    from PIL import Image
    rng = np.random.default_rng(0)
    for fid in fids:
        sheet = np.clip(np.array(WHITE) + rng.normal(0, 12, (*shape, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(sheet).save(root / f'hh/track/f_{fid:06d}.jpg', quality=98)


def test_driver_completes_dropped_parts_into_memory_in_both_directions(tmp_path):
    req, image, whole = duck_job(tmp_path)
    models = FakeTracker(image, whole)
    report = run_tracker(tmp_path, req, models)
    validate_report(report)
    assert report['counts'] == {'tracking': 5} and report['segmenter'] == 'tracker'
    # Each direction primes from the seed; the backward one never reuses a forward prediction.
    assert models.starts == [False, True]
    assert models.propagated[:3] == [(False, 2), (False, 3), (False, 4)]
    assert models.propagated[3:] == [(True, 2), (True, 1), (True, 0)]
    # The seed conditions the whole object, so nothing is dropped and nothing completed.
    assert models.conditioned == []
    rows = {r['id']: r for r in report['frames']}
    assert rows[2]['scores']['reason'] == 'trusted_anchor' and rows[2]['direction'] == 'forward'
    assert {rows[i]['direction'] for i in (0, 1)} == {'backward'}
    lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000004.png')
    assert (lab == labels.OBJECT)[25:55, 25:75].all()


def test_driver_feeds_a_verified_whole_object_back_as_memory(tmp_path):
    req, image, whole = duck_job(tmp_path)
    models = FakeTracker(image, whole)
    original = models.prompt
    def partial_seed(session, index, masks, image_size):
        original(session, index, masks, image_size)
        session['whole'] = False  # SAM forgot the hat right after the seed
    models.prompt = partial_seed
    report = run_tracker(tmp_path, req, models)
    # The first propagated frame in each direction is completed and becomes memory; later
    # frames then propagate the whole object without another completion.
    assert models.conditioned == [(False, 3), (True, 1)]
    rows = {r['id']: r for r in report['frames']}
    assert rows[3]['scores']['completion']['accepted'] and rows[3]['scores']['conditioned']
    assert 'completion' not in rows[4]['scores']
    assert all(reconstruction_usable(r) for r in report['frames'])
    lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000003.png')
    assert (lab == labels.OBJECT)[25:55, 62:75].all()  # the completed part of the hat is OBJECT


def test_absent_frames_are_lost_and_reacquisition_starts_a_new_tracklet(tmp_path):
    req, image, whole = duck_job(tmp_path, count=6, seed=0)
    empty_sheet(tmp_path, (2, 3))
    models = FakeTracker(image, whole, absent={2, 3})
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    assert [rows[i]['identity_status'] for i in range(6)] == ['tracking', 'tracking', 'lost', 'lost', 'tracking', 'tracking']
    assert rows[1]['tracklet_id'] == 't0' and rows[4]['tracklet_id'] == rows[5]['tracklet_id'] == 't4'
    # Confidently absent frames are unusable but need no review (no uncertain frame here).
    assert report['status'] == 'ok'
    assert not (labels.load(tmp_path / req['staging'] / 'labels_track/f_000002.png') == labels.OBJECT).any()
    events = [json.loads(line) for line in (tmp_path / req['staging'] / 'events.jsonl').read_text().splitlines()]
    assert {'event': 'reacquired', 'id': 4, 'direction': 'forward'} in events
    kinds = {e['id']: e['kind'] for e in json.loads((tmp_path / 'hh/review/index.json').read_text())}
    # A confident absence needs no look in review.
    assert kinds[0] == 'seed' and kinds[4] == 'reacquire' and 2 not in kinds


def test_excluded_frames_never_reach_the_tracker_and_review_taps_reprompt(tmp_path):
    req, image, whole = duck_job(tmp_path, count=6, seed=0)
    req['corrections'] = {'excluded_intervals': [{'from_id': 2, 'to_id': 3}],
                          'points': {'5': [[.5, .5, 'object']]}}
    models = FakeTracker(image, whole)
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    # Excluded frames get no SAM index: SAM sees exactly the other frames, consecutively.
    assert {index for _, index in models.propagated} == {rows[f]['sam_index'] for f in (0, 1, 4, 5)} == {0, 1, 2, 3}
    assert 'sam_index' not in rows[2] and 'sam_index' not in rows[3]
    assert rows[2]['excluded'] and rows[3]['excluded'] and not reconstruction_usable(rows[3])
    assert (False, rows[5]['sam_index'], [1]) in models.prompts and rows[5]['candidate'] == 'anchor'


def test_a_hand_box_over_the_target_never_becomes_the_hand_object(tmp_path):
    req, image, whole = duck_job(tmp_path, count=3, seed=0)
    hat_box = np.zeros((80, 100), bool)
    hat_box[20:60, 50:80] = True
    models = FakeTracker(image, whole, hand=hat_box)
    report = run_tracker(tmp_path, req, models)
    assert all(2 not in objs for _, _, objs in models.prompts)
    events = [json.loads(line) for line in (tmp_path / req['staging'] / 'events.jsonl').read_text().splitlines()]
    assert any(e['event'] == 'hand_rejected_as_target' for e in events)
    assert report['counts'] == {'tracking': 3}


def test_fingers_inside_the_seed_mask_become_the_hand_and_leave_the_object(tmp_path):
    """The tap's mask held the fingers too: at the seed they are prompted as the hand, the object without them."""
    req, image, whole = duck_job(tmp_path, count=3, seed=0)
    fingers = np.zeros((80, 100), bool)
    fingers[45:60, 25:40] = True                              # inside the object's mask, below the tap (30, 40)
    image[fingers] = SKIN
    from PIL import Image
    for fid in range(3):
        Image.fromarray(image).save(tmp_path / f'hh/track/f_{fid:06d}.jpg', quality=98)
        depth = np.full((40, 50), .6, np.float32)
        depth[10:30, 10:40] = .45
        np.savez(tmp_path / f'hh/depth/f_{fid:06d}.npz', depth=depth, valid=np.ones((40, 50), bool), t_unc_ms=0.)
    handed = []

    class Recording(FakeTracker):
        def prompt(self, session, index, masks, image_size):
            handed.append({k: v.copy() for k, v in masks.items()})
            super().prompt(session, index, masks, image_size)

    models = Recording(image, whole, hand=fingers)
    report = run_tracker(tmp_path, req, models)
    seed_prompts = [objs for reverse, index, objs in models.prompts if index == 0]
    assert seed_prompts and all(objs == [1, 2] for objs in seed_prompts)
    assert all(not m[1][fingers].any() and m[2][fingers].all() for m in handed if 2 in m)
    events = [json.loads(line) for line in (tmp_path / req['staging'] / 'events.jsonl').read_text().splitlines()]
    assert any(e['event'] == 'hand_inside_seed' and e['object_kept'] > .85 for e in events)
    assert any('also held a hand' in w for w in report['warnings'])
    assert report['status'] == 'needs_review' and any('hand was separated' in r for r in report['review_reasons'])


def test_a_hand_as_large_as_the_scene_never_becomes_the_hand_object(tmp_path):
    """A skin-coloured table: one detection over most of the frame is scenery, not a hand."""
    req, image, whole = duck_job(tmp_path, count=3, seed=0)
    table = np.zeros((80, 100), bool)
    table[:, 40:] = True                                      # 60 % of the frame, at three borders
    table &= ~whole
    models = FakeTracker(image, whole, hand=table)
    report = run_tracker(tmp_path, req, models)
    assert all(2 not in objs for _, _, objs in models.prompts)
    events = [json.loads(line) for line in (tmp_path / req['staging'] / 'events.jsonl').read_text().splitlines()]
    assert any(e['event'] == 'hand_rejected_as_scene' and e['borders'] == 3 for e in events)
    assert report['counts'] == {'tracking': 3}
    from scanforge_server.handheld.track_video import TRACKER_CONFIG, hand_is_scene
    arm = np.zeros((80, 100), bool)
    arm[50:, 60:] = True                                      # a hand and forearm from a corner: 12 %, two borders
    assert not hand_is_scene(arm, TRACKER_CONFIG)


def test_unresolvable_seed_tap_is_refused(tmp_path):
    req, image, whole = duck_job(tmp_path, count=3, seed=0)
    with pytest.raises(ValueError, match='seed tap'):
        run_tracker(tmp_path, req, FakeTracker(image, np.zeros_like(whole)))


def test_tracker_config_and_stage_config_selection():
    with pytest.raises(ValueError, match='Unknown tracker'):
        tracker_config({'nope': 1})
    with pytest.raises(ValueError):
        tracker_config({'area_jump': 1.})
    stored = stage_config(SimpleNamespace(job={}))
    assert 'segmenter' not in stored and 'tracker' not in stored  # stored jobs keep their provenance
    new = stage_config(SimpleNamespace(job={'segmenter': 'tracker', 'hh_tracker_config': {'colour_tau': 2.}}))
    assert new['segmenter'] == 'tracker' and new['tracker']['colour_tau'] == 2.
    assert 'tracker' not in stage_config(SimpleNamespace(job={'segmenter': 'identity'}))
    with pytest.raises(ValueError, match='segmenter'):
        stage_config(SimpleNamespace(job={'segmenter': 'nope'}))


def test_new_handheld_jobs_get_the_segmenter_setting(tmp_path, monkeypatch):
    from scanforge_server import jobs
    monkeypatch.setattr(jobs.settings, 'handheld_segmenter', 'tracker')
    store = jobs.JobStore(tmp_path)
    assert store.create('hh', 'handheld')['segmenter'] == 'tracker'
    with pytest.raises(ValueError, match='handheld'):
        store.create('p', 'photos')


def test_uncertain_frames_never_become_memory_and_contested_pixels_are_uncertain(tmp_path):
    req, image, whole = duck_job(tmp_path, count=4, seed=0)
    models = FakeTracker(image, whole)
    propagate = models.propagate
    def odd(session, image, index):
        obj, hand, logit = propagate(session, image, index)
        if index == 2:
            obj = np.zeros_like(obj)
            obj[0:10, 0:30] = True  # a white-sheet region: the colour guard rejects it
        if index == 3:
            hand = np.zeros_like(obj)
            hand[50:70, 20:80] = True  # a hand prediction overlapping the target's lower rows
        return obj, hand, logit
    models.propagate = odd
    box_mask = models.box_mask
    def wrong_box(session, index, image, points, box, **kwargs):
        if index == 2:  # the location prior's re-prompt fails here too
            out = np.zeros(image.shape[:2], bool)
            out[0:10, 0:30] = True
            return out
        return box_mask(session, index, image, points, box)
    models.box_mask = wrong_box
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    assert rows[2]['identity_status'] == 'uncertain' and rows[2]['scores']['reason'] == 'colour'
    assert models.forgotten == [(False, 2)]
    lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000003.png')
    assert (lab[52:58, 25:75] == labels.UNCERTAIN).all() and (lab[62:70, 25:75] == labels.OCCLUDER).all()


def test_unseen_colours_are_no_object_evidence():
    """A colour neither histogram has seen (a hand entering later, a new distractor) must not
    look like the target just because the background histogram is the larger one."""
    cfg = tracker_config()
    image, body, hat = duck()
    colour = ColourModel(image, body | hat, cfg)
    entering = image.copy()
    entering[body | hat] = SKIN
    ratio = colour.log_ratio(entering)
    assert np.allclose(ratio[body], 0.)
    assert not hand_is_target(body | hat, None, ratio, cfg)
    assert Guard(cfg).judge(body | hat, 3., ratio, np.zeros_like(body), 0.)[:2] == ('uncertain', 'colour')
    assert (colour.log_ratio(image)[body | hat] > cfg['colour_tau']).all()


def test_excluded_seed_is_replaced_by_the_nearest_object_tap_or_refused(tmp_path):
    req, image, whole = duck_job(tmp_path, count=6, seed=2)
    req['corrections'] = {'excluded_intervals': [{'from_id': 2, 'to_id': 2}],
                          'points': {'5': [[.5, .5, 'object']], '4': [[.5, .5, 'occluder']]}}
    models = FakeTracker(image, whole)
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    assert models.prompts[0] == (False, 5, [1]) and 'sam_index' not in rows[2]
    assert len(models.propagated) == 6  # 5, 4, 3 forward/backward from the anchor, then 1, 0 (2 excluded)
    assert report['frames'][2]['excluded'] and any('frame 5 anchors' in w for w in report['warnings'])
    req['corrections'] = {'excluded_intervals': [{'from_id': 2, 'to_id': 2}], 'points': {'4': [[.5, .5, 'occluder']]}}
    with pytest.raises(ValueError, match='excluded the seed frame'):
        run_tracker(tmp_path, req, FakeTracker(image, whole))


def test_taps_without_an_object_tap_correct_but_never_replace_the_target(tmp_path):
    req, image, whole = duck_job(tmp_path, count=4, seed=0)
    finger = np.zeros((80, 100), bool)
    finger[60:80, 40:60] = True
    req['corrections'] = {'points': {'2': [[.5, .9, 'occluder']], '3': [[.3, .5, 'background']]}}
    models = FakeTracker(image, whole, hand=finger)
    models.seed_mask = lambda *a, **k: pytest.fail('a negative-only correction resolved an object')
    calls = []
    def image_mask(image, *, points=None, point_labels=None, **kwargs):
        calls.append(point_labels)
        if point_labels and point_labels[0] == 1 and len(point_labels) > 1:  # background trim
            keep = np.ones((80, 100), bool)
            keep[:, :35] = False
            return keep, .9
        return finger, .9
    models.image_mask = image_mask
    seed_mask = FakeTracker.seed_mask.__get__(models)
    models.seed_mask = lambda *a, **k: seed_mask(*a, **k) if not calls else pytest.fail('replaced the target')
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    assert rows[2]['candidate'] == rows[3]['candidate'] == 'propagation'
    assert (False, 2, [2]) in models.prompts and all(1 not in objs for _, i, objs in models.prompts if i in (2, 3))
    lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000003.png')
    assert not (lab[:, :35] == labels.OBJECT).any() and (lab[25:55, 40:75] == labels.OBJECT).all()


@pytest.mark.skipif(os.environ.get('SCANFORGE_SLOW') != '1', reason='slow: loads SAM 2.1 on the GPU')
def test_real_session_conditioning_and_forgetting(tmp_path):
    """Against the installed HF Sam2Video: a completed mask becomes a CONDITIONING frame, and
    forgetting a rejected prompt removes its conditioning output."""
    from scanforge_server.config import settings
    from scanforge_server.handheld.track_video import TrackerModels
    image, body, hat = duck((480, 640))
    models = TrackerModels(str(settings.models_cache), tracker_config())
    try:
        session = models.start(image.shape[:2])
        models.prompt(session, 0, {1: body | hat}, image.shape[:2])
        models.propagate(session, image, 0)
        obj, _, logit = models.propagate(session, image, 1)
        assert logit > 0 and obj[body].mean() > .9
        target = session.obj_id_to_idx(1)
        assert models.condition(session, 1, image, body | hat)
        assert 1 in session.output_dict_per_obj[target]['cond_frame_outputs']
        assert 1 not in session.output_dict_per_obj[target]['non_cond_frame_outputs']
        models.prompt(session, 2, {1: body}, image.shape[:2])
        models.propagate(session, image, 2)
        assert 2 in session.output_dict_per_obj[target]['cond_frame_outputs']
        models.forget(session, 2)
        assert 2 not in session.output_dict_per_obj[target]['cond_frame_outputs']
        assert models.propagate(session, image, 3)[2] > 0
        # Neither the target nor the hand in view: both are reported absent.
        hand = np.zeros(image.shape[:2], bool)
        hand[380:480, 200:400] = True
        with_hand = image.copy()
        with_hand[hand] = SKIN
        models.prompt(session, 4, {2: hand}, image.shape[:2])
        assert models.propagate(session, with_hand, 4)[1] is not None
        empty = np.full_like(image, WHITE)
        for index in (5, 6, 7):
            obj, gone, logit = models.propagate(session, empty, index)
        assert logit <= 0 and gone is None
        obj, _, logit = models.propagate(session, image, 8)
        assert logit > 0 and obj[body].mean() > .9  # back in view: re-found from memory
    finally:
        models.close()


def test_a_detected_hand_must_stand_in_front_of_its_surroundings():
    cfg = tracker_config()
    hand = np.zeros((120, 160), bool)
    hand[60:100, 40:100] = True
    sheet = np.full((60, 80), .45, np.float32)        # depth maps are coarser than the image
    assert abs(depth_contrast(hand, sheet)) < 1e-6
    assert not hand_is_occluder(hand, sheet, None, cfg)  # a fold of the empty sheet
    held = sheet.copy()
    held[30:50, 20:50] = .25
    assert depth_contrast(hand, held) == pytest.approx(.2)
    assert hand_is_occluder(hand, held, None, cfg)
    assert hand_is_occluder(hand, None, None, cfg)       # no depth: no veto
    invalid = np.zeros_like(sheet, bool)
    assert hand_is_occluder(hand, sheet, invalid, cfg)   # unmeasured: no veto


def test_frames_with_neither_target_nor_hand_are_empty_lost_and_need_no_review(tmp_path):
    """Object and hand both out of view: no object, no occluder, no review demand, and the
    target is tracked again when it returns. A detector 'hand' on the empty sheet (flat
    depth) is not an occluder."""
    req, image, whole = duck_job(tmp_path, count=8, seed=0)
    req['tracker'] = tracker_config({'no_hand_band_px': 1., 'hand_detect_every': 3})
    empty_sheet(tmp_path, (2, 3, 4, 5))
    for fid in range(8):
        np.savez(tmp_path / f'hh/depth/f_{fid:06d}.npz', depth=np.full((40, 50), .45, np.float32),
                 valid=np.ones((40, 50), bool), t_unc_ms=0.)
    fold = np.zeros((80, 100), bool)
    fold[0:15, 70:100] = True  # GDINO 'hand' on a sheet fold, away from the target
    models = FakeTracker(image, whole, absent={2, 3, 4, 5}, hand=fold)
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    assert [rows[i]['identity_status'] for i in range(8)] == ['tracking', 'tracking'] + ['lost'] * 4 + ['tracking'] * 2
    assert all(2 not in objs for _, _, objs in models.prompts)
    for fid in (2, 3, 4, 5):
        lab = labels.load(tmp_path / req['staging'] / f'labels_track/f_{fid:06d}.png')
        assert not (lab == labels.OBJECT).any() and not (lab == labels.OCCLUDER).any()
    assert report['status'] == 'ok' and rows[6]['tracklet_id'] == 't6'


def test_review_is_requested_only_when_the_result_needs_it():
    from scanforge_server.handheld.track_video import review_needs
    cfg = tracker_config()
    frames = [{'id': i, 't': i / 16} for i in range(200)]
    def rows(statuses):
        return [{'id': i, 'identity_status': s, 'tracklet_id': 't0' if s == 'tracking' else None}
                for i, s in enumerate(statuses)]
    lens_covered = ['lost'] * 40  # confidently absent frames never count
    assert review_needs(rows(lens_covered + ['tracking'] * 150 + ['uncertain'] * 10), frames, cfg) == []
    long_run = review_needs(rows(lens_covered + ['tracking'] * 120 + ['uncertain'] * 40), frames, cfg)
    assert any('uncertain stretch' in r for r in long_run)
    scattered = ['tracking', 'tracking', 'tracking', 'uncertain'] * 40
    assert any('usable' in r for r in review_needs(rows(lens_covered + scattered), frames, cfg))
    assert review_needs(rows(['lost'] * 200), frames, cfg) == ['no usable frame']


def test_a_newly_seen_differently_lit_side_is_not_a_colour_failure():
    """Seed colours only: half the mask in an unseen darker shade still agrees enough; the empty
    sheet does not."""
    cfg = tracker_config()
    image, body, hat = duck()
    ratio_model = ColourModel(image, body | hat, cfg)
    shaded = image.copy()
    shaded[40:80, 40:60] = (60, 20, 50)  # the purple in shadow, never seen at the seed
    assert Guard(cfg).judge(body | hat, 3., ratio_model.log_ratio(shaded), np.zeros_like(body), 0.)[0] == 'tracking'
    sheet = np.zeros_like(body)
    sheet[0:30, 0:100] = True
    assert Guard(cfg).judge(sheet, 3., ratio_model.log_ratio(image), np.zeros_like(body), 0.)[1] == 'colour'


def test_a_publish_failure_raises_instead_of_hanging(tmp_path, monkeypatch):
    """Labels are written while tracking continues; a frame that cannot be written (full disk) must stop the run
    with its error, also when it is among the last frames still in flight after the end of the queue."""
    import threading
    from scanforge_server.handheld import track_video
    original = track_video.labels.save
    for bad in range(5):
        req, image, whole = duck_job(tmp_path / str(bad))
        def save(path, value, bad=bad):
            if path.name == f'f_{bad:06d}.png' and 'labels_track' in path.parts:
                raise OSError('disk full')
            return original(path, value)
        monkeypatch.setattr(track_video.labels, 'save', save)
        outcome = []
        def run():
            try:
                run_tracker(tmp_path / str(bad), req, FakeTracker(image, whole))
            except OSError as exc:
                outcome.append(str(exc))
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(30)
        assert not worker.is_alive(), f'hung on frame {bad}'
        assert outcome == ['disk full']
