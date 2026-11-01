"""Tracker v2 (docs/PIPELINE-ROBUSTNESS-PLAN.md): observability, location prior, presence hysteresis,
track-before-confirm, continuity, evidence-driven hand detection, fragmentation and review."""
import numpy as np
from PIL import Image

from scanforge_server.handheld import cues
from scanforge_server.handheld.track_video import Guard, regions, review_needs, run_tracker, tracker_config

from test_hh_tracker import FakeTracker, duck_job, empty_sheet


def save(root, fid, image):
    Image.fromarray(image).save(root / f'hh/track/f_{fid:06d}.jpg', quality=98)


def test_observability_separates_a_covered_lens_and_black_frames_from_scenes():
    cfg = tracker_config()
    rng = np.random.default_rng(1)
    # A finger over the lens: a smooth, nearly flat brown field (real: luma std 2.3, edge energy 0.5).
    covered = (88 + 4 * np.linspace(0, 1, 80)[None, :] + np.zeros((60, 1))).astype(np.uint8)
    black = rng.integers(0, 20, (60, 80)).astype(np.uint8)
    scene = np.full((60, 80), 150, np.uint8)
    scene[20:40, 20:50] = 60
    assert cues.observability(covered, cfg)[0] == 'blank'
    assert cues.observability(black, cfg)[0] == 'dark'
    assert cues.observability(scene, cfg)[0] == 'ok'


def test_unobservable_frames_never_reach_sam_and_sam_indices_stay_consecutive(tmp_path):
    req, image, whole = duck_job(tmp_path, count=6, seed=0)
    for fid in (2, 3):
        save(tmp_path, fid, np.full((80, 100, 3), 25, np.uint8))  # lens covered
    models = FakeTracker(image, whole)
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    assert [rows[i]['scores']['reason'] for i in (2, 3)] == ['unobservable'] * 2
    assert [index for _, index in models.propagated] == [0, 1, 2, 3, 0]
    assert rows[4]['sam_index'] == 2 and rows[5]['sam_index'] == 3
    assert rows[4]['identity_status'] == 'tracking'


def test_location_prior_rescues_a_near_identical_frame_that_sam_drops(tmp_path):
    """SAM says 'absent' on a frame that looks just like the previous one: the prior's re-prompt
    finds the object again, it is accepted and written into memory."""
    req, image, whole = duck_job(tmp_path, count=5, seed=0)
    models = FakeTracker(image, whole, absent={3})
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    assert rows[3]['identity_status'] == 'tracking' and rows[3]['candidate'] == 'prior'
    assert rows[3]['scores']['prior_prompt']['dip'] and rows[3]['scores']['prior_prompt']['accepted']
    assert (False, 3) in models.conditioned


def test_hallucinated_small_masks_on_empty_frames_stay_absent(tmp_path):
    """Coming back needs more than staying: after an absence a weak, small SAM mask on the
    empty sheet is absence (not an uncertain object), and no unexplained loss."""
    req, image, whole = duck_job(tmp_path, count=8, seed=0)
    empty_sheet(tmp_path, range(2, 8))
    models = FakeTracker(image, whole, absent={2, 3})
    propagate = models.propagate

    def ghost(session, img, index):
        obj, hand, logit = propagate(session, img, index)
        if index >= 4:
            obj = np.zeros_like(obj)
            obj[5:12, 5:20] = True        # a small blob on the sheet
            return obj, hand, 1.8         # the logits measured for such masks: 1.4-2.3
        return obj, hand, logit
    models.propagate = ghost
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    assert {rows[i]['identity_status'] for i in range(2, 8)} == {'lost'}
    assert {rows[i]['scores']['reason'] for i in range(4, 8)} == {'weak_entry'}
    assert report['status'] == 'ok' and not any(rows[i]['scores'].get('unexplained') for i in range(2, 8))


def test_a_reentry_showing_new_colours_is_confirmed_after_consecutive_detections(tmp_path):
    """Track-before-confirm: the object returns showing colours the seed never had. Three
    consecutive confident detections of the usual size confirm it and the waiting frames are
    relabelled; its colours are learnt."""
    req, image, whole = duck_job(tmp_path, count=9, seed=0)
    empty_sheet(tmp_path, (2, 3))
    other = image.copy()
    other[whole] = (30, 160, 60)  # a green side
    for fid in range(4, 9):
        save(tmp_path, fid, other)
    models = FakeTracker(image, whole, absent={2, 3})
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    assert [rows[i]['identity_status'] for i in range(4, 9)] == ['tracking'] * 5
    assert {rows[i]['scores']['reason'] for i in (4, 5, 6)} == {'confirmed_entry'}
    assert rows[4]['tracklet_id'] == rows[8]['tracklet_id'] == 't4'


def test_continuity_accepts_a_newly_seen_side_and_learns_its_colours():
    cfg = tracker_config()
    guard = Guard(cfg)
    mask = np.zeros((60, 80), bool)
    mask[20:40, 20:50] = True
    ratio = np.full(mask.shape, -2.)          # no object colour at all
    status, reason, scores = guard.judge(mask, 8., ratio, np.zeros_like(mask), 0., prior=mask.copy())
    assert (status, reason) == ('tracking', 'accepted') and scores['by_continuity']
    shifted = np.roll(mask, 15, axis=1)       # same colours, but somewhere else: no continuity
    assert guard.judge(shifted, 8., ratio, np.zeros_like(mask), .1, prior=mask)[:2] == ('uncertain', 'colour')


def test_thin_parts_separated_by_a_few_pixels_are_not_a_second_object():
    mask = np.zeros((120, 160), bool)
    mask[30:90, 30:100] = True               # body
    mask[50:54, 103:150] = True              # a thin strand 3 px away
    far = np.zeros_like(mask)
    far[30:90, 30:100] = True
    far[40:80, 130:158] = True               # a second blob far away
    gap = .02 * np.hypot(*mask.shape)
    assert regions(mask, 50, rel_area=.1, gap_px=gap) == 1
    assert regions(far, 50, rel_area=.1, gap_px=gap) == 2


def test_hand_evidence_needs_skin_in_front_of_the_scene_and_reaching_in():
    cfg = tracker_config()
    h, w = 60, 80
    rgb = np.full((h, w, 3), (120, 120, 118), np.uint8)
    skin_rgb = (205, 150, 120)
    target = np.zeros((h, w), bool)
    target[20:40, 30:50] = True
    depth = np.full((h, w), .40, np.float32)
    valid = np.ones((h, w), bool)
    novelty = np.zeros((h, w), bool)
    # A skin-coloured patch lying flat on the table: no evidence.
    flat = rgb.copy()
    flat[40:60, 55:80] = skin_rgb
    assert cues.hand_evidence(flat, novelty, target, None, depth, valid, None, cfg) is None
    # The same patch 10 cm above the table, reaching in from the border: evidence.
    raised = depth.copy()
    raised[40:60, 55:80] = .30
    found = cues.hand_evidence(flat, novelty, target, None, raised, valid, None, cfg)
    assert found is not None and found[1]['near'] > 0
    # Something raised but not skin-like (a dark sleeve, clutter): no evidence.
    dark = rgb.copy()
    dark[40:60, 55:80] = (40, 30, 30)
    assert cues.hand_evidence(dark, novelty, target, None, raised, valid, None, cfg) is None
    # Back-off: the same evidence seen again (moved a little) is the same region; doubled is new.
    region = found[0]
    assert cues.same_region(np.roll(region, 3, axis=1), region)
    bigger = region.copy()
    bigger[20:60, 40:80] = True
    assert not cues.same_region(bigger, region)


def test_hand_detection_runs_only_on_evidence(tmp_path):
    req, image, whole = duck_job(tmp_path, count=8, seed=0)
    hand = np.zeros((80, 100), bool)
    hand[0:15, 70:100] = True
    models = FakeTracker(image, whole, hand=hand)
    calls = []
    original = models.hands

    def hands(img):
        calls.append(1)
        return original(img)
    models.hands = hands
    report = run_tracker(tmp_path, req, models)
    # Only the seed tap asks (no depth, no skin, no motion here): no cadence.
    assert report['detector']['calls'] == len(calls) == 1
    assert report['detector']['by_trigger'] == {'tap': 1}


def test_an_unexplained_loss_asks_for_review():
    cfg = tracker_config()
    frames = [{'id': i, 't': i / 10} for i in range(60)]
    rows = [{'id': i, 'identity_status': 'tracking', 'tracklet_id': 't0', 'scores': {}} for i in range(10)]
    rows += [{'id': i, 'identity_status': 'lost', 'tracklet_id': None, 'scores': {'unexplained': True}}
             for i in range(10, 50)]
    rows += [{'id': i, 'identity_status': 'tracking', 'tracklet_id': 't1', 'scores': {}} for i in range(50, 60)]
    assert any('not followed' in r for r in review_needs(rows, frames, cfg))
    for r in rows[10:50]:
        r['scores']['unexplained'] = False   # confidently absent: no review
    assert review_needs(rows, frames, cfg) == []


def test_flow_prior_follows_motion_and_lapses_after_a_gap():
    cfg = tracker_config({'prior_max_gap': 2})
    prior = cues.LocationPrior(cfg)
    mask = np.zeros((40, 60), bool)
    mask[10:20, 10:20] = True
    prior.accept(mask)
    flow = np.zeros((40, 60, 2), np.float32)
    flow[..., 0] = -3.          # current pixel x came from x - 3: the object moved right by 3
    error = np.zeros((40, 60), np.float32)
    moved = prior.advance(flow, error)
    assert moved[10:20, 13:23].all() and not moved[10:20, 10:13].any()
    prior.advance(flow, error)
    assert prior.advance(flow, error) is None   # three frames without an accepted mask


def test_continuity_waives_only_the_colour_check():
    """Sol review: continuity must not skip the depth / fragmentation guards."""
    cfg = tracker_config()
    guard = Guard(cfg)
    mask = np.zeros((60, 80), bool)
    mask[20:40, 20:50] = True
    ratio = np.full(mask.shape, 2.)
    depth, valid = np.full((60, 80), .4, np.float32), np.ones((60, 80), bool)
    assert guard.judge(mask, 8., ratio, np.zeros_like(mask), 0., depth, valid, prior=mask)[0] == 'tracking'
    no_colour = np.full(mask.shape, -2.)
    status, reason, scores = guard.judge(mask, 8., no_colour, np.zeros_like(mask), .05, depth + 1., valid, prior=mask)
    assert (status, reason) == ('uncertain', 'depth_jump') and scores.get('by_continuity')


def test_an_unconfirmed_plausible_reentry_is_unexplained_and_asks_for_review(tmp_path):
    """Sol review: a returning object that SAM keeps finding but colour cannot confirm must not
    look like a clean absence. Here the candidate jumps around (never confirmed): every such
    frame is an unexplained loss."""
    req, image, whole = duck_job(tmp_path, count=8, seed=0)
    empty_sheet(tmp_path, (2, 3))
    other = image.copy()
    other[whole] = (30, 160, 60)
    for fid in range(4, 8):
        save(tmp_path, fid, np.roll(other, 25 * (fid % 2), axis=1))   # alternating places: no overlap
    models = FakeTracker(image, whole, absent={2, 3})
    propagate = models.propagate

    def jumping(session, img, index):
        obj, hand, logit = propagate(session, img, index)
        return (np.roll(obj, 25 * (index % 2), axis=1) if index >= 4 else obj), hand, logit
    models.propagate = jumping
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    assert {rows[i]['identity_status'] for i in range(4, 8)} == {'lost'}
    assert all(rows[i]['scores'].get('unexplained') for i in range(4, 8))


def test_last_seen_reseed_finds_an_object_that_returns_showing_a_new_side(tmp_path):
    """SAM's memory no longer recognises the object (new side, negative logits) and colour cannot
    either: prompting at the last-seen place finds it, confirmation accepts it and SAM is
    conditioned on it."""
    req, image, whole = duck_job(tmp_path, count=10, seed=0)
    empty_sheet(tmp_path, (2, 3))
    other = image.copy()
    other[whole] = (30, 160, 60)
    for fid in range(4, 10):
        save(tmp_path, fid, other)
    models = FakeTracker(image, whole, absent={2, 3, 4, 5, 6, 7, 8, 9})
    asked = []

    def image_mask(img, *, box=None, **kwargs):
        asked.append(box)
        found = bool((img[whole] == (30, 160, 60)).all(axis=-1).mean() > .5)
        return (whole.copy() if found else np.zeros(img.shape[:2], bool)), (.95 if found else .2)
    models.image_mask = image_mask
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    assert [rows[i]['identity_status'] for i in (2, 3)] == ['lost', 'lost']
    assert all(rows[i]['identity_status'] == 'tracking' for i in range(4, 10))
    assert rows[4]['scores']['reason'] == 'confirmed_entry' and rows[6]['scores'].get('conditioned')
    assert asked and all(box is not None for box in asked)


def test_last_seen_reseed_rejects_the_hand_left_at_that_place(tmp_path):
    req, image, whole = duck_job(tmp_path, count=8, seed=0)
    hand_frame = np.full((80, 100, 3), (120, 120, 118), np.uint8)
    hand_frame[whole] = (205, 150, 120)       # skin where the object used to be
    for fid in range(2, 8):
        save(tmp_path, fid, hand_frame)
    models = FakeTracker(image, whole, absent=set(range(2, 8)))
    models.image_mask = lambda img, **kwargs: (whole.copy(), .95)
    report = run_tracker(tmp_path, req, models)
    rows = {r['id']: r for r in report['frames']}
    assert {rows[i]['identity_status'] for i in range(2, 8)} == {'lost'}
    assert rows[3]['scores']['reseed']['accepted'] is False and rows[3]['scores']['reseed']['skin'] > .5
