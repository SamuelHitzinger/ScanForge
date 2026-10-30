"""Hand/target conflicts: pixels a hand proposal releases for the target stay out of memory.

A hand box over the held target is refined with verified target correspondences as
negatives; the pixels it releases may still be fingers. Only those inside the hull of the
verified correspondences are resolved as target. The rest never reach identity features,
gallery evidence, a seed or session object mask, or an OBJECT label, in the conflict frame
or after it, in every branch (review anchor, propagation, re-acquisition). CPU fakes only.
"""
import json

import numpy as np
import pytest

from scanforge_server.handheld import labels
from scanforge_server.handheld.segment_video import run_masks
from test_hh_masks import TwoObjectVideo, fake_job

SHAPE = (320, 400)


def region(rows, cols):
    m = np.zeros(SHAPE, bool)
    m[rows[0]:rows[1], cols[0]:cols[1]] = True
    return m


TARGET = region((80, 240), (120, 280))     # FakeModels.mask on the textured job
FINGERS = region((240, 300), (200, 260))   # a real hand gripping the target from below
FAR_FINGER = (290, 230)                    # beyond every target support: stays the hand


class Conditioned(TwoObjectVideo):
    """Like SAM 2: a session propagates the target and hand it was conditioned on; prompted
    hand pixels are never target. Records every identity feature and gallery-evidence mask."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.conditioned, self.hand_boxes, self.features, self.measured = None, [], [], []

    def new_session(self, image, obj, hand, frame_id, **kwargs):
        self.conditioned = obj.copy(), hand.copy()
        return super().new_session(image, obj, hand, frame_id, **kwargs)

    def trial(self, committed, image, frame_id, hand_mask=None, **kwargs):
        session, obj, hand = super().trial(committed, image, frame_id, hand_mask=hand_mask, **kwargs)
        if obj.any() and self.conditioned is not None:
            obj, hand = (m.copy() for m in self.conditioned)
            if hand_mask is not None:
                obj &= ~hand_mask
        return session, obj, hand

    def box_mask(self, image):
        raise NotImplementedError

    def image_mask(self, image, **kwargs):
        if kwargs.get('box') is not None:
            if kwargs.get('point_labels'):  # verified target points as negatives
                assert set(kwargs['point_labels']) == {0}
                return self.refined(image)
            hm = self.box_mask(image)
            self.hand_boxes.append(hm.copy())
            return hm, .97
        return super().image_mask(image, **kwargs)

    def patch(self, image, mask):
        # The hand proposal's own observation only finds correspondences; it is no feature.
        if not any(np.array_equal(mask, hm) for hm in self.hand_boxes):
            self.features.append(mask.copy())
        return super().patch(image, mask)

    def memory_quality(self, image, mask, **kwargs):
        self.measured.append(mask.copy())
        kwargs['diagnostics'].update(route='box_and_point')
        return .95, .5


def events_of(tmp_path, req):
    return [json.loads(line) for line in
            (tmp_path / req['staging'] / 'events.jsonl').read_text(encoding='utf-8').splitlines() if line]


def label(tmp_path, req, fid):
    return labels.load(tmp_path / req['staging'] / f'labels_track/f_{fid:06d}.png')


def gallery_adds(events):
    return [e['id'] for e in events if e.get('event') == 'identity' and e.get('memory_change') == 'gallery_add'
            and e.get('source') != 'bidirectional_verifier']


def assert_fingers_never_object(tmp_path, req, frames):
    for fid in frames:
        assert not ((label(tmp_path, req, fid) == labels.OBJECT) & FINGERS).any(), fid


@pytest.mark.parametrize('mode', ['reacquisition', 'tracking'])
def test_review_anchor_seed_never_takes_released_fingers(tmp_path, mode):
    # Opus gap-anchor-release: a review tap on the target, and a hand box whose mask covers the
    # gripping fingers and the lower target but not the tap. The released fingers used to
    # leave the hand mask given to the seed, so the anchor's gallery view and its new SAM 2
    # session held them as target, and the next frames published them as OBJECT.
    req = fake_job(tmp_path, 6, textured=True)
    req['identity'].update(hand_detect_early_frames=0, hand_detect_every=100)
    req['corrections'] = {'points': {'2': [[.5, .27, 'object']]}}  # upper target, outside the box
    lower = region((100, 240), (120, 280))
    edge = region((236, 240), (130, 270))  # target pixels beyond the verified hull

    class Anchor(Conditioned):
        def detect(self, image, prompt):
            return [[120, 90, 290, 310]] if prompt == 'hand' and self.commits else []

        def box_mask(self, image):
            return lower | FINGERS

        def refined(self, image):  # cannot separate (lost) / degenerate (tracking)
            return ((lower | FINGERS), .9) if mode == 'reacquisition' else (np.zeros(SHAPE, bool), .3)

        def seed_mask(self, image, *, points, point_labels, hand_mask, **kwargs):
            # Models.seed_mask: SAM's tap hypothesis (target + gripping fingers) minus the hand.
            hypothesis = (TARGET | FINGERS) if self.commits else TARGET
            return hypothesis & ~hand_mask, .95

        def proposals(self, image, prompt):
            return [(TARGET.copy(), .95, 'sam_grid'), (edge.copy(), .9, 'sam_grid')]
    models = Anchor(fail_frame=1 if mode == 'reacquisition' else None)
    report = run_masks(tmp_path, req, models)
    assert report['frames'][2]['identity_status'] == 'tracking'
    frame, hand, obj = models.session_hands[-1]
    assert frame == 2 and obj[86, 200] and not (obj & FINGERS).any()
    assert hand[FAR_FINGER]  # the release is bounded: the hand beyond the support stays tracked
    assert not any((m & FINGERS).any() for m in models.features)
    events = events_of(tmp_path, req)
    conflict = [e for e in events if e['event'] == 'hand_target_conflict' and e['id'] == 2]
    assert conflict and conflict[0]['mode'] == mode and conflict[0]['unresolved_px'] > 0
    anchor = [e for e in events if e.get('event') == 'anchor' and e['id'] == 2 and 'source' not in e]
    assert anchor and anchor[0]['memory_change'] is None  # a conflicted view is not a gallery view
    assert 2 not in gallery_adds(events)
    # Released target pixels the seed no longer holds are no negative either.
    assert not [e for e in events if e.get('memory_change') == 'negative_add' and e['id'] == 2]
    assert_fingers_never_object(tmp_path, req, range(2, 6))
    assert (label(tmp_path, req, 2)[FINGERS] == labels.UNCERTAIN).any()  # released in that frame


def test_propagation_conflict_keeps_released_fingers_out_of_features_and_gallery(tmp_path):
    # Sol #1: while tracking, a degenerate refinement releases the whole target support, which
    # holds real fingers. The video trial is not told they are hand, so it predicts them as
    # target; identity features and the gallery-admission mask used to include them, and the
    # frame was admitted to the gallery (its exported label was UNCERTAIN, hiding this).
    req = fake_job(tmp_path, 8, textured=True)
    req['identity'].update(hand_detect_every=5, hand_detect_early_frames=0, memory_every=5)

    class Propagation(Conditioned):
        def detect(self, image, prompt):
            return [[120, 80, 280, 310]] if prompt == 'hand' and len(self.trials) >= 4 else []

        def box_mask(self, image):
            return TARGET | FINGERS  # a hand box mask swallowing the held target

        def refined(self, image):
            return np.zeros(SHAPE, bool), .3

        def trial(self, committed, image, frame_id, hand_mask=None, **kwargs):
            session, obj, hand = super().trial(committed, image, frame_id, hand_mask=hand_mask, **kwargs)
            if hand_mask is not None:  # SAM keeps unprompted fingers next to the target
                obj = obj | (FINGERS & ~hand_mask)
            return session, obj, hand
    models = Propagation()
    report = run_masks(tmp_path, req, models)
    assert report['counts'] == {'tracking': 8}  # identity keeps tracking on the resolved target
    # The last accepted silhouette resolves the target itself: identity judges a whole view.
    assert report['frames'][5]['scores']['area'] > .85 * report['frames'][4]['scores']['area']
    assert not any((m & FINGERS).any() for m in models.measured)
    assert not any((m & FINGERS).any() for m in models.features)
    assert report['frames'][5]['scores']['memory_admission'] == {'route': 'blocked', 'reason': 'hand_target_conflict'}
    events = events_of(tmp_path, req)
    assert 5 not in gallery_adds(events)
    conflict = [e for e in events if e['event'] == 'hand_target_conflict']
    assert [e['id'] for e in conflict] == [5] and conflict[0]['unresolved_px'] > 0
    lab = label(tmp_path, req, 5)
    assert lab[250, 230] == labels.UNCERTAIN and lab[FAR_FINGER] == labels.OCCLUDER
    assert_fingers_never_object(tmp_path, req, range(8))


def test_conflict_frame_prediction_never_becomes_session_memory(tmp_path):
    # Fix verifier (2026-10-30, review-20261029/fixcheck/p_memory.py): on a tracking conflict
    # frame the trial, not told the released fingers are hand, predicts them as target. The
    # committed trial carried that prediction as SAM memory, so the next frames published the
    # fingers as OBJECT and admitted those views to the gallery.
    req = fake_job(tmp_path, 10, textured=True)
    req['identity'].update(hand_detect_every=5, hand_detect_early_frames=0, memory_every=3, gallery_novelty=0.)

    class Memory(Conditioned):
        def detect(self, image, prompt):
            return [[120, 80, 280, 310]] if prompt == 'hand' and len(self.trials) == 4 else []

        def box_mask(self, image):
            return TARGET | FINGERS

        def refined(self, image):
            return np.zeros(SHAPE, bool), .3

        def new_session(self, image, obj, hand, frame_id, **kwargs):
            self.commits.append(frame_id)
            self.session_hands.append((frame_id, hand.copy(), obj.copy()))
            return {'memory': obj.copy()}

        def trial(self, committed, image, frame_id, hand_mask=None, **kwargs):
            self.trials.append(frame_id)
            obj = committed['memory'].copy()  # SAM propagates what its memory holds
            if hand_mask is not None:
                obj &= ~hand_mask
            if frame_id == 5:  # the conflict frame: unprompted fingers next to the target
                obj |= FINGERS
            return {'memory': obj.copy()}, obj, np.zeros(SHAPE, bool)

        def backward(self, images, obj, hand, *, accept=None):
            yield from ((i, obj, hand) for i in range(len(images)))

        def forward(self, images, obj, hand, *, accept=None):
            yield from ((i, obj, hand) for i in range(len(images)))
    models = Memory()
    report = run_masks(tmp_path, req, models)
    assert report['counts'] == {'tracking': 10}
    events = events_of(tmp_path, req)
    assert [e['id'] for e in events if e['event'] == 'hand_target_conflict'] == [5]
    assert (label(tmp_path, req, 5)[FINGERS] == labels.UNCERTAIN).any()
    assert_fingers_never_object(tmp_path, req, range(10))
    assert not any((m & FINGERS).any() for m in models.measured)
    assert not any((m & FINGERS).any() for m in models.features)
    assert not set(gallery_adds(events)) & {5}


@pytest.mark.parametrize('anchor_kind', ['seed', 'review'])
def test_unresolved_tap_refuses_anchor_even_when_other_target_pixels_remain(tmp_path, anchor_kind):
    # An unresolved hand proposal covers the tap but only the lower target. Merely
    # subtracting it leaves enough upper-target pixels to pass anchor's area gate;
    # those pixels do not resolve the selected point, so they cannot seed a session.
    req = fake_job(tmp_path, 5, textured=True)
    req['identity'].update(hand_detect_early_frames=0, hand_detect_every=100)
    fid = 0 if anchor_kind == 'seed' else 2
    if anchor_kind == 'seed':
        req['seed'].update(nx=.5, ny=.6)
    else:
        # A resolved upper tap must not override an unresolved lower tap.
        req['corrections'] = {'points': {'2': [[.5, .27, 'object'], [.5, .6, 'object']]}}
    lower = region((150, 240), (120, 280))

    class PartialTap(Conditioned):
        def detect(self, image, prompt):
            return ([[120, 150, 280, 310]] if prompt == 'hand'
                    and (anchor_kind == 'seed' or self.commits) else [])

        def box_mask(self, image):
            return lower | FINGERS

        def refined(self, image):
            return lower | FINGERS, .9  # still claims the tapped pixel

        def seed_mask(self, image, *, hand_mask, **kwargs):
            return (TARGET | FINGERS) & ~hand_mask, .95

    models = PartialTap(fail_frame=1 if anchor_kind == 'review' else None)
    report = run_masks(tmp_path, req, models)
    assert report['frames'][fid]['identity_status'] != 'tracking'
    assert report['frames'][fid]['scores']['reason'] == 'unresolved_tap_conflict'
    assert fid not in models.commits
    assert not (label(tmp_path, req, fid) == labels.OBJECT).any()
    assert label(tmp_path, req, fid)[192, 200] == labels.UNCERTAIN
    events = events_of(tmp_path, req)
    assert not [e for e in events if e.get('event') == 'anchor' and e['id'] == fid]
    assert any(e['event'] == 'hand_tap_conflict' and e['id'] == fid and not e['resolved'] for e in events)


@pytest.mark.parametrize('separable', [True, False])
def test_reacquired_hand_and_target_proposal_never_tracks_the_hand_as_target(tmp_path, separable):
    # Opus identity-1 / tests-docs-1 (review-20261029/identity/check_hand_merge.py): while
    # lost, a hand box mask covers the held target and the real fingers. The whole hand used
    # to be released when the refinement could not separate them, so a hand+target proposal
    # was confirmed, its session held the fingers as object with no hand track, and every
    # frame after the confirmation published the real hand as OBJECT. A separable hand is cut
    # from the proposal; a non-separable one defers re-acquisition (fingers lying across the
    # target cannot be told from it, review-20261029/fixcheck/p_across.py).
    req = fake_job(tmp_path, 7, textured=True)
    req['identity'].update(hand_detect_early_frames=0, hand_detect_every=100, memory_every=3, gallery_novelty=0.,
                           area_tolerance=1.)  # the resolved candidate is smaller than the seed

    class Merged(Conditioned):
        def detect(self, image, prompt):
            # A non-separable box at the seed tap refuses the seed (test_hh_masks seed-tap test).
            return [[190, 70, 290, 310]] if prompt == 'hand' and (separable or self.commits) else []

        def box_mask(self, image):
            return TARGET | FINGERS

        def refined(self, image):
            return (FINGERS.copy() if separable else TARGET | FINGERS), .9

        def proposals(self, image, prompt):
            return [(TARGET | FINGERS, .95, 'sam_grid')]  # SAM's segment of the held object
    models = Merged(fail_frame=1)
    report = run_masks(tmp_path, req, models)
    events = events_of(tmp_path, req)
    conflicts = [e for e in events if e['event'] == 'hand_target_conflict']
    assert conflicts and all(e['mode'] == 'reacquisition' and e['resolved'] is separable and e['kept_hand_px'] > 0
                             for e in conflicts)
    statuses = [r['identity_status'] for r in report['frames']]
    if separable:
        assert models.commits == [0, 4]
        assert statuses == ['tracking', 'lost', 'reacquire_pending', 'reacquire_pending', 'tracking', 'tracking',
                            'tracking']
        frame, hand, obj = models.session_hands[-1]
        assert frame == 4 and obj[150:190, 170:230].all() and not (obj & ~TARGET).any()
        assert hand[FAR_FINGER] and hand[FINGERS].all()
        assert report['frames'][4]['scores']['memory_admission'] == {'route': 'blocked',
                                                                     'reason': 'hand_target_conflict'}
        assert 4 not in gallery_adds(events)
    else:
        assert models.commits == [0] and 'tracking' not in statuses[1:]
        deferred = [e['id'] for e in events if e['event'] == 'reacquisition_deferred']
        assert deferred == list(range(2, 7))
    assert not any((m & FINGERS).any() for m in models.features)
    assert not any((m & FINGERS).any() for m in models.measured)
    assert_fingers_never_object(tmp_path, req, range(7))
    assert label(tmp_path, req, 6)[FAR_FINGER] == labels.OCCLUDER
