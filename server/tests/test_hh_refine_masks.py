"""Full-resolution refinement of the tracked object mask (refine_masks) and its call in the tracker."""
import json

import numpy as np
import pytest
from PIL import Image

from scanforge_server.handheld import labels
from scanforge_server.handheld.provenance import atomic_json
from scanforge_server.handheld.refine_masks import (confine, crop_window, interior_points, refine, refine_config,
                                                    working_labels)
from scanforge_server.handheld.track_video import run_tracker, tracker_config

from test_hh_masks import fake_job
from test_hh_tracker import PURPLE, SKIN, WHITE, FakeTracker

# Working and tracking sizes in the real ratio (1920 / 1024 = 1.875), small enough to be quick.
FULL, LOW = (360, 480), (192, 256)
SCALE = FULL[1] / LOW[1]
RED, DIM_RED, GREY = (0, 0, 255), (0, 0, 120), (40, 40, 40)   # BGR


def disc(cx, cy, radius, shape=FULL):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2


def tracked_from(truth):
    """The tracker's mask of ``truth``: what a tracking-size frame shows of it."""
    return labels.resize_nearest(truth, (LOW[1], LOW[0]))


def upsampled(low):
    return labels.resize_nearest(low, (FULL[1], FULL[0]))


def picture(truth):
    image = np.full((*FULL, 3), GREY, np.uint8)
    image[truth] = RED
    return image


class RedSam:
    """SAM's image head for a picture whose object is red: the red pixels of the RGB image it is
    given, changed by ``edit`` (crop mask -> crop mask). Records its calls."""

    def __init__(self, edit=None):
        self.edit, self.calls = edit, []

    def image_mask(self, image, *, points=None, point_labels=None, box=None):
        self.calls.append({'image': image.copy(), 'points': points, 'labels': point_labels, 'box': box})
        mask = (image[..., 0] > 128) & (image[..., 2] < 128)
        return (mask if self.edit is None else self.edit(mask)), .9


def test_accepted_refinement_is_the_models_outline_placed_back_at_the_crops_offset():
    truth = disc(300, 200, 60)
    low, image, models = tracked_from(truth), picture(truth), RedSam()
    mask, info = refine(image, low, None, models, refine_config())
    assert info['accepted'] and info['reason'] == 'accepted' and info['regions'] == 1
    # The tracking mask misses the true outline by its sampling; the refined one is the model's.
    assert (upsampled(low) != truth).any() and (mask == truth).all()
    x0, y0, x1, y1 = info['crop']
    ys, xs = np.nonzero(upsampled(low))
    band = refine_config()['band_px'] * SCALE
    assert x1 - x0 == y1 - y0 and x0 >= 0 and y0 >= 0 and x1 <= FULL[1] and y1 <= FULL[0]
    assert min(xs.min() - x0, ys.min() - y0, x1 - 1 - xs.max(), y1 - 1 - ys.max()) >= 2 * band
    call, = models.calls
    # The model sees the crop of the picture in RGB, and prompts in the crop's coordinates.
    assert (call['image'] == image[y0:y1, x0:x1, ::-1]).all()
    assert call['box'] == [xs.min() - x0, ys.min() - y0, xs.max() - x0, ys.max() - y0]
    assert call['points'] == [] and call['labels'] == []   # the box alone (the config says why)


@pytest.mark.parametrize('case, reason', [('nothing', 'no_mask'), ('half', 'iou'), ('blob', 'grown'), ('hole', 'lost')])
def test_a_mask_that_is_not_the_tracked_object_is_refused_and_the_upsampled_mask_kept(case, reason):
    truth = disc(240, 180, 60)
    low = tracked_from(truth)

    def edit(mask):
        side = mask.shape[0]
        centre = side // 2
        out = mask.copy()
        if case == 'nothing':
            out[:] = False
        elif case == 'half':
            out[:, centre:] = False
        elif case == 'blob':     # 14 x 14 px of background, 10 px beyond the outline: 1.7 % of the area
            out[centre - 7:centre + 7, centre + 70:centre + 84] = True
        else:                    # a 14 x 14 px hole in the middle
            out[centre - 7:centre + 7, centre - 7:centre + 7] = False
        return out
    models = RedSam(edit)
    mask, info = refine(picture(truth), low, None, models, refine_config())
    assert not info['accepted'] and info['reason'] == reason and len(models.calls) == 1
    # Kept: the nearest-neighbour upsample with pixel centres aligned, exactly as the tracker made it.
    assert (mask == labels.resize_nearest(low, (FULL[1], FULL[0]))).all()
    if case in ('blob', 'hole'):
        assert info['iou'] >= refine_config()['min_iou']   # refused for where it differs, not how much


def test_the_tracking_mask_is_scaled_about_pixel_centres():
    low = np.zeros(LOW, bool)
    low[100, 40] = True
    mask, info = refine(picture(np.zeros(FULL, bool)), low, None, RedSam(), refine_config())
    assert info['reason'] == 'no_mask'
    ys, xs = np.nonzero(mask)
    # One tracking pixel (40, 100) covers the working pixels whose centres fall into it: its centre
    # maps to ((40 + .5) * 1.875 - .5, (100 + .5) * 1.875 - .5) = (75.4, 187.9).
    assert abs(xs.mean() - 75.4) <= .5 and abs(ys.mean() - 187.9) <= .5 and 2 <= len(xs) <= 4


def test_small_differences_far_from_the_outline_are_confined_not_adopted():
    truth = disc(240, 180, 60)
    low = tracked_from(truth)

    def edit(mask):
        centre = mask.shape[0] // 2
        out = mask.copy()
        out[centre, centre] = False                  # a pinhole deep inside
        out[centre, centre + 75] = True              # a speck beyond the band
        return out
    mask, info = refine(picture(truth), low, None, RedSam(edit), refine_config())
    assert info['accepted'] and 0 < info['lost'] < .001 and 0 < info['grown'] < .001
    assert (mask == truth).all()
    # confine itself: within the band the candidate, elsewhere the tracked mask.
    tracked, band = upsampled(low), refine_config()['band_px'] * SCALE
    confined, grown, lost = confine(np.zeros_like(tracked), tracked, band)
    assert lost > .5 and grown == 0 and confined.any() and not (confined & ~tracked).any()
    assert labels.distance_to_non_object(tracked.astype(np.uint8))[confined].min() > band


def test_an_object_cut_by_the_image_border_keeps_a_square_crop_inside_the_image():
    truth = disc(20, 30, 50)
    low, models = tracked_from(truth), RedSam()
    mask, info = refine(picture(truth), low, None, models, refine_config())
    assert info['accepted'] and (mask == truth).all()
    x0, y0, x1, y1 = info['crop']
    assert (x0, y0) == (0, 0) and x1 == y1 and models.calls[0]['box'][:2] == [0., 0.]
    # No outline along the border: the object's pixels there are its interior.
    assert mask[:40, 0].all() and mask[0, :40].all()
    low_right = tracked_from(disc(FULL[1] - 10, FULL[0] - 10, 50))
    window = crop_window(upsampled(low_right), refine_config(), 3 * SCALE)
    assert window[2:] == (FULL[1], FULL[0]) and window[2] - window[0] == window[3] - window[1]


def test_an_object_too_large_to_gain_resolution_and_an_empty_mask_never_reach_the_model():
    models = RedSam()
    big = disc(240, 180, 95)                      # a 287 px crop: under 1.5 times in the 360 px height
    mask, info = refine(picture(big), tracked_from(big), None, models, refine_config())
    assert info == {'accepted': False, 'reason': 'too_large', 'seconds': info['seconds']}
    assert (mask == upsampled(tracked_from(big))).all()
    mask, info = refine(picture(big), np.zeros(LOW, bool), np.zeros(LOW, bool), models, refine_config())
    assert info['reason'] == 'empty' and mask.shape == FULL and not mask.any()
    assert models.calls == []
    assert crop_window(upsampled(tracked_from(big)), refine_config({'min_gain': 1.2}), 3 * SCALE) is not None


def hand_scene():
    """A disc held from the right: the hand covers its right part and the model leaks into the hand."""
    hand_low = np.zeros(LOW, bool)
    hand_low[80:112, 150:176] = True
    hand = upsampled(hand_low)
    truth = disc(240, 180, 60) & ~hand
    image = picture(truth | hand)                 # the hand is red too: SAM takes it for the object
    return image, tracked_from(disc(240, 180, 60)) & ~hand_low, hand_low, hand, truth


def test_hand_pixels_are_removed_and_the_inputs_are_left_alone():
    image, low, hand_low, hand, truth = hand_scene()
    before = image.copy(), low.copy(), hand_low.copy()
    mask, info = refine(image, low, hand_low, RedSam(), refine_config())
    assert info['accepted'] and not (mask & hand).any() and (mask == truth).all()
    assert (image == before[0]).all() and (low == before[1]).all() and (hand_low == before[2]).all()


def test_prompt_points_lie_deep_inside_the_object_and_the_hand():
    image, low, hand_low, hand, truth = hand_scene()
    models = RedSam()
    cfg = refine_config({'positive_points': 3, 'negative_points': 2})
    refine(image, low, hand_low, models, cfg)
    call, = models.calls
    x0, y0 = call['box'][0], call['box'][1]
    ys, xs = np.nonzero(upsampled(low))
    offset = np.array([xs.min() - x0, ys.min() - y0])           # crop origin in the working image
    inside = labels.distance_to_non_object(upsampled(low).astype(np.uint8))
    inside_hand = labels.distance_to_non_object(hand.astype(np.uint8))
    signs = call['labels']
    assert signs[0] == 1 and 0 in signs and len(signs) == len(call['points']) <= 5
    for (x, y), sign in zip(call['points'], signs):
        x, y = int(x + offset[0]), int(y + offset[1])
        depth = inside[y, x] if sign else inside_hand[y, x]
        assert depth > cfg['band_px'] * SCALE                   # never near an outline that may be off
    # A long object gets points along it, a compact one only its centre; a thin hand gets none.
    bar = np.zeros((60, 300), bool)
    bar[20:40, 10:290] = True
    points = interior_points(bar, 3, .5)
    assert len(points) == 3 and np.ptp([p[0] for p in points]) > 150
    assert len(interior_points(disc(100, 100, 40, (200, 200)), 3, .5)) == 1
    assert interior_points(bar, 2, .5, min_depth=15.) == []


def dumbbell(hand_across):
    """Two discs joined by a thin neck that SAM does not see (dim red), drawn at tracking size so
    that only the neck differs between the tracked mask and the model's."""
    discs_low = disc(107, 96, 16, LOW) | disc(155, 96, 16, LOW)
    neck_low = np.zeros(LOW, bool)
    neck_low[94:98, 107:155] = True               # 7.5 working px wide: all of it within the band
    hand_low = np.zeros(LOW, bool)
    if hand_across:
        hand_low[80:112, 124:139] = True          # fingers across the neck, between the discs
    discs = upsampled(discs_low)
    image = picture(discs)
    image[upsampled(neck_low) & ~discs] = DIM_RED
    return image, (discs_low | neck_low) & ~hand_low, hand_low, upsampled(hand_low), discs


def test_pieces_count_once_when_the_hand_joins_them_and_twice_when_nothing_does():
    image, low, hand_low, hand, discs = dumbbell(hand_across=False)
    mask, info = refine(image, low, hand_low, RedSam(), refine_config())
    assert info['reason'] == 'fragmented' and info['regions'] == 2 and (mask == upsampled(low)).all()
    image, low, hand_low, hand, discs = dumbbell(hand_across=True)
    mask, info = refine(image, low, hand_low, RedSam(), refine_config())
    assert info['accepted'] and info['regions'] == 1
    assert (mask == discs & ~hand).all() and not (mask & hand).any()


def test_working_labels_compose_the_bands_at_working_resolution_or_hand_the_frame_back():
    tracker = tracker_config()
    image, low, hand_low, hand, truth = hand_scene()
    contested = np.zeros(LOW, bool)
    contested[90:92, 148:150] = True
    lab, info = working_labels(image, low, hand_low, contested, RedSam(), tracker)
    assert info['accepted'] and lab.shape == FULL
    expected = labels.compose(truth, hand, contact_band_px=tracker['contact_band_px'] * SCALE,
                              disagreement=upsampled(contested))
    assert (lab == expected).all()
    # The hand is the tracker's: every hand pixel is occluder or uncertain, and nothing else is occluder.
    assert not ((lab == labels.OCCLUDER) & ~hand).any() and np.isin(lab[hand], (labels.OCCLUDER, labels.UNCERTAIN)).all()
    # No hand in the frame: the wide band, scaled to working pixels.
    alone = disc(240, 180, 60)
    lab, info = working_labels(picture(alone), tracked_from(alone), np.zeros(LOW, bool), None, RedSam(), tracker)
    wide = labels.widen_uncertain(labels.compose(alone, np.zeros(FULL, bool), contact_band_px=0),
                                  tracker['no_hand_band_px'] * SCALE)
    assert (lab == wide).all() and (lab == labels.UNCERTAIN).any()
    # Refused: no labels, the caller keeps its own.
    lab, info = working_labels(picture(alone), tracked_from(alone), None, None, RedSam(lambda m: m & False), tracker)
    assert lab is None and info['reason'] == 'no_mask'


def test_settings_are_checked():
    assert refine_config({'band_px': 2.})['band_px'] == 2.
    with pytest.raises(ValueError, match='Unknown'):
        refine_config({'band': 2.})
    with pytest.raises(ValueError, match='Invalid'):
        refine_config({'min_iou': 0.})


# ----------------------------------------------------------------------------- the tracker's call

class PurpleTracker(FakeTracker):
    """FakeTracker whose image head segments the purple pixels of the (working) image it is given,
    and whose propagation carries a finger beside the target when one is set."""

    def __init__(self, image, whole, finger=None):
        super().__init__(image, whole)
        self.finger, self.image_calls = finger, []

    def image_mask(self, image, **kwargs):
        self.image_calls.append(image.shape[:2])
        return image[..., 1] < 128, .9

    def propagate(self, session, image, index):
        obj, _, logit = super().propagate(session, image, index)
        return obj, (None if self.finger is None else self.finger.copy()), logit


def working_job(root, *, refine_on, finger=False):
    """Four 80 x 100 tracking frames of a purple block (and a skin finger beside it); 160 x 200
    working images whose block is one pixel smaller at the left and the top than the upsampled
    tracking mask; frame 1 is tracked but is no working frame."""
    req = fake_job(root, 4)
    whole = np.zeros((80, 100), bool)
    whole[30:50, 38:62] = True
    touch = np.zeros((80, 100), bool)
    touch[36:44, 62:80] = True
    track = np.full((80, 100, 3), WHITE, np.uint8)
    track[whole] = PURPLE
    full = np.full((160, 200, 3), WHITE, np.uint8)
    full[61:100, 77:124] = PURPLE
    if finger:
        track[touch] = SKIN
        full[72:88, 124:160] = SKIN
    frames = json.loads((root / 'hh/frames.json').read_text())['frames']
    frames[1]['use']['pose'] = False
    atomic_json(root / 'hh/frames.json', {'frames': frames})
    for fid in range(4):
        Image.fromarray(track).save(root / f'hh/track/f_{fid:06d}.jpg', quality=98)
        Image.fromarray(full).save(root / f'images/f_{fid:06d}.jpg', quality=100, subsampling=0)
    req['seed'] = {'frame_id': 2, 'x': .5, 'y': .5}
    req['tracker'] = tracker_config({'no_hand_band_px': 1., 'refine_working_masks': refine_on})
    req['segmenter'] = 'tracker'
    return req, PurpleTracker(track, whole, touch if finger else None)


@pytest.mark.parametrize('finger', [False, True])
def test_tracker_refines_working_frames_only_and_leaves_tracking_labels_and_the_hand_alone(tmp_path, finger):
    off_req, off_models = working_job(tmp_path / 'off', refine_on=False, finger=finger)
    off = run_tracker(tmp_path / 'off', off_req, off_models)
    on_req, on_models = working_job(tmp_path / 'on', refine_on=True, finger=finger)
    on = run_tracker(tmp_path / 'on', on_req, on_models)
    assert off['counts'] == on['counts'] == {'tracking': 4}
    assert off_models.image_calls == [] and all('refine' not in row for row in off['frames'])
    # One image-head call per working frame, on a crop; the non-working frame is never refined.
    assert len(on_models.image_calls) == 3 and all(shape[0] == shape[1] < 160 for shape in on_models.image_calls)
    rows = {row['id']: row for row in on['frames']}
    assert 'refine' not in rows[1] and not (tmp_path / 'on/hh/mask_work/labels/f_000001.png').exists()
    with Image.open(tmp_path / 'on/images/f_000000.jpg') as im:
        purple = np.asarray(im.convert('RGB'))[..., 1] < 128
    for fid in range(4):
        name = f'f_{fid:06d}.png'
        before = labels.load(tmp_path / 'off/hh/mask_work/labels_track' / name)
        assert (labels.load(tmp_path / 'on/hh/mask_work/labels_track' / name) == before).all()
        if fid == 1:
            continue
        assert rows[fid]['refine']['accepted']
        old, new = (labels.load(tmp_path / side / 'hh/mask_work/labels' / name) for side in ('off', 'on'))
        assert (old == labels.resize_nearest(before, (200, 160))).all()
        hand = labels.resize_nearest(before == labels.OCCLUDER, (200, 160)) if finger else np.zeros((160, 200), bool)
        if finger:
            hand |= labels.resize_nearest(on_models.finger, (200, 160))
            expected = labels.compose(purple & ~hand, hand, contact_band_px=6.)
            assert not ((new == labels.OCCLUDER) & ~hand).any()
            assert np.isin(new[hand], (labels.OCCLUDER, labels.UNCERTAIN)).all()
        else:
            expected = labels.widen_uncertain(labels.compose(purple, hand, contact_band_px=6.), 2.)
        assert (new == expected).all() and (new != old).any()
        assert rows[fid]['working_label_counts'] == labels.label_counts(new)
