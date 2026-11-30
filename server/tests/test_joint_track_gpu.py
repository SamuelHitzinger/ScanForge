"""JointTrackerModels against the installed Hugging Face Sam2Video (slow: loads SAM 2.1 on the GPU).

The adapter replaces Sam2VideoModel.forward for several objects. These tests pin what it must preserve:
- one object, nothing clipped: masks and presence logits equal to forward's, frame by frame;
- two objects in one session: each object's masks equal to its own single-object session (memories are separate,
  and one object's prompt no longer changes another's memory encoding);
- a backward session with an object conditioned mid-way: the other object keeps tracking backward;
- clipping and rewinding touch only the object they are applied to."""
import os

import numpy as np
import pytest

from scanforge_server.handheld.track_video import tracker_config

pytestmark = pytest.mark.skipif(os.environ.get("SCANFORGE_SLOW") != "1", reason="slow: loads SAM 2.1 on the GPU")


def _scene(n=8, shape=(480, 640)):
    """Two textured squares; the right one slides 6 px per frame."""
    rng = np.random.default_rng(3)
    tex_a = rng.integers(40, 200, (120, 120, 3), dtype=np.uint8)
    tex_b = rng.integers(60, 255, (100, 100, 3), dtype=np.uint8)
    frames, a_masks, b_masks = [], [], []
    for t in range(n):
        image = np.full((*shape, 3), (225, 222, 215), np.uint8)
        a, b = np.zeros(shape, bool), np.zeros(shape, bool)
        image[180:300, 120:240], a[180:300, 120:240] = tex_a, True
        c = 380 + 6 * t
        image[190:290, c:c + 100], b[190:290, c:c + 100] = tex_b, True
        frames.append(image)
        a_masks.append(a)
        b_masks.append(b)
    return frames, a_masks, b_masks


@pytest.fixture(scope="module")
def models():
    from scanforge_server.config import settings
    from scanforge_server.handheld.joint_track import JointTrackerModels
    m = JointTrackerModels(str(settings.models_cache), tracker_config())
    yield m
    m.close()


def _forward_run(models, frames, seeds, reverse=False):
    """Masks per frame per object with the stock forward (TrackerModels.prompt + self.video)."""
    import torch
    from PIL import Image
    session = models.start(frames[0].shape[:2], reverse=reverse)
    models.prompt(session, 0, seeds, frames[0].shape[:2])
    out_all = []
    for index, image in enumerate(frames):
        frame = models.vproc(images=Image.fromarray(image), device=models.device, return_tensors="pt").pixel_values[0]
        with torch.inference_mode():
            out = models.video(inference_session=session, frame_idx=index, frame=frame.to(models.device, models.dtype),
                               reverse=reverse)
        masks = models.vproc.post_process_masks([out.pred_masks.float()], original_sizes=[image.shape[:2]])[0]
        ids = list(out.object_ids)
        logits = out.object_score_logits.float().reshape(-1).cpu().numpy()
        out_all.append({k: (masks[ids.index(k), 0].cpu().numpy().astype(bool), float(logits[ids.index(k)])) for k in ids})
        models._prune(session, index)
    return out_all


def _joint_run(models, frames, seeds, reverse=False, decide=None):
    session = models.start(frames[0].shape[:2], reverse=reverse)
    models.prompt(session, 0, seeds, frames[0].shape[:2])
    out_all = []
    for index, image in enumerate(frames):
        proposals = models.step(session, image, index)
        decisions = decide(index, proposals, session) if decide else {k: True for k in proposals}
        models.commit(session, index, decisions)
        out_all.append(proposals)
    return out_all, session


def test_one_object_equals_the_stock_forward(models):
    frames, a, _ = _scene()
    stock = _forward_run(models, frames, {1: a[0]})
    joint, _ = _joint_run(models, frames, {1: a[0]})
    for s, j in zip(stock, joint):
        assert np.array_equal(s[1][0], j[1][0])
        assert s[1][1] == pytest.approx(j[1][1], abs=1e-4)


def test_each_object_of_a_joint_session_equals_its_own_session(models):
    frames, a, b = _scene()
    joint, _ = _joint_run(models, frames, {1: a[0], 2: b[0]})
    only_a, _ = _joint_run(models, frames, {1: a[0]})
    only_b, _ = _joint_run(models, frames, {2: b[0]})
    for j, sa, sb in zip(joint, only_a, only_b):
        assert np.array_equal(j[1][0], sa[1][0]) and np.array_equal(j[2][0], sb[2][0])
    assert np.mean([j[2][0][bm].mean() for j, bm in zip(joint, b)]) > .9      # the sliding square is followed


def test_clipping_and_rewinding_touch_only_their_object(models):
    frames, a, b = _scene()

    def clip_b(index, proposals, session):
        keep_b = proposals[2][0].copy()
        keep_b[:, :420] = False                       # a clipped memory for object 2 only
        return {1: True, 2: keep_b}
    clipped, session = _joint_run(models, frames, {1: a[0], 2: b[0]}, decide=clip_b)
    plain, _ = _joint_run(models, frames, {1: a[0], 2: b[0]})
    assert all(np.array_equal(c[1][0], p[1][0]) for c, p in zip(clipped, plain))   # object 1 unaffected
    i2 = session.obj_id_to_idx(2)
    i1 = session.obj_id_to_idx(1)
    before = set(session.output_dict_per_obj[i1]["non_cond_frame_outputs"])
    models.rewind(session, 2, [6, 7])
    assert not {6, 7} & set(session.output_dict_per_obj[i2]["non_cond_frame_outputs"])
    assert set(session.output_dict_per_obj[i1]["non_cond_frame_outputs"]) == before
    assert 0 in session.output_dict_per_obj[i2]["cond_frame_outputs"]               # the seed stays


def test_backward_session_with_a_mid_way_condition_keeps_the_other_object_backward(models):
    frames, a, b = _scene()
    frames, a, b = frames[::-1], a[::-1], b[::-1]

    def condition_a(index, proposals, session):
        return {1: True, 2: True}
    session = models.start(frames[0].shape[:2], reverse=True)
    models.prompt(session, 7, {1: a[0], 2: b[0]}, frames[0].shape[:2])
    for n, image in enumerate(frames):
        index = 7 - n
        proposals = models.step(session, image, index)
        models.commit(session, index, {1: True, 2: True})
        if index == 4:
            assert models.condition_object(session, index, image, 1, a[n])
        if index < 4:
            assert proposals[2][0][b[n]].mean() > .9
    i2 = session.obj_id_to_idx(2)
    assert all(v["reverse"] for k, v in session.frames_tracked_per_obj[i2].items())
