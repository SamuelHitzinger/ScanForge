"""Mask publication/corrections/session isolation, plus opt-in real-model E2 probes."""
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scanforge_server.handheld import labels
from scanforge_server.handheld.identity import config_with
from scanforge_server.handheld.masks import (MODEL_REVISIONS, apply_review_corrections, corrections_for,
    native_to_tracking, reconstruction_usable, rotate_cw, st_masks, validate_report)
from scanforge_server.handheld.provenance import StageProvenance, atomic_json, mask_directory, publish_masks
from scanforge_server.handheld.segment_video import run_masks

slow = pytest.mark.skipif(os.environ.get('SCANFORGE_SLOW') != '1', reason='slow')


def test_box_supported_seed_selects_whole_object_over_high_scoring_patch():
    from scanforge_server.handheld.segment_video import Models
    model = Models.__new__(Models)
    model.config = config_with()
    image = np.zeros((100, 100, 3), np.uint8)
    whole = np.zeros((100, 100), bool); whole[20:80, 20:80] = True
    patch = np.zeros_like(whole); patch[40:50, 40:50] = True
    hand = np.zeros_like(whole); hand[65:85, 60:85] = True
    model.detect = lambda image, prompt: [[18, 18, 82, 82], [0, 0, 100, 100]]
    def predict(image, *, points, point_labels, box=None, **kwargs):
        assert point_labels[0] == 1
        if box is None:
            return patch, .99
        assert 0 in point_labels
        return (whole | hand, .96) if box[0] else (np.ones_like(whole), .999)
    model.image_mask = predict
    mask, quality = model.seed_mask(image, points=[[45, 45]], point_labels=[1], hand_mask=hand, prompt='object')
    assert mask[25, 25] and mask[75, 25]
    assert not (mask & hand).any()
    assert not mask[0, 0]
    assert quality == .96


def test_seed_in_middle_propagates_both_directions_without_future_memory(tmp_path):
    req = fake_job(tmp_path, 7, textured=True)
    req['seed']['frame_id'] = 3
    models = FakeModels()
    report = run_masks(tmp_path, req, models)
    assert report['counts'] == {'tracking': 7}
    assert [r['id'] for r in report['frames']] == list(range(7))
    assert all(labels.load(tmp_path / req['staging'] / f'labels_track/f_{fid:06d}.png')[100, 140] == labels.OBJECT for fid in range(3))
    assert any(fid == 2 and committed == (3,) for fid, committed in models.trials)
    assert any(fid == 0 and committed == (3, 2, 1) for fid, committed in models.trials)


def test_reverse_failure_never_reuses_rejected_frame(tmp_path):
    req = fake_job(tmp_path, 7, textured=True)
    req['seed']['frame_id'] = 4
    models = FakeModels(fail_frame=2)
    report = run_masks(tmp_path, req, models)
    assert report['frames'][3]['identity_status'] == 'tracking'
    assert not reconstruction_usable(report['frames'][2])
    assert all(2 not in history for _, history in models.trials)
    assert not any(fid < 2 for fid, _ in models.trials)


def test_video_quality_not_measured_is_null_not_zero(tmp_path):
    req = fake_job(tmp_path, 3)
    report = run_masks(tmp_path, req, FakeModels())
    assert report['frames'][1]['scores']['predicted_iou'] is None


def test_memory_quality_reports_measured_iou_when_prediction_disagrees():
    from scanforge_server.handheld.segment_video import Models
    model = Models.__new__(Models)
    model.config = config_with()
    mask = np.zeros((80, 100), bool); mask[20:60, 30:70] = True
    patch = np.zeros_like(mask); patch[30:40, 40:50] = True
    model.image_mask = lambda *args, **kwargs: (patch, .97) if kwargs.get('box') else (patch, .97, 3000)
    quality, ratio = model.memory_quality(np.zeros((80, 100, 3), np.uint8), mask)
    assert quality == .97
    assert ratio is None  # disagreement still blocks gallery admission


def test_memory_quality_measures_object_head_without_losing_point_alternatives():
    from scanforge_server.handheld.segment_video import Models
    model = Models.__new__(Models)
    model.config = config_with()
    mask = np.zeros((80, 100), bool); mask[20:60, 30:70] = True
    patch = np.zeros_like(mask); patch[30:40, 40:50] = True
    def predict(image, **kwargs):
        if kwargs.get('box'):
            assert kwargs['box'] == [30., 20., 70., 60.]
            return mask, .95
        return patch, .99, 3000
    model.image_mask = predict
    quality, ratio = model.memory_quality(np.zeros((80, 100, 3), np.uint8), mask)
    assert quality == .95
    assert ratio == pytest.approx(1600 / 3000)


def test_gallery_quality_is_measured_on_unconflicted_visible_object(tmp_path):
    req = fake_job(tmp_path, 6)
    class Conflict(FakeModels):
        checked = False
        def trial(self, *args, **kwargs):
            session, obj, hand = super().trial(*args, **kwargs)
            hand[55:60, 30:70] = True
            return session, obj, hand
        def memory_quality(self, image, mask):
            assert mask[30, 50]
            assert not mask[57, 50]  # hand conflict
            assert not mask[54, 50]  # contact band
            self.checked = True
            return .95, .5
    model = Conflict()
    run_masks(tmp_path, req, model)
    assert model.checked


@pytest.mark.parametrize('false_hand', [True, False])
def test_new_hand_proposal_cannot_swallow_verified_target_but_real_hand_is_preserved(tmp_path, false_hand):
    req = fake_job(tmp_path, 6, textured=True)
    req['identity'].update(hand_detect_every=5, hand_detect_early_frames=0)
    class HandProposal(FakeModels):
        def detect(self, image, prompt):
            return [[120, 80, 340, 270]] if prompt == 'hand' and len(self.trials) >= 4 else []
        def image_mask(self, image, **kwargs):
            if kwargs.get('box') is not None:
                hand = np.zeros(image.shape[:2], bool)
                if false_hand:
                    hand = self.mask(image)
                    if kwargs.get('point_labels') and all(s == 0 for s in kwargs['point_labels']):
                        hand[:] = False
                else:
                    hand[200:270, 260:340] = True
                return hand, .98
            return super().image_mask(image, **kwargs)
    report = run_masks(tmp_path, req, HandProposal())
    assert report['counts'] == {'tracking': 6}
    lab = labels.load(tmp_path / req['staging'] / 'labels_track/f_000005.png')
    assert lab[120, 160] == labels.OBJECT
    if not false_hand:
        assert lab[250, 300] == labels.OCCLUDER


def fake_job(root, count=7, *, textured=False):
    root.mkdir(parents=True, exist_ok=True)
    for directory in ('hh/track', 'images', 'hh/depth'):
        (root / directory).mkdir(parents=True, exist_ok=True)
    frames = []
    for fid in range(count):
        image = np.zeros((80, 100, 3), np.uint8)
        image[20:60, 30:70] = [180, 70, 30]
        if textured:
            # Successful re-acquisition needs real, spatially spread SIFT support.
            image = np.zeros((320, 400, 3), np.uint8)
            image[80:240, 120:280] = np.random.default_rng(12).integers(0, 256, (160, 160, 3), dtype=np.uint8)
        image[0, 0] = fid
        Image.fromarray(image).save(root / f'hh/track/f_{fid:06d}.jpg')
        Image.fromarray(image).resize((200, 160)).save(root / f'images/f_{fid:06d}.jpg')
        frames.append({'id': fid, 't': fid * .1, 'use': {'track': True, 'pose': True}, 'gravity_dev': [0, -1, 0]})
    atomic_json(root / 'hh/frames.json', {'frames': frames})
    atomic_json(root / 'hh/spaces.json', {'native_size': [image.shape[1], image.shape[0]], 'identity': True})
    return {'identity': config_with({'no_hand_band_px': 1.}), 'seed': {'frame_id': 0, 'x': .5, 'y': .5},
            'corrections': {}, 'staging': 'hh/mask_work', 'model_revisions': MODEL_REVISIONS}


class FakeModels:
    def __init__(self, fail_frame=None):
        self.fail_frame = fail_frame
        self.commits, self.trials, self.reverse_calls = [], [], []
        self.prompts = []

    def mask(self, image):
        m = np.zeros(image.shape[:2], bool)
        h, w = m.shape
        m[h//4:3*h//4, 3*w//10:7*w//10] = True
        return m

    def patch(self, image, mask):
        return np.array([1., 0.]) if mask.any() else None

    def detect(self, image, prompt):
        return []

    def image_mask(self, image, **kwargs):
        self.prompts.append(kwargs)
        return self.mask(image), .95

    def seed_mask(self, image, *, points, point_labels, **kwargs):
        return self.image_mask(image, points=points, point_labels=point_labels)

    def proposals(self, image, prompt):
        return [(self.mask(image), .95, 'sam_grid')]

    def memory_quality(self, image, mask):
        return .95, .5

    def new_session(self, image, obj, hand, frame_id, **kwargs):
        self.commits.append(frame_id)
        return [frame_id]

    def trial(self, committed, image, frame_id, **kwargs):
        assert self.fail_frame not in committed
        self.trials.append((frame_id, tuple(committed)))
        mask = self.mask(image)
        if frame_id == self.fail_frame:
            mask[:] = False
        return [*committed, frame_id], mask, np.zeros_like(mask)

    def backward(self, images, obj, hand, *, accept=None):
        self.reverse_calls.append(len(images))
        for i in range(len(images)):
            yield i, obj, hand

    def resources(self):
        return {'peak_vram_bytes': 0, 'device': 'fake'}


def test_session_failure_discards_interval_and_restarts_only_after_confirmation(tmp_path):
    req = fake_job(tmp_path, textured=True)
    models = FakeModels(fail_frame=1)
    report = run_masks(tmp_path, req, models, proposal_observer=lambda fid, masks: .75)
    assert models.commits == [0, 4]
    assert [r['identity_status'] for r in report['frames']][1:5] == ['lost', 'reacquire_pending', 'reacquire_pending', 'tracking']
    assert all(1 not in committed for _, committed in models.trials)
    assert not models.reverse_calls  # no replay through the failed/pending interval
    assert report['candidate_recall']['recall'] == 1.
    assert report['candidate_recall']['visible_proposal_frames'] == 3
    for row in report['frames']:
        lab = labels.load(tmp_path / f'hh/mask_work/labels_track/f_{row["id"]:06d}.png')
        assert reconstruction_usable(row) or not (lab == labels.OBJECT).any()


def test_review_corrections_clear_rejected_tracklet_and_excluded_interval():
    previous = {'frames': [{'id': 7, 'tracklet_id': 't7'}, {'id': 8, 'tracklet_id': 't7'}]}
    correction = corrections_for({'rejected_candidates': ['t7'], 'excluded_intervals': [{'from_id': 10, 'to_id': 12}]}, previous)
    for fid in (7, 8, 10, 11, 12):
        row, lab = apply_review_corrections({'id': fid, 'identity_status': 'tracking', 'tracklet_id': 'renumbered'},
                                           np.ones((4, 4), np.uint8), correction)
        assert row['excluded'] and not reconstruction_usable(row)
        assert np.all(lab == labels.UNCERTAIN)


def test_publish_layout_schema_review_coordinates_and_resize(tmp_path):
    req = fake_job(tmp_path, 3)
    report = run_masks(tmp_path, req, FakeModels())
    validate_report(report)
    fingerprint = {'inputs': {}, 'config': req['identity'], 'model_revisions': MODEL_REVISIONS, 'code_version': 'test'}
    revision = publish_masks(tmp_path, tmp_path / req['staging'], fingerprint)
    directory = mask_directory(tmp_path)
    assert directory.name == revision
    assert (directory / 'events.jsonl').is_file()
    assert (directory / 'review/index.json').is_file()
    assert labels.load(directory / 'labels/f_000000.png').shape == (160, 200)
    assert labels.load(directory / 'labels_track/f_000000.png').shape == (80, 100)
    index = json.loads((tmp_path / 'hh/review/index.json').read_text())
    assert index[0]['kind'] == 'seed' and index[0]['rotate_cw'] == 90
    assert (tmp_path / 'hh/review' / index[0]['image']).exists()
    assert report['status'] == 'ok' and report['counts'] == {'tracking': 3}


def test_native_coordinate_mapping_never_assumes_unrecorded_rectification():
    with pytest.raises(ValueError, match='unavailable'):
        native_to_tracking([[.5, .5]], 0, {'native_size': [200, 100]}, (100, 50))
    got = native_to_tracking([[.25, .5]], 0, {'native_size': [200, 100],
                              'native_to_tracking': [[.5, 0, -.25], [0, .5, -.25], [0, 0, 1]]}, (100, 50))
    assert np.allclose(got, [[24.5, 24.5]])
    assert rotate_cw({'gravity_dev': [0, -1, 0]}) == 90


def test_nontracking_gate_and_report_validation():
    assert not reconstruction_usable({})
    assert not reconstruction_usable({'identity_status': 'uncertain', 'tracklet_id': 't0'})
    with pytest.raises(ValueError, match='OBJECT'):
        validate_report({'status': 'ok', 'identity_config': {}, 'counts': {'lost': 1},
                         'frames': [{'id': 0, 'identity_status': 'lost', 'label_counts': {'object': 1}}]})


def test_exclusion_never_reaches_committed_memory(tmp_path):
    req = fake_job(tmp_path, 6, textured=True)
    req['corrections'] = {'excluded_intervals': [{'from_id': 1, 'to_id': 2}]}
    models = FakeModels()
    report = run_masks(tmp_path, req, models)
    assert models.commits == [0, 5]
    assert all(fid not in (1, 2) for fid, _ in models.trials)
    assert all(r['excluded'] for r in report['frames'][1:3])


def test_rejections_survive_another_revision_with_unassigned_tracklets():
    correction = corrections_for({'rejected_candidates': ['t7']},
                                 {'frames': [{'id': 7, 'tracklet_id': 't7'}]})
    next_report = {'frames': [{'id': 7, 'tracklet_id': None}], 'corrections': correction}
    assert corrections_for({'rejected_candidates': ['t7']}, next_report)['rejected_frame_ids'] == [7]


def test_review_object_click_is_anchor_and_bidirectional_disagreement_is_uncertain(tmp_path):
    req = fake_job(tmp_path, 3)
    req['corrections'] = {'points': {'2': [[.5, .5, 'object'], [.1, .1, 'background']]}}
    class Disagree(FakeModels):
        def backward(self, images, obj, hand, *, accept=None):
            for i in range(len(images)):
                other = obj.copy()
                other[20:30, 30:40] = False
                yield i, other, hand
    models = Disagree()
    report = run_masks(tmp_path, req, models)
    assert models.commits == [0, 2]
    assert any(p.get('point_labels') == [1, 0] for p in models.prompts)
    lab = labels.load(tmp_path / 'hh/mask_work/labels_track/f_000001.png')
    assert np.all(lab[20:30, 30:40] == labels.UNCERTAIN)
    assert report['frames'][1]['disagreement_px'] == 100


def test_sparse_ids_are_contiguous_inside_sam_and_two_objects_added_together():
    from scanforge_server.handheld.segment_video import Models
    class Processor:
        def __init__(self):
            self.inputs = []
        def init_video_session(self, **kwargs):
            assert kwargs['video_storage_device'] == 'cpu'
            return SimpleNamespace()
        def add_inputs_to_inference_session(self, session, **kwargs):
            self.inputs.append(kwargs)
    model = Models.__new__(Models)
    model.vproc, model.device, model.dtype = Processor(), 'cpu', 'fake'
    calls = []
    model._forward = lambda session, image, idx, **kwargs: (calls.append(idx) or np.ones((2, 2), bool), np.ones((2, 2), bool))
    image, mask = np.zeros((2, 2, 3), np.uint8), np.ones((2, 2), bool)
    session = model.new_session(image, mask, mask, 120)
    session, _, _ = model.trial(session, image, 126)
    session, _, _ = model.trial(session, image, 150)
    assert calls == [0, 1, 2]
    assert model.vproc.inputs[0]['obj_ids'] == [1, 2]
    assert len(model.vproc.inputs[0]['input_masks']) == 2
    calls.clear()
    session = model.new_session(image, mask, mask, 120, reverse=True, start_index=9)
    session, _, _ = model.trial(session, image, 110, reverse=True)
    session, _, _ = model.trial(session, image, 90, reverse=True)
    assert calls == [9, 8, 7]


def synthetic_job(scene, root):
    """Adapter-independent fixture from rendered raw data (no GT enters predictions)."""
    raw = scene / 'raw'
    meta = json.loads((raw / 'meta.json').read_text())
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(scene / 'recording', root / 'bundle', dirs_exist_ok=True)
    for directory in ('hh/track', 'images', 'hh/depth'):
        (root / directory).mkdir(parents=True, exist_ok=True)
    for frame in meta['frames']:
        fid = frame['id']
        with Image.open(raw / f'rgb/f_{fid:06d}.png') as im:
            im.convert('RGB').save(root / f'hh/track/f_{fid:06d}.jpg', quality=95)
            im.convert('RGB').save(root / f'images/f_{fid:06d}.jpg', quality=95)
        depth = np.load(raw / f'depth/f_{fid:06d}.npy')
        np.savez(root / f'hh/depth/f_{fid:06d}.npz', depth=depth, valid=depth > 0, t_unc_ms=0.)
        frame['use'] = {'track': True, 'pose': True}
    atomic_json(root / 'hh/frames.json', {'frames': meta['frames']})
    atomic_json(root / 'hh/spaces.json', {'native_size': meta['rgb_size'], 'identity': True})
    atomic_json(root / 'hh/camera.json', {'width': meta['rgb_size'][0], 'height': meta['rgb_size'][1], 'K': meta['K']})
    return {'identity': config_with(), 'seed': meta['seed'], 'corrections': {}, 'staging': 'hh/mask_work',
            'prompt': meta.get('prompt') or '', 'model_revisions': MODEL_REVISIONS}, meta


def test_stage_publishes_revision_and_invalidates_after_review_edit(tmp_path):
    from scanforge_server.handheld.synthetic import make_scene, SceneSpec
    from scanforge_server.pipeline.stages import Context
    import threading
    scene = tmp_path / 'scene'
    make_scene(scene, SceneSpec(fps=5, settle_s=.2, upright_s=.2, scan_s=.2,
                               rgb_size=(100, 80), depth_size=(20, 16), noise='none'))
    root = tmp_path / 'job'
    synthetic_job(scene, root)
    # Use the deterministic model image fixture, but keep an actual Bundle seed source.
    fake_job(root, 3)
    ctx = Context(root, {'hh_identity_config': {'no_hand_band_px': 1.}}, threading.Event(), lambda *x: None, lambda *x: None)
    def subprocess(stage, module, *args):
        assert (stage, module, args[0]) == ('masks', 'scanforge_server.handheld.segment_video', 'masks')
        request = json.loads((root / 'hh/mask_request.json').read_text())
        run_masks(root, request, FakeModels())
    ctx.python_stage = subprocess
    provenance = StageProvenance(ctx, 'masks', st_masks)
    st_masks(ctx)
    provenance.publish()
    first = mask_directory(root)
    assert first and StageProvenance(ctx, 'masks', st_masks).valid()
    atomic_json(root / 'hh/review_clicks.json', {'version': 2, 'space': 'native_norm',
                 'image_revision': first.name, 'excluded_intervals': [{'from_id': 1, 'to_id': 2}]})
    provenance = StageProvenance(ctx, 'masks', st_masks)
    assert not provenance.valid()
    st_masks(ctx)
    provenance.publish()
    second = mask_directory(root)
    assert second != first and first.is_dir()
    assert json.loads((second / 'report.json').read_text())['frames'][1]['excluded']
    assert ctx.warnings


def test_shared_adapter_native_mapping_and_native_review_canvas():
    spaces = {'native': [200, 100], 'working': [100, 50], 'tracking': [50, 25],
              'mirrored': True, 'lens': {'values': None}, 'chain': [],
              'frames': {'4': {'warp': [.5, 0, -.25, 0, .5, -.25, 0, 0, 1]}}}
    # Native_norm is UNMIRRORED in the bundle. It must not get flipped twice.
    points = native_to_tracking([[.25, .5]], 4, spaces, (50, 25))
    assert np.allclose(points, [[12., 12.]])


@slow
@pytest.mark.parametrize('scenario', ['clutter', 'regrip', 'exit_reentry'])
def test_real_sam_dino_synthetic_metrics(tmp_path, scenario):
    from scanforge_server.handheld.synthetic import make_scene, SceneSpec
    from scanforge_server.handheld.segment_video import Models
    # Dense 0.2 s tracking cadence, tiny rendering; SAM still runs its native encoder.
    scene = tmp_path / 'scene'
    make_scene(scene, SceneSpec(scenario=scenario, fps=5, settle_s=.2, upright_s=.2,
                               scan_s=2.4, rgb_size=(320, 240), depth_size=(80, 60), noise='none'))
    root = tmp_path / 'job'
    request, meta = synthetic_job(scene, root)
    models = Models(Path('C:/Users/samue/ScanForgeServer/data/hf-cache'), request['identity'])
    def recall(fid, candidates):
        truth = labels.load_instances(scene / f'gt/labels/f_{fid:06d}.png') == labels.GT_TARGET
        if not truth.any():
            return None
        return max((float((m & truth).sum() / max(1, (m | truth).sum())) for m in candidates), default=0.)
    try:
        report = run_masks(root, request, models, proposal_observer=recall)
        # Exercise the installed native reverse API independently of production's
        # reversed-list fallback, including both target and occluder ids.
        import torch
        images = [Image.open(root / f'hh/track/f_{f["id"]:06d}.jpg').convert('RGB') for f in meta['frames'][:2]]
        session = models.vproc.init_video_session(images, inference_device=models.device,
                      inference_state_device='cpu', processing_device='cpu', video_storage_device='cpu', dtype=models.dtype)
        models.vproc.add_inputs_to_inference_session(session, frame_idx=1, obj_ids=[1, 2],
                      input_points=[[[[160., 120.]], [[160., 175.]]]], input_labels=[[[1], [1]]])
        with torch.inference_mode():
            models.video(session, frame_idx=1)
            reverse_ids = [out.frame_idx for out in models.video.propagate_in_video_iterator(session, start_frame_idx=1, reverse=True)]
        assert reverse_ids == [1, 0]
        del session
        anchor = labels.load(root / 'hh/mask_work/labels_track/f_000001.png') == labels.OBJECT
        reverse_stream = list(models.backward([np.array(im) for im in images], anchor, np.zeros_like(anchor)))
        assert [i for i, _, _ in reverse_stream] == [1, 0]
    finally:
        models.close()
    metrics = labels.clip_leakage(labels.leakage(labels.load(root / f'hh/mask_work/labels_track/f_{f["id"]:06d}.png'),
               labels.load_instances(scene / f'gt/labels/f_{f["id"]:06d}.png'), frame_id=f['id']) for f in meta['frames'])
    # Delay starts at the first visible target following a truly absent frame.
    absent, reentry = False, None
    for f in meta['frames']:
        visible = (labels.load_instances(scene / f'gt/labels/f_{f["id"]:06d}.png') == labels.GT_TARGET).any()
        if not visible:
            absent = True
        elif absent:
            reentry = f
            break
    confirmed = next((f for f, r in zip(meta['frames'], report['frames']) if reentry and f['id'] >= reentry['id'] and reconstruction_usable(r)), None)
    numbers = {'scenario': scenario, **metrics, 'resources': report['resources'],
               'reacquisition_delay_s': confirmed['t'] - reentry['t'] if confirmed else None,
               'candidate_recall': report['candidate_recall'], 'status': report['status'],
               'counts': report['counts'], 'native_reverse_frames': reverse_ids}
    atomic_json(root / 'measured_metrics.json', numbers)
    print('HANDHELD_METRICS ' + json.dumps(numbers))
    # Gate numbers are measurements, not success assertions: abstaining is failure of
    # retention, and remains visible even when switches/leakage happen to be zero.
    assert metrics['frames'] == len(meta['frames'])
    assert report['resources']['seconds_per_frame'] > 0
