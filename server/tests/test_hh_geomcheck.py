"""Conservative held-out geometry, immutable publication and fixed-set acceptance."""
import copy
import json
import os
import shutil
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scanforge_server.handheld import geomcheck as gc
from scanforge_server.handheld.labels import BACKGROUND, OBJECT, OCCLUDER, UNCERTAIN


def test_positive_free_space_required_and_never_grow():
    labels = np.array([[OBJECT, OBJECT, OBJECT, OBJECT, BACKGROUND]], np.uint8)
    depth = np.array([[1., 1.5, .7, 1., 1.]])
    rendered = np.array([[0., 0., 1., 0., 1.]])
    verdict = gc.classify(labels, depth, rendered, np.full_like(depth, .02),
                          free=np.array([[False, True, False, False, False]]),
                          target_like=np.zeros_like(labels, bool), dilation_px=0)
    np.testing.assert_array_equal(verdict.labels, [[OBJECT, BACKGROUND, OCCLUDER, OBJECT, BACKGROUND]])
    assert not np.any((verdict.labels == OBJECT) & (labels != OBJECT))
    assert verdict.unknown[0, 0] and verdict.unknown[0, 3]


def test_target_like_foreground_is_uncertain_and_invalid_is_unknown():
    x = np.full((2, 3), OBJECT, np.uint8)
    z = np.array([[.7, .7, 0], [np.nan, 1, 1.4]])
    v = gc.classify(x, z, np.ones_like(z), np.full_like(z, .03),
                    free=np.ones_like(x, bool), target_like=np.ones_like(x, bool), dilation_px=0)
    assert v.labels[0, 0] == UNCERTAIN
    assert v.labels[0, 2] == OBJECT and v.labels[1, 0] == OBJECT
    assert v.unknown[1, 2]  # behind a partial surface is not positive free space


def test_fixed_E_deletions_are_penalized():
    before = np.ones((2, 4), bool)
    agree = np.array([[True, True, True, False], [True, True, True, False]])
    E = np.ones_like(before)
    p1 = gc.fixed_score(before, agree, E)
    assert p1 == .75
    assert gc.fixed_score(np.zeros_like(before), agree, E) == .25
    assert gc.fixed_score(agree, agree, E) == 1


def test_folds_exclude_block_and_temporal_guard():
    rows = [SimpleNamespace(id=i, t=i * .1) for i in range(20)]
    folds = gc.temporal_folds(rows, block_size=4, guard_s=.15)
    for fold in folds:
        for a in fold['train']:
            assert all(abs(rows[a].t - rows[b].t) > .15 for b in fold['heldout'])
    assert sorted(i for f in folds for i in f['heldout']) == list(range(20))


def test_robust_scale_and_unobservable():
    z = np.linspace(.2, .5, 200)
    sensor = z * 2
    sensor[::11] *= 4
    scale = gc.fit_scale(z, sensor, np.repeat(np.arange(4), 50), gc.DEFAULTS)
    assert scale['meters_per_unit'] == pytest.approx(2, rel=.01)
    assert scale['uncertainty'] > 0
    assert gc.fit_scale([], [], [], gc.DEFAULTS)['status'] == 'unobservable'


def test_acceptance_floors_and_insufficient_support():
    floors = dict(retained_area=True, registration=True, connectivity=True, silhouette=True)
    assert gc.acceptance(.7, .8, 200, .8, .8, floors, gc.DEFAULTS) == ('ok', True, 'accepted')
    assert gc.acceptance(.7, .6, 200, .8, .8, floors, gc.DEFAULTS)[1] is False
    assert gc.acceptance(.7, .8, 200, .8, .8, dict(floors, connectivity=False), gc.DEFAULTS)[1] is False
    assert gc.acceptance(.7, .8, 2, .01, .01, floors, gc.DEFAULTS)[0] == 'skipped'


def plane_samples():
    from scanforge_server.handheld.coarse_model import Sample
    K = np.array([[70., 0, 31.5], [0, 70., 23.5], [0, 0, 1.]])
    result = []
    for i, tx in enumerate((-.03, -.015, 0, .015, .03)):
        T = np.eye(4); T[0, 3] = tx
        depth = np.full((48, 64), .4)
        labels = np.full(depth.shape, OBJECT, np.uint8)
        result.append(Sample(i, i * .2, labels, depth, depth > 0, K, T,
                             grip='a' if i < 2 else 'b'))
    return result


def test_real_weighted_tsdf_raycast_and_unknown_space(tmp_path):
    from scanforge_server.handheld.coarse_model import CoarseModel
    cfg = dict(gc.DEFAULTS, voxel_m=.006, erode_px=1, view_translation_m=.01)
    model = CoarseModel(plane_samples(), {'meters_per_unit': 1., 'uncertainty': .001}, cfg)
    assert model.reason is None
    render = model.render(plane_samples()[2])
    assert np.median(render[render > 0]) == pytest.approx(.4, abs=.008)
    assert model.observed_free([[0, 0, .2], [0, 0, .5], [2, 2, .2]]).tolist() == [True, False, False]
    model.save_provenance(tmp_path / 'p.npz')
    with np.load(tmp_path / 'p.npz') as data:
        assert np.any(data['support_frame_bits'])
    assert not model.regrip_indices.size


def test_invalid_occluder_uncertain_rays_do_not_carve():
    from scanforge_server.handheld.coarse_model import CoarseModel
    frames = plane_samples()
    for s in frames:
        s.labels[:, :32] = OCCLUDER
        s.labels[:24, 32:] = UNCERTAIN
        s.valid[24:30, 32:] = False
    model = CoarseModel(frames, {'meters_per_unit': 1., 'uncertainty': .001}, gc.DEFAULTS)
    assert not model.observed_free([[-.05, -.05, .2], [.05, -.05, .2]]).any()


def test_duplicate_views_cannot_supply_support():
    from scanforge_server.handheld.coarse_model import CoarseModel
    frames = plane_samples()
    for s in frames:
        s.T = np.eye(4)
    model = CoarseModel(frames, {'meters_per_unit': 1., 'uncertainty': .001}, gc.DEFAULTS)
    assert model.reason == 'insufficient distinct viewpoints'


def test_camera_roll_at_one_optical_centre_is_not_viewpoint_diversity():
    from scanforge_server.handheld.coarse_model import select_views
    frames = plane_samples()
    for s, angle in zip(frames, np.linspace(0, .8, len(frames))):
        c, sn = np.cos(angle), np.sin(angle)
        s.T = np.array([[c, -sn, 0, 0], [sn, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])
    assert len(select_views(frames, gc.DEFAULTS)) == 1


def test_regrip_requires_other_grip_free_rays():
    from scanforge_server.handheld.coarse_model import CoarseModel
    frames = plane_samples()
    # A rigid hand-sized foreground patch exists throughout grip a, then disappears.
    for s in frames[:2]:
        s.depth[18:30, 23:41] = .30
    cfg = dict(gc.DEFAULTS, voxel_m=.004, erode_px=0, view_translation_m=.009)
    model = CoarseModel(frames, {'meters_per_unit': 1., 'uncertainty': .001}, cfg)
    assert model.regrip_indices.size > 0
    frames2 = copy.deepcopy(frames)
    for s in frames2:
        s.grip = 'a'
    no_regrip = CoarseModel(frames2, {'meters_per_unit': 1., 'uncertainty': .001}, cfg)
    assert no_regrip.regrip_indices.size == 0


@pytest.fixture(scope='module')
def synthetic_scene(tmp_path_factory):
    from scanforge_server.handheld.synthetic import make_scene, SceneSpec
    root = tmp_path_factory.mktemp('geom-scene')
    make_scene(root, SceneSpec(scenario='foreground_crossing', fps=8, settle_s=.25,
                              upright_s=.25, scan_s=3., rgb_size=(96, 72), depth_size=(96, 72), noise='none'))
    return root


def scene_samples(root):
    from scanforge_server.handheld.coarse_model import Sample
    raw = root / 'raw'
    meta = json.loads((raw / 'meta.json').read_text())
    poses = json.loads((raw / 'poses.json').read_text())['frames']
    K = np.array(meta['K']).reshape(3, 3)
    frames = []
    gt = {}
    for row, pose in zip(meta['frames'], poses):
        fid = row['id']
        depth = np.load(raw / 'depth' / f'f_{fid:06d}.npy')
        truth = cv2.imread(str(raw / 'labels' / f'f_{fid:06d}.png'), 0)
        labels = np.where(truth == 1, OBJECT, np.where(np.isin(truth, [2, 4]), OCCLUDER, BACKGROUND)).astype(np.uint8)
        gt[fid] = truth
        frames.append(Sample(fid, row['t'], labels, depth, depth > 0, K,
                             np.array(pose['T_CO']).reshape(4, 4), target_like=truth == 1))
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(raw / 'object.ply'))
    o3d.utility.random.seed(17)
    geometry = np.asarray(mesh.sample_points_uniformly(20000).points)
    return frames, gt, geometry


def test_synthetic_gt_poses_injected_foreground_corrections(synthetic_scene):
    frames, gt, geometry = scene_samples(synthetic_scene)
    # Inject all foreground crossing and hand pixels only into one held-out block.
    held = [s.id for s in frames if np.any(gt[s.id] == 4)]
    assert held
    lo, hi = min(held), max(held)
    held = list(range(lo, hi + 1))
    for s in frames:
        if s.id in held:
            s.labels[np.isin(gt[s.id], [2, 4])] = OBJECT
    fold = {'heldout': held, 'train': [s.id for s in frames if s.id < lo - 1 or s.id > hi + 1]}
    cfg = dict(gc.DEFAULTS, erode_px=1, min_interior_pixels=8, scale_min_samples=20,
               scale_min_frames=2, voxel_m=.002, pose_sigma_default_units=0)
    verdicts, info, model = gc.evaluate_fold(frames, geometry, fold, cfg)
    assert info['scale']['status'] == 'observable', info
    assert verdicts, info
    tp = fp = injected = 0
    for s in frames:
        if s.id not in verdicts:
            continue
        v = verdicts[s.id]
        bad = (s.labels == OBJECT) & np.isin(gt[s.id], [2, 4])
        tp += int((v.occluder & bad).sum())
        fp += int((v.occluder & ~bad).sum())
        injected += int(bad.sum())
        assert not ((v.labels == OBJECT) & (s.labels != OBJECT)).any()
    metrics = {'occluder_tp': tp, 'occluder_fp': fp, 'injected': injected,
               'precision': tp / max(tp + fp, 1), 'recall': tp / max(injected, 1)}
    print('MEASURED_SYNTHETIC', json.dumps(metrics))
    assert tp > 0
    assert metrics['precision'] >= .98


def make_job(tmp_path, frames, geometry):
    from scanforge_server.handheld.poses import contract
    from scanforge_server.handheld.provenance import publish_masks, atomic_json
    import open3d as o3d
    root = tmp_path
    (root / 'hh/depth').mkdir(parents=True)
    source = root / 'source'; (source / 'labels').mkdir(parents=True)
    rows = []
    for s in frames:
        cv2.imwrite(str(source / 'labels' / f'f_{s.id:06d}.png'), s.labels)
        np.savez(root / 'hh/depth' / f'f_{s.id:06d}.npz', depth=s.depth, valid=s.valid,
                 K=s.K, dt_ms=0., t_unc_ms=0.)
        rows.append({'id': s.id, 'identity_status': 'tracking', 'tracklet_id': 0,
                     'target_like': False, 'grip_segment': s.grip})
        image = root / 'hh/track' / f'f_{s.id:06d}.jpg'
        image.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(image), np.zeros((*s.labels.shape, 3), np.uint8))
    atomic_json(source / 'report.json', {'frames': rows})
    (source / 'events.jsonl').write_text('')
    mask = publish_masks(root, source, dict(inputs={}, config={}, model_revisions={}, code_version='test'))
    atomic_json(root / 'hh/frames.json', {'frames': [{'id': s.id, 't': s.t} for s in frames]})
    intr = {'width': frames[0].depth.shape[1], 'height': frames[0].depth.shape[0],
            'K': frames[0].K.ravel().tolist(), 'model': 'PINHOLE'}
    atomic_json(root / 'hh/camera.json', intr)
    atomic_json(root / 'hh/spaces.json', {'identity': True, 'native_size': [intr['width'], intr['height']]})
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(geometry)
    if len(geometry):
        o3d.io.write_point_cloud(str(root / 'geometry.ply'), pc)
    result = contract.PoseResult(contract.backend_block('colmap_masked', 'test', {}), 'm', 'metric', intr,
                                 [contract.Component(0, geometry={'file': 'points.ply', 'units': 'm'} if len(geometry) else None)],
                                 [contract.FramePose(s.id, 0, True, s.T) for s in frames])
    result.recount()
    contract.write_revision(result, root / 'poses', input_fingerprint='test', model_revisions={},
                            code_version='test', artifacts={'points.ply': root / 'geometry.ply'} if len(geometry) else {})
    contract.write_selected(root / 'poses', 'colmap_masked', result.revision, 0, manual=True)
    return SimpleNamespace(job_dir=root, job={}), result, mask


def test_stage_scale_unobservable_keeps_revision(tmp_path):
    ctx, first, mask = make_job(tmp_path, plane_samples(), np.empty((0, 3)))
    selected = (tmp_path / 'poses/selected.json').read_bytes()
    r = gc.st_identity(ctx)
    assert r['status'] == 'skipped' and not r['accepted']
    assert 'scale unobservable' in r['reason']
    assert (tmp_path / 'poses/selected.json').read_bytes() == selected
    assert json.loads((tmp_path / 'hh/masks/current.json').read_text())['revision'] == mask


def test_lifting_corrections_does_not_remove_resampling_boundary():
    original = np.array([[BACKGROUND, OBJECT, OBJECT, OBJECT]], np.uint8)
    prior = np.array([[BACKGROUND, OBJECT]], np.uint8)
    candidate = prior.copy()
    np.testing.assert_array_equal(gc._correct_full(original, prior, candidate), original)


@pytest.mark.parametrize('candidate, expected', [
    ([OBJECT, OCCLUDER], [OBJECT] * 7 + [OCCLUDER] * 8),
    ([OCCLUDER, OBJECT], [OCCLUDER] * 7 + [OBJECT] * 8),
])
def test_correction_lifting_uses_pixel_centres_at_fractional_ratio(candidate, expected):
    original = np.full((1, 15), OBJECT, np.uint8)
    prior = np.array([[OBJECT, OBJECT]], np.uint8)
    candidate = np.array([candidate], np.uint8)
    # Centre 7 maps to source floor((7 + .5) * 2 / 15) == 1.
    expected = np.array([expected], np.uint8)
    np.testing.assert_array_equal(gc._correct_full(original, prior, candidate), expected)


def stage_fixture(tmp_path):
    from scanforge_server.handheld.coarse_model import unproject
    frames = []
    for i, tx in enumerate(np.linspace(-.09, .09, 15)):
        s = copy.deepcopy(plane_samples()[0])
        s.id, s.t, s.T[0, 3], s.grip = i, i * .2, tx, 'unknown'
        frames.append(s)
    geometry = unproject(frames[7].depth, frames[7].K, frames[7].T).reshape(-1, 3)
    frames[7].depth[20:26, 29:35] = .3  # 36 injected occluder pixels
    ctx, first, mask = make_job(tmp_path, frames, geometry)
    return ctx, first, mask, frames


@pytest.mark.parametrize('worse, review', [(False, False), (True, False), (False, True)])
def test_stage_accepts_or_rolls_back_with_fixed_E(tmp_path, monkeypatch, worse, review):
    from scanforge_server.handheld.poses import runner, contract
    from scanforge_server.handheld.provenance import StageProvenance
    ctx, first, mask, frames = stage_fixture(tmp_path)
    original_selection = json.loads((tmp_path / 'poses/selected.json').read_text())
    original_labels = {p.name: p.read_bytes() for p in (tmp_path / 'hh/masks' / mask / 'labels').glob('*.png')}
    cfg = dict(gc.DEFAULTS, block_size=3, guard_s=.01, voxel_m=.004, erode_px=1,
               epsilon=.0001, pose_sigma_default_units=0, large_change_fraction=.005 if review else .15)
    monkeypatch.setattr(gc, 'load_config', lambda: cfg)
    calls = []
    def rerun(root, labels_dir, *, pass_number, backend, **kwargs):
        calls.append((pass_number, backend))
        lab = cv2.imread(str(labels_dir / 'f_000007.png'), 0)
        assert np.all(lab[20:26, 29:35] == OCCLUDER)
        second = copy.deepcopy(first)
        if worse:
            # Bad re-estimation loses all but one registration; cannot delete E.
            for f in second.frames[1:]:
                f.valid, f.component, f.T_CO = False, None, None
        second.recount()
        contract.write_revision(second, root / 'poses', input_fingerprint='pass2', model_revisions={},
                                code_version='test', artifacts={'points.ply': root / 'geometry.ply'})
        return second
    monkeypatch.setattr(runner, 'run_poses', rerun)
    StageProvenance(ctx, 'identity', gc.st_identity)
    report = gc.st_identity(ctx)
    ctx.provenance.publish()
    assert calls == [(2, 'colmap_masked')]
    assert report['accepted'] is (not worse), report
    assert (report['status'] == 'needs_review') is review
    assert report['scores']['E_size'] > 0
    assert report['scores']['E_sha256']
    assert original_labels == {p.name: p.read_bytes() for p in (tmp_path / 'hh/masks' / mask / 'labels').glob('*.png')}
    pointer = json.loads((tmp_path / 'poses/selected.json').read_text())
    if worse:
        assert pointer == original_selection
        assert json.loads((tmp_path / 'hh/masks/current.json').read_text())['revision'] == mask
    else:
        assert pointer['pass'] == 2 and pointer['manual'] is True
        assert gc._entry(tmp_path) == (original_selection, mask)
    assert StageProvenance(ctx, 'identity', gc.st_identity).valid()


def test_pass2_publication_regenerates_review_pixels_and_adds_flagged_frames(tmp_path, monkeypatch):
    from scanforge_server.handheld.poses import runner, contract
    from scanforge_server.handheld.provenance import publish_masks, mask_directory
    from PIL import Image
    ctx, first, mask, frames = stage_fixture(tmp_path)
    # A legitimate pass-1 review sample omits frame 7, which pass 2 newly flags.
    source = tmp_path / 'source'
    (source / 'review').mkdir()
    (source / 'thumbs').mkdir()
    Image.new('RGB', (64, 48), 'green').save(source / 'review/f_000000.jpg')
    Image.new('RGB', (64, 48), 'green').save(source / 'thumbs/f_000007.jpg')
    gc.atomic_json(source / 'review/index.json', [{'id': 0, 'image': 'f_000000.jpg', 'kind': 'seed'}])
    legacy = tmp_path / 'hh/review/index.json'
    gc.atomic_json(legacy, [{'pass': 1}])
    legacy_bytes = legacy.read_bytes()
    publish_masks(tmp_path, source, dict(inputs={}, config={}, model_revisions={}, code_version='test'))
    monkeypatch.setattr(gc, 'load_config', lambda: dict(gc.DEFAULTS, block_size=3, guard_s=.01,
                       voxel_m=.004, erode_px=1, epsilon=.0001, pose_sigma_default_units=0,
                       large_change_fraction=.005))
    def rerun(root, labels_dir, **kwargs):
        second = copy.deepcopy(first)
        contract.write_revision(second, root / 'poses', input_fingerprint='pass2', model_revisions={},
                                code_version='test', artifacts={'points.ply': root / 'geometry.ply'})
        return second
    monkeypatch.setattr(runner, 'run_poses', rerun)
    report = gc.st_identity(ctx)
    assert report['accepted'] and report['status'] == 'needs_review'
    candidate = mask_directory(tmp_path)
    index = json.loads((candidate / 'review/index.json').read_text())
    assert {row['id'] for row in index} >= {0, 7}
    for folder in ('review', 'thumbs'):
        pixels = np.array(Image.open(candidate / folder / 'f_000007.jpg').convert('RGB'))
        # Project colour convention: OCCLUDER red, OBJECT green on black RGB.
        centre = pixels[23, 32].astype(int)
        assert centre[0] > centre[1] + 30, (folder, centre)
    original = tmp_path / 'hh/masks' / report['pass1']['masks']
    assert not (original / 'review/f_000007.jpg').exists()
    assert legacy.read_bytes() == legacy_bytes


def test_rerun_exception_restores_both_pointers(tmp_path, monkeypatch):
    from scanforge_server.handheld.poses import runner
    ctx, first, mask, frames = stage_fixture(tmp_path)
    original = (tmp_path / 'poses/selected.json').read_bytes()
    monkeypatch.setattr(gc, 'load_config', lambda: dict(gc.DEFAULTS, block_size=3, guard_s=.01, voxel_m=.004, erode_px=1))
    def fail(*args, **kwargs):
        raise RuntimeError('test backend failure')
    monkeypatch.setattr(runner, 'run_poses', fail)
    with pytest.raises(RuntimeError, match='test backend failure'):
        gc.st_identity(ctx)
    assert (tmp_path / 'poses/selected.json').read_bytes() == original
    assert json.loads((tmp_path / 'hh/masks/current.json').read_text())['revision'] == mask


@pytest.mark.parametrize('scenario', ['clutter', 'same_depth_distractor', 'underside', 'regrip'])
def test_generated_clutter_underside_regrip(tmp_path, scenario):
    from scanforge_server.handheld.synthetic import make_scene, SceneSpec
    make_scene(tmp_path, SceneSpec(scenario=scenario, fps=8, settle_s=.25, upright_s=.25,
                                  scan_s=3., rgb_size=(96, 72), depth_size=(96, 72), noise='none'))
    frames, gt, geometry = scene_samples(tmp_path)
    held = list(range(12, 16))
    if scenario == 'underside':
        held = list(range(12, len(frames)))
    if scenario == 'regrip':
        hands = json.loads((tmp_path / 'raw/hand_poses.json').read_text())['frames']
        for s, row in zip(frames, hands):
            s.grip = ','.join(str(h['grip']) for h in row['hands']) or 'unknown'
            s.labels[gt[s.id] == 2] = OBJECT
    else:
        for s in frames:
            if s.id in held:
                s.labels[np.isin(gt[s.id], [2, 3, 4, 5])] = OBJECT
    fold = {'heldout': held, 'train': [s.id for s in frames if s.id < min(held) - 1 or s.id > max(held) + 1]}
    cfg = dict(gc.DEFAULTS, erode_px=1, min_interior_pixels=8, scale_min_samples=20,
               scale_min_frames=2, voxel_m=.002, pose_sigma_default_units=0)
    verdicts, info, model = gc.evaluate_fold(frames, geometry, fold, cfg)
    assert verdicts, info
    metrics = {}
    for name in ('leak', 'occluder'):
        tp = fp = positives = 0
        for s in frames:
            if s.id not in verdicts:
                continue
            pred = getattr(verdicts[s.id], name)
            expected = (s.labels == OBJECT) & np.isin(gt[s.id], [0, 3, 5] if name == 'leak' else [2, 4])
            tp += int((pred & expected).sum()); fp += int((pred & ~expected).sum())
            positives += int(expected.sum())
        metrics[name] = {'tp': tp, 'fp': fp, 'injected': positives,
                         'precision': tp / (tp + fp) if tp + fp else None,
                         'recall': tp / positives if positives else None}
    unknown_target = sum(int((v.unknown & (gt[fid] == 1)).sum()) for fid, v in verdicts.items())
    for fid, v in verdicts.items():
        assert not ((v.labels == OBJECT) & (frames[fid].labels != OBJECT)).any()
        assert np.all(v.labels[v.unknown] == frames[fid].labels[v.unknown])
    if scenario == 'underside':
        assert unknown_target > 0
    if scenario == 'regrip':
        assert model.regrip_indices.size > 0
    print('MEASURED_SCENARIO', scenario, json.dumps(metrics), 'unknown_target', unknown_target,
          'regrip_voxels', len(model.regrip_indices))


def test_farther_distractor_with_free_evidence_only_is_removed():
    # Explicit GT-derived target labels with two injected distractors: equal target
    # depth has no independent contradiction, farther one has trusted free evidence.
    gt = np.array([[1, 3, 3, 1]], np.uint8)
    labels = np.full(gt.shape, OBJECT, np.uint8)
    z = np.array([[.3, .3, .45, .3]])
    render = np.array([[.3, 0, 0, 0]])
    v = gc.classify(labels, z, render, np.full_like(z, .01),
                    free=np.array([[False, False, True, False]]), dilation_px=0)
    assert v.labels.tolist() == [[OBJECT, OBJECT, BACKGROUND, OBJECT]]
    tp = int((v.leak & (gt == 3)).sum()); fp = int((v.leak & (gt != 3)).sum())
    print('MEASURED_CONTROLLED_LEAK', json.dumps({'tp': tp, 'fp': fp, 'injected': 2,
                                                 'precision': tp / (tp + fp), 'recall': tp / 2}))


def test_rendered_two_depth_target_proves_farther_leak_with_trusted_rays():
    """Two planar parts of one target, rendered analytically with exact GT poses.

    Off-axis training views see free space in front of the rear part. A distractor
    farther than the front target part is outside the held-out silhouette but in
    that observed free space. The equal-depth distractor is genuinely unobserved.
    """
    from scanforge_server.handheld.coarse_model import Sample, CoarseModel, unproject, tolerance
    K = np.array([[40., 0, 47.5], [0, 40., 31.5], [0, 0, 1.]])
    y, x = np.indices((64, 96))
    def render(cx, fid):
        depth = np.zeros((64, 96), float)
        for z, left, right in [(.6, -.20, -.04), (.3, .02, .10)]:
            X = cx + (x - K[0, 2]) / K[0, 0] * z
            Y = (y - K[1, 2]) / K[1, 1] * z
            hit = (X >= left) & (X <= right) & (np.abs(Y) < .1)
            depth[hit] = z
        T = np.eye(4); T[0, 3] = -cx
        return Sample(fid, fid * .2, (depth > 0).astype(np.uint8), depth, depth > 0, K, T)
    training = [render(c, i) for i, c in enumerate((-.30, -.32, -.34, -.36, -.38))]
    held = render(0, 10)
    cfg = dict(gc.DEFAULTS, erode_px=0, voxel_m=.003, min_interior_pixels=8)
    scale = {'meters_per_unit': 1., 'uncertainty': .001}
    model = CoarseModel(training, scale, cfg)
    assert model.reason is None
    # Exact projected locations of the two distractors, with neither in the target.
    farther, same = (31, 30), (31, 82)
    assert held.labels[farther] == held.labels[same] == BACKGROUND
    held.labels[farther] = held.labels[same] = OBJECT
    held.depth[farther], held.depth[same] = .45, .3
    held.valid[farther] = held.valid[same] = True
    points = unproject(held.depth, K, held.T)
    free = model.observed_free(points.reshape(-1, 3)).reshape(held.depth.shape)
    v = gc.classify(held.labels, held.depth, model.render(held), tolerance(held, scale, model.voxel, cfg),
                    free=free, dilation_px=1)
    assert free[farther] and not free[same]
    assert v.labels[farther] == BACKGROUND and v.labels[same] == OBJECT
    predicted = v.leak
    truth = np.zeros_like(predicted); truth[farther] = truth[same] = True
    tp, fp = int((predicted & truth).sum()), int((predicted & ~truth).sum())
    assert (tp, fp) == (1, 0)
    print('MEASURED_RAYCAST_LEAK', json.dumps({'tp': tp, 'fp': fp, 'injected': 2, 'precision': 1., 'recall': .5}))


def test_pose_floor_preserves_manually_selected_component():
    from scanforge_server.handheld.poses.contract import PoseResult, FramePose, Component, backend_block
    K = dict(width=10, height=10, K=[10., 0, 5, 0, 10, 5, 0, 0, 1], model='PINHOLE')
    first = PoseResult(backend_block('colmap_masked', 'test', {}), 'm', 'metric', K,
                       [Component(2), Component(7)],
                       [FramePose(i, 2 if i < 8 else 7, True, np.eye(4)) for i in range(10)])
    second = copy.deepcopy(first)
    for c in second.components:
        c.id += 10
    for f in second.frames:
        f.component += 10
    floors = gc._pose_floors(first, second, {'component': 7, 'manual': True})
    assert floors['selected_component'] == 17 and floors['connectivity']


def test_grip_segments_use_regrip_events_never_identity_tracklets():
    from scanforge_server.handheld.poses.contract import Component
    comp = Component(2, diagnostics={'transitions': {'events': [{'type': 'regrip', 'frame_range': [10, 12]}]}})
    assert gc._grip_segment(9, {'tracklet_id': 99}, comp, []) == 'component-2/grip-0'
    assert gc._grip_segment(11, {'tracklet_id': 99}, comp, []) == 'unknown'
    assert gc._grip_segment(13, {'tracklet_id': 99}, comp, []) == 'component-2/grip-1'
    assert gc._grip_segment(13, {'tracklet_id': 99}, Component(2), []) == 'unknown'


def test_tolerances_include_depth_pose_rotation_scale_and_timing():
    from scanforge_server.handheld.coarse_model import tolerance
    s = plane_samples()[0]
    scale = {'meters_per_unit': 2., 'uncertainty': .01}
    baseline = tolerance(s, scale, .003, gc.DEFAULTS)
    for field, value in [('pose_sigma', .02), ('rotation_sigma_rad', .1)]:
        modified = copy.deepcopy(s); setattr(modified, field, value)
        assert np.all(tolerance(modified, scale, .003, gc.DEFAULTS) > baseline)
    s.timing_s, s.motion_m_s = .03, .4
    assert np.all(tolerance(s, scale, .003, gc.DEFAULTS) > baseline)


def test_regrip_candidate_without_appearance_evidence_abstains():
    lab = np.full((1, 2), OBJECT, np.uint8)
    v = gc.classify(lab, np.full((1, 2), .3), np.zeros((1, 2)), np.full((1, 2), .01),
                    free=np.ones((1, 2), bool), regrip=np.ones((1, 2), bool),
                    target_like=np.array([[True, False]]), dilation_px=0)
    assert v.labels.tolist() == [[UNCERTAIN, OCCLUDER]]


def test_missing_pose_or_depth_still_counts_in_pixel_support(tmp_path):
    (tmp_path / 'labels').mkdir()
    rows = {i: {'id': i, 'identity_status': 'tracking'} for i in range(4)}
    for i in rows:
        cv2.imwrite(str(tmp_path / 'labels' / f'f_{i:06d}.png'), np.full((48, 64), OBJECT, np.uint8))
    sample = plane_samples()[0]
    # Only one of four tracking frames has any evaluated sensor/pose evidence.
    fs, ps = gc._support_shares([sample], rows, tmp_path, {0: np.ones((48, 64), bool)})
    assert fs == ps == .25


def test_fold_scale_ignores_heldout_and_guard_sensor_changes():
    from scanforge_server.handheld.coarse_model import unproject
    frames = plane_samples()
    geo = unproject(frames[2].depth, frames[2].K, frames[2].T).reshape(-1, 3)
    fold = gc.temporal_folds(frames, block_size=1, guard_s=.05)[2]
    cfg = dict(gc.DEFAULTS, scale_min_frames=2)
    scale = gc.scale_for_fold([s for s in frames if s.id in fold['train']], geo, cfg)
    frames[2].depth *= 100
    again = gc.scale_for_fold([s for s in frames if s.id in fold['train']], geo, cfg)
    assert scale == again and scale['status'] == 'observable'
    assert 2 not in scale['fit_frames']


@pytest.mark.skipif(os.environ.get('SCANFORGE_SLOW') != '1', reason='SCANFORGE_SLOW=1: real SAM/DINO and COLMAP')
def test_real_masks_poses_geomcheck_integration(tmp_path):
    """Real backends only. A backend failure must remain a failure, never a fake pose."""
    from scanforge_server.handheld.synthetic import make_scene, SceneSpec
    from scanforge_server.handheld.ingest import st_ingest
    from scanforge_server.handheld.masks import st_masks
    from scanforge_server.handheld.poses.runner import st_poses
    from scanforge_server.handheld.provenance import StageProvenance, current_mask_revision
    from scanforge_server.handheld.poses.contract import read_selected
    from scanforge_server.pipeline.stages import Context
    scene = tmp_path / 'scene'
    make_scene(scene, SceneSpec(scenario='both', fps=5, settle_s=.2, upright_s=.2,
                               scan_s=2.4, rgb_size=(640, 480), depth_size=(160, 120), noise='none'))
    root = tmp_path / 'job'; root.mkdir()
    shutil.copytree(scene / 'recording', root / 'bundle')
    ctx = Context(root, {'input_type': 'handheld'}, threading.Event(), lambda *a: None, lambda *a: None)
    st_ingest(ctx)
    StageProvenance(ctx, 'masks', st_masks)
    st_masks(ctx)
    ctx.provenance.publish()
    st_poses(ctx)
    pass1 = read_selected(root / 'poses'); mask1 = current_mask_revision(root)
    StageProvenance(ctx, 'identity', gc.st_identity)
    report = gc.st_identity(ctx)
    ctx.provenance.publish()
    assert report['status'] in ('ok', 'skipped', 'needs_review')
    assert (root / 'hh/masks' / mask1).is_dir()
    if not report['accepted']:
        assert read_selected(root / 'poses') == pass1
        assert current_mask_revision(root) == mask1
    print('REAL_GEOMCHECK', json.dumps({k: report[k] for k in ('status', 'reason', 'accepted', 'scores')}))
