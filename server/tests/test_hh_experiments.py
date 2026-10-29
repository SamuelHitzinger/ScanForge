"""Phase-0 experiments: no held-out leakage and no success through abstention."""
import copy
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest

BACKENDS = ['bundlesdf', 'colmap_masked']


def experiments():
    from scanforge_server.handheld.experiments import gates, e1, e2, e3, aruco
    return gates, e1, e2, e3, aruco


@pytest.fixture(autouse=True)
def isolated_ledger(tmp_path, monkeypatch):
    # The evaluation ledger is per installation (SCANFORGE_HOME); never touch the real one.
    monkeypatch.setenv('SCANFORGE_HOME', str(tmp_path/'home'))


def ledger_claims():
    ledger = experiments()[0].ledger_dir()
    return sorted(ledger.glob('*.json')) if ledger.is_dir() else []


def calibration(cfg, **changes):
    """A full-route calibration record as e2.calibrate_reports writes it, for frozen gates."""
    from scanforge_server.handheld.provenance import code_version
    gates = experiments()[0]
    return {'run_id': 'cal', 'split': 'dev', 'kind': 'synthetic', 'scenes': cfg['dev'],
            'calibration_method': 'full_route_reruns', 'selection_policy': gates.SELECTION_POLICY,
            'gates_sha256': cfg['freeze']['config_sha256'],
            'pixel_leakage_limits': gates.calibration_limits(cfg), 'source_digest': code_version(),
            'backends': BACKENDS, 'selected_config': cfg['identity']['config'], 'false_acceptances': 0,
            'retained': .9, 'reacquired_share': 1., 'candidates': [{}], **changes}


def claim(path, output, backends=BACKENDS):
    return experiments()[0].claim_evaluation(path, 'bench-run', output=output, backends=backends)


@pytest.mark.parametrize('module', ['e1', 'e2'])
@pytest.mark.parametrize('gates_frozen', [False, True])
def test_standalone_evaluation_rejects_unfrozen_eval_before_loading_results(tmp_path, module, gates_frozen):
    gates, e1, e2, _, _ = experiments()
    cfg = gates.load(); path = tmp_path / 'gates.json'; gates.save(cfg, path)
    if gates_frozen:
        gates.freeze_gates(dev_report(cfg), path)
    gt = tmp_path / 'truth'; gt.mkdir()
    (gt / 'meta.json').write_text(json.dumps({'split':'eval', 'scene_id':cfg['eval'][0]}))
    out = tmp_path / 'report.json'
    args = ([str(tmp_path/'missing-poses.json'), str(gt)] if module == 'e1' else
            ['masks', str(tmp_path/'missing-masks'), str(gt), '--meta', str(gt/'meta.json')])
    with pytest.raises(ValueError, match='frozen'):
        (e1 if module == 'e1' else e2).main([*args, '--gates', str(path), '--out', str(out)])
    assert not out.exists()


@pytest.mark.parametrize('module', ['e1', 'e2'])
def test_standalone_cli_never_claims_heldout_scenes(tmp_path, module):
    # One clip must not consume the whole held-out set's single look: that would block the
    # benchmark and every other clip, and invite a re-keyed second evaluation.
    _, e1, e2, _, _ = experiments()
    gates, path = freeze_fixture(tmp_path)
    cfg = gates.load(path)
    gt = tmp_path/'truth'; gt.mkdir()
    (gt/'meta.json').write_text(json.dumps({'split':'eval', 'scene_id':cfg['eval'][0], 'eval_frames':[0]}))
    args = ([str(tmp_path/'missing.json'), str(gt)] if module == 'e1' else
            ['masks', str(tmp_path/'missing-masks'), str(gt)])
    with pytest.raises(ValueError, match='no evaluation claim'):
        (e1 if module == 'e1' else e2).main([*args, '--gates', str(path), '--out', str(tmp_path/'report.json')])
    assert not ledger_claims() and not (tmp_path/'report.json').exists()
    claim(path, tmp_path/'run')  # The benchmark's single claim is still available.


@pytest.mark.parametrize('split', ['dev', 'eval'])
def test_e1_cli_rescores_only_outputs_of_the_claimed_run(tmp_path, split):
    _, e1, _, _, _ = experiments()
    if split == 'eval':
        gates, path = freeze_fixture(tmp_path)
    else:
        gates = experiments()[0]
        path = tmp_path/'gates.json'; gates.save(gates.load(), path)
    cfg = gates.load(path)
    run = tmp_path/'run'; run.mkdir()
    result, poses = pose_fixture()
    result.write(run/'poses.json')
    gt = tmp_path/'truth'; gt.mkdir()
    (gt/'meta.json').write_text(json.dumps(dict(split=split, scene_id=cfg[split][0],
        calibration_frames=[0, 1, 2], eval_frames=[3, 4, 5, 6, 7])))
    (gt/'poses.json').write_text(json.dumps({'frames':[
        {'id':fid, 'T_CO':T.ravel().tolist()} for fid, T in poses.items()]}))
    args = [str(gt), '--gates', str(path), '--out']
    if split == 'eval':
        claim(path, run)
        shutil.copy(run/'poses.json', tmp_path/'other-poses.json')
        with pytest.raises(ValueError, match='claimed run outputs'):
            e1.main([str(tmp_path/'other-poses.json'), *args, str(tmp_path/'other.json')])
        assert not (tmp_path/'other.json').exists()
    e1.main([str(run/'poses.json'), *args, str(tmp_path/'report.json')])
    # Re-scoring the claimed run's own outputs is not another look at the held-out set.
    e1.main([str(run/'poses.json'), *args, str(tmp_path/'again.json')])
    assert json.loads((tmp_path/'report.json').read_text())['status'] == 'evaluated'
    assert len(ledger_claims()) == (1 if split == 'eval' else 0)


def test_e2_masks_split_comes_from_the_truth_directory_itself(tmp_path):
    _, _, e2, _, _ = experiments()
    from scanforge_server.handheld import labels
    gates, path = freeze_fixture(tmp_path)
    cfg = gates.load(path)
    heldout = tmp_path/'scenes'/cfg['eval'][0]/'gt'
    (heldout/'labels').mkdir(parents=True)
    (tmp_path/'pred/labels').mkdir(parents=True)
    labels.save(heldout/'labels/f_000000.png', np.ones((4, 4), np.uint8))
    labels.save(tmp_path/'pred/labels/f_000000.png', np.ones((4, 4), np.uint8))
    (heldout/'meta.json').write_text(json.dumps({'split': 'eval', 'eval_frames': [0]}))
    dev_meta = tmp_path/'dev-meta.json'
    dev_meta.write_text(json.dumps({'split': 'dev', 'scene_id': cfg['dev'][0], 'eval_frames': [0]}))
    args = ['masks', str(tmp_path/'pred/labels'), str(heldout/'labels'), '--gates', str(path),
            '--out', str(tmp_path/'r.json')]
    with pytest.raises(ValueError, match='own meta.json'):
        e2.main([*args, '--meta', str(dev_meta)])
    with pytest.raises(ValueError, match='no evaluation claim'):
        e2.main(args)  # The held-out split is read from the truth, identified by its directory.
    (heldout/'meta.json').write_text(json.dumps({'split': 'dev', 'eval_frames': [0]}))
    with pytest.raises(ValueError, match='declared split'):
        e2.main(args)  # A held-out scene directory relabelled as development.
    assert not (tmp_path/'r.json').exists() and not ledger_claims()


def test_run_configuration_touches_a_heldout_route_once_inside_the_claimed_run(tmp_path, monkeypatch):
    from benchmarks import run_handheld_bench as bench
    from scanforge_server.jobs import JobStore
    gates, path = freeze_fixture(tmp_path)
    cfg = gates.require_evaluation(path)
    scene = tmp_path/'scene'
    (scene/'recording').mkdir(parents=True)
    (scene/'recording/manifest.json').write_text(json.dumps({'stats': {'duration_s': 15}}))
    monkeypatch.setattr(bench, 'stages_for', lambda job: [])
    monkeypatch.setattr(bench, '_measure', lambda *args: args[-1].update(metrics={}))
    run = lambda root, c=cfg: bench.run_configuration(JobStore(root), scene, cfg['eval'][0], 'pass1', 'colmap_masked', c)
    with pytest.raises(ValueError, match='no evaluation claim'):
        run(tmp_path/'run/jobs')  # A driver calling the route directly is held to the ledger too.
    claim(path, tmp_path/'run')
    with pytest.raises(ValueError, match='inside the claimed run'):
        run(tmp_path/'elsewhere/jobs')
    other = copy.deepcopy(cfg)
    other['identity']['config']['tau_hi'] = .9
    with pytest.raises(ValueError, match='claimed frozen identity'):
        run(tmp_path/'run/jobs', other)
    row = run(tmp_path/'run/jobs')
    assert row['status'] == 'completed'
    with pytest.raises(ValueError, match='already measured'):
        run(tmp_path/'run/jobs')
    # The frozen run carries the archived identity-freeze record for segmentation to verify.
    job = json.loads((Path(row['job_dir'])/'job.json').read_text())
    archived = json.loads((tmp_path/'gates.history'/f"identity-v{cfg['identity']['version']}.json").read_text())
    assert job['hh_identity_certificate'] == archived
    assert job['hh_identity_config'] == cfg['identity']['config']


def test_benchmark_route_certificate_verifies_in_the_masks_stage_only_for_the_frozen_config(tmp_path, monkeypatch):
    # End to end through the job record: run_configuration -> job.json -> masks.stage_config
    # -> identity.calibration_status, the check segmentation makes before warning
    # "provisional". Only the frozen identity config is certified.
    from types import SimpleNamespace
    from benchmarks import run_handheld_bench as bench
    from scanforge_server.handheld import masks
    from scanforge_server.handheld.identity import calibration_status, config_with
    from scanforge_server.jobs import JobStore
    gates, path = freeze_fixture(tmp_path)
    frozen = gates.require_evaluation(path)
    scene = tmp_path/'scene'
    (scene/'recording').mkdir(parents=True)
    (scene/'recording/manifest.json').write_text(json.dumps({'stats': {'duration_s': 15}}))
    seen = []
    def masks_stage(ctx):
        config = masks.stage_config(ctx)
        seen.append(calibration_status(config_with(config['identity']), config.get('identity_certificate')))
    monkeypatch.setattr(bench, 'stages_for', lambda job: [('masks', 1., 'Masks')])
    monkeypatch.setattr(bench, 'stage_func', lambda job, name: masks_stage)
    monkeypatch.setattr(bench, 'StageProvenance', lambda ctx, name, fn: SimpleNamespace(publish=lambda: None))
    monkeypatch.setattr(bench, '_measure', lambda *args: args[-1].update(metrics={}))
    store = JobStore(tmp_path/'jobs')
    route = lambda c: bench.run_configuration(store, scene, frozen['dev'][0], 'pass1', 'colmap_masked', c)
    row = route(frozen)
    assert row['status'] == 'completed' and seen == ['frozen']
    job = json.loads((Path(row['job_dir'])/'job.json').read_text())
    assert job['hh_identity_certificate'] == gates.identity_certificate(frozen)
    # A development candidate rerun drops the freeze (run_benchmark identity override): provisional.
    rerun = copy.deepcopy(frozen)
    rerun['identity'].update(config=config_with({'tau_hi': .9}), freeze=None)
    route(rerun)
    # Another config under the frozen record cannot borrow the certificate either.
    borrowed = copy.deepcopy(frozen)
    borrowed['identity']['config'] = config_with({'tau_hi': .9})
    route(borrowed)
    assert seen == ['frozen', 'provisional', 'provisional']


def dev_report(cfg, retained=.8):
    return dict(run_id='first-dev', split='dev', kind='synthetic', quick=False,
                complete=True, scenes=cfg['dev'],
                floor_proposals={'retained_target_area': retained, 'transition_registration': .75})


def test_experiment_package_exists():
    import scanforge_server.handheld as hh
    assert (Path(hh.__file__).parent / 'experiments' / '__init__.py').exists()


def test_freeze_requires_development_and_both_freezes(tmp_path):
    gates, _, _, _, _ = experiments()
    path = tmp_path / 'gates.json'
    cfg = gates.load()
    gates.save(cfg, path)
    with pytest.raises(ValueError, match='frozen'):
        gates.require_evaluation(path)
    report = dev_report(cfg)
    with pytest.raises(ValueError, match='development'):
        gates.freeze_gates({**report, 'split': 'eval'}, path)
    frozen = gates.freeze_gates(report, path)
    assert frozen['freeze']['report_sha256'] == gates.digest(report)
    with pytest.raises(ValueError, match='identity'):
        gates.require_evaluation(path)
    gates.freeze_identity(calibration(gates.load(path), run_id='cal-dev'), path)
    frozen = gates.require_evaluation(path)
    assert frozen['identity']['freeze']['run_id'] == 'cal-dev'
    assert frozen['identity']['freeze']['gates_sha256'] == frozen['freeze']['config_sha256']
    changed = gates.load(path)
    changed['thresholds']['synthetic']['translation_mm'] = 2
    with pytest.raises(ValueError, match='version'):
        gates.save(changed, path)
    revised = gates.revise(path, version=2, identity_version=2)
    assert revised['freeze'] is None and revised['identity']['freeze'] is None
    with pytest.raises(ValueError, match='frozen'):
        gates.require_evaluation(path)


def test_gate_revision_invalidates_the_identity_calibration(tmp_path):
    gates, path = freeze_fixture(tmp_path)
    before = path.read_bytes()
    # Floors must not be re-chosen while the identity calibrated under them stays frozen.
    with pytest.raises(ValueError, match='identity version'):
        gates.revise(path, version=2)
    assert path.read_bytes() == before
    old = calibration(gates.load(path))
    cfg = gates.revise(path, version=2, identity_version=2)
    assert cfg['freeze'] is None and cfg['identity']['freeze'] is None
    gates.freeze_gates(dev_report(cfg, retained=.04), path)
    with pytest.raises(ValueError, match='frozen gates'):
        gates.freeze_identity(old, path)  # selected under gates v1


def test_copied_frozen_config_cannot_claim_the_same_heldout_scenes_again(tmp_path):
    gates, path = freeze_fixture(tmp_path)
    claim(path, tmp_path/'eval1')
    elsewhere = tmp_path/'elsewhere'; elsewhere.mkdir()
    shutil.copy(path, elsewhere/'gates.json')
    shutil.copytree(tmp_path/'gates.history', elsewhere/'gates.history')
    with pytest.raises(ValueError, match='already claimed'):
        claim(elsewhere/'gates.json', tmp_path/'eval2')
    assert len(ledger_claims()) == 1
    record = json.loads(ledger_claims()[0].read_text())
    assert record['scenes'] == sorted(gates.load(path)['eval']) and record['split'] == 'eval'


def test_claim_binds_effective_identity_config_source_and_backends(tmp_path, monkeypatch):
    gates, path = freeze_fixture(tmp_path)
    from scanforge_server.handheld import identity, provenance
    with pytest.raises(ValueError, match='backends'):
        claim(path, tmp_path/'eval', backends=['colmap_masked'])
    monkeypatch.setitem(identity.IDENTITY_CONFIG, 'knob_added_after_freeze', 1.)
    with pytest.raises(ValueError, match='defaults changed'):
        claim(path, tmp_path/'eval')
    monkeypatch.delitem(identity.IDENTITY_CONFIG, 'knob_added_after_freeze')
    monkeypatch.setattr(provenance, 'code_version', lambda: 'edited source')
    with pytest.raises(ValueError, match='Source changed'):
        claim(path, tmp_path/'eval')
    assert not ledger_claims()


def test_benchmark_report_records_effective_identity_config_and_source(tmp_path, monkeypatch):
    from benchmarks import run_handheld_bench as bench
    from scanforge_server.handheld.identity import config_with
    from scanforge_server.handheld.poses import colmap_masked
    from scanforge_server.handheld.provenance import code_version
    gates = experiments()[0]
    monkeypatch.setattr(colmap_masked, 'colmap_version', lambda: 'test')
    cfg = gates.load()
    # No Blender: the scene fails to render, which is recorded without running a route.
    report = bench.run_benchmark(tmp_path/'out', scene_ids=cfg['dev'][:1], backends=('colmap_masked',))
    effective = config_with(cfg['identity']['config'])
    assert report['identity_config_sha256'] == gates.digest(effective)
    assert report['identity_effective_config'] == effective
    assert report['source_digest'] == code_version() and report['backends'] == ['colmap_masked']


def test_frozen_file_tampering_and_reject_all_calibration(tmp_path):
    gates, _, _, _, _ = experiments()
    path = tmp_path / 'gates.json'
    cfg = gates.load()
    gates.save(cfg, path)
    gates.freeze_gates(dev_report(cfg), path)
    bad = gates.load(path)
    bad['thresholds']['synthetic']['rotation_deg'] = 9
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='hash|modified'):
        gates.load(path)


def pose_fixture():
    from scanforge_server.handheld.poses.contract import PoseResult, FramePose, Component, backend_block
    from scanforge_server.handheld.poses.metrics import Similarity
    gt = {}
    for i in range(8):
        T = np.eye(4)
        T[:3, 3] = [.03*np.cos(i), .03*np.sin(i), .3 + i*.001]
        gt[i] = T
    sim = Similarity(2., np.eye(3), np.array([.1, -.2, .3]))
    frames = []
    for i, T in gt.items():
        E = sim.gt_to_est(T)
        if i >= 4:
            E[0, 3] += .006
        frames.append(FramePose(i, 0, True, E))
    result = PoseResult(backend=backend_block('test', '1', {}), units='model',
                        scale_status='similarity', intrinsics={'width': 640, 'height': 480,
                        'K': [600, 0, 320, 0, 600, 240, 0, 0, 1], 'model': 'PINHOLE'},
                        components=[Component(0, 8, 10)], frames=frames)
    return result, gt


def test_e1_alignment_and_pre_event_transitions():
    _, e1, _, _, _ = experiments()
    result, gt = pose_fixture()
    meta = dict(calibration_frames=[0, 1, 2], eval_frames=[3, 4, 5, 6, 7],
                events=[{'type': 'regrip', 'frame_range': [3, 4]}], connectable=True)
    report = e1.evaluate(result, gt, meta, rotation_deg=1, translation_mm=1)
    assert report['pose']['summary']['trans_mm']['median'] == pytest.approx(3)
    assert report['transitions']['alignment']['calib_ids'] == [0, 1, 2]
    assert report['transitions']['summary']['wrong_joins'] == 1
    assert not report['one_correct_component']
    meta['calibration_frames'] = [0, 1, 4]
    meta['eval_frames'] = [2, 3, 5, 6, 7]
    with pytest.raises(ValueError, match='pre-event'):
        e1.evaluate(result, gt, meta, rotation_deg=1, translation_mm=1)


def test_hand_proxy_literal_and_off_surface_area():
    _, e1, _, _, _ = experiments()
    m = e1.hand_proxy_metrics([.0002, .0002, .005], [.0001, .003, .006],
                              [2., 3., 5.], object_area=100., distance_mm=1.)
    assert m['literal_area'] == 5
    assert m['off_surface_area'] == 3
    assert m['off_surface_fraction'] == .03
    assert m['gate_metric'] == 'off_surface_fraction'


def test_e2_absent_frames_leakage_and_switches():
    _, _, e2, _, _ = experiments()
    gt = {0: np.array([[1, 1, 2, 3]], np.uint8),
          1: np.array([[0, 3, 3, 0]], np.uint8),
          2: np.array([[1, 1, 0, 0]], np.uint8)}
    pred = {0: np.array([[1, 0, 1, 0]], np.uint8),
            1: np.array([[0, 1, 1, 0]], np.uint8)}
    r = e2.evaluate(pred, gt, eval_ids=[0, 1, 2])
    assert r['summary']['identity_switches'] == 1
    assert r['summary']['false_positive_frames'] == 1
    assert r['summary']['retained'] == .25
    assert r['summary']['occluder_leakage'] == .25
    assert r['absent_target']['false_positive_pixels'] == 2
    assert r['missing_predictions'] == [2]


def test_calibration_selects_retaining_safe_config():
    _, _, e2, _, _ = experiments()
    rows = [dict(scene='dev_a', clip='a', id=i, target_present=True,
                 target_score=s, distractor_score=d, retained_if_accepted=1.,
                 memory_quality=1.) for i, (s, d) in enumerate(
                     [(1., .1), (.9, .1), (.85, .1), (.82, .1), (.3, .6)] + [(.99, .1)]*4)]
    cfgs = [dict(tau_hi=.95, tau_lo=.9, runner_up_margin=.1, memory_every=2),
            dict(tau_hi=.8, tau_lo=.5, runner_up_margin=.1, memory_every=1),
            dict(tau_hi=.5, tau_lo=.2, runner_up_margin=.1, memory_every=1)]
    r = e2.calibrate_scores(rows, cfgs, dev_scenes=['dev_a'], run_id='cal')
    assert r['false_acceptances'] == 0
    assert r['selected_config']['tau_hi'] == .8
    assert r['retained'] > .5
    with pytest.raises(ValueError, match='development'):
        e2.calibrate_scores(rows, cfgs, dev_scenes=['other'], run_id='bad')


def test_e3_recovers_bias_and_separates_manufacturing_error(tmp_path):
    _, _, _, e3, _ = experiments()
    z = np.linspace(.21, .49, 20)
    ref = dict(id='printed1', kind='printed', measurement_method='calipers',
               measured_dimensions_m={'width': .1002}, manufacturing_error_m={'width': .0002})
    entry = e3.calibrate_depth(z, .98*z+.002, device_model='test',
                              depth_format=dict(mode='lidar', width=64, height=48, filtered=False),
                              distance_band_m=[.2, .5], references=[ref],
                              table_path=tmp_path/'cal.json')
    assert entry['bias']['scale_factor'] == pytest.approx(.98)
    assert entry['bias']['offset_m'] == pytest.approx(.002)
    assert entry['references'][0]['manufacturing_error_m']['width'] == .0002
    assert entry['uncertainty_m'] < 1e-10


def test_e3_similarity_withheld_dimensions():
    _, _, _, e3, _ = experiments()
    r = e3.evaluate_similarity([1., 2., 3.], [.02, .04, .06], [0, 1, 2],
                               [0, 1], {'width': {'model': 10., 'measured_m': .2}})
    assert r['meters_per_unit'] == pytest.approx(.02)
    assert r['max_relative_error'] < 1e-10
    with pytest.raises(ValueError, match='withheld'):
        e3.evaluate_similarity([1., 2.], [.02, .04], [0, 1], [0, 1], {})


def test_aruco_pose_from_rendered_board_and_exclusion():
    _, _, _, _, aruco = experiments()
    board = aruco.make_board(columns=3, rows=2, marker_length_m=.02, separation_m=.005)
    K = np.array([[900., 0, 480], [0, 900., 360], [0, 0, 1]])
    rv, tv = np.array([.08, -.12, .02]), np.array([-.035, -.025, .3])
    image = np.full((720, 960), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for points, marker_id in zip(board.getObjPoints(), board.getIds()):
        pixels = cv2.projectPoints(points, rv, tv, K, None)[0].reshape(4, 2)
        marker = cv2.aruco.generateImageMarker(dictionary, int(marker_id), 160)
        M = cv2.getPerspectiveTransform(np.float32([[0,0], [159,0], [159,159], [0,159]]), pixels.astype(np.float32))
        warped = cv2.warpPerspective(marker, M, (960, 720), borderValue=255)
        image = np.minimum(image, warped)
    ref = aruco.reference_pose(image, K, board, min_markers=3)
    assert ref['valid'], ref
    T = np.array(ref['T_CO']).reshape(4, 4)
    assert np.linalg.norm(T[:3, 3] - tv) < .001
    assert np.linalg.norm(cv2.Rodrigues(T[:3,:3])[0].ravel() - rv) < .02
    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    clean, labs, depth = aruco.exclude_board(rgb, np.ones(image.shape, np.uint8),
                                            np.ones(image.shape), ref['region'])
    region = ref['region']
    assert np.all(clean[region] == 0)
    assert np.all(labs[region] == 3)
    assert np.all(depth[region] == 0)


def test_reject_everything_fails_gates():
    gates, _, _, _, _ = experiments()
    cfg = gates.load()
    cfg['thresholds']['clutter']['retained_target_area_floor'] = .8
    cfg['thresholds']['clutter']['transition_registration_floor'] = .8
    report = gates.evaluate({'retained_target_area': 0., 'identity_switches': 0,
                             'wrong_joins': 0, 'transition_registration': 0.}, cfg)
    assert report['clutter_retention']['status'] == 'failed'
    assert report['clutter_transitions']['status'] == 'failed'


def test_score_probe_cannot_freeze_identity(tmp_path):
    gates, _, _, _, _ = experiments()
    path = tmp_path/'gates.json'
    cfg = gates.load()
    gates.save(cfg, path)
    gates.freeze_gates(dev_report(cfg), path)
    report = dict(run_id='score-only', split='dev', kind='synthetic', scenes=cfg['dev'],
                  selected_config=cfg['identity']['config'], false_acceptances=0,
                  retained=.9, reacquired_share=1., candidates=[{}], calibration_method='scalar_score_probe_only')
    with pytest.raises(ValueError, match='full.route'):
        gates.freeze_identity(report, path)


def test_benchmark_declares_all_three_configurations_and_evaluation_guard(tmp_path):
    from benchmarks import run_handheld_bench as bench
    assert bench.CONFIGURATIONS == ('oracle', 'pass1', 'pass2')
    with pytest.raises(ValueError, match='frozen'):
        bench.run_benchmark(tmp_path, split='eval', quick=False)
    assert not list(tmp_path.iterdir())


def test_no_evaluation_subset_or_quick_mode(tmp_path):
    from benchmarks import run_handheld_bench as bench
    with pytest.raises(ValueError, match='quick|subset'):
        bench.run_benchmark(tmp_path, split='eval', quick=True)


def freeze_fixture(tmp_path):
    gates, _, _, _, _ = experiments()
    path = tmp_path/'gates.json'
    cfg = gates.load()
    gates.save(cfg, path)
    gates.freeze_gates(dev_report(cfg), path)
    gates.freeze_identity(calibration(gates.load(path)), path)
    return gates, path


def test_eval_claim_is_once_per_heldout_scene_set_across_versions(tmp_path):
    gates, path = freeze_fixture(tmp_path)
    claim(path, tmp_path/'eval1')
    # An identity-only bump re-frozen from the SAME calibration must not re-key the ledger.
    gates.revise(path, identity_version=2)
    gates.freeze_identity(calibration(gates.load(path)), path)
    with pytest.raises(ValueError, match='one evaluation'):
        claim(path, tmp_path/'eval2')
    # Nor does a full gates + identity revision over the same held-out scenes.
    gates.revise(path, version=2, identity_version=3)
    gates.freeze_gates(dev_report(gates.load(path)), path)
    gates.freeze_identity(calibration(gates.load(path)), path)
    with pytest.raises(ValueError, match='one evaluation'):
        claim(path, tmp_path/'eval3')
    # A list that still contains a looked-at scene is not untouched either.
    cfg = gates.revise(path, version=3, identity_version=4)
    cfg['eval'] = [cfg['eval'][0], 'eval_fresh_a']
    gates.save(cfg, path)
    gates.freeze_gates(dev_report(cfg), path)
    gates.freeze_identity(calibration(gates.load(path)), path)
    with pytest.raises(ValueError, match='one evaluation'):
        claim(path, tmp_path/'eval4')
    # Only new, untouched held-out scenes give another evaluation.
    cfg = gates.revise(path, version=4, identity_version=5)
    cfg['eval'] = ['eval_fresh_a', 'eval_fresh_b']
    gates.save(cfg, path)
    gates.freeze_gates(dev_report(cfg), path)
    gates.freeze_identity(calibration(gates.load(path)), path)
    claim(path, tmp_path/'eval5')
    assert len(ledger_claims()) == 2


@pytest.mark.parametrize('field,value', [('split', 'eval'), ('kind', 'real'), ('quick', True), ('complete', False)])
def test_invalid_freeze_source(tmp_path, field, value):
    gates, _, _, _, _ = experiments()
    cfg = gates.load()
    path = tmp_path/'gates.json'
    gates.save(cfg, path)
    with pytest.raises(ValueError):
        gates.freeze_gates({**dev_report(cfg), field: value}, path)


def test_identity_version_bump_does_not_unfreeze_gates(tmp_path):
    gates, path = freeze_fixture(tmp_path)
    cfg = gates.revise(path, identity_version=2, real_test_set='untouched-real-b')
    assert cfg['freeze']
    assert cfg['identity']['freeze'] is None
    assert cfg['identity']['version'] == 2
    with pytest.raises(ValueError, match='identity'):
        gates.require_evaluation(path)


def test_identity_reject_all_not_freezable(tmp_path):
    gates, _, _, _, _ = experiments()
    path = tmp_path/'gates.json'
    cfg = gates.load()
    gates.save(cfg, path)
    gates.freeze_gates(dev_report(cfg), path)
    with pytest.raises(ValueError, match='retention'):
        gates.freeze_identity(calibration(gates.load(path), run_id='reject', retained=0, reacquired_share=0), path)


@pytest.mark.parametrize('limits', [None, {'distractor_leakage': 1., 'occluder_leakage': .005},
                                    {'distractor_leakage': .005}])
def test_identity_freeze_requires_leakage_limits_from_frozen_gates(tmp_path, limits):
    gates, _, _, _, _ = experiments()
    path = tmp_path/'gates.json'
    cfg = gates.load()
    gates.save(cfg, path)
    gates.freeze_gates(dev_report(cfg), path)
    frozen = gates.load(path)
    with pytest.raises(ValueError, match='leakage limits'):
        gates.freeze_identity(calibration(frozen, pixel_leakage_limits=limits), path)
    with pytest.raises(ValueError, match='source digest'):
        gates.freeze_identity(calibration(frozen, source_digest=None), path)
    assert gates.load(path)['identity']['freeze'] is None
    assert frozen['calibration'] == {'occluder_leakage': .005}  # Written explicitly at the gate freeze.


def test_older_gate_config_without_calibration_block_still_loads(tmp_path):
    gates, _, _, _, _ = experiments()
    cfg = gates.load()
    del cfg['calibration']
    path = tmp_path/'gates.json'
    path.write_text(json.dumps(cfg))
    loaded = gates.load(path)
    assert gates.calibration_limits(loaded) == {'distractor_leakage': .005, 'occluder_leakage': .005}
    gates.freeze_gates(dev_report(loaded), path)
    assert gates.load(path)['calibration'] == gates.CALIBRATION_DEFAULTS


def test_e2_reacquisition_has_explicit_unrecovered_case():
    _, _, e2, _, _ = experiments()
    truth = {i: np.ones((2, 2), np.uint8) for i in range(6)}
    pred = {0: truth[0], 4: truth[4], 5: truth[5]}
    events = [{'type': 'occlusion', 'frame_range': [1, 2]}]
    r = e2.evaluate(pred, truth, events=events, times={i:i*.1 for i in truth}, retained_floor=.8)
    assert r['transitions'][0]['reacquisition_delay_frames'] == 1
    assert r['transitions'][0]['reacquisition_delay_s'] == pytest.approx(.1)
    r = e2.evaluate({}, truth, events=events)
    assert r['transitions'][0]['reacquired'] is False
    assert r['transitions'][0]['reacquisition_delay_frames'] is None


def test_aruco_invisible_reference_fails_closed():
    _, _, _, _, aruco = experiments()
    r = aruco.reference_pose(np.full((200,200),255,np.uint8), np.eye(3), aruco.make_board())
    assert not r['valid'] and r['region'] is None
    with pytest.raises(ValueError, match='region required'):
        aruco.exclude_board(np.zeros((2,2,3)), np.ones((2,2)), np.ones((2,2)), None)


def test_real_reference_visibility_uses_all_eval_frames():
    _, e1, _, _, _ = experiments()
    result, gt = pose_fixture()
    refs = {'frames': [{'id': i, 'valid': i < 4, 'T_CO': T.ravel().tolist()} for i,T in gt.items()]}
    r = e1.evaluate_real(result, refs, {'calibration_frames':[0,1,2], 'eval_frames':[3,4,5,6,7]},
                          minimum_reference_share=.5)
    assert r['status'] == 'failed'
    assert r['reference_share'] == .2
    assert r['registration_share'] == 1.


def test_read_track_masks_as_well_as_pose_masks(tmp_path):
    from benchmarks import run_handheld_bench as bench
    from scanforge_server.handheld import labels
    (tmp_path/'labels').mkdir()
    (tmp_path/'labels_track').mkdir()
    labels.save(tmp_path/'labels/f_000000.png', np.ones((4,4),np.uint8))
    labels.save(tmp_path/'labels_track/f_000001.png', np.ones((2,2),np.uint8))
    result = bench.read_predictions(tmp_path, {'width':4,'height':4})
    assert set(result) == {0,1}
    assert np.array_equal(result[1], np.ones((4,4),np.uint8))


def test_surface_measurement_uses_fixed_pose_alignment(tmp_path):
    _, e1, _, _, _ = experiments()
    import trimesh
    # A metre-space cube and an identical model-gauge cube; the hand touches its face.
    obj = trimesh.creation.box(extents=[.02]*3)
    rec = obj.copy()
    rec.vertices = rec.vertices*2 + [.1,.2,.3]
    hand = trimesh.creation.box(extents=[.01]*3)
    hand.vertices += [.015,0,0]
    paths = [tmp_path/n for n in ('rec.ply','obj.ply','hand.ply')]
    for mesh,path in zip((rec,obj,hand),paths):
        mesh.export(path)
    r = e1.surface_metrics(*paths, {'scale':2., 'R':np.eye(3).tolist(), 't':[.1,.2,.3]}, samples=2000)
    assert r['fscore_1mm'] == 1.
    assert r['hand_proxy']['literal_area'] > 0
    assert r['hand_proxy']['off_surface_area'] == 0


def test_score_memory_rule_changes_retention():
    _, _, e2, _, _ = experiments()
    rows = [dict(scene='dev_a', id=0, target_present=True, target_score=1., distractor_score=0.),
            dict(scene='dev_a', id=1, target_present=True, target_score=.9, distractor_score=0., memory_quality=1.),
            dict(scene='dev_a', id=2, target_present=True, target_score=.6, distractor_score=0.,
                 memory_scores={'1': {'target': .9, 'distractor': .1}})]
    r = e2.calibrate_scores(rows, [{'memory_every':1}, {'memory_every':5}], dev_scenes=['dev_a'], run_id='mem')
    assert r['selected_config']['memory_every'] == 1
    assert r['retained'] == 1.


def frozen_gates(tmp_path, retained=.8, limits=None):
    """Gates over two development clips, frozen from the first development run."""
    gates = experiments()[0]
    cfg = gates.load()
    cfg['dev'], cfg['eval'] = ['dev_a', 'dev_b'], ['eval_a']
    if limits is not None:
        cfg['calibration'] = limits
    path = tmp_path/'gates.json'
    gates.save(cfg, path)
    gates.freeze_gates(dev_report(cfg, retained), path)
    return gates.load(path)


def clip(scene, configuration, backend, *, post=1., switch=False, distractor=0, occluder=0,
         occluder_frames=4, floor=None):
    """A benchmark pass row whose E2 block is real e2.evaluate output on a 4-frame clip.

    100 target, 100 distractor and 100 hand pixels. Frames 2-3 follow an occlusion at frame
    1 and retain `post`; `switch` puts the OBJECT label mostly on the distractor in frame 3.
    """
    _, _, e2, _, _ = experiments()
    truth = {i: np.array([[1]*100 + [3]*100 + [2]*100], np.uint8) for i in range(4)}
    pred = {}
    for i in range(4):
        p = np.zeros((1, 300), np.uint8)
        p[0, :100 if i < 2 else round(post*100)] = 1
        p[0, 100:100+distractor] = 1
        p[0, 200:200+(occluder if i < occluder_frames else 0)] = 1
        if switch and i == 3:
            p[0, :], p[0, :60], p[0, 100:200] = 0, 1, 1
        pred[i] = p
    e = e2.evaluate(pred, truth, events=[{'type': 'occlusion', 'frame_range': [1, 1]}], retained_floor=floor)
    return {'scene': scene, 'configuration': configuration, 'backend': backend, 'status': 'completed',
            'route_completed': True, 'e2': e, 'e1': {'status': 'evaluated', 'transitions': None},
            'metrics': {'wrong_joins': 0, 'retained_target_area': e['summary']['retained'],
                        'transition_registration': 1., 'has_transitions': True, 'connectable': True}}


def route_report(gates_cfg, overrides, *, run_id='rerun', snapshot=None, source='source-a', rows=None, **options):
    """A complete development benchmark report for one identity candidate."""
    from scanforge_server.handheld.identity import config_with
    gates = experiments()[0]
    identity = config_with(overrides)
    snapshot = copy.deepcopy(gates_cfg if snapshot is None else snapshot)
    snapshot['identity'] = {**snapshot['identity'], 'config': identity, 'freeze': None}
    if rows is None:
        rows = [clip(s, c, b, **options) for s in gates_cfg['dev'] for c in ('pass1', 'pass2') for b in BACKENDS]
    return {'run_id': run_id, 'split': 'dev', 'kind': 'synthetic', 'quick': False, 'complete': True,
            'scenes': gates_cfg['dev'], 'identity_config_sha256': gates.digest(identity),
            'source_digest': source, 'config_snapshot': snapshot, 'results': rows}


def calibrate(gates_cfg, *runs):
    e2 = experiments()[2]
    return e2.calibrate_reports([{'config': c, 'report': r} for c, r in runs], gates_cfg=gates_cfg,
                                run_id='sweep', backends=BACKENDS)


def test_full_route_calibration_requires_config_provenance(tmp_path):
    gates_cfg = frozen_gates(tmp_path)
    report = route_report(gates_cfg, {})
    report['identity_config_sha256'] = 'wrong'
    with pytest.raises(ValueError, match='provenance'):
        calibrate(gates_cfg, ({}, report))


def test_failed_measurement_still_reports_zero_registration(tmp_path):
    from benchmarks import run_handheld_bench as bench
    from scanforge_server.handheld.poses.contract import PoseResult, backend_block
    gates, _, _, _, _ = experiments()
    scene = tmp_path/'scene'
    (scene/'gt').mkdir(parents=True)
    (scene/'gt/meta.json').write_text(json.dumps({'connectable':True,'events':[{'name':'regrip','frames':[1,2]}],
                                                'calibration_frames':[0], 'eval_frames':[1,2]}))
    job = tmp_path/'job'
    from scanforge_server.handheld.poses.contract import write_revision
    result = PoseResult(backend_block('colmap_masked','1',{}), 'model','similarity',
                        {'width':10,'height':10,'K':[10,0,5,0,10,5,0,0,1],'model':'PINHOLE'})
    write_revision(result, job/'poses', input_fingerprint={}, model_revisions={}, code_version='test')
    row = {'backend':'colmap_masked'}
    bench._measure(job, scene, gates.load(), {'pose_eval_ids':[1,2],'mask_eval_ids':[1,2]}, row)
    assert row['metrics']['registration_share'] == 0
    assert row['metrics']['wrong_joins'] == 0
    assert row['metrics']['transition_registration'] == 0


def test_real_scale_unscaled_is_explicit_alternative():
    gates, _, _, _, _ = experiments()
    r = gates.evaluate({'scale_status':'unscaled'}, real=True)
    assert r['real_scale']['status'] == 'passed'
    assert 'unscaled' in r['real_scale']['reason']
    assert r['real_registration']['status'] == 'failed'


def test_prepare_real_inputs_masks_board_even_without_reference(tmp_path):
    _, _, _, _, aruco = experiments()
    rgb = np.full((80,100,3), 200, np.uint8)
    region = np.zeros((80,100), np.uint8)
    region[20:60,20:60] = 255
    cv2.imwrite(str(tmp_path/'rgb.png'), rgb)
    cv2.imwrite(str(tmp_path/'labels.png'), np.ones((80,100),np.uint8))
    cv2.imwrite(str(tmp_path/'region.png'), region)
    np.save(tmp_path/'depth.npy', np.ones((80,100)))
    spec = {'camera': {'width':100,'height':80,'K':[100,0,50,0,100,40,0,0,1]},
            'board': {}, 'frames':[{'id':0,'rgb':'rgb.png','labels':'labels.png',
                                     'depth':'depth.npy','exclusion_region':'region.png'}]}
    manifest = tmp_path/'input.json'
    manifest.write_text(json.dumps(spec))
    report = aruco.prepare_frames(manifest, tmp_path/'prepared')
    assert report['frames'][0]['valid'] is False
    assert report['frames'][0]['exclusion_source'] == 'annotation'
    clean = cv2.imread(str(tmp_path/'prepared/rgb/f_000000.png'))
    assert not clean[region > 0].any()
    assert np.all(clean[region == 0] == 200)
    assert np.all(np.load(tmp_path/'prepared/depth/f_000000.npy')[region > 0] == 0)


def test_full_route_sweep_chooses_retention_subject_to_zero_errors(tmp_path):
    gates_cfg = frozen_gates(tmp_path, retained=.3)
    r = calibrate(gates_cfg, *[({'tau_hi': tau}, route_report(gates_cfg, {'tau_hi': tau}, run_id=str(tau), **o))
                               for tau, o in [(.9, {'post': .4}), (.8, {'post': .5}),
                                              (.7, {'post': 1., 'switch': True})]])
    assert r['selected_config']['tau_hi'] == .8
    assert r['retained'] == .75
    assert r['calibration_method'] == 'full_route_reruns'
    assert r['gates_sha256'] == gates_cfg['freeze']['config_sha256'] and r['backends'] == BACKENDS
    assert r['source_digest'] == 'source-a' and r['selection_policy'] == experiments()[0].SELECTION_POLICY


@pytest.mark.parametrize('failure,reason', [
    ('unfinished_report', 'report incomplete'), ('failed_route', 'route incomplete'),
    ('distractor_leak', 'distractor_leakage over limit'), ('occluder_leak', 'occluder_leakage over limit'),
    ('missing_leakage', 'occluder_leakage unmeasured'), ('blocked_backend', 'backend environment blocked'),
    ('missing_clip', 'missing or duplicated clip evidence'), ('failed_e1', 'E1 not evaluated'),
    ('wrong_join', 'false acceptance'), ('absent_false_positive', 'false acceptance'),
    ('switch', 'false acceptance')])
def test_full_route_calibration_cannot_freeze_incomplete_or_leaking_candidate(tmp_path, failure, reason):
    _, _, e2, _, _ = experiments()
    gates_cfg = frozen_gates(tmp_path)
    report = route_report(gates_cfg, {})
    rows = report['results']
    if failure == 'unfinished_report': report['complete'] = False
    elif failure == 'failed_route': rows[1]['route_completed'] = False
    elif failure == 'missing_leakage': del rows[1]['e2']['summary']['occluder_leakage']
    elif failure == 'distractor_leak': rows[1] = clip('dev_a', 'pass1', 'colmap_masked', distractor=3)
    elif failure == 'occluder_leak': rows[1] = clip('dev_a', 'pass1', 'colmap_masked', occluder=3)
    elif failure == 'blocked_backend': rows[1] = {**rows[1], 'status': 'not evaluated', 'e2': None,
                                                  'backend_status': 'environment blocked', 'metrics': {}}
    elif failure == 'missing_clip': del rows[1]
    elif failure == 'failed_e1':  # no verdict at all (an unknown verdict is reported, not blocking)
        rows[1]['e1'] = {'status': 'failed', 'error': 'ValueError: no calibration frame is registered in the component'}
    elif failure == 'wrong_join': rows[1]['metrics']['wrong_joins'] = 1  # no oracle control explains it
    elif failure == 'absent_false_positive': rows[1]['e2']['summary']['false_positive_frames'] = 1
    else: rows[1]['e2']['summary']['identity_switches'] = 1
    with pytest.raises(e2.NoEligibleConfiguration, match='No configuration') as error:
        calibrate(gates_cfg, ({}, report))
    assert reason in str(error.value)
    candidate = error.value.candidates[0]
    assert candidate['rejection_reasons'] == [reason]
    # The per-clip report names the clip; the other clip stays clean.
    clips = {c['scene']: c for c in candidate['reruns'][0]['clips']}
    if failure != 'unfinished_report':
        assert not clips['dev_a']['eligible'] and clips['dev_b']['eligible']
    if failure in ('wrong_join', 'absent_false_positive', 'switch'):
        named = {'wrong_join': 'wrong join', 'absent_false_positive': 'absent-target false positive',
                 'switch': 'identity switch'}[failure]
        assert clips['dev_a']['false_acceptance'] == [named]


@pytest.mark.parametrize('failure', ['retention_floor', 'transition_floor'])
def test_frozen_floors_rank_but_never_block_the_identity_freeze(tmp_path, failure):
    # Plan §6: the floors are evaluation gates. One hard development clip below a floor must
    # not make every candidate ineligible (the held-out set could then never be evaluated).
    gates, _, _, _, _ = experiments()
    gates_cfg = frozen_gates(tmp_path)
    report = route_report(gates_cfg, {'tau_hi': .7})
    rows = report['results']
    if failure == 'retention_floor':
        rows[1] = clip('dev_a', 'pass1', 'colmap_masked', post=.55)
    else:
        rows[1]['metrics']['transition_registration'] = .1
    r = calibrate(gates_cfg, ({'tau_hi': .7}, report))
    assert r['selected_config']['tau_hi'] == .7 and r['selection_policy'] == 'e2-full-route-v4'
    assert r['clips_meeting_floors'] == 1 and r['clips_total'] == 2
    candidate = r['candidates'][0]
    assert candidate['eligible'] and candidate['rejection_reasons'] == []
    clips = {c['scene']: c for c in candidate['reruns'][0]['clips']}
    assert clips['dev_a']['floors_met'] is False and clips['dev_b']['floors_met'] is True
    gate = 'clutter_retention' if failure == 'retention_floor' else 'clutter_transitions'
    failed = [row for row in clips['dev_a']['rows'] if not row['floors_met']]
    assert [(row['configuration'], row['backend']) for row in failed] == [('pass1', 'colmap_masked')]
    assert failed[0]['floors'][gate]['status'] == 'failed'
    # The floors still decide the evaluation gates exactly as frozen, and the freeze goes through.
    assert gates.evaluate(rows[1]['metrics'], gates_cfg)[gate]['status'] == 'failed'
    frozen = gates.freeze_identity(r, tmp_path/'gates.json')
    assert frozen['identity']['config']['tau_hi'] == .7
    assert frozen['thresholds'] == gates_cfg['thresholds']


def test_ranking_counts_clips_meeting_floors_before_pooled_retention(tmp_path):
    gates_cfg = frozen_gates(tmp_path)
    # A: higher pooled retention, one clip below the transition floor.
    a = route_report(gates_cfg, {'tau_hi': .7}, run_id='a', post=1.)
    for row in a['results']:
        if row['scene'] == 'dev_b':
            row['metrics']['transition_registration'] = .5
    # B: lower pooled retention, both clips meet both floors.
    b = route_report(gates_cfg, {'tau_hi': .8}, run_id='b', post=.85)
    # C: meets the floors in both clips too, with lower retention than B: B outranks it.
    c = route_report(gates_cfg, {'tau_hi': .75}, run_id='c', post=.8)
    r = calibrate(gates_cfg, ({'tau_hi': .7}, a), ({'tau_hi': .8}, b), ({'tau_hi': .75}, c))
    by = {x['config']['tau_hi']: x for x in r['candidates']}
    assert all(x['eligible'] for x in by.values())
    assert by[.7]['clips_meeting_floors'] == 1 and by[.7]['retained'] == 1.
    assert by[.8]['clips_meeting_floors'] == 2 and by[.75]['clips_meeting_floors'] == 2
    assert by[.8]['retained'] > by[.75]['retained']
    assert r['selected_config']['tau_hi'] == .8 and r['clips_meeting_floors'] == 2
    # No candidate meets the floors in any clip: retention decides among the eligible ones.
    low = route_report(gates_cfg, {'tau_hi': .7}, run_id='x', post=.85)
    high = route_report(gates_cfg, {'tau_hi': .8}, run_id='y', post=.9)
    for report in (low, high):
        for row in report['results']:
            row['metrics']['transition_registration'] = .5
    r2 = calibrate(gates_cfg, ({'tau_hi': .7}, low), ({'tau_hi': .8}, high))
    assert r2['clips_meeting_floors'] == 0 and r2['candidates_eligible'] == 2
    assert r2['selected_config']['tau_hi'] == .8


def test_environment_blocked_backend_is_missing_evidence_not_a_smaller_test(tmp_path):
    gates_cfg = frozen_gates(tmp_path, retained=.3)
    blocked = route_report(gates_cfg, {'tau_hi': .7}, run_id='a', post=1.)
    for row in blocked['results']:
        if row['backend'] == 'bundlesdf':
            row.update(status='not evaluated', backend_status='environment blocked', e2=None, metrics={})
    measured = route_report(gates_cfg, {'tau_hi': .8}, run_id='b', post=.5)
    r = calibrate(gates_cfg, ({'tau_hi': .7}, blocked), ({'tau_hi': .8}, measured))
    assert r['selected_config']['tau_hi'] == .8
    rejected = next(c for c in r['candidates'] if c['config']['tau_hi'] == .7)
    assert rejected['eligible'] is False and rejected['rejection_reasons'] == ['backend environment blocked']


def test_selection_applies_the_frozen_floors_in_every_clip(tmp_path):
    # The original review case: pooled retention must not hide one collapsed clip that
    # already fails its frozen gate. Since protocol v3 the collapsed candidate stays
    # eligible (identity-safe) but ranks below one meeting the floors in more clips.
    gates_cfg = frozen_gates(tmp_path)
    collapsed = route_report(gates_cfg, {'tau_hi': .7}, run_id='a', post=1.)
    collapsed['results'][0] = clip('dev_a', 'pass1', 'bundlesdf', post=0.)
    steady = route_report(gates_cfg, {'tau_hi': .8}, run_id='b', post=.8)
    r = calibrate(gates_cfg, ({'tau_hi': .7}, collapsed), ({'tau_hi': .8}, steady))
    a = next(c for c in r['candidates'] if c['config']['tau_hi'] == .7)
    assert a['retained'] > r['retained'] == .9  # A pools higher but fails a clip.
    assert r['selected_config']['tau_hi'] == .8
    assert a['eligible'] and a['clips_meeting_floors'] == 1 and r['clips_meeting_floors'] == 2
    dev_a = next(c for c in a['reruns'][0]['clips'] if c['scene'] == 'dev_a')
    assert dev_a['floors_met'] is False and dev_a['eligible'] is True


def test_every_rerun_of_a_config_counts_so_a_clean_one_cannot_be_cherry_picked(tmp_path):
    gates_cfg = frozen_gates(tmp_path, retained=.3)
    dirty = route_report(gates_cfg, {'tau_hi': .7}, run_id='a1', post=1.)
    dirty['results'][-1] = clip('dev_b', 'pass2', 'colmap_masked', post=1., switch=True)
    clean = route_report(gates_cfg, {'tau_hi': .7}, run_id='a2', post=1.)
    other = route_report(gates_cfg, {'tau_hi': .8}, run_id='b1', post=.5)
    same = route_report(gates_cfg, {}, run_id='b2', post=.5)
    # {} and the explicit default are one effective config: both reruns rank by the worse.
    again = route_report(gates_cfg, {'tau_hi': .78}, run_id='b3', post=.4)
    r = calibrate(gates_cfg, ({'tau_hi': .7}, dirty), ({'tau_hi': .7}, clean), ({'tau_hi': .8}, other),
                  ({}, same), ({'tau_hi': .78}, again))
    assert r['selected_config']['tau_hi'] == .8 and r['candidates_tried'] == 3
    a = next(c for c in r['candidates'] if c['config']['tau_hi'] == .7)
    assert [x['run_id'] for x in a['reruns']] == ['a1', 'a2'] and a['eligible'] is False
    default = next(c for c in r['candidates'] if c['config']['tau_hi'] == .78)
    assert [x['run_id'] for x in default['reruns']] == ['b2', 'b3'] and default['retained'] == .7


def test_calibration_leakage_limits_come_from_the_frozen_gates(tmp_path):
    _, _, e2, _, _ = experiments()
    gates_cfg = frozen_gates(tmp_path, limits={'occluder_leakage': .001})
    with pytest.raises(TypeError):
        e2.calibrate_reports([], gates_cfg=gates_cfg, run_id='x', backends=BACKENDS,
                             leakage_limits={'distractor_leakage': 1., 'occluder_leakage': 1.})
    leaky = route_report(gates_cfg, {}, run_id='a')
    leaky['results'][0] = clip('dev_a', 'pass1', 'bundlesdf', occluder=1, occluder_frames=1)  # 1/400
    with pytest.raises(e2.NoEligibleConfiguration, match='occluder_leakage over limit'):
        calibrate(gates_cfg, ({}, leaky))
    r = calibrate(gates_cfg, ({}, route_report(gates_cfg, {}, run_id='b')))
    # The distractor limit is the frozen §6 clutter gate itself.
    assert r['pixel_leakage_limits'] == {'distractor_leakage': gates_cfg['thresholds']['clutter']['distractor_leakage'],
                                         'occluder_leakage': .001}


def test_calibration_candidates_must_be_measured_under_the_frozen_gates(tmp_path):
    gates, _, e2, _, _ = experiments()
    gates_cfg = frozen_gates(tmp_path, retained=.4)
    before = copy.deepcopy(gates_cfg)
    before['freeze'] = None
    before['thresholds']['clutter'].update(retained_target_area_floor=None, transition_registration_floor=None)
    other_version = copy.deepcopy(gates_cfg)
    other_version['version'] = 2
    other_geomcheck = copy.deepcopy(gates_cfg)
    other_geomcheck['geomcheck']['min_views'] += 1
    for snapshot in (before, other_version, other_geomcheck):
        with pytest.raises(ValueError, match='frozen gates'):
            calibrate(gates_cfg, ({}, route_report(gates_cfg, {}, run_id='later', snapshot=snapshot)))
    with pytest.raises(ValueError, match='source digest'):
        calibrate(gates_cfg, ({}, route_report(gates_cfg, {}, run_id='a')),
                  ({'tau_hi': .8}, route_report(gates_cfg, {'tau_hi': .8}, run_id='b', source='source-b')))
    # The run that froze the gates was measured before its floors existed; it is admitted,
    # but its 1-pixel "re-acquisitions" are recomputed under the frozen floor.
    first = route_report(gates_cfg, {}, run_id='first-dev', snapshot=before, post=.01)
    stored = first['results'][0]['e2']['transitions'][0]
    assert stored['reacquired'] and stored['reacquisition_retained_floor'] is None
    with pytest.raises(e2.NoEligibleConfiguration, match='no re-acquisition'):
        calibrate(gates_cfg, ({}, first))
    r = calibrate(gates_cfg, ({}, route_report(gates_cfg, {}, run_id='first-dev', snapshot=before, post=.5)))
    assert r['reacquired_share'] == 1. and r['retained_floor'] == .4
    with pytest.raises(ValueError, match='frozen'):
        e2.calibrate_reports([], gates_cfg=gates.load(), run_id='x', backends=BACKENDS)
    with pytest.raises(ValueError, match='backend set'):
        e2.calibrate_reports([], gates_cfg=gates_cfg, run_id='x', backends=[])


def test_rejected_candidates_stay_in_the_calibration_report(tmp_path):
    gates_cfg = frozen_gates(tmp_path, retained=.3)
    good = route_report(gates_cfg, {'tau_hi': .8}, run_id='good', post=.5)
    bad = route_report(gates_cfg, {'tau_hi': .7}, run_id='bad', post=1.)
    bad['results'][0]['route_completed'] = False
    r = calibrate(gates_cfg, ({'tau_hi': .8}, good), ({'tau_hi': .7}, bad))
    assert len(r['candidates']) == 2
    assert r['candidates_tried'] == 2 and r['candidates_eligible'] == 1
    rejected = next(c for c in r['candidates'] if not c['eligible'])
    assert rejected['rejection_reasons'] == ['route incomplete']
    assert rejected['reruns'][0]['run_id'] == 'bad'


def test_quick_limits_backend_runtime_and_records_options():
    from benchmarks import run_handheld_bench as bench
    cfg = bench.backend_options(quick=True)
    assert cfg['bundlesdf']['timeout_s'] <= 180
    assert cfg['colmap_masked']['timeout_s'] <= 180
    assert bench.backend_options(quick=False) == {}


def test_pending_real_gates_cannot_certify_backend_pass():
    from benchmarks import run_handheld_bench as bench
    rows = [{'backend':'test','configuration':config,'status':'completed',
             'gates':{'synthetic':{'status':'passed'}, 'real':{'status':'pending real data'}}}
            for config in ('pass1','pass2')]
    assert bench.backend_passes(rows, 'test') is False
    rows[0]['gates']['real']['status'] = 'passed'
    rows[1]['gates']['real']['status'] = 'passed'
    assert bench.backend_passes(rows, 'test') is True


def test_calibration_driver_releases_old_full_reports(tmp_path, monkeypatch):
    import weakref
    from benchmarks import run_handheld_bench as bench
    gates, _, _, _, _ = experiments()
    gates_cfg = frozen_gates(tmp_path)
    references = []
    class Report(dict):
        pass
    def run_route(out, *, identity_config, gates_path, backends, **kwargs):
        if len(references) >= 2:
            assert references[-2]() is None, 'Prior full reports must be released during the sweep'
        report = Report(route_report(gates.load(gates_path), identity_config, run_id=str(len(references))))
        assert sorted(backends) == BACKENDS
        references.append(weakref.ref(report))
        return report
    # Only the expensive route boundary is replaced; selection/hashing/output are real.
    monkeypatch.setattr(bench, 'run_benchmark', run_route)
    report = bench.calibrate_identity(tmp_path, gates_path=tmp_path/'gates.json',
                configurations=[{'tau_hi':hi} for hi in (.75,.8,.85)])
    assert len(report['candidates']) == 3
    assert report['gates_sha256'] == gates_cfg['freeze']['config_sha256']
    assert (tmp_path/'identity-calibration.json').exists()


def test_calibration_driver_records_every_rejection_when_nothing_is_eligible(tmp_path, monkeypatch):
    from benchmarks import run_handheld_bench as bench
    gates, _, e2, _, _ = experiments()
    frozen_gates(tmp_path)
    def run_route(out, *, identity_config, gates_path, **kwargs):
        report = route_report(gates.load(gates_path), identity_config, run_id=str(identity_config))
        report['results'][0]['route_completed'] = False
        return report
    monkeypatch.setattr(bench, 'run_benchmark', run_route)
    with pytest.raises(e2.NoEligibleConfiguration, match='route incomplete'):
        bench.calibrate_identity(tmp_path, gates_path=tmp_path/'gates.json',
                                 configurations=[{'tau_hi': hi} for hi in (.75, .8)])
    record = json.loads((tmp_path/'identity-calibration.json').read_text())
    assert record['status'] == 'failed' and len(record['candidates']) == 2
    assert all(c['rejection_reasons'] == ['route incomplete'] for c in record['candidates'])
    assert gates.load(tmp_path/'gates.json')['identity']['freeze'] is None


def test_one_correct_component_allows_unregistered_occlusion_frames():
    _, e1, _, _, _ = experiments()
    result, gt = pose_fixture()
    for f in result.frames:
        f.T_CO = gt[f.id].copy()
    result.frames[4].valid = False
    result.frames[4].component = None
    result.frames[4].T_CO = None
    result.recount()
    meta = {'calibration_frames':[0,1,2], 'eval_frames':[3,4,5,6,7],
            'events':[{'type':'occlusion','frame_range':[3,4]}], 'connectable':True}
    r = e1.evaluate(result, gt, meta)
    assert r['one_correct_component'] is True
    assert r['registration_share'] == .8
    assert r['transitions']['summary']['transition_window_registration_share'] == .5
    # Coverage is judged by its explicit frozen floor, not an implicit 100% component rule.


def test_connectable_component_requires_post_event_registration():
    _, e1, _, _, _ = experiments()
    result, gt = pose_fixture()
    for f in result.frames:
        f.T_CO = gt[f.id].copy()
        if f.id >= 5:
            f.valid, f.component, f.T_CO = False, None, None
    result.recount()
    r = e1.evaluate(result, gt, {'calibration_frames':[0,1,2], 'eval_frames':[3,4,5,6,7],
        'events':[{'type':'regrip','frame_range':[3,4]}], 'connectable':True})
    assert r['transitions']['summary']['transition_window_registration_share'] == 1.
    assert r['one_correct_component'] is False


# ----------------------------------------------------------------------------- protocol v4
# Identity calibration judges only what identity causes (plan §13, user's choice "Restart as
# v4"): wrong joins beyond the same scene's oracle-mask control, unknown E1 verdicts reported,
# a pose refusal on a declared ambiguous clip a correct abstention. Evaluation gates unchanged.

REFUSAL = ("ToolError: Couldn't place enough frames of the object. Keep textured parts visible across views and "
           "grip changes. Diagnostics: database_stats.json")


def with_joins(row, *events):
    """Attach E1 transition verdicts as e1.evaluate reports them: (frame_range, verdict, frames[, status])."""
    out = []
    for frame_range, verdict, frames, *status in events:
        out.append({'type': 'occlusion', 'frame_range': list(frame_range), 'wrong_join': verdict,
                    'wrong_join_frames': list(range(100, 100 + frames)) if verdict else [],
                    'status': status[0] if status else ('evaluated' if verdict is not None else
                                                        'inconsistent_calibration')})
    known = all(e['wrong_join'] is not None for e in out)
    row['e1'] = {'status': 'evaluated', 'transitions': {
        'events': out, 'summary': {'events': len(out), 'evaluable_events': sum(e['wrong_join'] is not None for e in out),
                                   'wrong_joins': sum(e['wrong_join'] is True for e in out),
                                   'wrong_join_frames': sum(len(e['wrong_join_frames']) for e in out)}}}
    row['metrics']['wrong_joins'] = sum(e['wrong_join'] is True for e in out) if known else None
    return row


def oracle_rows(gates_cfg, joins, *, skip=()):
    """The oracle-mask control rows of a run: one per development scene and backend."""
    return [with_joins(clip(s, 'oracle', b), *joins.get(s, ())) for s in gates_cfg['dev'] for b in BACKENDS
            if s not in skip]


def refused(scene, configuration, backend, *, connectable=False, **options):
    """A route the pose stage refused explicitly (no component); its masks were measured."""
    row = clip(scene, configuration, backend, **options)
    row.update(status='failed', route_completed=False, failed_stage='poses', error=REFUSAL,
               measured_pose_selection=None,
               e1={'status': 'failed', 'error': 'ValueError: no calibration frame is registered in the component'})
    row['metrics'].update(connectable=connectable, registration_share=0., transition_registration=0.,
                          one_correct_component=False, wrong_joins=0)
    return row


def calibrate_v4(gates_cfg, *runs, oracle_control=None, ambiguous=()):
    e2 = experiments()[2]
    return e2.calibrate_reports([{'config': c, 'report': r} for c, r in runs], gates_cfg=gates_cfg, run_id='sweep',
                                backends=BACKENDS, oracle_control=oracle_control, ambiguous_scenes=ambiguous)


@pytest.mark.parametrize('oracle,automatic,blocking', [
    ([((1, 1), True, 4)], [((1, 1), True, 4)], False),  # the regrip case: equal to the perfect-mask control
    ([((1, 1), True, 4)], [((1, 1), True, 3)], False),
    ([((1, 1), True, 4)], [((1, 1), True, 5)], True),   # one automatic wrong-join frame beyond the control
    ([((1, 1), False, 0)], [((1, 1), True, 1)], True),  # the oracle control has none
    ([((1, 1), None, 0)], [((1, 1), True, 1)], True),   # an unknown control explains nothing
    (None, [((1, 1), True, 4)], True),                  # no oracle control for the scene
    ([((1, 1), True, 4), ((2, 2), False, 0)], [((1, 1), True, 2), ((2, 2), True, 2)], True),  # unshared event
    ([((1, 1), True, 4), ((2, 2), True, 3)], [((1, 1), True, 6), ((2, 2), False, 0)], True),  # no offsetting
])
def test_wrong_joins_count_only_beyond_the_same_scenes_oracle_control(tmp_path, oracle, automatic, blocking):
    gates, _, e2, _, _ = experiments()
    gates_cfg = frozen_gates(tmp_path)
    report = route_report(gates_cfg, {})
    for row in report['results']:
        if row['scene'] == 'dev_a':
            with_joins(row, *automatic)
    report['results'] += oracle_rows(gates_cfg, {'dev_a': oracle or []}, skip=('dev_a',) if oracle is None else ())
    if blocking:
        with pytest.raises(e2.NoEligibleConfiguration, match='false acceptance') as error:
            calibrate_v4(gates_cfg, ({}, report))
        candidate = error.value.candidates[0]
        assert candidate['rejection_reasons'] == ['false acceptance'] and candidate['false_acceptances'] > 0
        clips = {c['scene']: c for c in candidate['reruns'][0]['clips']}
        assert clips['dev_a']['false_acceptance'] == ['wrong join'] and clips['dev_b']['eligible']
        assert all(r['wrong_join_verdict'] == 'beyond the oracle control' for r in clips['dev_a']['rows'])
        assert error.value.policy['selection_policy'] == 'e2-full-route-v4'
        return
    r = calibrate_v4(gates_cfg, ({}, report))
    candidate = r['candidates'][0]
    assert candidate['eligible'] and r['false_acceptances'] == 0
    assert candidate['wrong_joins_within_oracle_clips'] == ['dev_a']
    row = next(c for c in candidate['reruns'][0]['clips'] if c['scene'] == 'dev_a')['rows'][0]
    assert row['wrong_join_verdict'] == 'within the oracle control'
    detail = row['wrong_joins_detail']
    assert detail['automatic']['frames'] == automatic[0][2] and detail['oracle']['frames'] == oracle[0][2]
    assert detail['oracle_status'] == 'evaluated' and detail['beyond_oracle']['blocking'] is False
    assert r['wrong_join_rule'] == e2.WRONG_JOIN_RULE
    # The E1 wrong-join GATE of the evaluation is unchanged: the same row still fails it.
    assert gates.evaluate({'wrong_joins': 1}, gates_cfg)['clutter_wrong_joins']['status'] == 'failed'
    gates.freeze_identity(r, tmp_path/'gates.json')


def test_the_protocol_runs_oracle_control_serves_every_candidate(tmp_path):
    gates_cfg = frozen_gates(tmp_path)
    regrip = [((1, 1), True, 4)]
    first = route_report(gates_cfg, {'tau_hi': .7}, run_id='first', post=.9)  # the run with the oracle controls
    second = route_report(gates_cfg, {'tau_hi': .8}, run_id='second', post=1.)  # candidate routes only
    for report in (first, second):
        for row in report['results']:
            if row['scene'] == 'dev_a':
                with_joins(row, *regrip)
    first['results'] += oracle_rows(gates_cfg, {'dev_a': regrip})
    # Each report's own oracle rows by default: the second run has none, so its joins block.
    r = calibrate_v4(gates_cfg, ({'tau_hi': .7}, first), ({'tau_hi': .8}, second))
    by = {c['config']['tau_hi']: c for c in r['candidates']}
    assert by[.7]['eligible'] and not by[.8]['eligible'] and r['selected_config']['tau_hi'] == .7
    # The declared control of the protocol run explains the same joins for both candidates.
    r = calibrate_v4(gates_cfg, ({'tau_hi': .7}, first), ({'tau_hi': .8}, second), oracle_control=first)
    assert all(c['eligible'] for c in r['candidates']) and r['selected_config']['tau_hi'] == .8
    assert r['oracle_control']['run_id'] == 'first' and r['oracle_control']['report_sha256']
    other = copy.deepcopy(first)
    other['source_digest'] = 'source-b'
    with pytest.raises(ValueError, match='source digest'):
        calibrate_v4(gates_cfg, ({'tau_hi': .8}, second), oracle_control=other)
    unfinished = copy.deepcopy(first)
    unfinished['complete'] = False
    with pytest.raises(ValueError, match='oracle-mask control'):
        calibrate_v4(gates_cfg, ({'tau_hi': .8}, second), oracle_control=unfinished)
    with pytest.raises(ValueError, match='oracle-mask control'):
        calibrate_v4(gates_cfg, ({'tau_hi': .8}, second), oracle_control=second)  # no oracle rows


def test_unknown_wrong_join_verdict_is_reported_not_blocking(tmp_path):
    _, _, e2, _, _ = experiments()
    gates_cfg = frozen_gates(tmp_path)
    report = route_report(gates_cfg, {})
    for row in report['results']:
        if row['scene'] == 'dev_a':  # E1 inconclusive, like the v2 oracle controls on five scenes
            with_joins(row, ((1, 1), None, 0, 'inconsistent_calibration'))
        else:  # E1 evaluated the clip but without event detail and no wrong-join count: unknown too
            assert row['e1'] == {'status': 'evaluated', 'transitions': None}
            row['metrics']['wrong_joins'] = None
    report['results'] += oracle_rows(gates_cfg, {'dev_a': [((1, 1), None, 0)]})
    r = calibrate_v4(gates_cfg, ({}, report))
    candidate = r['candidates'][0]
    assert candidate['eligible'] and candidate['rejection_reasons'] == [] and r['false_acceptances'] == 0
    assert candidate['unknown_wrong_join_clips'] == ['dev_a', 'dev_b']
    clips = {c['scene']: c for c in candidate['reruns'][0]['clips']}
    assert len(clips['dev_a']['unknown_wrong_joins']) == 4  # every pass/backend is reported
    row = clips['dev_a']['rows'][0]
    assert row['wrong_join_verdict'] == 'unknown (E1 inconclusive)'
    assert row['unknown_wrong_join_events'][0]['status'] == 'inconsistent_calibration'
    assert r['unknown_wrong_join_rule'] == e2.UNKNOWN_RULE
    # Missing E1 evidence is not an inconclusive verdict: a row without an E1 block blocks.
    missing = copy.deepcopy(report)
    for row in missing['results']:
        if row['scene'] == 'dev_b' and row['configuration'] == 'pass1':
            del row['e1']
    with pytest.raises(e2.NoEligibleConfiguration, match='E1 not evaluated') as error:
        calibrate_v4(gates_cfg, ({}, missing))
    clips = {c['scene']: c for c in error.value.candidates[0]['reruns'][0]['clips']}
    assert not clips['dev_b']['eligible'] and clips['dev_a']['eligible']
    assert {r['wrong_join_verdict'] for r in clips['dev_b']['rows'] if r.get('configuration') == 'pass1'} == {
        'not evaluated (no E1 evidence)'}
    # A measured wrong join beside an unknown event is still judged against the control.
    for row in report['results']:
        if row['scene'] == 'dev_a' and row['configuration'] != 'oracle':
            with_joins(row, ((1, 1), None, 0), ((2, 2), True, 1))
    with pytest.raises(e2.NoEligibleConfiguration, match='false acceptance'):
        calibrate_v4(gates_cfg, ({}, report))


def test_pose_refusal_on_a_declared_ambiguous_clip_is_correct_abstention(tmp_path):
    gates, _, e2, _, _ = experiments()
    gates_cfg = frozen_gates(tmp_path)

    def report_with(make):
        report = route_report(gates_cfg, {})
        report['results'] = [make(r) if r['scene'] == 'dev_b' else r for r in report['results']]
        report['results'] += [refused('dev_b', 'oracle', b) if s == 'dev_b' else clip(s, 'oracle', b)
                              for s in gates_cfg['dev'] for b in BACKENDS]
        return report
    co_motion = report_with(lambda r: refused(r['scene'], r['configuration'], r['backend']))
    r = calibrate_v4(gates_cfg, ({}, co_motion), ambiguous=['dev_b'])
    candidate = r['candidates'][0]
    assert candidate['eligible'] and candidate['abstained_clips'] == ['dev_b'] and r['ambiguous_scenes'] == ['dev_b']
    clips = {c['scene']: c for c in candidate['reruns'][0]['clips']}
    assert clips['dev_b']['eligible'] and clips['dev_b']['declared_ambiguous'] and len(clips['dev_b']['abstained']) == 4
    row = clips['dev_b']['rows'][0]
    assert row['abstention']['failed_stage'] == 'poses' and row['wrong_join_verdict'].startswith('none: correct abstention')
    assert row['identity_switches'] == 0 and row['distractor_leakage'] == 0
    # Abstention is no success: the clip misses the frozen transition floor, which ranks (and gates) it.
    assert clips['dev_b']['floors_met'] is False and r['clips_meeting_floors'] == 1
    assert gates.evaluate(co_motion['results'][4]['metrics'], gates_cfg)['clutter_transitions']['status'] == 'failed'
    assert r['abstention_rule'] == e2.ABSTENTION_RULE
    gates.freeze_identity(r, tmp_path/'gates.json')

    # An identity switch or leakage on the ambiguous clip still blocks.
    def switched(row):
        row = refused(row['scene'], row['configuration'], row['backend'])
        row['e2']['summary']['identity_switches'] = 1
        return row
    for make, reason in ((switched, 'false acceptance'),
                         (lambda r: refused(r['scene'], r['configuration'], r['backend'], distractor=3),
                          'distractor_leakage over limit'),
                         (lambda r: refused(r['scene'], r['configuration'], r['backend'], occluder=3),
                          'occluder_leakage over limit')):
        with pytest.raises(e2.NoEligibleConfiguration, match=reason) as error:
            calibrate_v4(gates_cfg, ({}, report_with(make)), ambiguous=['dev_b'])
        clips = {c['scene']: c for c in error.value.candidates[0]['reruns'][0]['clips']}
        assert not clips['dev_b']['eligible'] and clips['dev_a']['eligible']


@pytest.mark.parametrize('case,reason', [
    ('connectable_clip', 'route incomplete'),         # the same refusal where the scene is connectable
    ('undeclared', 'route incomplete'),               # not declared ambiguous by the manifest
    ('metadata_connectable', 'ambiguity declaration differs from the scene metadata'),
    ('other_stage', 'route incomplete'),              # a failure after poses is no pose refusal
    ('other_error', 'route incomplete'),
    ('pose_component', 'route incomplete'),           # a component exists: not an abstention
    ('driver_failure', 'route incomplete'),
    ('masks_unmeasured', 'E2 not evaluated'),
])
def test_other_route_failures_still_block_calibration(tmp_path, case, reason):
    _, _, e2, _, _ = experiments()
    gates_cfg = frozen_gates(tmp_path)
    report = route_report(gates_cfg, {})
    scene = 'dev_a' if case == 'connectable_clip' else 'dev_b'
    rows = report['results']
    for index, row in enumerate(rows):
        if row['scene'] != scene:
            continue
        rows[index] = row = refused(row['scene'], row['configuration'], row['backend'],
                                    connectable=case in ('connectable_clip', 'metadata_connectable'))
        if case == 'other_stage': row['failed_stage'] = 'identity'
        elif case == 'other_error': row['error'] = 'RuntimeError: COLMAP crashed'
        elif case == 'pose_component': row['measured_pose_selection'] = {'backend': 'colmap_masked', 'component': 0}
        elif case == 'driver_failure': row['synthesized_by_driver'] = True
        elif case == 'masks_unmeasured': row['e2'] = {'status': 'failed', 'error': 'masks missing'}
    with pytest.raises(e2.NoEligibleConfiguration, match='No configuration') as error:
        calibrate_v4(gates_cfg, ({}, report), ambiguous=[] if case == 'undeclared' else ['dev_b'])
    assert error.value.candidates[0]['rejection_reasons'] == [reason]
    clips = {c['scene']: c for c in error.value.candidates[0]['reruns'][0]['clips']}
    assert not clips[scene]['eligible'] and not clips[scene]['abstained']
    with pytest.raises(ValueError, match='ambiguous scenes'):
        calibrate_v4(gates_cfg, ({}, report), ambiguous=['eval_a'])


def test_v4_ranking_still_counts_clips_meeting_floors_before_pooled_retention(tmp_path):
    # The earlier review case under v4: joins within the oracle control do not let pooled
    # retention beat a candidate that meets the frozen floors in more clips.
    gates_cfg = frozen_gates(tmp_path)
    collapsed = route_report(gates_cfg, {'tau_hi': .7}, run_id='a', post=1.)
    collapsed['results'][0] = clip('dev_a', 'pass1', 'bundlesdf', post=0.)
    steady = route_report(gates_cfg, {'tau_hi': .8}, run_id='b', post=.8)
    for report in (collapsed, steady):
        for row in report['results']:
            if row['scene'] == 'dev_b':
                with_joins(row, ((1, 1), True, 4))
    control = copy.deepcopy(steady)
    control['results'] = oracle_rows(gates_cfg, {'dev_b': [((1, 1), True, 4)]})
    r = calibrate_v4(gates_cfg, ({'tau_hi': .7}, collapsed), ({'tau_hi': .8}, steady), oracle_control=control)
    a = next(c for c in r['candidates'] if c['config']['tau_hi'] == .7)
    assert a['eligible'] and a['retained'] > r['retained'] and a['clips_meeting_floors'] == 1
    assert a['wrong_joins_within_oracle_clips'] == ['dev_b']
    assert r['selected_config']['tau_hi'] == .8 and r['clips_meeting_floors'] == 2
    assert r['selection_policy'] == experiments()[0].SELECTION_POLICY == 'e2-full-route-v4'

