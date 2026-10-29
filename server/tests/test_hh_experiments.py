"""Phase-0 experiments: no held-out leakage and no success through abstention."""
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest


def experiments():
    from scanforge_server.handheld.experiments import gates, e1, e2, e3, aruco
    return gates, e1, e2, e3, aruco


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


def test_e1_claims_persistent_evaluation_ledger_even_if_pose_read_fails(tmp_path):
    gates, e1, _, _, _ = experiments()
    path = tmp_path/'gates.json'; cfg=gates.load(); gates.save(cfg,path)
    gates.freeze_gates(dev_report(cfg),path)
    gates.freeze_identity(dict(run_id='cal',split='dev',kind='synthetic',scenes=cfg['dev'],
        selected_config=cfg['identity']['config'],false_acceptances=0,retained=.8,reacquired_share=1.,
        candidates=[{}],calibration_method='full_route_reruns'),path)
    gt=tmp_path/'truth';gt.mkdir()
    (gt/'meta.json').write_text(json.dumps({'split':'eval','scene_id':cfg['eval'][0]}))
    args=[str(tmp_path/'missing.json'),str(gt),'--gates',str(path),'--out',str(tmp_path/'report.json')]
    from scanforge_server.handheld.poses.contract import PoseContractError
    with pytest.raises(PoseContractError): e1.main(args)
    assert len(list((tmp_path/'evaluation-ledger').glob('*.json'))) == 1
    with pytest.raises(ValueError,match='already claimed'): e1.main(args)
    assert not (tmp_path/'report.json').exists()


@pytest.mark.parametrize('split', ['dev', 'eval'])
def test_e1_cli_writes_report_and_eval_cannot_repeat_with_another_output(tmp_path, split):
    gates, e1, _, _, _ = experiments()
    path = tmp_path/'gates.json'; cfg = gates.load(); gates.save(cfg, path)
    if split == 'eval':
        gates.freeze_gates(dev_report(cfg), path)
        gates.freeze_identity(dict(run_id='cal', split='dev', kind='synthetic', scenes=cfg['dev'],
            selected_config=cfg['identity']['config'], false_acceptances=0, retained=.8,
            reacquired_share=1., candidates=[{}], calibration_method='full_route_reruns'), path)
    result, poses = pose_fixture()
    result.write(tmp_path/'poses.json')
    gt = tmp_path/'truth'; gt.mkdir()
    (gt/'meta.json').write_text(json.dumps(dict(split=split, scene_id=cfg[split][0],
        calibration_frames=[0, 1, 2], eval_frames=[3, 4, 5, 6, 7])))
    (gt/'poses.json').write_text(json.dumps({'frames':[
        {'id':fid, 'T_CO':T.ravel().tolist()} for fid, T in poses.items()]}))
    args = [str(tmp_path/'poses.json'), str(gt), '--gates', str(path), '--out']
    e1.main([*args, str(tmp_path/'report.json')])
    assert json.loads((tmp_path/'report.json').read_text())['status'] == 'evaluated'
    if split == 'eval':
        with pytest.raises(ValueError, match='already claimed'):
            e1.main([*args, str(tmp_path/'fresh-output.json')])
        assert not (tmp_path/'fresh-output.json').exists()
    else:
        assert not (tmp_path/'evaluation-ledger').exists()


def dev_report(cfg):
    return dict(run_id='first-dev', split='dev', kind='synthetic', quick=False,
                complete=True, scenes=cfg['dev'],
                floor_proposals={'retained_target_area': .8, 'transition_registration': .75})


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
    cal = dict(run_id='cal-dev', split='dev', kind='synthetic', scenes=cfg['dev'],
               selected_config=cfg['identity']['config'], false_acceptances=0,
               retained=.8, reacquired_share=1., candidates=[{'retained': .8}],
               calibration_method='full_route_reruns')
    gates.freeze_identity(cal, path)
    assert gates.require_evaluation(path)['identity']['freeze']['run_id'] == 'cal-dev'
    changed = gates.load(path)
    changed['thresholds']['synthetic']['translation_mm'] = 2
    with pytest.raises(ValueError, match='version'):
        gates.save(changed, path)
    revised = gates.revise(path, version=2)
    assert revised['freeze'] is None
    with pytest.raises(ValueError, match='frozen'):
        gates.require_evaluation(path)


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
    gates.freeze_identity(dict(run_id='cal', split='dev', kind='synthetic', scenes=cfg['dev'],
        selected_config=cfg['identity']['config'], false_acceptances=0, retained=.9,
        reacquired_share=1., candidates=[{}], calibration_method='full_route_reruns'), path)
    return gates, path


def test_eval_claim_is_once_per_identity_even_after_gate_revision(tmp_path):
    gates, path = freeze_fixture(tmp_path)
    gates.claim_evaluation(path, 'eval1', tmp_path/'ledger')
    gates.revise(path, version=2)
    gates.freeze_gates(dev_report(gates.load(path)), path)
    with pytest.raises(ValueError, match='one evaluation'):
        gates.claim_evaluation(path, 'eval2', tmp_path/'ledger')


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
        gates.freeze_identity(dict(run_id='reject', split='dev', kind='synthetic', scenes=cfg['dev'],
            selected_config=cfg['identity']['config'], false_acceptances=0, retained=0,
            reacquired_share=0, candidates=[{}], calibration_method='full_route_reruns'), path)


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


def test_full_route_calibration_requires_config_provenance():
    _, _, e2, _, _ = experiments()
    report = dict(split='dev', kind='synthetic', quick=False, scenes=['dev_a'],
                  identity_config_sha256='wrong', results=[])
    with pytest.raises(ValueError, match='provenance'):
        e2.calibrate_reports([{'config':{}, 'report':report}], dev_scenes=['dev_a'], run_id='cal')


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


def test_full_route_sweep_chooses_retention_subject_to_zero_errors():
    gates, _, e2, _, _ = experiments()
    from scanforge_server.handheld.identity import config_with
    candidates = []
    for tau, retention, switches in [(.9, .5, 0), (.8, .8, 0), (.7, .9, 1)]:
        cfg = config_with({'tau_hi':tau})
        rows = []
        for configuration in ('pass1','pass2'):
            rows.append({'scene':'dev_a','configuration':configuration,
                         'route_completed':True,
                         'metrics':{'wrong_joins':0},
                         'e2':{'status':'evaluated', 'summary':{'identity_switches':switches,
                          'distractor_leakage':0., 'occluder_leakage':0.,
                          'false_positive_frames':0, 'totals':{'target_px':100,'retained_px':retention*100}},
                          'transitions':[{'status':'evaluated','reacquired':True,'reacquisition_delay_frames':2}]}})
        report = {'run_id':str(tau),'kind':'synthetic','split':'dev','scenes':['dev_a'], 'complete':True,
                  'identity_config_sha256':gates.digest(cfg),'results':rows}
        candidates.append({'config':cfg,'report':report})
    r = e2.calibrate_reports(candidates, dev_scenes=['dev_a'], run_id='sweep')
    assert r['selected_config']['tau_hi'] == .8
    assert r['retained'] == .8
    assert r['calibration_method'] == 'full_route_reruns'


@pytest.mark.parametrize('failure', ['unfinished_report', 'failed_route', 'distractor_leak', 'occluder_leak', 'missing_leakage'])
def test_full_route_calibration_cannot_freeze_incomplete_or_leaking_candidate(failure):
    gates, _, e2, _, _ = experiments()
    from scanforge_server.handheld.identity import config_with
    cfg = config_with()
    rows = [{'scene':'dev_a', 'configuration':c, 'route_completed':True,
             'metrics':{'wrong_joins':0},
             'e2':{'status':'evaluated', 'summary':{'identity_switches':0,
                    'false_positive_frames':0, 'distractor_leakage':0., 'occluder_leakage':0.,
                    'totals':{'target_px':100, 'retained_px':90}},
                    'transitions':[{'status':'evaluated','reacquired':True,'reacquisition_delay_frames':2}]}}
            for c in ('pass1','pass2')]
    report = {'run_id':'bad', 'kind':'synthetic', 'split':'dev', 'scenes':['dev_a'],
              'complete':True, 'identity_config_sha256':gates.digest(cfg), 'results':rows}
    if failure == 'unfinished_report': report['complete'] = False
    elif failure == 'failed_route': rows[1]['route_completed'] = False
    elif failure == 'missing_leakage': del rows[1]['e2']['summary']['occluder_leakage']
    else: rows[1]['e2']['summary']['distractor_leakage' if failure == 'distractor_leak' else 'occluder_leakage'] = .006
    with pytest.raises(ValueError, match='No configuration'):
        e2.calibrate_reports([{'config':cfg, 'report':report}], dev_scenes=['dev_a'], run_id='bad-sweep')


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
    from scanforge_server.handheld.identity import config_with
    gates, _, _, _, _ = experiments()
    cfg = gates.load()
    cfg['dev'], cfg['eval'] = ['dev_a'], ['eval_a']
    path = tmp_path/'gates.json'
    gates.save(cfg, path)
    gates.freeze_gates(dev_report(cfg), path)
    references = []
    class Report(dict):
        pass
    def run_route(out, *, identity_config, **kwargs):
        if len(references) >= 2:
            assert references[-2]() is None, 'Prior full reports must be released during the sweep'
        config = config_with(identity_config)
        rows = [{'scene':'dev_a','configuration':c,'route_completed':True,'metrics':{'wrong_joins':0},
                 'e2':{'status':'evaluated','summary':{'identity_switches':0,'false_positive_frames':0,
                    'distractor_leakage':0.,'occluder_leakage':0.,
                    'totals':{'target_px':100,'retained_px':90}},
                    'transitions':[{'status':'evaluated','reacquired':True,'reacquisition_delay_frames':1}]}}
                for c in ('pass1','pass2')]
        report = Report(run_id=str(len(references)), split='dev',kind='synthetic',scenes=['dev_a'],complete=True,
                        identity_config_sha256=gates.digest(config),results=rows)
        references.append(weakref.ref(report))
        return report
    # Only the expensive route boundary is replaced; selection/hashing/output are real.
    monkeypatch.setattr(bench, 'run_benchmark', run_route)
    report = bench.calibrate_identity(tmp_path, gates_path=path,
                configurations=[{'tau_hi':hi} for hi in (.75,.8,.85)])
    assert len(report['candidates']) == 3
    assert (tmp_path/'identity-calibration.json').exists()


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

