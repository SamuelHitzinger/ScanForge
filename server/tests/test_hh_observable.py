import json
import numpy as np
import pytest
import trimesh

from scanforge_server.handheld.experiments import e1


@pytest.fixture(autouse=True)
def isolated_ledger(tmp_path, monkeypatch):
    # The evaluation ledger is per installation (SCANFORGE_HOME); never touch the real one.
    monkeypatch.setenv('SCANFORGE_HOME', str(tmp_path/'home'))


def surface_scene(gt, *, articulated):
    """GT for the E1 CLI: a 2 cm cube seen in 4 frames, and estimated poses equal to GT.

    With `articulated`, the hand proxy is a 5 mm cube at x=+10 cm in its base grip pose
    and at x=+5 cm in a later recorded pose; otherwise GT explicitly has no hand.
    """
    import cv2
    from scanforge_server.handheld.poses.contract import PoseResult, FramePose, Component, backend_block
    (gt/'labels').mkdir(parents=True)
    camera = {'width':64,'height':64,'K':[100,0,32,0,100,32,0,0,1],'model':'PINHOLE'}
    poses = []
    for i,xy in enumerate([(0,0),(.001,0),(0,.001),(.001,.001)]):
        T=np.eye(4);T[:3,3]=[*xy,.2]
        poses.append(FramePose(i,0,True,T))
        cv2.imwrite(str(gt/'labels'/f'f_{i:06d}.png'),np.ones((64,64),np.uint8))
    trimesh.creation.box(extents=[.02]*3).export(gt/'object.ply')
    (gt/'poses.json').write_text(json.dumps({'frames':[{'id':f.id,'T_CO':f.T_CO.ravel().tolist()} for f in poses]}))
    base, moved = np.eye(4), np.eye(4)
    moved[0,3] = -.05
    grips = []
    if articulated:
        hand = trimesh.creation.box(extents=[.005]*3)
        hand.vertices += [.1,0,0]
        hand.vertex_attributes['grip'] = np.full(len(hand.vertices), 7, np.int32)
        hand.export(gt/'hand.ply')
        grips = [{'grip':7,'T_OH':base.ravel().tolist()}]
    rows = [{'id':i,'hands':[{'grip':7,'T_OH':(base if i < 2 else moved).ravel().tolist()}] if articulated else []}
            for i in range(4)]
    (gt/'hand_poses.json').write_text(json.dumps({'frames':rows}))
    (gt/'meta.json').write_text(json.dumps({'split':'dev','connectable':True,'events':[],
        'calibration_frames':[0,1,2],'eval_frames':[3],'K':camera['K'],'rgb_size':[64,64],'grips':grips}))
    result = PoseResult(backend_block('colmap_masked','test',{}),'m','metric',camera,
                        components=[Component(0,4,10)],frames=poses)
    result.write(gt.parent/'poses.json')
    return gt.parent/'poses.json'


@pytest.mark.parametrize('articulated', [True, False])
def test_e1_cli_surface_is_the_gated_definition(tmp_path, articulated):
    # The CLI must measure what the gate measures: hand-proxy union of every recorded part
    # pose and the observable GT surface, and must not need a hand.ply that GT lacks.
    from scanforge_server.handheld.experiments import gates
    gt = tmp_path/'scene'/'gt'
    poses = surface_scene(gt, articulated=articulated)
    fake = trimesh.creation.box(extents=[.005]*3)
    fake.vertices += [.05,0,0]  # Reconstructed "finger" surface 4 cm off the object.
    trimesh.util.concatenate([trimesh.creation.box(extents=[.02]*3), fake]).export(tmp_path/'mesh.ply')
    path = tmp_path/'gates.json'
    gates.save(gates.load(), path)
    e1.main([str(poses), str(gt), '--mesh', str(tmp_path/'mesh.ply'), '--gates', str(path),
             '--out', str(tmp_path/'report.json')])
    surface = json.loads((tmp_path/'report.json').read_text())['surface']
    if articulated:
        assert surface['hand_proxy']['off_surface_fraction'] > .01
        assert surface['hand_proxy_geometry'] == 'union of distinct recorded articulated-part poses'
    else:
        assert surface['hand_proxy']['absent'] is True
    assert surface['gate_fscore_1mm'] is not None


def test_observable_requires_two_unoccluded_views_and_rejects_back_faces():
    obj = trimesh.creation.box(extents=[.02] * 3)
    T = np.eye(4)
    T[2, 3] = .2
    camera = {'K': [100,0,32,0,100,32,0,0,1], 'rgb_size': [64,64]}
    truth = {i: np.ones((64,64), np.uint8) for i in range(2)}
    visible, report = e1.observable_surface(obj, {0:T,1:T}, camera, truth.get, max_edge_m=.004)
    assert visible.area == pytest.approx(.0004, rel=.001)
    assert report['minimum_views'] == 2
    assert np.allclose(visible.triangles_center[:,2], -.01)
    truth[1][:] = 2  # A foreground occluder blocks the entire second view.
    hidden, _ = e1.observable_surface(obj, {0:T,1:T}, camera, truth.get, max_edge_m=.004)
    assert len(hidden.faces) == 0


def test_observable_fscore_does_not_replace_full_surface_result(tmp_path):
    obj = trimesh.creation.box(extents=[.02]*3)
    front = obj.submesh([np.flatnonzero(obj.triangles_center[:,2] < -.009)], append=True)
    hand = trimesh.creation.box(extents=[.01]*3)
    hand.vertices += [.1,0,0]
    for name, mesh in [('object',obj),('rec',front),('observed',front),('hand',hand)]:
        mesh.export(tmp_path/(name+'.ply'))
    result = e1.surface_metrics(tmp_path/'rec.ply',tmp_path/'object.ply',tmp_path/'hand.ply',
        {'scale':1.,'R':np.eye(3).tolist(),'t':[0,0,0]}, samples=10000,
        observable_path=tmp_path/'observed.ply')
    assert result['observable']['fscore_1mm'] == 1.
    assert result['full_surface']['fscore_1mm'] < .4
    assert result['fscore_1mm'] == result['full_surface']['fscore_1mm']
    assert result['gate_fscore_1mm'] == 1.


def test_hand_proxy_union_uses_articulated_poses(tmp_path):
    hand = trimesh.Trimesh(vertices=[[0,0,0],[.01,0,0],[0,.01,0]], faces=[[0,1,2]], process=False)
    hand.vertex_attributes['grip'] = np.array([7,7,7], np.int32)
    hand.export(tmp_path/'hand.ply')
    base = np.eye(4)
    moved = base.copy()
    moved[0,3] = .1
    (tmp_path/'meta.json').write_text(json.dumps({'grips':[{'grip':7,'T_OH':base.ravel().tolist()}]}))
    (tmp_path/'hand_poses.json').write_text(json.dumps({'frames':[
        {'id':0,'hands':[{'grip':7,'T_OH':base.ravel().tolist()}]},
        {'id':1,'hands':[{'grip':7,'T_OH':moved.ravel().tolist()}]},
        {'id':2,'hands':[{'grip':7,'T_OH':moved.ravel().tolist()}]}]}))
    union, report = e1.hand_proxy_union(tmp_path)
    assert len(union.faces) == 2  # Identical poses do not duplicate surfaces.
    assert union.bounds[1,0] == pytest.approx(.11)
    assert report['distinct_part_poses'] == 2


def test_failed_benchmark_stage_retains_elapsed_time(tmp_path, monkeypatch):
    from benchmarks import run_handheld_bench as bench
    from scanforge_server.jobs import JobStore
    from scanforge_server.handheld.experiments import gates
    scene = tmp_path/'scene'
    (scene/'recording').mkdir(parents=True)
    (scene/'recording/manifest.json').write_text(json.dumps({'stats':{'duration_s':15}}))
    def fail(ctx):
        raise RuntimeError('intentional ingest failure')
    monkeypatch.setattr(bench, 'stages_for', lambda job: [('ingest',None,None)])
    monkeypatch.setattr(bench, 'stage_func', lambda job,name: fail)
    monkeypatch.setattr(bench, '_measure', lambda *args: args[-1].update(metrics={}))
    result = bench.run_configuration(JobStore(tmp_path/'jobs'),scene,'dev_test','pass1','colmap_masked',gates.load())
    assert result['status'] == 'failed'
    assert len(result['stages']) == 1
    assert result['stages'][0]['name'] == 'ingest'
    assert result['stages'][0]['status'] == 'failed'
    assert result['stages'][0]['seconds'] >= 0
    assert result['metrics']['processing_seconds_per_60s'] is None


def test_benchmark_gates_observable_score_and_reports_full_score(tmp_path):
    from benchmarks import run_handheld_bench as bench
    from scanforge_server.handheld.experiments import gates
    from scanforge_server.handheld.poses.contract import (PoseResult, FramePose, Component,
                                                         backend_block, write_revision)
    import cv2
    job, scene = tmp_path/'job', tmp_path/'scene'
    gt = scene/'gt'
    (gt/'labels').mkdir(parents=True)
    job.mkdir()
    obj = trimesh.creation.box(extents=[.02]*3)
    front = obj.submesh([np.flatnonzero(obj.triangles_center[:,2] < -.009)], append=True)
    hand = obj.copy()
    hand.vertices += [.1,0,0]
    for mesh,path in [(obj,gt/'object.ply'),(front,job/'mesh.ply'),(hand,gt/'hand.ply')]:
        mesh.export(path)
    camera = {'width':64,'height':64,'K':[100,0,32,0,100,32,0,0,1],'model':'PINHOLE'}
    poses = []
    for i,xy in enumerate([(0,0),(.001,0),(0,.001),(.001,.001)]):
        T=np.eye(4);T[:3,3]=[*xy,.2]
        poses.append(FramePose(i,0,True,T))
        cv2.imwrite(str(gt/'labels'/f'f_{i:06d}.png'),np.ones((64,64),np.uint8))
    result = PoseResult(backend_block('colmap_masked','test',{}),'m','metric',camera,
                       components=[Component(0,4,10)],frames=poses)
    revision = write_revision(result,job/'poses',input_fingerprint={},model_revisions={},code_version='test')
    # Use the actually published revision, not a hand-built pose fixture path.
    from scanforge_server.handheld.poses import contract
    published = contract.read_revision(job/'poses','colmap_masked')
    (job/'poses/selected.json').write_text(json.dumps({'backend':'colmap_masked','revision':published.revision,'component':0}))
    (job/'mesh.json').write_text(json.dumps({'textured':'mesh.ply'}))
    (gt/'poses.json').write_text(json.dumps({'frames':[{'id':f.id,'T_CO':f.T_CO.ravel().tolist()} for f in poses]}))
    (gt/'meta.json').write_text(json.dumps({'connectable':True,'events':[], 'calibration_frames':[0,1,2],
        'eval_frames':[3],'K':camera['K'],'rgb_size':[64,64],'grips':[]}))
    row={'backend':'colmap_masked'}
    bench._measure(job,scene,gates.load(),{'pose_eval_ids':[3],'mask_eval_ids':[3]},row)
    assert row['metrics']['fscore_1mm'] > .99
    assert row['metrics']['full_surface_fscore_1mm'] < .4
    assert row['metrics']['hand_proxy_literal'] == 0.


def test_absent_hand_requires_explicit_empty_ground_truth(tmp_path):
    (tmp_path/'meta.json').write_text(json.dumps({'grips':[]}))
    (tmp_path/'hand_poses.json').write_text(json.dumps({'frames':[{'id':0,'hands':[]}]}))
    mesh, report = e1.hand_proxy_union(tmp_path)
    assert len(mesh.faces) == 0 and report['absent'] is True
    (tmp_path/'meta.json').write_text(json.dumps({'grips':[{'grip':1}]}))
    with pytest.raises((ValueError, FileNotFoundError)):
        e1.hand_proxy_union(tmp_path)


def test_surface_without_hand_still_scores_geometry(tmp_path):
    obj=trimesh.creation.box(extents=[.02]*3)
    obj.export(tmp_path/'object.ply')
    result=e1.surface_metrics(tmp_path/'object.ply',tmp_path/'object.ply',None,
        {'scale':1.,'R':np.eye(3).tolist(),'t':[0,0,0]},samples=1000,observable_path=tmp_path/'object.ply')
    assert result['gate_fscore_1mm'] == 1.
    assert result['hand_proxy']['off_surface_fraction'] == 0.
    assert result['hand_proxy']['literal_fraction'] == 0.
    assert result['hand_proxy']['absent'] is True
