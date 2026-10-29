import json

import numpy as np
import pytest
import trimesh

from scanforge_server.handheld.evidence import decode_labels, encode_labels, geometry_sha256, load_measured
from scanforge_server.handheld.provenance import atomic_json, sha256


def open_box():
    mesh = trimesh.creation.box()
    mesh.update_faces(mesh.face_normals[:, 2] < .9)
    return mesh


def test_hole_fill_preserves_observed_surface():
    from scanforge_server.handheld.completion import GeometricCompleter, validate_completion
    mesh = open_box()
    closed = GeometricCompleter().complete(mesh)
    check = validate_completion(mesh, closed, np.zeros(len(mesh.faces), np.uint8), epsilon=1e-8)
    assert closed.is_watertight
    assert check['observed_hausdorff_upper_bound'] <= 1e-8
    np.testing.assert_array_equal(closed.triangles[:len(mesh.faces)], mesh.triangles)


def test_texture_seams_are_welded_for_hole_detection():
    from scanforge_server.handheld.completion import GeometricCompleter, validate_completion
    box = open_box()
    split = trimesh.Trimesh(box.triangles.reshape(-1, 3), np.arange(30).reshape(-1, 3), process=False)
    closed = GeometricCompleter().complete(split)
    check = validate_completion(split, closed, np.zeros(10, np.uint8))
    assert check['added_faces'] == 2  # only the real square opening
    np.testing.assert_array_equal(closed.faces[:10], split.faces)
    np.testing.assert_array_equal(closed.vertices[:30], split.vertices)
    welded = closed.copy()
    welded.merge_vertices()
    assert welded.is_watertight and welded.is_winding_consistent
    assert welded.volume == pytest.approx(1.)
    assert np.all(closed.area_faces[10:] > 0)


def test_completion_rejects_reverse_triangle_zero_volume_shell():
    from scanforge_server.handheld.completion import validate_completion
    mesh = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], process=False)
    shell = trimesh.Trimesh(mesh.vertices, [[0, 1, 2], [2, 1, 0]], process=False)
    with pytest.raises(ValueError, match='volume|duplicate|degenerate'):
        validate_completion(mesh, shell, np.array([0]))


def test_completion_moving_observed_surface_is_rejected():
    from scanforge_server.handheld.completion import GeometricCompleter, validate_completion
    mesh = open_box()
    closed = GeometricCompleter().complete(mesh)
    closed.vertices[0] += .01
    with pytest.raises(ValueError, match='observed|measured'):
        validate_completion(mesh, closed, np.zeros(len(mesh.faces), np.uint8), epsilon=1e-5)


def test_closed_export_keeps_measured_files_and_labels_additions(tmp_path):
    from scanforge_server.handheld.completion import complete_job
    from scanforge_server.handheld.provenance import publish_masks
    from test_hh_phase3_adapters import pose_job
    poses = pose_job(tmp_path)
    (tmp_path / 'recording').mkdir()
    (tmp_path / 'recording/source').write_bytes(b'immutable fixture')
    atomic_json(tmp_path / 'hh/ingest.json', {'recording_root': 'recording',
                'recording_sha256': {'source': sha256(tmp_path / 'recording/source')}})
    mask_source = tmp_path / 'mask_source'
    (mask_source / 'labels').mkdir(parents=True)
    atomic_json(mask_source / 'report.json', {'frames': []})
    publish_masks(tmp_path, mask_source, {'inputs': {}, 'config': {}, 'model_revisions': {}, 'code_version': 'test'})
    output = tmp_path / 'output'
    output.mkdir()
    mesh = open_box()
    mesh.export(output / 'model.ply')
    atomic_json(output / 'evidence.json', {'mesh_sha256': sha256(output / 'model.ply'),
                'labels': encode_labels(np.zeros(len(mesh.faces), np.uint8)),
                'geometry_sha256': geometry_sha256(load_measured(output / 'model.ply'))})
    atomic_json(output / 'report.json', {'mesh_kind': 'measured_open_holes', 'output_units': 'm',
                'pose_revision': poses.revision, 'selected_component': 0,
                'transform_model_to_output': np.eye(4).tolist()})
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    report = complete_job(tmp_path)
    for name, content in before.items():
        assert (output / name).read_bytes() == content
    closed = trimesh.load(output / 'model_closed.ply', process=False)
    side = json.loads((output / 'model_closed.evidence.json').read_text())
    values = decode_labels(side['labels'], len(closed.faces))
    assert np.all(values[:len(mesh.faces)] == 0)
    assert np.all(values[len(mesh.faces):] == 2)
    assert b'property uchar evidence' in (output / 'model_closed.ply').read_bytes()
    assert side['mesh_sha256'] == sha256(output / 'model_closed.ply')
    assert 'hypothetical' in report['note']
    assert (output / 'model_closed.glb').exists()
    assert (output / 'model_closed.stl').exists()
    from scanforge_server.handheld.record import read_inferred
    layer = read_inferred(tmp_path, report['inferred_revision'])
    assert layer['hypothetical'] is True and layer['coordinates'] == 'output'


def test_trellis_probe_uses_actual_vram(monkeypatch):
    from scanforge_server.handheld import completion
    monkeypatch.setattr(completion, 'probe_gpus', lambda: [{'name': 'test', 'memory_mib': 16303}])
    result = completion.probe_trellis()
    assert not result['ok']
    assert '24 GB' in result['status']
    assert result['gpus'][0]['memory_mib'] == 16303


def test_completion_rejects_stale_evidence(tmp_path):
    from scanforge_server.handheld.completion import complete_job
    (tmp_path / 'output').mkdir()
    open_box().export(tmp_path / 'output/model.ply')
    atomic_json(tmp_path / 'output/evidence.json', {'mesh_sha256': 'stale'})
    with pytest.raises(ValueError, match='hash'):
        complete_job(tmp_path)
