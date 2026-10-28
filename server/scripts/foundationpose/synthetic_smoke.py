"""Actual isolated model registration on a rendered asymmetric mesh (development).

Run with the server venv from server/: python scripts/foundationpose/synthetic_smoke.py.
No GT is passed to the estimator; GT is used only to measure its returned candidate.
"""
import json
from pathlib import Path
import tempfile
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial.transform import Rotation

from scanforge_server.handheld.poses.foundationpose import probe_environment, register_model


def run():
    start = time.monotonic()
    probe = probe_environment()
    if not probe['ok']:
        return probe
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=1)
    p = mesh.vertices.copy()
    p *= (1+.25*p[:, 0]*p[:, 1]+.30*p[:, 2]**3)[:, None]
    p *= [.09, .065, .045]
    mesh.vertices = p
    mesh.visual.vertex_colors = np.column_stack((np.clip((p/[.18, .13, .09]+.5)*255, 0, 255), np.full(len(p), 255))).astype(np.uint8)
    native = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(p), o3d.utility.Vector3iVector(mesh.faces))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(native))
    w, h = 320, 240
    K = np.array([[300., 0, (w-1)/2], [0, 300., (h-1)/2], [0, 0, 1]])
    frames = []
    for fid, degrees in enumerate(([-10, 20, 8], [5, 30, 13], [20, 40, 18])):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('xyz', degrees, degrees=True).as_matrix()
        T[:3, 3] = [.01*fid, -.01, .4]
        y, x = np.indices((h, w))
        rays = np.stack(((x-K[0, 2])/K[0, 0], (y-K[1, 2])/K[1, 1], np.ones((h, w))), -1) @ T[:3, :3]
        origin = -T[:3, :3].T @ T[:3, 3]
        inputs = np.concatenate([np.broadcast_to(origin, rays.shape), rays], -1).astype(np.float32)
        result = scene.cast_rays(o3d.core.Tensor(inputs))
        depth = result['t_hit'].numpy()
        mask = np.isfinite(depth)
        depth = np.where(mask, depth, 0)
        surface = origin + rays*depth[..., None]
        rgb = np.clip((surface/[.18, .13, .09]+.5)*255, 0, 255).astype(np.uint8)
        rgb[~mask] = 40
        frames.append(dict(id=fid, rgb=rgb, depth=depth, mask=mask, K=K, T_CO=T))
    with tempfile.TemporaryDirectory(prefix='scanforge-foundationpose-smoke-') as temp:
        path = Path(temp)/'model.ply'
        mesh.export(path)
        result = register_model(path, frames, meters_per_unit_a=1., meters_per_unit_b=1.)
    T = np.asarray(result['T'])
    rotation = float(Rotation.from_matrix(T[:3, :3]).magnitude()*180/np.pi)
    translation = float(np.linalg.norm(T[:3, 3])*1000)
    return {'status': 'evaluated', 'probe': probe, 'registration': result,
            'candidate_error': {'rotation_deg': rotation, 'translation_mm': translation},
            'elapsed_s': time.monotonic()-start,
            'note': 'Development asymmetric mesh; not an E1 gate or a real-recording result.'}


if __name__ == '__main__':
    try:
        report = run()
    except Exception as exc:
        report = {'status': 'not evaluated — registration blocked', 'reason': str(exc)}
    path = Path(__file__).with_name('smoke.json')
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))
    raise SystemExit(0 if report.get('status') == 'evaluated' else 1)
