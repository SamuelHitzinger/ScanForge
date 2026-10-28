"""Generate a known synthetic sphere, then exercise the *real* 2DGS bridge.

This measures environment execution only. It is not an E1/E3 accuracy gate.
Run with the server venv, from server: python scripts/refine/synthetic_smoke.py JOB
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import trimesh
from PIL import Image

from scanforge_server.handheld.poses.contract import Component, FramePose, PoseResult, backend_block, write_revision, write_selected
from scanforge_server.handheld.provenance import atomic_json, sha256
from scanforge_server.handheld.evidence import encode_labels, geometry_sha256, load_measured
from scanforge_server.handheld.refine import run_refinement


def make_job(root):
    root.mkdir(parents=True, exist_ok=False)
    for folder in ('images', 'hh/labels', 'dense', 'mvs', 'evidence'):
        (root / folder).mkdir(parents=True)
    size, focal = 96, 110.
    K = np.array([[focal, 0, (size-1)/2], [0, focal, (size-1)/2], [0, 0, 1.]])
    yy, xx = np.indices((size, size))
    rays = np.stack([xx.ravel(), yy.ravel(), np.ones(size*size)], axis=1) @ np.linalg.inv(K).T
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    frames = []
    for i, angle in enumerate(np.linspace(0, 2*np.pi, 8, endpoint=False)):
        centre = np.array([2*np.sin(angle), .4, 2*np.cos(angle)])
        z = -centre / np.linalg.norm(centre)
        x = np.cross(z, [0, 1, 0])
        x /= np.linalg.norm(x)
        R = np.array([x, np.cross(z, x), z])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, -R @ centre
        frames.append(FramePose(i, 0, True, T))
        directions = rays @ R
        b = directions @ centre
        discriminant = b*b - (centre @ centre - .4**2)
        mask = discriminant > 0
        t = -b - np.sqrt(np.maximum(discriminant, 0))
        position = centre + t[:, None] * directions
        rgb = np.full((size*size, 3), 30, np.uint8)
        rgb[mask] = np.clip(128 + 110*np.sin(position[mask]*27), 0, 255).astype(np.uint8)
        Image.fromarray(rgb.reshape(size, size, 3)).save(root / f'images/f_{i:06d}.jpg')
        Image.fromarray(mask.reshape(size, size).astype(np.uint8)).save(root / f'hh/labels/f_{i:06d}.png')
    poses = PoseResult(backend_block('colmap_masked', 'synthetic-analytic-reference', {}), 'model', 'similarity',
                      {'width': size, 'height': size, 'K': K.ravel().tolist(), 'model': 'PINHOLE'}, [Component(0, len(frames))], frames)
    write_revision(poses, root / 'poses', input_fingerprint={'synthetic': True}, model_revisions={}, code_version='synthetic-v1')
    write_selected(root / 'poses', 'colmap_masked', poses.revision, 0)
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=.4)
    sphere.export(root / 'mvs/measured.ply')
    trimesh.PointCloud(sphere.vertices).export(root / 'dense/fused.ply')
    atomic_json(root / 'mesh.json', {'textured': 'mvs/measured.ply', 'engine': 'analytic synthetic reference'})
    atomic_json(root / 'evidence/evidence.json', {'mesh_sha256': sha256(root / 'mvs/measured.ply'),
                'geometry_sha256': geometry_sha256(load_measured(root / 'mvs/measured.ply')),
                'labels': encode_labels(np.zeros(len(sphere.faces), np.uint8)), 'pose_revision': poses.revision, 'component': 0})
    atomic_json(root / 'poses/validation.json', {'status': 'validated', 'pose_revision': poses.revision, 'component': 0,
                'checks': {'synthetic': 'analytic reference camera, not a reconstructed pose'}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job', type=Path)
    parser.add_argument('--iterations', type=int, default=400)
    args = parser.parse_args()
    make_job(args.job)
    destination = run_refinement(args.job, {'iterations': args.iterations, 'run_timeout_s': 600})
    print(destination)
    print((destination / 'report.json').read_text())
