"""Exercise the complete MapAnything API on explicitly synthetic inputs.

This forces recovery for an environment test; it does not invent a failed baseline
run or claim that a random texture has a measured reconstructed shape.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image

from scanforge_server.handheld.provenance import atomic_json
from scanforge_server.handheld.poses.feedforward import run_feedforward


def make_job(root):
    root.mkdir(parents=True, exist_ok=False)
    for folder in ('images', 'hh/labels', 'hh/depth'):
        (root / folder).mkdir(parents=True)
    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    K = np.array([[180, 0, 111.5], [0, 180, 111.5], [0, 0, 1]], float)
    for i in range(2):
        Image.fromarray(np.roll(rgb, i*4, axis=1)).save(root / f'images/f_{i:06d}.jpg', quality=100, subsampling=0)
        Image.fromarray(np.ones((224, 224), np.uint8)).save(root / f'hh/labels/f_{i:06d}.png')
    np.savez_compressed(root / 'hh/depth/f_000001.npz', depth=np.ones((224, 224), np.float32),
                        valid=np.ones((224, 224), bool), K=K)
    atomic_json(root / 'hh/camera.json', {'width': 224, 'height': 224, 'K': K.ravel().tolist(), 'model': 'PINHOLE'})
    atomic_json(root / 'hh/frames.json', {'frames': [{'id': i, 't': i*.1, 'use': {'pose': True},
                                'depth': {} if i == 1 else None} for i in range(2)]})
    atomic_json(root / 'hh/seg/report.json', {'frames': [{'id': i, 'identity_status': 'tracking', 'tracklet_id': 0}
                                                        for i in range(2)]})
    atomic_json(root / 'synthetic.json', {'purpose': 'environment/API execution only', 'measurement': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job', type=Path)
    parser.add_argument('--cache', type=Path, required=True)
    args = parser.parse_args()
    make_job(args.job)
    result = run_feedforward(args.job, cfg={'cache': str(args.cache), 'run_timeout_s': 900}, force=True)
    if result is None:
        for report in (args.job / 'alternatives/feedforward').glob('*/report.json'):
            print(report.read_text())
        raise SystemExit(1)
    print('Published synthetic environment-test revision: ' + result.revision)
    print('Frames: ' + str(len(result.frames)))
    assert not (args.job / 'poses/selected.json').exists()
    assert result.scale_status == 'metric'
    print('No selected revision or calibrated metric export created.')
