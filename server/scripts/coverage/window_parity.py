"""Compare one LM/Schur step of the actual Swift and NumPy RGB-D window solvers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def export(output: Path, rgb_only=False):
    import numpy as np
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(318)
    points = rng.uniform([-.1, -.08, .4], [.1, .08, .8], (80, 3))
    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[:, :3, :3] = Rotation.from_rotvec(np.arange(5)[:, None] * [0.01, 0.03, -.005]).as_matrix()
    poses[:, :3, 3] = np.arange(5)[:, None] * [-.04, .005, .002]
    K = np.tile([[520, 0, 320], [0, 515, 240], [0, 0, 1]], (5, 1, 1))
    camera, landmark = np.repeat(np.arange(5), 80), np.tile(np.arange(80), 5)
    Y = np.einsum('nij,nj->ni', poses[camera, :3, :3], points[landmark]) + poses[camera, :3, 3]
    projected = np.einsum('nij,nj->ni', K[camera], Y)
    pixels = projected[:, :2] / projected[:, 2:] + rng.normal(0, .15, (400, 2))
    depths = Y[:, 2] + rng.normal(0, .003, 400)
    pixels[::39] += [25, -15]
    depths[::39] += .05
    points += rng.normal(0, .005, points.shape)
    poses[1:, :3, 3] += rng.normal(0, .007, (4, 3))
    values = dict(poses=poses.tolist(), landmarks=points.tolist(), intrinsics=K.tolist(), iterations=1,
                  camera_indices=camera.tolist(), landmark_indices=landmark.tolist(), pixels=pixels.tolist(),
                  depth=[None if i % 4 == 0 else float(d) for i, d in enumerate(depths)])
    if rgb_only:
        values.update(depth=[None] * len(depths), baseline_prior=[0, 4, .16],
                      pixel_sigma=rng.uniform(.7, 2.5, len(depths)).tolist())
    output.write_text(json.dumps(values) + '\n', encoding='utf8')


def run(source: Path, output: Path, compiler: str):
    with tempfile.TemporaryDirectory(prefix='scanforge-window-') as directory:
        executable = Path(directory) / 'window-replay'
        subprocess.run([compiler, '-O', '-o', str(executable),
                        str(ROOT / 'ScanForge/Lab/RGBDWindowOptimizer.swift'),
                        str(ROOT / 'server/scripts/coverage/swift/WindowReplay.swift')], check=True)
        with output.open('w', encoding='utf8') as handle:
            subprocess.run([str(executable), str(source)], stdout=handle, check=True)


def compare(source: Path, output: Path):
    import numpy as np
    from research.rgbd_window import optimize_window, WindowConfig
    a = json.loads(source.read_text(encoding='utf8'))
    swift = json.loads(output.read_text(encoding='utf8'))
    fit = optimize_window(a['poses'], a['landmarks'], a['camera_indices'], a['landmark_indices'],
                          a['pixels'], [np.nan if d is None else d for d in a['depth']], a['intrinsics'],
                          pixel_sigma=a.get('pixel_sigma'), baseline_prior=a.get('baseline_prior'),
                          config=WindowConfig(max_iterations=1))
    report = dict(pose_element_max_error=float(np.abs(fit.poses - swift['poses']).max()),
                  landmark_max_error_m=float(np.abs(fit.landmarks - swift['landmarks']).max()),
                  initial_cost_abs_error=abs(fit.stats['cost_initial'] - swift['cost_initial']),
                  final_cost_abs_error=abs(fit.stats['cost_final'] - swift['cost_final']),
                  python_accepted_steps=fit.stats['accepted_steps'], swift_accepted_steps=swift['accepted_steps'])
    report['passed'] = all(report[key] < 1e-7 for key in (
        'pose_element_max_error', 'landmark_max_error_m', 'initial_cost_abs_error', 'final_cost_abs_error'))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    p = modes.add_parser('export'); p.add_argument('output', type=Path); p.add_argument('--rgb-only', action='store_true')
    p = modes.add_parser('run'); p.add_argument('source', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--swiftc', default='swiftc')
    p = modes.add_parser('compare'); p.add_argument('source', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.mode == 'export': export(args.output, args.rgb_only)
    elif args.mode == 'run': run(args.source, args.output, args.swiftc)
    else:
        report = compare(args.source, args.output)
        text = json.dumps(report, indent=2) + '\n'
        if args.report: args.report.write_text(text, encoding='utf8')
        print(text, end='')
        raise SystemExit(0 if report['passed'] else 1)
