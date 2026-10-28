"""Isolated native bridges. MapAnything consumes calibrated, object-only crops.

VGGT/MASt3R-SLAM are probe adapters until their masked/camera/trajectory bridges
are validated; installing a package alone never falsely marks them executable.
"""
import argparse
import importlib.util
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

VERSION = '3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9'
CHECKPOINT = 'facebook/map-anything-apache'
CHECKPOINT_REVISION = '00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a'
DINO_REVISION = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
WEIGHTS_SHA256 = 'fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201'
CONFIG_SHA256 = '65701d09d99ed37a21d295f0d138978b3d584ab3bccdbcb4a2853da212b676c5'


def fit_calibrated_pose(points_world, valid, K, native_camera_to_world):
    """Refit learned correspondences with fixed calibration, never measured geometry.

    MapAnything conditions on K but its output ray field can imply a different K.
    A fixed-K PnP fit makes the *adapter's* camera explicit and rejects incompatible
    predictions. Residuals here measure internal consistency, not sensor accuracy.
    """
    import cv2
    points = np.asarray(points_world, dtype=np.float64)
    valid = np.asarray(valid, bool).squeeze() & np.isfinite(points).all(axis=-1)
    valid &= np.linalg.norm(points, axis=-1) > 0
    yy, xx = np.indices(valid.shape)
    xyz = points[valid]
    pixels = np.column_stack([xx[valid], yy[valid]]).astype(np.float64)
    if len(xyz) < 30:
        raise ValueError('Insufficient learned support for a calibrated pose fit')
    subset = np.linspace(0, len(xyz)-1, min(len(xyz), 2048), dtype=int)
    xyz, pixels = np.ascontiguousarray(xyz[subset]), np.ascontiguousarray(pixels[subset])
    T = np.linalg.inv(np.asarray(native_camera_to_world, float))
    rvec, tvec = cv2.Rodrigues(T[:3, :3])[0], T[:3, 3].reshape(3, 1).copy()
    cv2.setRNGSeed(17)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(xyz, pixels, np.asarray(K, float), None,
            rvec=rvec, tvec=tvec, useExtrinsicGuess=True, iterationsCount=200,
            reprojectionError=3., confidence=.999, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inliers is None or len(inliers) < max(30, .7 * len(xyz)):
        raise ValueError(f'Learned geometry is inconsistent with fixed calibrated intrinsics: '
                         f'{0 if inliers is None else len(inliers)}/{len(xyz)} PnP inliers')
    ids = inliers.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(xyz[ids], pixels[ids], np.asarray(K, float), None, rvec, tvec)
    projected = cv2.projectPoints(xyz[ids], rvec, tvec, np.asarray(K, float), None)[0].reshape(-1, 2)
    residual = np.linalg.norm(projected-pixels[ids], axis=1)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    if np.median(residual) > 1.5 or np.quantile(residual, .95) > 3. or np.mean((xyz[ids] @ T[:3, :3].T + T[:3, 3])[:, 2] > 0) < .99:
        raise ValueError('Calibrated pose fit failed residual/cheirality validation')
    return np.linalg.inv(T), {'inlier_ratio': len(ids)/len(xyz), 'points': len(xyz),
                'median_residual_px': float(np.median(residual)), 'p95_residual_px': float(np.quantile(residual, .95)),
                'note': 'Learned internal consistency only; no measurement/accuracy validation.'}


def probe(backend):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA not available inside isolated environment')
    value = torch.randn(32, 32, device='cuda')
    assert torch.isfinite(value @ value).all()
    torch.cuda.synchronize()
    module = {'mapanything': 'mapanything', 'vggt': 'vggt', 'mast3r_slam': 'mast3r_slam'}[backend]
    installed = importlib.util.find_spec(module) is not None
    if not installed:
        raise RuntimeError(module + ' package/checkpoint not installed in this isolated image')
    if backend != 'mapanything':
        raise RuntimeError(backend + ' native masked-input/trajectory bridge not validated; external adapter only')
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs
    return {'ok': True, 'backend': backend, 'upstream': VERSION, 'checkpoint': CHECKPOINT,
            'checkpoint_revision': CHECKPOINT_REVISION, 'weights_loaded': False,
            'gpu': torch.cuda.get_device_name(), 'memory_bytes': torch.cuda.get_device_properties(0).total_memory,
            'capability': list(torch.cuda.get_device_capability()), 'torch': torch.__version__}


def infer_views(views, *, size=518, diagnostic_dir=None):
    import torch
    import faulthandler
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs
    start = time.monotonic()
    torch.set_num_threads(4)
    faulthandler.dump_traceback_later(120, repeat=True)
    hub_load = torch.hub.load
    def pinned_hub(repo, *args, **kwargs):
        if repo.split(':')[0] == 'facebookresearch/dinov2':
            repo = 'facebookresearch/dinov2:' + DINO_REVISION
        print('Loading encoder source ' + repo, flush=True)
        value = hub_load(repo, *args, **kwargs)
        print('Encoder initialized', flush=True)
        return value
    torch.hub.load = pinned_hub
    try:
        local = Path('/cache/local-mapanything')
        if (local / 'model.safetensors').exists():
            if hashlib.sha256((local / 'config.json').read_bytes()).hexdigest() != CONFIG_SHA256:
                raise ValueError('Local model configuration differs from pinned checkpoint')
            with (local / 'model.safetensors').open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != WEIGHTS_SHA256:
                raise ValueError('Local checkpoint hash does not match pinned Apache weights')
            model = MapAnything.from_pretrained(str(local)).to('cuda').eval()
        else:
            model = MapAnything.from_pretrained(CHECKPOINT, revision=CHECKPOINT_REVISION).to('cuda').eval()
    finally:
        torch.hub.load = hub_load
    print('Checkpoint loaded; preparing views', flush=True)
    processed = preprocess_inputs(views, resize_mode='longest_side', size=size)
    # Preserve caller calibration exactly through preprocessing. MapAnything takes
    # optional depth and input K; no camera-prior poses from ARKit are introduced.
    with torch.inference_mode():
        predictions = model.infer(processed, memory_efficient_inference=True, minibatch_size=1,
                    use_amp=True, amp_dtype='bf16', apply_mask=True, mask_edges=True,
                    ignore_calibration_inputs=False, ignore_depth_inputs=False,
                    ignore_pose_inputs=False, ignore_depth_scale_inputs=False)
    poses, diagnostics = [], []
    for index, (view, prediction) in enumerate(zip(processed, predictions)):
        pose = prediction['camera_poses'][0].detach().cpu().float().numpy()
        input_K = view['intrinsics'].detach().cpu().float().numpy().reshape(3, 3)
        output_K = prediction['intrinsics'][0].detach().cpu().float().numpy()
        print(json.dumps({'supplied_K': input_K.tolist(), 'predicted_K': output_K.tolist()}), flush=True)
        if not np.isfinite(pose).all():
            raise ValueError('MapAnything produced a nonfinite pose')
        points = prediction['pts3d'][0].detach().cpu().float().numpy()
        valid = prediction['mask'][0].detach().cpu().numpy().squeeze().astype(bool)
        if diagnostic_dir:
            Path(diagnostic_dir).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(diagnostic_dir) / f'view_{index}.npz', points=points, valid=valid,
                                input_K=input_K, predicted_K=output_K, native_pose=pose)
        calibrated, fit = fit_calibrated_pose(points, valid, input_K, pose)
        poses.append(calibrated.tolist())
        diagnostics.append({'inference_K': input_K.tolist(), 'predicted_K': output_K.tolist(),
                'native_camera_to_world': pose.tolist(), 'fixed_calibration_fit': fit,
                'inference_shape': list(view['img'].shape[-2:])})
    faulthandler.cancel_dump_traceback_later()
    return poses, {'elapsed_s': time.monotonic() - start, 'peak_vram_bytes': torch.cuda.max_memory_allocated(),
                    'views': diagnostics}


def run(source, output):
    import torch
    source = Path(source)
    manifest = json.loads((source / 'manifest.json').read_text())
    camera = manifest['intrinsics']
    records = {f['id']: f for f in manifest['frames']}
    frame_ids, poses, diagnostics = [], [], []
    for component in manifest['components']:
        ids = component['frame_ids']
        if len(ids) < 2:
            continue
        views = []
        for fid in ids:
            rec = records[fid]
            image = np.asarray(Image.open(source / f'images/f_{fid:06d}.jpg').convert('RGB'))
            mask = np.asarray(Image.open(source / f'masks/f_{fid:06d}.png')) > 0
            x0, y0, x1, y1 = rec['crop_xyxy']
            if min(x1 - x0, y1 - y0) < 14 or not mask[y0:y1, x0:x1].all():
                raise ValueError('Object-only recovery crop is too small or contains excluded pixels')
            K = np.asarray(camera['K'], np.float32).reshape(3, 3).copy()
            K[:2, 2] -= [x0, y0]
            view = {'img': image[y0:y1, x0:x1].copy(), 'intrinsics': K}
            if rec.get('depth_z'):
                view['depth_z'] = np.load(source / rec['depth_z'], allow_pickle=False)[y0:y1, x0:x1]
                view['is_metric_scale'] = torch.tensor([True])
            views.append(view)
        native, measured = infer_views(views)
        poses.extend(native)
        frame_ids.extend(ids)
        diagnostics.append({'component': component['id'], **measured})
    if not poses:
        raise ValueError('No usable multi-frame recovery components')
    result = {'version': VERSION, 'checkpoint': CHECKPOINT + '@' + CHECKPOINT_REVISION,
              'encoder_source_revision': DINO_REVISION,
              'units': 'm', 'frame_ids': frame_ids, 'camera_to_world': poses,
              'intrinsics': camera, 'diagnostics': diagnostics,
              'note': 'Learned metre gauge is provisional; no calibration or pose accuracy claim.'}
    Path(output).write_text(json.dumps(result), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['mapanything', 'vggt', 'mast3r_slam'], default='mapanything')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--input')
    parser.add_argument('--output')
    parser.add_argument('--diagnostics')
    parser.add_argument('--size', type=int, default=518)
    args = parser.parse_args()
    if args.probe:
        try:
            result = probe(args.backend)
        except Exception as exc:
            result = {'ok': False, 'reason': repr(exc)}
        print('SCANFORGE_PROBE=' + json.dumps(result), flush=True)
        if not result['ok']:
            raise SystemExit(1)
    elif args.smoke:
        import torch
        probe(args.backend)
        rng = np.random.default_rng(42)
        rgb = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
        K = np.array([[180, 0, 111.5], [0, 180, 111.5], [0, 0, 1]], np.float32)
        views = [{'img': rgb, 'intrinsics': K}, {'img': np.roll(rgb, 4, axis=1), 'intrinsics': K,
                 'depth_z': np.ones((224, 224), np.float32), 'is_metric_scale': torch.tensor([True])}]
        poses, measured = infer_views(views, size=args.size, diagnostic_dir=args.diagnostics)
        result = {'status': 'synthetic environment execution only; NOT an accuracy evaluation',
                  'poses_returned': len(poses), **measured}
        print(json.dumps(result), flush=True)
        if args.output:
            Path(args.output).write_text(json.dumps(result), encoding='utf-8')
    else:
        if args.backend != 'mapanything':
            raise RuntimeError('Native masked-input/trajectory bridge not validated for ' + args.backend)
        run(args.input, args.output)


if __name__ == '__main__':
    main()
