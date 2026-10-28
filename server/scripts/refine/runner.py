"""Isolated 2DGS runner, pinned upstream; only Gaussian parameters are optimized.

This bridge intentionally uses a masked L1 loss (no SSIM window can read invalid
pixels). It is a method adaptation, not a reproduction of upstream DTU scores.
Masks also gate normal/distortion terms and bounded TSDF extraction.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, '/opt/2dgs')
UPSTREAM = 'f3e3b9fa67bbd1c75e05167ff37391d8dab2a678'


def probe():
    import torch
    import open3d
    import runpy
    from scene import Scene, GaussianModel
    from utils.mesh_utils import GaussianExtractor
    runpy.run_path(str(Path(__file__).with_name('tsdf_probe.py')))
    from simple_knn._C import distCUDA2
    from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    points = torch.randn(32, 3, device='cuda')
    assert torch.isfinite(distCUDA2(points)).all()
    settings = GaussianRasterizationSettings(
        image_height=16, image_width=16, tanfovx=1., tanfovy=1.,
        bg=torch.zeros(3, device='cuda'), scale_modifier=1.,
        viewmatrix=torch.eye(4, device='cuda'), projmatrix=torch.eye(4, device='cuda'),
        sh_degree=0, campos=torch.zeros(3, device='cuda'), prefiltered=False, debug=False)
    raster = GaussianRasterizer(settings)
    xyz = torch.tensor([[0., 0., 2.]], device='cuda', requires_grad=True)
    rgb, _, _ = raster(means3D=xyz, means2D=torch.zeros_like(xyz, requires_grad=True),
                       shs=None, colors_precomp=torch.ones((1, 3), device='cuda'),
                       opacities=torch.ones((1, 1), device='cuda') * .5,
                       scales=torch.ones((1, 2), device='cuda') * .1,
                       rotations=torch.tensor([[1., 0., 0., 0.]], device='cuda'), cov3D_precomp=None)
    rgb.sum().backward()
    torch.cuda.synchronize()
    assert torch.isfinite(rgb).all() and xyz.grad is not None and torch.isfinite(xyz.grad).all()
    return {'ok': True, 'upstream': UPSTREAM, 'torch': torch.__version__,
            'gpu': torch.cuda.get_device_name(), 'capability': list(torch.cuda.get_device_capability()),
            'fixed_poses': True, 'masked_loss': True, 'masked_fusion': True,
            'raster_forward_backward': 'passed', 'knn_cuda_kernel': 'passed'}


def run(source, output, iterations, resume_iteration=None):
    import torch
    import open3d as o3d
    from arguments import ModelParams, OptimizationParams, PipelineParams
    from scene import Scene, GaussianModel
    from gaussian_renderer import render
    from utils.mesh_utils import GaussianExtractor

    source, output = Path(source), Path(output)
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest.get('fixed_poses') is not True or not manifest.get('seed_points'):
        raise ValueError('Validated fixed poses and measured seed geometry required')
    K = np.asarray(manifest['intrinsics']['K']).reshape(3, 3)
    width, height = manifest['intrinsics']['width'], manifest['intrinsics']['height']
    # Upstream renderer/normal estimator assumes centred principal point. Do not
    # silently alter calibrated cameras or pretend its FoV-only loader respects K.
    if abs(K[0, 2] - (width - 1) / 2) > 1e-5 or abs(K[1, 2] - (height - 1) / 2) > 1e-5:
        raise ValueError('2DGS centred-intrinsics limitation: off-centre calibrated camera not evaluated')
    if iterations < 1:
        raise ValueError('iterations must be positive')
    output.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    model_params = ModelParams(parser)
    opt_params = OptimizationParams(parser)
    pipe_params = PipelineParams(parser)
    args = parser.parse_args(['-s', str(source), '-m', str(output), '-r', '1', '--iterations', str(iterations)])
    dataset, opt, pipe = model_params.extract(args), opt_params.extract(args), pipe_params.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, shuffle=False, load_iteration=resume_iteration)
    gaussians.training_setup(opt)
    cameras = scene.getTrainCameras()
    original_poses = [c.world_view_transform.clone() for c in cameras]
    for camera in cameras:
        mask = np.asarray(Image.open(source / 'masks' / (camera.image_name + '.jpg.png'))) > 0
        if mask.shape != (height, width) or not mask.any():
            raise ValueError('Missing or malformed surface validity mask')
        camera.gt_alpha_mask = torch.from_numpy(mask[None]).to('cuda', torch.float32)
        assert not camera.world_view_transform.requires_grad
    bg = torch.zeros(3, device='cuda')
    for iteration in range(1, iterations + 1) if resume_iteration is None else ():
        camera = cameras[(iteration - 1) % len(cameras)]
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
        package = render(camera, gaussians, pipe, bg)
        valid = camera.gt_alpha_mask
        loss = ((package['render'] - camera.original_image.cuda()).abs() * valid).sum() / (3 * valid.sum())
        if iteration > 3000:
            loss += opt.lambda_dist * (package['rend_dist'] * valid).sum() / valid.sum()
        if iteration > 7000:
            normal = 1 - (package['rend_normal'] * package['surf_normal']).sum(0, keepdim=True)
            loss += opt.lambda_normal * (normal * valid).sum() / valid.sum()
        loss.backward()
        with torch.no_grad():
            if iteration < opt.densify_until_iter:
                visible = package['visibility_filter']
                gaussians.max_radii2D[visible] = torch.max(gaussians.max_radii2D[visible], package['radii'][visible])
                gaussians.add_densification_stats(package['viewspace_points'], visible)
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    gaussians.densify_and_prune(opt.densify_grad_threshold, .005, scene.cameras_extent,
                                              20 if iteration > opt.opacity_reset_interval else None)
                if iteration % opt.opacity_reset_interval == 0:
                    gaussians.reset_opacity()
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
        if iteration == 1 or iteration == iterations or iteration % 500 == 0:
            print(json.dumps({'iteration': iteration, 'masked_l1_and_regularization': float(loss.detach())}), flush=True)
    for camera, before in zip(cameras, original_poses):
        if not torch.equal(camera.world_view_transform, before):
            raise ValueError('Fixed pose changed during refinement')
    if resume_iteration is None:
        scene.save(iterations)
    extractor = GaussianExtractor(gaussians, render, pipe, bg_color=[0, 0, 0])
    extractor.reconstruction(cameras)
    statistics = []
    for depth, camera in zip(extractor.depthmaps, cameras):
        visible = depth[camera.gt_alpha_mask.detach().cpu().bool()]
        statistics.append({'valid_pixels': visible.numel(), 'positive_depths': int((visible > 0).sum()),
                           'finite_depths': int(torch.isfinite(visible).sum()),
                           'maximum_depth': float(torch.nan_to_num(visible).max())})
    print(json.dumps({'depth_diagnostics': statistics, 'gaussians': int(gaussians.get_xyz.shape[0])}), flush=True)
    # Explicit CPU mask application and manifest cameras avoid cross-device bool
    # indexing and keep TSDF's calibration identical to the adapter's input model.
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=max(extractor.radius / 256, 1e-6), sdf_trunc=max(extractor.radius / 64, 4e-6),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    frames = {f'f_{f["id"]:06d}': f for f in manifest['frames']}
    for depth, rgb, camera in zip(extractor.depthmaps, extractor.rgbmaps, cameras):
        d = depth.detach().cpu().numpy().reshape(height, width).astype(np.float32)
        valid = camera.gt_alpha_mask.detach().cpu().numpy().reshape(height, width) > .5
        d[~valid | ~np.isfinite(d) | (d <= 0)] = 0
        colour = np.ascontiguousarray(np.clip(rgb.detach().cpu().numpy().transpose(1, 2, 0)*255, 0, 255), dtype=np.uint8)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(colour),
            o3d.geometry.Image(np.ascontiguousarray(d)), depth_scale=1., depth_trunc=extractor.radius*4,
            convert_rgb_to_intensity=False)
        volume.integrate(rgbd, intrinsic, np.asarray(frames[camera.image_name]['T_CO'], float))
    mesh = volume.extract_triangle_mesh()
    print(json.dumps({'tsdf_vertices': len(mesh.vertices), 'tsdf_triangles': len(mesh.triangles)}), flush=True)
    if not len(mesh.triangles):
        raise ValueError('Masked TSDF extraction produced no surface')
    o3d.io.write_triangle_mesh(str(output / 'mesh.ply'), mesh)
    (output / 'run.json').write_text(json.dumps({'fixed_poses': True, 'upstream': UPSTREAM,
        'iterations': iterations, 'loss': 'surface-valid L1 plus masked distortion/normal regularization',
        'peak_vram_bytes': torch.cuda.max_memory_allocated()}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--input')
    parser.add_argument('--output')
    parser.add_argument('--iterations', type=int, default=7000)
    parser.add_argument('--resume-iteration', type=int)
    args = parser.parse_args()
    if args.probe:
        try:
            result = probe()
        except Exception as exc:
            result = {'ok': False, 'reason': repr(exc)}
        print('SCANFORGE_PROBE=' + json.dumps(result))
        if not result['ok']:
            raise SystemExit(1)
    else:
        run(args.input, args.output, args.iterations, args.resume_iteration)


if __name__ == '__main__':
    main()
