"""Conservative handheld dense reconstruction; original RGB, categorical masks.

The common rectified PINHOLE images stay at working resolution. We verify that
COLMAP's undistorter kept that camera exactly, then use an identity categorical
transform. No JPEG masks, inferred scale, arbitrary origin-based depth bounds,
or static-pipeline behaviour changes are involved.
"""
from __future__ import annotations

import copy
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image

from ..config import settings
from ..pipeline.colmap_model import read_model
from ..pipeline.tools import ToolError
from . import adapter, labels
from .colmap_io import read_array, write_array, read_ply, write_ply, read_vis, write_vis, cloud_xyz
from .poses.contract import (resolve_selected, read_selected, to_colmap, frame_name,
                             Points, colmap_points, parse_frame_name)
from .provenance import tracked, mask_directory, sha256


def select_views(result, component, max_frames=None) -> list[int]:
    """Deterministic farthest-pose sampling, balancing baseline and optical axes.

    Baselines are normalized by the component's camera-centre diameter, making
    selection invariant to its similarity gauge. Frame time is only a tie break.
    """
    cap = settings.hh_max_dense_frames if max_frames is None else int(max_frames)
    frames = result.component_frames(component)
    if cap <= 0 or not frames:
        return []
    if len(frames) <= cap:
        return [f.id for f in frames]
    centers = np.array([-f.R.T @ f.t for f in frames])
    axes = np.array([f.R[2] for f in frames])
    baseline = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    baseline /= max(float(baseline.max()), 1e-12)
    angle = np.arccos(np.clip(axes @ axes.T, -1, 1)) / np.pi
    distance = baseline + angle
    chosen = [0]
    nearest = distance[0].copy()
    for _ in range(cap - 1):
        nearest[chosen] = -1
        idx = int(np.argmax(nearest))
        chosen.append(idx)
        nearest = np.minimum(nearest, distance[idx])
    return sorted(frames[i].id for i in chosen)


def zero_boundary(depth, normals, label_map, k_px):
    """In-place depth AND normal invalidation before geometric fusion."""
    if depth.shape != label_map.shape or normals.shape != (*depth.shape, 3):
        raise ValueError('depth, normals and categorical labels must share the image grid')
    if not np.isfinite(k_px) or k_px < 0:
        raise ValueError('boundary width must be finite and nonnegative')
    before = int(np.count_nonzero(np.isfinite(depth) & (depth > 0)))
    reject = labels.boundary_band(label_map, k_px) | ~np.isfinite(depth) | (depth <= 0)
    reject |= ~np.isfinite(normals).all(axis=2)
    depth[reject], normals[reject] = 0, 0
    return {'before': before, 'after': int(np.count_nonzero(depth > 0)),
            'boundary_pixels': int(np.count_nonzero(labels.boundary_band(label_map, k_px)))}


def _project_valid(xyz, T, K, valid):
    pc = np.asarray(xyz) @ T[:3, :3].T + T[:3, 3]
    ok = np.isfinite(pc).all(axis=1) & (pc[:, 2] > 0)
    uv = pc @ K.T
    np.divide(uv[:, :2], uv[:, 2:3], out=uv[:, :2], where=uv[:, 2:3] != 0)
    # Native K has integer pixel centres: nearest is floor(u + .5).
    q = np.floor(uv[:, :2] + .5)
    h, w = valid.shape
    ok &= np.isfinite(q).all(axis=1) & (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    ix = np.flatnonzero(ok)
    qi = q[ix].astype(np.int64)
    ok[ix] &= valid[qi[:, 1], qi[:, 0]]
    return ok, uv[:, :2]


def source_support(xyz, visibility, views) -> np.ndarray:
    """Keep points with nonempty support whose EVERY recorded source is valid.

    views[index] = (T_CO, native-centre K, surface-validity bool mask).
    Unknown indices/count mismatch are corruption, never silently ignored.
    """
    if len(xyz) != len(visibility):
        raise ValueError('point and visibility counts differ')
    keep = np.array([len(v) > 0 for v in visibility], bool)
    members = [[] for _ in views]
    for p, indices in enumerate(visibility):
        for v in indices:
            if int(v) != v or not 0 <= v < len(views):
                raise ValueError(f'unknown source view index {v}')
            members[int(v)].append(p)
    for (T, K, mask), indices in zip(views, members):
        if indices:
            ix = np.asarray(indices)
            ok, _ = _project_valid(np.asarray(xyz)[ix], T, K, mask)
            keep[ix] &= ok
    return keep


def config(ctx):
    out = {'engine': ctx.job.get('hh_dense_engine', 'colmap'),
           'max_frames': min(settings.hh_max_dense_frames, int(ctx.job.get('hh_max_dense_frames', settings.hh_max_dense_frames))),
           'boundary_px': float(ctx.job.get('hh_dense_boundary_px', 3)),
           'min_points': int(ctx.job.get('hh_dense_min_points', 2000)),
           'threads': int(ctx.job.get('hh_dense_threads', 8)),
           # Installed OpenMVS 2.4 CUDA kernels fail on RTX 5080 (SM 12.0,
           # CUDA error 500). CPU mode of that same binary is the tested option.
           'openmvs_cuda_device': int(ctx.job.get('hh_openmvs_cuda_device', -2))}
    return out


def tool_revisions(ctx):
    files = {'colmap': settings.colmap.parent / 'bin/colmap.exe',
             **{name: settings.openmvs_dir / (name + '.exe') for name in
                ('InterfaceCOLMAP', 'DensifyPointCloud', 'ReconstructMesh', 'TextureMesh')}}
    return {k: sha256(p) if p.is_file() else 'unavailable' for k, p in files.items()}


def _fresh(root: Path, name: str) -> Path:
    """Only delete our explicitly named, direct-child generated workspaces."""
    root = root.resolve()
    target = root / name
    if target.is_symlink() or target.resolve().parent != root or name not in ('dense', 'mvs'):
        raise ToolError(f'Refusing to reset unsafe workspace {target}')
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    return target


def _sparse_points(root, selection, result, component, maps):
    """Use published geometry for stereo ranges/overlap, never as new pose evidence."""
    c = result.component(component)
    geom = c.geometry
    if not geom:
        raise ToolError('Handheld dense needs selected-component sparse geometry with poses; the pose backend published none.')
    base = root / 'poses' / selection['backend']
    if selection.get('revision'):
        base /= selection['revision']
    path = (base / geom['file']).resolve()
    if not path.is_relative_to(base.resolve()) or not path.exists():
        raise ToolError('Selected-component sparse geometry is missing or outside its pose revision.')
    if geom.get('units') != result.component_units(component):
        raise ToolError('Sparse geometry units do not match the selected pose component.')
    # Prefer measured sparse tracks when published next to the geometry. The
    # pose contract documents colmap/<component>/ as its optional TXT export.
    model_path = base / 'colmap' / str(component)
    if (model_path / 'points3D.txt').is_file():
        return colmap_points(model_path)
    if path.is_dir():
        return colmap_points(path)
    import trimesh
    geometry = trimesh.load(path, process=False)
    xyz = np.asarray(geometry.vertices)
    if not len(xyz):
        raise ToolError('Selected-component sparse geometry is empty.')
    tracks = [[] for _ in xyz]
    for fr in result.component_frames(component):
        ok, uv = _project_valid(xyz, fr.T_CO, result.K, labels.surface_validity(maps[fr.id]))
        for j in np.flatnonzero(ok):
            tracks[j].append((fr.id, float(uv[j, 0]), float(uv[j, 1])))
    # Projected associations serve depth ranges / view-neighbour selection only.
    return Points(xyz, tracks)


def _workspace(ctx, result, component, points, dense):
    model = to_colmap(result, component, dense / 'input_sparse', points)
    ctx.colmap('dense', 'image_undistorter', '--image_path', str(ctx.job_dir / 'images'),
               '--input_path', str(model), '--output_path', str(dense),
               '--max_image_size', '-1', '--jpeg_quality', '100')
    converted = dense / 'undistorted_model'
    converted.mkdir()
    ctx.colmap('dense', 'model_converter', '--input_path', str(dense / 'sparse'),
               '--output_path', str(converted), '--output_type', 'TXT')
    actual = read_model(converted)
    expected = read_model(model)
    for im in actual.images.values():
        before = expected.image_by_name(im.name)
        if before is None:
            raise ToolError('Undistorter changed the selected image set.')
        a, b = actual.cameras[im.camera_id], expected.cameras[before.camera_id]
        if (a.model != 'PINHOLE' or (a.width, a.height) != (b.width, b.height)
                or not np.allclose(a.params, b.params, atol=1e-8, rtol=0)):
            raise ToolError('Undistorter changed the calibrated PINHOLE grid; categorical masks cannot use the identity transform.')
        if not np.allclose(im.R, before.R, atol=1e-8) or not np.allclose(im.tvec, before.tvec, atol=1e-8):
            raise ToolError('Undistorter changed the selected object poses.')
    if len(actual.images) != len(expected.images):
        raise ToolError('Undistorter omitted selected views.')
    # Force both tools to read the same legacy TXT image order, with one camera
    # per frame implicit in COLMAP 4.2. No binary or rig/frame file may override it.
    sparse = dense / 'sparse'
    if sparse.is_symlink() or sparse.resolve().parent != dense.resolve():
        raise ToolError('Unsafe dense sparse path')
    shutil.rmtree(sparse)
    shutil.copytree(model, sparse)


def _fuse(ctx, dense, cfg, name, masked=False):
    args = ['--StereoFusion.mask_path', str(dense / 'masks')] if masked else []
    ctx.colmap('dense', 'stereo_fusion', '--workspace_path', str(dense),
               '--input_type', 'geometric', '--output_path', str(dense / name),
               '--StereoFusion.max_image_size', '-1', '--StereoFusion.num_threads', str(cfg['threads']), *args)
    from ..pipeline.stages import ply_vertex_count
    return ply_vertex_count(dense / name)


@tracked(inputs=('images', 'hh/camera.json', 'hh/frames.json', 'hh/masks', 'poses'),
         outputs=('dense',), config=config, model_revisions=tool_revisions)
def st_dense(ctx):
    start = time.monotonic()
    cfg = config(ctx)
    if cfg['engine'] not in ('colmap', 'openmvs'):
        raise ToolError(f"Unknown handheld dense engine {cfg['engine']!r}")
    if cfg['min_points'] < 1 or cfg['boundary_px'] < 0 or not np.isfinite(cfg['boundary_px']):
        raise ToolError('Invalid handheld dense point threshold or boundary width.')
    root = Path(ctx.job_dir)
    selection = read_selected(root / 'poses')
    result = copy.deepcopy(resolve_selected(root / 'poses'))
    component = selection['component']
    ids = select_views(result, component, cfg['max_frames'])
    if len(ids) < 3:
        raise ToolError('Handheld dense needs at least three valid views of the selected component.')
    result.frames = [f for f in result.frames if f.id in ids and f.component == component]
    result.components = [result.component(component)]
    result.recount()
    cam = adapter.camera(root)
    if cam.get('model') != 'PINHOLE' or not cam.get('rectified') or not np.allclose(np.asarray(cam['K']).reshape(3, 3), result.K):
        raise ToolError('Working camera must be the same rectified PINHOLE camera used by poses.')
    revision = mask_directory(root)
    if revision is None:
        raise ToolError('No published mask revision for handheld dense.')
    maps = {}
    size = (result.intrinsics['width'], result.intrinsics['height'])
    for fid in ids:
        p = revision / 'labels' / f'f_{fid:06d}.png'
        if not p.is_file() or not adapter.working_image_path(root, fid).is_file():
            raise ToolError(f'Working image or revision label map missing for frame {fid}.')
        with Image.open(p) as im:
            maps[fid] = labels.check(np.array(im))
        with Image.open(adapter.working_image_path(root, fid)) as im:
            if im.size != size or maps[fid].shape != size[::-1]:
                raise ToolError(f'Image/label/pose camera dimensions disagree for frame {fid}.')
    points = _sparse_points(root, selection, result, component, maps)
    dense = _fresh(root, 'dense')
    ctx.progress(.01, 'Preparing selected object views')
    _workspace(ctx, result, component, points, dense)
    (dense / 'masks').mkdir()
    (dense / 'labels').mkdir()
    for fid in ids:
        labels.save_mask(dense / 'masks' / (frame_name(fid) + '.png'), labels.surface_validity(maps[fid]))
        Image.fromarray(maps[fid]).save(dense / 'labels' / f'f_{fid:06d}.png')
    report = {'engine': cfg['engine'], 'selection': selection, 'mask_revision': revision.name,
              'frame_ids': ids, 'view_index_to_frame': ids, 'config': cfg,
              'mask_transform': 'identity; PINHOLE camera and image dimensions verified',
              'depth_samples': {}, 'points': {}}
    if cfg['engine'] == 'openmvs':
        _openmvs_dense(ctx, dense, ids, maps, cfg)
    else:
        ctx.progress(.1, 'Computing geometric depth on original images')
        ctx.colmap('dense', 'patch_match_stereo', '--workspace_path', str(dense),
                   '--PatchMatchStereo.geom_consistency', '1', '--PatchMatchStereo.max_image_size', '-1')
        report['points']['before_boundary_unmasked'] = _fuse(ctx, dense, cfg, 'before_boundary.ply')
        for fid in ids:
            name = frame_name(fid) + '.geometric.bin'
            dp, npth = dense / 'stereo/depth_maps' / name, dense / 'stereo/normal_maps' / name
            if not dp.is_file() or not npth.is_file():
                raise ToolError(f'COLMAP did not produce geometric depth/normal maps for frame {fid}.')
            depth, normals = read_array(dp), read_array(npth)
            report['depth_samples'][str(fid)] = zero_boundary(depth, normals, maps[fid], cfg['boundary_px'])
            write_array(dp, depth)
            write_array(npth, normals)
        ctx.progress(.85, 'Fusing depth with surface-validity masks')
        report['points']['after_boundary_unmasked'] = _fuse(ctx, dense, cfg, 'after_boundary.ply')
        _fuse(ctx, dense, cfg, 'fused.ply', masked=True)
    try:
        cloud, vis = read_ply(dense / 'fused.ply'), read_vis(dense / 'fused.ply.vis')
        views = [(result.frame(fid).T_CO, result.K, labels.surface_validity(maps[fid])) for fid in ids]
        keep = source_support(cloud_xyz(cloud), vis, views)
    except (OSError, ValueError) as e:
        raise ToolError(f'Invalid dense cloud/source-view visibility: {e}') from e
    report['points'].update(after_masked_fusion=len(cloud), after_source_support=int(keep.sum()),
                            rejected_source_support=int((~keep).sum()))
    write_ply(dense / 'fused.ply', cloud[keep])
    write_vis(dense / 'fused.ply.vis', [v for v, k in zip(vis, keep) if k])
    report['runtime_s'] = time.monotonic() - start
    ctx.write_json('dense/report.json', report)
    ctx.update_job({'dense_points': int(keep.sum()), 'hh_dense': report})
    if keep.sum() < cfg['min_points']:
        raise ToolError(f"Too few handheld surface points after masks and source-view support: {keep.sum()} / {cfg['min_points']} required. Check overlap and object masks.")
    ctx.progress(1, f'Dense surface: {keep.sum()} supported points')


def _openmvs_dense(ctx, dense, ids, maps, cfg):
    """Experimental alternative; export source visibility back through InterfaceCOLMAP."""
    mvs = _fresh(Path(ctx.job_dir), 'mvs')
    for fid in ids:
        # OpenMVS replaces the image extension (f_000001.mask.png).
        labels.save_mask((dense / 'images' / frame_name(fid)).with_suffix('.mask.png'),
                         labels.dense_validity(maps[fid], cfg['boundary_px']))
    ctx.openmvs('dense', 'InterfaceCOLMAP', '-i', str(dense), '-o', 'scene.mvs',
                '--image-folder', str(dense / 'images'), '-w', str(mvs))
    ctx.openmvs('dense', 'DensifyPointCloud', '-i', 'scene.mvs', '-o', 'scene_dense.mvs',
                '--ignore-mask-label', '0', '--resolution-level', '0', '--max-threads', str(cfg['threads']),
                '--cuda-device', str(cfg['openmvs_cuda_device']), '--archive-type', '-1', '-w', str(mvs))
    from ..pipeline.stages import ply_vertex_count
    if not (mvs / 'scene_dense.ply').is_file() or not ply_vertex_count(mvs / 'scene_dense.ply'):
        raise ToolError('Too few OpenMVS surface points: masked densification produced no cloud. Check object masks and view overlap.')
    exported = mvs / 'colmap'
    exported.mkdir()
    ctx.openmvs('dense', 'InterfaceCOLMAP', '-i', 'scene_dense.mvs', '-o', str(exported),
                '--pointcloud-file', 'scene_dense.ply', '--force-points', '1', '--binary', '0', '-w', str(mvs))
    _normalize_openmvs_export(exported, dense, ids)


def _normalize_openmvs_export(exported, dense, ids):
    """Use explicitly identified tracks, independent of OpenMVS's dense/sparse
    export heuristic. Its dense .vis can contain image IDs rather than indices.
    --force-points exports ALL densified points with measured source image IDs;
    those tracks let us build an unambiguous canonical .vis at any cloud size.
    """
    model = read_model(exported / 'sparse')
    exported_ids = [parse_frame_name(im.name) for im in model.images.values()]
    if len(exported_ids) != len(ids) or set(exported_ids) != set(ids):
        raise ToolError('OpenMVS dense export changed the source-view set.')
    ordered = list(model.points.values())
    if not ordered:
        raise ToolError('Too few OpenMVS points: no densified points with source tracks were exported.')
    cloud = np.zeros(len(ordered), dtype=[(k, '<f4') for k in ('x', 'y', 'z')] +
                     [(k, 'u1') for k in ('red', 'green', 'blue')])
    by_id = {im.id: ids.index(parse_frame_name(im.name)) for im in model.images.values()}
    visibility = []
    for i, p in enumerate(ordered):
        for j, k in enumerate(('x', 'y', 'z')):
            cloud[k][i] = p.xyz[j]
        for j, k in enumerate(('red', 'green', 'blue')):
            cloud[k][i] = p.rgb[j]
        if any(int(v) not in by_id for v in p.image_ids):
            raise ToolError('OpenMVS dense export has invalid source visibility.')
        visibility.append(np.array([by_id[int(v)] for v in p.image_ids], np.uint32))
    write_ply(dense / 'fused.ply', cloud)
    write_vis(dense / 'fused.ply.vis', visibility)
