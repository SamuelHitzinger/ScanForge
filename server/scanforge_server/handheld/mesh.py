"""OpenMVS handheld surface and masked texture. Refinement/Poisson are disabled."""
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image

from ..pipeline.stages import _check_openmvs_import, ply_vertex_count
from ..pipeline.tools import ToolError
from . import labels
from .colmap_io import read_vis
from .dense import _fresh, tool_revisions
from .provenance import tracked


def import_dense(ctx, dense, mvs):
    expected = ply_vertex_count(dense / 'fused.ply')
    if not expected or len(read_vis(dense / 'fused.ply.vis')) != expected:
        raise ToolError('OpenMVS needs a nonempty dense cloud and matching source visibility.')
    ctx.openmvs('mesh', 'InterfaceCOLMAP', '-i', str(dense), '-o', str(mvs / 'scene.mvs'),
                '--image-folder', str(dense / 'images'), '-w', str(mvs))
    _check_openmvs_import(ctx, mvs, expected)
    # The static helper tolerates absent logs. Handheld fails closed, and checks
    # the actual dense import line, not the sparse model's point count.
    logs = sorted(mvs.glob('InterfaceCOLMAP*.log'), key=lambda p: p.stat().st_mtime_ns)
    text = logs[-1].read_text(encoding='utf-8', errors='replace') if logs else ''
    counts = [int(x) for x in re.findall(r'(\d+) dense points', text)]
    if expected not in counts or not (mvs / 'scene.mvs').is_file():
        raise ToolError(f'OpenMVS dense import could not be verified ({expected} expected points); see InterfaceCOLMAP log.')


def remove_empty_texture_faces(path):
    """OpenMVS's uncovered patch has three IDENTICAL UVs per face.

    Replace that sentinel with an actual untextured OBJ material (no map_Kd),
    keeping all geometry and face order. Do not classify by colour: a measured
    black surface is still measured. A collapsed chart carries no image area.
    """
    path = Path(path)
    lines = path.read_text(encoding='utf-8').splitlines()
    uv, out, material, emitted, count = [], [], None, None, 0
    mtl = None
    for line in lines:
        fields = line.split()
        if not fields:
            out.append(line)
            continue
        if fields[0] == 'vt':
            uv.append(tuple(map(float, fields[1:3])))
        elif fields[0] == 'mtllib':
            mtl = path.parent / fields[1]
        elif fields[0] == 'usemtl':
            material = fields[1]
            continue
        elif fields[0] == 'f':
            refs = [f.split('/') for f in fields[1:]]
            coords = [uv[int(f[1]) - 1] for f in refs if len(f) > 1 and f[1]]
            empty = len(coords) == len(refs) and len(set(coords)) == 1
            wanted = 'scanforge_untextured' if empty else material
            if wanted and wanted != emitted:
                out.append('usemtl ' + wanted)
                emitted = wanted
            if empty:
                count += 1
                line = 'f ' + ' '.join(f[0] + ('//' + f[2] if len(f) > 2 and f[2] else '') for f in refs)
        out.append(line)
    if count:
        if mtl is None or not mtl.resolve().is_relative_to(path.parent.resolve()):
            raise ToolError('TextureMesh OBJ has no safe material library for untextured faces.')
        with mtl.open('a', encoding='utf-8') as f:
            f.write('\nnewmtl scanforge_untextured\nKd 0.5 0.5 0.5\nKa 0 0 0\nKs 0 0 0\nillum 1\n')
        path.write_text('\n'.join(out) + '\n', encoding='utf-8')
    return count


def texture(ctx, mvs, surface, output='scene_textured.obj', *, strip_empty=True):
    ctx.openmvs('mesh', 'TextureMesh', '-i', 'scene.mvs', '-m', surface, '-o', output,
                '--export-type', 'obj', '--ignore-mask-label', '0',
                '--resolution-level', '0', '--close-holes', '0',
                '--empty-color', '0', '--sharpness-weight', '0',
                '--max-threads', str(ctx.job.get('hh_dense_threads', 8)), '-w', str(mvs))
    if not (mvs / output).is_file():
        raise ToolError('TextureMesh did not publish the requested OBJ.')
    return remove_empty_texture_faces(mvs / output) if strip_empty else 0


@tracked(inputs=('dense',), outputs=('mesh.json', 'mvs'), model_revisions=tool_revisions,
         config=lambda ctx: {'hh_dense_threads': ctx.job.get('hh_dense_threads', 8)})
def st_mesh(ctx):
    start = time.monotonic()
    root = Path(ctx.job_dir)
    dense = root / 'dense'
    report = ctx.read_json('dense/report.json', {})
    ids = report.get('frame_ids', [])
    if not ids:
        raise ToolError('Handheld mesh needs dense/report.json with its selected views and mask revision.')
    # Keep masks in mvs-owned images: meshing must not mutate dense provenance.
    mvs = _fresh(root, 'mvs')
    import shutil
    workspace = mvs / 'workspace'
    workspace.mkdir()
    shutil.copytree(dense / 'sparse', workspace / 'sparse')
    shutil.copytree(dense / 'images', workspace / 'images')
    for name in ('fused.ply', 'fused.ply.vis'):
        shutil.copy2(dense / name, workspace / name)
    for fid in ids:
        with Image.open(dense / 'labels' / f'f_{fid:06d}.png') as im:
            valid = labels.surface_validity(np.array(im))
        labels.save_mask(workspace / 'images' / f'f_{fid:06d}.mask.png', valid)
    try:
        ctx.progress(.02, 'Importing the supported dense surface')
        import_dense(ctx, workspace, mvs)
        ctx.progress(.15, 'Building the object surface')
        # Graph-cut can bridge unobserved grip regions even without hole filling.
        # Prune edges above 5x the mesh's 95th-percentile edge length (OpenMVS's
        # scale-invariant spurious filter); its default 20 leaves those bridges.
        ctx.openmvs('mesh', 'ReconstructMesh', '-i', 'scene.mvs', '-o', 'scene_mesh.ply',
                    '--close-holes', '0', '--remove-spurious', '5',
                    '--max-threads', str(ctx.job.get('hh_dense_threads', 8)), '-w', str(mvs))
        if not (mvs / 'scene_mesh.ply').is_file():
            raise ToolError('ReconstructMesh did not publish a surface.')
        ctx.progress(.7, 'Texturing from valid object pixels')
        untextured = texture(ctx, mvs, 'scene_mesh.ply')
    except ToolError as e:
        raise ToolError(f'Handheld OpenMVS meshing failed: {e}. Poisson fallback and RefineMesh are disabled.') from e
    ctx.write_json('mesh.json', {'engine': 'openmvs', 'surface': 'scene_mesh.ply',
                                'textured': 'mvs/scene_textured.obj',
                                'notes': ['RefineMesh disabled; Poisson fallback disabled; hole closing disabled.',
                                          'Conservative long-edge/component pruning: OpenMVS remove-spurious=5; unsupported spans may remain open.',
                                          'Texture uses surface-validity masks, ignore-mask-label=0; uncovered faces have no texture assignment.',
                                          'surface is relative to mvs/; textured is relative to job directory.'],
                                'untextured_faces': untextured, 'runtime_s': time.monotonic() - start})
    ctx.progress(1, 'Object surface and masked texture ready')
