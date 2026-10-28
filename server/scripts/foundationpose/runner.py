"""Container-only model-based runner for the pinned upstream FoundationPose."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path('/opt/FoundationPose')


def environment():
    import torch
    import nvdiffrast.torch as dr
    from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
    import mycpp
    assert torch.cuda.is_available(), 'CUDA is unavailable'
    capability = torch.cuda.get_device_capability()
    assert capability >= (12, 0), f'expected sm_120-class device, got {capability}'
    v = torch.ones((16, 16), device='cuda')
    assert float((v @ v).sum()) == 4096
    ctx = dr.RasterizeCudaContext()
    pos = torch.tensor([[[-.5, -.5, 0, 1], [.5, -.5, 0, 1], [0, .5, 0, 1]]], device='cuda', dtype=torch.float32)
    tri = torch.tensor([[0, 1, 2]], device='cuda', dtype=torch.int32)
    raster, _ = dr.rasterize(ctx, pos, tri, resolution=[16, 16])
    assert int((raster[..., 3] > 0).sum()) > 0
    scorer, refiner = ScorePredictor(), PoseRefinePredictor()
    torch.cuda.synchronize()
    weights = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (ROOT/'weights').rglob('*') if p.is_file()}
    assert weights, 'weights missing'
    return {'ok': True, 'upstream_commit': (ROOT/'SCANFORGE_COMMIT').read_text().strip(),
            'torch': torch.__version__, 'cuda': torch.version.cuda, 'capability': list(capability),
            'gpu': torch.cuda.get_device_name(), 'weights': weights}, (FoundationPose, scorer, refiner, ctx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    report, objects = environment()
    if args.probe:
        print('SCANFORGE_PROBE='+json.dumps(report))
        return
    import torch
    import trimesh
    Estimator, scorer, refiner, ctx = objects
    root = args.job
    manifest = json.loads((root/'input.json').read_text())
    assert manifest['upstream_commit'] == report['upstream_commit']
    mesh = trimesh.load(root/'model.ply', force='mesh', process=False)
    estimator = Estimator(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                          scorer=scorer, refiner=refiner, debug=0, debug_dir=str(root/'debug'), glctx=ctx)
    output = []
    for row in manifest['frames']:
        with np.load(root/row['file'], allow_pickle=False) as frame:
            pose = estimator.register(K=frame['K'], rgb=frame['rgb'], depth=frame['depth'],
                                      ob_mask=frame['mask'], iteration=manifest['iterations'])
        output.append({'id': row['id'], 'T_CO': np.asarray(pose).reshape(-1).tolist()})
    torch.cuda.synchronize()
    (root/'result.json').write_text(json.dumps({'upstream_commit': report['upstream_commit'], 'frames': output,
                                               'runtime': {'elapsed_s': time.monotonic()-start,
                                                           'peak_cuda_bytes': torch.cuda.max_memory_allocated()}}))


if __name__ == '__main__':
    main()
