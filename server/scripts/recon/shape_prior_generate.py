"""Hunyuan3D-Omni point-conditioned generation for the reconstruction's shape prior (recon/prior.py).

Runs in the prior's OWN environment (install_shape_prior.sh), never in the server's: it imports only the model's code.

    python shape_prior_generate.py --root ROOT --work DIR [--seed 1234] [--steps 50] [--octree 512] [--guidance 4.5]

Reads DIR/condition.png (RGBA photo) and DIR/points.npy (N x 3, already in the model's normalised, upright frame),
writes DIR/gen_normalised.ply (same frame) and DIR/generate.json (timings, GPU memory). The weights are loaded from
ROOT/weights/tencent/Hunyuan3D-Omni as a local path, so nothing is downloaded.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--octree", type=int, default=512)
    ap.add_argument("--guidance", type=float, default=4.5)
    a = ap.parse_args()
    root, work = Path(a.root), Path(a.work)
    sys.path.insert(0, str(root / "Hunyuan3D-Omni"))
    import numpy as np
    import torch
    import trimesh
    from hy3dshape.pipelines import Hunyuan3DOmniSiTFlowMatchingPipeline

    t0 = time.time()
    # fast_decode (passed to the call too: __call__ resets vae.fast_decode to its own argument) extracts the surface hierarchically instead of querying all 512^3 grid points: 7 s instead of
    # 88-98 s for the decode, with the same faces and every vertex within 1e-6 (normalised units) of the full
    # decode on fixture_b's prior (2026-12-05, experiments/speedup-20261203/decode_ab).
    pipe = Hunyuan3DOmniSiTFlowMatchingPipeline.from_pretrained(str(root / "weights" / "tencent" / "Hunyuan3D-Omni"),
                                                                fast_decode=True)
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    points = torch.as_tensor(np.load(work / "points.npy"), dtype=torch.float32)[None].to(pipe.device).to(pipe.dtype)
    result = pipe(image=str(work / "condition.png"), point=points, num_inference_steps=a.steps,
                  octree_resolution=a.octree, mc_level=0, guidance_scale=a.guidance, fast_decode=True,
                  generator=torch.Generator("cuda").manual_seed(a.seed))
    g = result["shapes"][0][0]
    v = np.asarray(g.vertices if hasattr(g, "vertices") else g.mesh_v)
    f = np.asarray(g.faces if hasattr(g, "faces") else g.mesh_f)
    trimesh.Trimesh(v, f, process=False).export(work / "gen_normalised.ply")
    (work / "generate.json").write_text(json.dumps({
        "load_s": round(load_s, 1), "generate_s": round(time.time() - t0, 1), "seed": a.seed, "steps": a.steps,
        "octree": a.octree, "guidance": a.guidance, "fast_decode": True, "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "vertices": int(len(v))}))


if __name__ == "__main__":
    main()
