"""Where does the reconstruction differ from the ground truth? Compares extents in the GT frame
and lists GT regions farther than 1 mm from the reconstruction."""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanforge_server.pipeline.colmap_model import read_model  # noqa: E402
from scanforge_server.pipeline.scale import umeyama  # noqa: E402

job, synth = Path(sys.argv[1]), Path(sys.argv[2])
model = read_model(job / "colmap" / "txt")
cams = {c["name"]: np.array(c["camera_to_world"])[:3, 3] for c in json.loads((synth / "cameras.json").read_text())["cameras"]}
meta = json.loads((job / "image_meta.json").read_text())
src = np.array([im.center for im in model.images.values()])
dst = np.array([cams[meta[im.name]["source"]] for im in model.images.values()])
s, R, t = umeyama(src, dst)
for label, path in (("final mesh", job / json.loads((job / "mesh.json").read_text())["textured"]),
                    ("raw mesh", job / "mvs" / "scene_mesh.ply"), ("masked cloud", job / "dense" / "fused.ply"),
                    ("unmasked cloud", job / "dense" / "fused_full.ply")):
    if not path.exists():
        continue
    g = trimesh.load(path, process=False)
    v = (s * (R @ np.asarray(g.vertices).T)).T + t
    keep = v[:, 2] > 0.002  # ignore table
    v = v[keep]
    print(f"{label:15s} x {v[:,0].min()*1000:7.1f}..{v[:,0].max()*1000:6.1f}  y {v[:,1].min()*1000:6.1f}..{v[:,1].max()*1000:6.1f}"
          f"  z ..{v[:,2].max()*1000:5.1f} mm  ({len(v)} pts)")
gt = trimesh.load(synth / "gt_mug.ply", process=False)
print(f"{'ground truth':15s} x {gt.vertices[:,0].min()*1000:7.1f}..{gt.vertices[:,0].max()*1000:6.1f}  y {gt.vertices[:,1].min()*1000:6.1f}..{gt.vertices[:,1].max()*1000:6.1f}  z ..{gt.vertices[:,2].max()*1000:5.1f}")
rec = trimesh.load(job / json.loads((job / "mesh.json").read_text())["textured"], force="mesh", process=False)
rv = (s * (R @ np.asarray(rec.vertices).T)).T + t
gp, _ = trimesh.sample.sample_surface_even(gt, 100000, seed=2)
gp = gp[gp[:, 2] > 0.001]
d = cKDTree(rv).query(gp)[0] * 1000
far = gp[d > 1.0]
print(f"GT samples > 1 mm from reconstruction: {len(far)} / {len(gp)}")
if len(far):
    print("  x range", far[:, 0].min() * 1000, far[:, 0].max() * 1000, " z range", far[:, 2].min() * 1000, far[:, 2].max() * 1000)
