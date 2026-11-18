import sys, numpy as np, json
from pathlib import Path
import proto
from scanforge_server.handheld.recon.attitude import quaternion_matrix
bp, rp = sys.argv[1], sys.argv[2]
b = proto.Bundle.load(Path(bp))
fr = {f['id']: f for f in b.depth_frames()}
z = np.load(rp)
ids = z['frame_ids']; T = z['T_CO']; o = np.argsort(ids); ids, T = ids[o], T[o]
# SfM vs gyro relative rotation, consecutive selected views
C = proto.C
errs = []
for a, bb, i, j in zip(T[:-1], T[1:], ids[:-1], ids[1:]):
    if i not in fr or j not in fr: errs.append(np.nan); continue
    Ri = quaternion_matrix(b.frame_attitude(fr[i])) @ C.T; Rj = quaternion_matrix(b.frame_attitude(fr[j])) @ C.T
    rel_g = Rj.T @ Ri            # cam_i -> cam_j via gyro
    rel_s = bb[:3, :3] @ a[:3, :3].T  # obj->cam_j * cam_i->obj
    e = rel_g.T @ rel_s; errs.append(np.degrees(np.arccos(np.clip((np.trace(e) - 1) / 2, -1, 1))))
errs = np.array(errs)
print('sfm vs gyro rel rot deg: median %.2f p90 %.2f max %.1f n>5: %d of %d' % (np.nanmedian(errs), np.nanpercentile(errs, 90), np.nanmax(errs), np.sum(errs > 5), len(errs)))
print('ids where >5:', ids[1:][errs > 5][:20])
