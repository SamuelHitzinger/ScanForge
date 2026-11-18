"""Check actual Swift BRIEF descriptor recall; PnP remains an offline comparator."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def main(args):
    cv2.setNumThreads(1)
    frames = [json.loads(x) for x in args.features.read_text().splitlines()]
    K = np.array(json.loads((args.packed / 'frames.json').read_text())['K_rgb']).reshape(3, 3)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    links = []
    for f in frames:
        f['d'] = np.array([x['words'] for x in f['features']], dtype='<u8').view(np.uint8).reshape(-1, 32)
        f['xy'] = np.array([x['xy'] for x in f['features']], dtype=float)
        f['xyz'] = np.array([x['xyz'] for x in f['features']], dtype=float)
    for i, b in enumerate(frames):
        for a in frames[:i]:
            if b['time'] - a['time'] < 2 or min(len(a['d']), len(b['d'])) < 12:
                continue
            m = matcher.knnMatch(b['d'], a['d'], k=2)
            back = {x.queryIdx: x.trainIdx for x in matcher.match(a['d'], b['d'])}
            pairs = [(x.trainIdx, x.queryIdx) for x, y in m
                     if x.distance <= 70 and x.distance < .75*y.distance and back[x.trainIdx] == x.queryIdx]
            if len(pairs) < 12:
                continue
            ia, ib = np.array(pairs).T
            A, B = a['xyz'][ia], b['xyz'][ib]
            ok, r, t, sel = cv2.solvePnPRansac(A, b['xy'][ib], K, None, iterationsCount=300,
                                               reprojectionError=1.5, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
            if not ok or sel is None or len(sel) < 12:
                continue
            s = sel[:, 0]
            R = cv2.Rodrigues(r)[0]
            err = np.linalg.norm(A @ R.T + t.ravel() - B, axis=1)
            s = s[err[s] < .015]
            if len(s) < 12 or len(s) < .5*len(pairs):
                continue
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, t.ravel()
            links.append(dict(a=a['id'], b=b['id'], dt_s=b['time']-a['time'], inliers=len(s), T_BA=T.tolist()))
    args.output.write_text(json.dumps(dict(links=links), indent=2))
    print(json.dumps(dict(frames=len(frames), median_features=float(np.median([len(f['d']) for f in frames])),
                          links=len(links), long_links=sum(r['dt_s'] > 10 for r in links))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['features', 'packed', 'output']:
        p.add_argument(name, type=Path)
    main(p.parse_args())
