"""Independent object-mounted ArUco reference and mandatory board exclusion.

Common calibrated PINHOLE images only. The board coordinate system is the reference
object frame; E1 fits its one calibration similarity. For poorly detected frames a manual
board-region annotation is required before processing: do not assume invisible == absent.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..labels import mark_region_uncertain
from ..provenance import atomic_json, sha256


def make_board(*, columns=3, rows=2, marker_length_m=.02, separation_m=.005,
               dictionary_id=cv2.aruco.DICT_4X4_50):
    return cv2.aruco.GridBoard((columns, rows), marker_length_m, separation_m,
                               cv2.aruco.getPredefinedDictionary(dictionary_id))


def reference_pose(image, K, board, *, min_markers=3, min_marker_area_px=64.,
                   max_reprojection_px=1., margin_px=4):
    image = np.asarray(image)
    K = np.asarray(K, float).reshape(3, 3)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    detector = cv2.aruco.ArucoDetector(board.getDictionary(), cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    empty = {'valid': False, 'T_CO': None, 'region': None, 'markers': 0}
    if ids is None:
        return {**empty, 'reason': 'No board markers detected; exclusion annotation required'}
    board_ids = set(int(i) for i in board.getIds())
    keep = [i for i, marker in enumerate(ids.ravel()) if int(marker) in board_ids
            and abs(cv2.contourArea(corners[i])) >= min_marker_area_px]
    if len(keep) < min_markers:
        return {**empty, 'markers': len(keep), 'reason': 'Poorly visible board; exclusion annotation required'}
    obj, pixels = board.matchImagePoints([corners[i] for i in keep], ids[keep])
    ok, rv, tv = cv2.solvePnP(obj, pixels, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or tv[2, 0] <= 0:
        return {**empty, 'reason': 'PnP failed'}
    projected = cv2.projectPoints(obj, rv, tv, K, None)[0]
    error = float(np.sqrt(np.mean(np.sum((projected-pixels)**2, axis=-1))))
    R = cv2.Rodrigues(rv)[0]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, tv.ravel()
    # Project the entire board envelope, including undetected marker cells and white gaps.
    points = np.concatenate(board.getObjPoints())
    hull = cv2.convexHull(points[:, :2].astype(np.float32)).reshape(-1, 2)
    outline = np.column_stack([hull, np.zeros(len(hull))])
    polygon = cv2.projectPoints(outline, rv, tv, K, None)[0].reshape(-1, 2)
    region = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(region, np.rint(polygon).astype(np.int32), 1)
    if margin_px:
        region = cv2.dilate(region, np.ones((2*margin_px+1,)*2, np.uint8))
    valid = error <= max_reprojection_px
    return {'valid': valid, 'T_CO': T.ravel().tolist() if valid else None,
            'markers': len(keep), 'reprojection_px': error,
            'region': region.astype(bool) if valid else None,
            'reason': None if valid else 'Poor reference reprojection; exclusion annotation required'}


def exclude_board(rgb, labels, depth, region):
    """Erase marker appearance BEFORE identity feature extraction; exclude all geometry.

    Depth must already share the common image grid (or call on its mapped board region).
    Call for working and tracking images. Never feed the unmodified RGB to an identity model.
    """
    if region is None:
        raise ValueError('Board exclusion region required even when reference pose is unavailable')
    region = np.asarray(region, bool)
    if region.shape != np.asarray(rgb).shape[:2] or region.shape != np.asarray(depth).shape:
        raise ValueError('RGB, labels, depth and board region must share the common camera grid')
    clean, z = np.array(rgb, copy=True), np.array(depth, copy=True)
    clean[region], z[region] = 0, 0
    return clean, mark_region_uncertain(labels, region), z


def prepare_frames(manifest_path, out):
    """Prepare common-camera real frames BEFORE running identity/reconstruction.

    Manifest: {camera:{width,height,K}, board:{make_board kwargs}, frames:[{id,rgb,
    labels,depth,exclusion_region?}]}. Paths relative to manifest; depth is NPY z metres
    on the RGB grid. Detection uses original RGB ONLY for independent reference poses.
    All downstream inputs are emitted under out; exclusion PNG is also retained so a
    later segmentation pass must reapply mark_region_uncertain to the new labels.
    Missing board detection requires an explicit annotation, never an empty guessed mask.
    """
    manifest_path, out = Path(manifest_path).resolve(), Path(out).resolve()
    spec = json.loads(manifest_path.read_text(encoding='utf-8'))
    camera, board = spec['camera'], make_board(**spec.get('board', {}))
    shape = (camera['height'], camera['width'])
    frames, source_hashes, seen = [], {}, set()
    for row in spec['frames']:
        fid = row['id']
        if type(fid) is not int or fid < 0 or fid in seen:
            raise ValueError('Unique nonnegative frame ids required')
        seen.add(fid)
        sources = {key: (manifest_path.parent/row[key]).resolve()
                   for key in ('rgb','labels','depth','exclusion_region') if key in row}
        if any(p.is_relative_to(out) for p in sources.values()):
            raise ValueError('Prepared outputs must not contain/overwrite source inputs')
        source_hashes.update({str(p):sha256(p) for p in sources.values()})
        image = cv2.imread(str(sources['rgb']), cv2.IMREAD_COLOR)
        lab = cv2.imread(str(sources['labels']), cv2.IMREAD_GRAYSCALE)
        if image is None or lab is None or image.shape[:2] != shape or lab.shape != shape:
            raise ValueError('All real inputs must match the common camera dimensions')
        rgb, depth = cv2.cvtColor(image, cv2.COLOR_BGR2RGB), np.load(sources['depth'], allow_pickle=False)
        reference = reference_pose(rgb, camera['K'], board, **spec.get('visibility', {}))
        region = reference.pop('region')
        origin = 'detected_board_envelope'
        if 'exclusion_region' in sources:
            annotated = cv2.imread(str(sources['exclusion_region']), cv2.IMREAD_GRAYSCALE)
            if annotated is None or annotated.shape != shape:
                raise ValueError('Board annotation must match the common camera')
            region = annotated > 0 if region is None else region | (annotated > 0)
            origin = 'annotation' if not reference['valid'] else 'detected_and_annotated'
        clean, lab, z = exclude_board(rgb, lab, depth, region)
        for sub in ('rgb','labels','depth','board_regions'):
            (out/sub).mkdir(parents=True, exist_ok=True)
        stem = f'f_{fid:06d}'
        for sub, array in (('rgb',cv2.cvtColor(clean,cv2.COLOR_RGB2BGR)), ('labels',lab),
                           ('board_regions',np.asarray(region,np.uint8)*255)):
            if not cv2.imwrite(str(out/sub/(stem+'.png')), array):
                raise OSError(f'Could not write {sub} frame {fid}')
        np.save(out/'depth'/(stem+'.npy'), z)
        frames.append({'id': fid, **reference, 'exclusion_source': origin,
                       'rgb': f'rgb/{stem}.png', 'labels': f'labels/{stem}.png',
                       'depth': f'depth/{stem}.npy', 'board_region': f'board_regions/{stem}.png'})
    report = {'format':'scanforge-aruco-reference', 'version':1, 'camera':camera,
              'board':spec.get('board',{}), 'frames':frames, 'source_sha256':source_hashes,
              'reference_share':sum(r['valid'] for r in frames)/len(frames) if frames else 0.,
              'downstream_policy':'Use only prepared RGB/depth for identity/reconstruction. '
                  'Reapply board_regions as UNCERTAIN after every mask revision, at each resolution.'}
    atomic_json(out/'reference.json', report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    prepare_frames(a.manifest, a.out)
    print(a.out/'reference.json')


if __name__ == '__main__':
    main()
