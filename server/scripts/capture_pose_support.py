"""Bounded CPU diagnostic on build14's existing 48-image selection, never tracking.

Run with server Python -B, --research ORIGINAL_RESEARCH --out NEW_DIRECTORY.
Only eight preselected adjacent pairs/run are fitted. No pose chain, fusion, GPU,
production jobs, rejected-depth restoration or global pose-coverage claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import scipy
from scipy.spatial import cKDTree
from scanforge_server.handheld import adapter
from scanforge_server.handheld import bundle as bundle_module, capture_cadence as cadence_module
from scanforge_server.handheld.bundle import Bundle
from scanforge_server.handheld.capture_calibration import CalibrationResolver, depth_rays, rgb_K, lut_from_spec, lens_spec
from scanforge_server.handheld.capture_cadence import capture_cadence

cv2.setNumThreads(2)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024*1024):
            h.update(block)
    return h.hexdigest()


def inventory(path):
    return {p.relative_to(path).as_posix(): sha(p) for p in sorted(path.rglob('*')) if p.is_file()}


def summary(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return dict(n=len(v), median=float(np.median(v)) if len(v) else None,
                p90=float(np.percentile(v, 90)) if len(v) else None, maximum=float(v.max()) if len(v) else None)


def pnp(xyz, target_normalized, focal):
    """Pair-relative hypothesis with every fourth match withheld from fitting."""
    if len(xyz) < 20:
        return dict(status='insufficient_depth_matches', correspondences=len(xyz)), None
    test = np.arange(len(xyz)) % 4 == 0
    cv2.setRNGSeed(29)
    ok, rv, tv, inliers = cv2.solvePnPRansac(xyz[~test], target_normalized[~test], np.eye(3), None,
        iterationsCount=500, reprojectionError=4/focal, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None:
        return dict(status='fit_unavailable', correspondences=len(xyz)), None
    R = cv2.Rodrigues(rv)[0]
    transformed = xyz @ R.T + tv.ravel()
    prediction = transformed[:, :2]/transformed[:, 2:]
    error = np.linalg.norm(prediction-target_normalized, axis=1)*focal
    singular = np.linalg.svd(xyz-xyz.mean(axis=0), compute_uv=False)
    report = dict(status='local_hypothesis_only', correspondences=len(xyz), training=len(xyz)-int(test.sum()),
        held_out=int(test.sum()), ransac_training_inliers=len(inliers),
        held_out_error_common_native_px=summary(error[test]), all_error_common_native_px=summary(error),
        positive_z_fraction=float((transformed[:, 2] > 0).mean()),
        centered_3d_singular_values_m=singular.tolist(), smallest_to_largest_3d_singular_ratio=float(singular[-1]/singular[0]),
        near_planar_warning=bool(singular[-1]/singular[0] < .02),
        rotation_degrees=float(np.linalg.norm(rv)*180/np.pi), translation_norm_mm=float(np.linalg.norm(tv)*1000))
    return report, (R, tv.ravel())


def compare_pair(first, second, ids, rows, rejections):
    report = dict(ids=ids, dt_s=rows[ids[1]]['t_rgb']-rows[ids[0]]['t_rgb'],
        mask_QA_exclusions={str(i): rejections[str(i)] for i in ids if str(i) in rejections},
        features=[len(first['raw']), len(second['raw'])],
        timestamp_paired_depth_frame_ids=[first['depth_frame_id'], second['depth_frame_id']],
        depth_supported_feature_counts=[int(np.isfinite(f['xyz']).all(axis=1).sum()) for f in (first,second)])
    report['RGB_lens_sources'] = [first['lens_source'], second['lens_source']]
    if report['dt_s'] <= 0 or report['dt_s'] > .2:
        report['status'] = 'temporal_boundary_not_fitted'; return report
    d0, d1 = first['descriptors'], second['descriptors']
    if d0 is None or d1 is None or min(len(d0), len(d1)) < 2:
        report['status'] = 'insufficient_features'; return report
    forward = {m[0].queryIdx: m[0].trainIdx for m in cv2.BFMatcher().knnMatch(d0, d1, k=2)
               if len(m) == 2 and m[0].distance < .75*m[1].distance}
    backward = {m[0].queryIdx: m[0].trainIdx for m in cv2.BFMatcher().knnMatch(d1, d0, k=2)
                if len(m) == 2 and m[0].distance < .75*m[1].distance}
    matches = [(i,j) for i,j in sorted(forward.items()) if backward.get(j) == i]
    report['mutual_ratio_matches'] = len(matches)
    if len(matches) < 8:
        report['status'] = 'insufficient_matches'; return report
    ii, jj = np.asarray(matches).T
    n0, n1 = first['normalized'][ii], second['normalized'][jj]
    focal = (first['focal']+second['focal'])/2
    cv2.setRNGSeed(29)
    E, ein = cv2.findEssentialMat(n0, n1, np.eye(3), method=cv2.RANSAC, prob=.999, threshold=1.5/focal)
    if E is not None and E.shape == (3,3) and ein is not None:
        report['essential_ransac_inliers'] = int(ein.sum())
        count, _, _, _ = cv2.recoverPose(E, n0, n1, np.eye(3), mask=ein.copy())
        report['essential_cheirality_inliers'] = int(count)
    cv2.setRNGSeed(29)
    H, hin = cv2.findHomography(n0*focal, n1*focal, cv2.RANSAC, 2.)
    report['homography_inliers'] = int(hin.sum()) if H is not None else None
    report['median_image_displacement_px'] = float(np.median(np.linalg.norm(first['raw'][ii]-second['raw'][jj], axis=1)))
    valid = np.isfinite(first['xyz'][ii]).all(axis=1) & np.isfinite(second['xyz'][jj]).all(axis=1)
    report['both_depth_supported_matches'] = int(valid.sum())
    if not valid.any():
        report['status'] = 'no_joint_depth_support'; return report
    x0, x1 = first['xyz'][ii[valid]], second['xyz'][jj[valid]]
    a, Ta = pnp(x0, n1[valid], focal)
    b, Tb = pnp(x1, n0[valid], focal)
    report.update(forward=a, reverse=b, status='local_diagnostic_only')
    if Ta is not None:
        R, t = Ta
        report['cross_depth_3d_residual_mm'] = summary(np.linalg.norm(x0@R.T+t-x1, axis=1)*1000)
        roi = first['roi']
        cells = np.floor((first['raw'][ii[valid]]-roi[:2])/(roi[2:]-roi[:2])*4).astype(int)
        report['source_4x4_ROI_cells'] = len(np.unique(np.clip(cells,0,3), axis=0))
        if Tb is not None:
            RR = Tb[0]@R
            report['bidirectional_rotation_closure_degrees'] = float(np.linalg.norm(cv2.Rodrigues(RR)[0])*180/np.pi)
            report['bidirectional_translation_closure_mm'] = float(np.linalg.norm(Tb[0]@t+Tb[1])*1000)
    return report


def features(image, row, bundle, resolver, make_mask):
    mask = cv2.erode(make_mask(image, row['roi']), np.ones((25,25), np.uint8))
    keys, desc = cv2.SIFT_create(nfeatures=1200).detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask)
    raw = np.asarray([k.pt for k in keys], float).reshape(-1,2)
    size = image.shape[1::-1]
    K = rgb_K(row, bundle.calibration, size)
    cal, lens_source = resolver.rgb_calibration(row)
    lens = lut_from_spec(lens_spec(cal, size))
    rect = lens.map_grid(raw, size, inverse=True) if lens else raw
    rays = np.c_[rect, np.ones(len(rect))]@np.linalg.inv(K).T
    xyz = np.full((len(raw),3), np.nan)
    pair = resolver.depth_for_rgb(row)
    if pair:
        depth = bundle.depth(pair); h,w = depth.shape
        resolved = resolver.depth(resolver.rows[pair['frame_id']], (w,h))
        yy,xx = np.indices(depth.shape)
        drays = depth_rays(np.c_[xx.ravel(),yy.ravel()], (w,h), resolved)
        uv = drays@K.T; uv = uv[:,:2]/uv[:,2:]
        if lens:
            uv = lens.map_grid(uv, size)
        distance, indices = cKDTree(uv).query(raw)
        # Original nearest sample, never interpolation or restoration. Reject local depth
        # discontinuities so the duck silhouette/background cannot create false support.
        for i, (delta,j) in enumerate(zip(distance,indices)):
            y,x = divmod(int(j),w)
            patch = depth[max(0,y-1):min(h,y+2), max(0,x-1):min(w,x+2)]
            if (delta <= 4.5 and np.isfinite(patch).all() and (patch > 0).all()
                    and float(patch.max()-patch.min()) <= .01):
                xyz[i] = drays[j]*depth[y,x]
    return dict(raw=raw, normalized=rays[:,:2], descriptors=desc, xyz=xyz, focal=float((K[0,0]+K[1,1])/2),
                depth_frame_id=pair['frame_id'] if pair else None,
                lens_source=lens_source,
                roi=np.asarray(row['roi'])*[size[0],size[1],size[0],size[1]])


def run(research, output):
    if output.exists() or research == output or output.is_relative_to(research):
        raise ValueError('Choose a NEW output outside preserved research')
    if not research.is_dir():
        raise ValueError('Missing original research')
    sources = {name: research.parent/f'2026-11-08-{suffix}' for name,suffix in [('baseline','baseline'),('cap8','cap8')]}
    if any(output.is_relative_to(p) for p in sources.values()):
        raise ValueError('Output must be outside original capture parents')
    before = {name: inventory(p) for name,p in {**sources,'research':research}.items()}
    output.mkdir(parents=True, exist_ok=False)
    (output/'preservation_before.json').write_text(json.dumps(before,indent=2))
    selected = json.loads((research/'metrics.json').read_text())
    comparison = json.loads((research/'comparison.json').read_text())
    sys.path.insert(0,str(research))
    from object_depth_analysis import make_mask  # Reuse exact original appearance proxy; no run() call.
    started = time.perf_counter()
    result = dict(version='build14-calibrated-local-pose-support-v2', runtime=dict(python=platform.python_version(),
        opencv=cv2.__version__, numpy=np.__version__, scipy=scipy.__version__, cpu_threads=2), recordings={},
        parameters=dict(images_per_recording=48, pairs_per_recording=8, features=1200, ratio=.75,
            mutual_matches=True, core_erosion_native_px=12, nearest_original_depth_px=4.5, local_depth_span_m=.01,
            pnp='EPNP_RANSAC_500_.999_4_common_native_px; every_fourth_match_withheld', seed=29),
        interpretation='Local calibrated pair hypotheses only. No global pose gauge/chain/refinement or pose coverage measurement.',
        limitations=['Selection reuses low-flow adjacent pairs; unrepresentative of full route, gaps and occluded tail.',
            'Appearance proxy and QA exclusions reused exactly; no ground truth segmentation.',
            'RGB corner origin and borrowing associated depth lens map remain experimental.',
            'PnP uses recorded processed depth and same-view feature matches; held-out matches are not independent frames.',
            'Near-planarity, small motion, texture, focus, gain/ISP and depth footprint can mask bad or ambiguous motion.',
            'No historical reconstruction/rejected samples were read or restored; no production writes or GPU.'])
    for name,parent in sources.items():
        bundle = Bundle.load(next((parent/'recording').iterdir())); resolver = CalibrationResolver(bundle)
        verification = bundle.verify(decode_depth=False)
        if not verification['ok']:
            raise ValueError(verification['errors'])
        config = selected['recordings'][name]
        wanted = {s['id'] for s in config['samples']}
        if len(wanted) != 48 or len(config['adjacent_pairs']) != 8:
            raise ValueError('Unexpected original selection; refuse expanding scope')
        rows = {f['id']:f for f in bundle.frames}
        store = {}
        for fid,image in adapter.decode_rgb(bundle):
            if fid in wanted:
                store[fid] = features(image,rows[fid],bundle,resolver,make_mask)
        if set(store) != wanted:
            raise ValueError('Incomplete original decode')
        rejects = comparison['visual_QA_rejections'][name]
        pairs = [compare_pair(store[i],store[j],[i,j],rows,rejects) for i,j in config['adjacent_pairs']]
        eligible = [p for p in pairs if not p['mask_QA_exclusions']]
        result['recordings'][name] = dict(source=str(bundle.root), verification=verification, cadence=capture_cadence(bundle),
            image_ids=sorted(wanted), sample_strata={str(i):dict(time=rows[i]['t_rgb'], flow_px_s=rows[i].get('roi_flow_px_per_s'),
                legacy_advisory_distance_m=rows[i].get('roi_distance_m'), lens_position=rows[i].get('lens_position'),
                QA_exclusion=rejects.get(str(i))) for i in sorted(wanted)}, pairs=pairs,
            accepted_mask_pairs=len(eligible), fitted_forward_pairs=sum('forward' in p and p['forward']['status']=='local_hypothesis_only' for p in eligible),
            globally_valid_poses=None, refined_pose_coverage=None)
        print(name, 'completed', len(store), 'images,',len(pairs),'pairs',flush=True)
    after = {name: inventory(p) for name,p in {**sources,'research':research}.items()}
    result['preservation'] = dict(unchanged=after==before, file_counts={k:len(v) for k,v in before.items()})
    result['seconds'] = time.perf_counter()-started
    result['code_sha256'] = {str(p):sha(p) for p in [Path(__file__), Path(adapter.__file__),
        Path(bundle_module.__file__), Path(cadence_module.__file__),
        Path(sys.modules[CalibrationResolver.__module__].__file__), research/'object_depth_analysis.py',research/'analyze.py',research/'inspect_inputs.py']}
    archive = output/'executed-code'
    archive.mkdir(exist_ok=False)
    for path, digest in result['code_sha256'].items():
        code = Path(path).read_bytes()
        if hashlib.sha256(code).hexdigest() != digest:
            raise ValueError('Diagnostic code changed during execution')
        (archive/Path(path).name).write_bytes(code)
    (output/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    (output/'preservation_after.json').write_text(json.dumps(after,indent=2))
    if after != before:
        raise ValueError('Input preservation failure')
    print('Output:', output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    run(args.research.resolve(),args.out.resolve())
