"""CPU-only, read-only capture diagnostics. Never runs ingest, poses or fusion.

python -m scanforge_server.cli benchmark-capture RECORDING_OR_JOB --out NEW_DIRECTORY
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from ..config import Settings
from scanforge_server.tools import ToolError
from . import adapter as a
from . import bundle as bundle_module
from . import capture_calibration as calibration
from .bundle import Bundle, FORMAT
from .provenance import atomic_json, sha256

BENCHMARK_VERSION = 'capture-input-benchmark-v2-cadence'


def _hashes(root):
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob('*')) if p.is_file()}


def _recording(source):
    if not source.is_dir():
        raise ToolError('Benchmark source must be a recording or job directory')
    candidates = []
    for p in ([source / 'manifest.json'] if (source / 'manifest.json').is_file() else
              sorted((source / 'bundle' if (source / 'bundle').is_dir() else source).rglob('manifest.json'))):
        try:
            if json.loads(p.read_text(encoding='utf-8')).get('format') == FORMAT:
                candidates.append(p.parent)
        except (ValueError, OSError, AttributeError):
            continue
    if len(candidates) != 1:
        raise ToolError(f'Expected exactly one source recording, found {len(candidates)}; pass its directory explicitly')
    return candidates[0]


def _summary(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return dict(count=len(v), median=float(np.median(v)) if len(v) else None,
                p95=float(np.percentile(v, 95)) if len(v) else None, max=float(v.max()) if len(v) else None)


def _native_rays(bundle, row, shape, resolver):
    """One calibrated ray per ORIGINAL distorted depth pixel, without rasterisation."""
    h, w = shape
    resolved = resolver.depth(row, (w, h))
    yy, xx = np.indices(shape)
    pixels = np.c_[xx.ravel(), yy.ravel()].astype(float)
    rays = calibration.depth_rays(pixels, (w, h), resolved, mirrored=bundle.orientation['mirrored'])
    return rays, resolved


def native_ray_diagnostic(bundle, rgb_row, pair, cam, spaces, resolver):
    raw = bundle.depth(pair)
    depth_row = resolver.rows[pair['frame_id']]
    h, w = raw.shape
    rays, resolved = _native_rays(bundle, depth_row, raw.shape, resolver)
    df = bundle.depth_format or {'type': 'z', 'units': 'm'}
    z = np.asarray(raw, float).ravel().copy()
    if df['type'] == 'disparity' and df['units'] == '1/m':
        np.divide(1, z, out=z, where=np.isfinite(z) & (z > 0))
    elif df['type'] == 'range' and df['units'] == 'm':
        z /= np.linalg.norm(rays, axis=1)
    elif (df['type'], df['units']) != ('z', 'm'):
        raise ToolError('Unsupported native-ray depth units')
    valid = np.isfinite(z) & (z > 0)
    spec = cam['source']['depth']
    T = calibration.extrinsics_metres(resolved['calibration']['depth_to_rgb'],
        resolved['calibration']['depth_to_rgb_units']) if resolved['inline'] else np.asarray(spec['depth_to_rgb']).reshape(4, 4)
    exact = (rays * z[:, None]) @ T[:3, :3].T + T[:3, 3]
    raster = a.adapt_depth(bundle, rgb_row, pair, cam, spaces)
    yy, xx = np.where(raster['valid'])
    original = raster['source_xy'][yy, xx]
    indices = original[:, 1] * w + original[:, 0]
    keep = (original >= 0).all(axis=1) & (original[:, 0] < w) & (original[:, 1] < h)
    indices = indices[keep]
    xx, yy = xx[keep], yy[keep]
    native = exact[indices]
    approx = (np.c_[xx, yy, np.ones(len(xx))] @ np.linalg.inv(raster['K']).T) * raster['depth'][yy, xx, None]
    ok = valid[indices] & np.isfinite(native).all(axis=1)
    delta = approx[ok] - native[ok]
    roi_valid = None
    roi_delta = np.empty((0, 3))
    roi = Bundle.frame_roi(rgb_row)
    if roi and spec['registered_to_rgb']:
        K_rgb = np.asarray(cam['frames'][str(rgb_row['id'])]['K']).reshape(3, 3)
        p = rays @ K_rgb.T
        p = p[:, :2] / p[:, 2:3]
        p = spaces._lens(p, frame_id=rgb_row['id'])
        dims = np.asarray(spaces.data['native'])
        p = (p + .5) / dims
        inside = (p[:, 0] >= roi[0]) & (p[:, 0] <= roi[2]) & (p[:, 1] >= roi[1]) & (p[:, 1] <= roi[3])
        roi_valid = float(valid[inside].mean()) if inside.any() else None
        roi_delta = delta[inside[indices[ok]]]
    return dict(depth_frame_id=depth_row['id'], depth_K_source=resolved['depth_K_source'],
        association=resolved['association'], K_depth=resolved['K'].ravel().tolist(), depth_reference=[w, h],
        K_rgb=cam['frames'][str(rgb_row['id'])]['K'], rgb_reference=spaces.data['native'],
        raw_valid_fraction=float(valid.mean()), calibrated_roi_valid_fraction=roi_valid,
        roi_provenance='depth rays projected into associated unmirrored RGB ROI; registered identity only',
        raster_valid_fraction=float(raster['valid'].mean()), retained_comparisons=int(ok.sum()),
        lateral_approximation_mm=_summary(np.linalg.norm(delta[:, :2], axis=1)*1000),
        lateral_approximation_roi_mm=_summary(np.linalg.norm(roi_delta[:, :2], axis=1)*1000),
        axial_approximation_mm=_summary(np.abs(delta[:, 2])*1000),
        axial_interpretation=('identity z data copies z; zero is expected algebraically, not independent accuracy evidence'
            if df['type'] == 'z' and np.allclose(T, np.eye(4)) else 'coordinate/raster approximation along optical z; not physical error'),
        interpretation='coordinate/raster approximation for retained original samples, NOT physical error or expected reconstruction improvement',
        evidence_scope='recorded positive depth; no reconstruction acceptance, historical rejection restoration or fusion')


def _features(image, frame, spaces, side, budget):
    native = image.shape[1::-1]
    dims = native if side is None else a.fit_size(native, side)
    small = image if dims == native else cv2.resize(image, dims, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = None
    roi = Bundle.frame_roi(frame)
    if roi:
        x0, y0, x1, y1 = roi
        if spaces.data['mirrored']:
            x0, x1 = 1-x1, 1-x0
        mask = np.zeros(gray.shape, np.uint8)
        mask[int(y0*dims[1]):int(np.ceil(y1*dims[1])), int(x0*dims[0]):int(np.ceil(x1*dims[0]))] = 255
    keypoints, descriptors = cv2.SIFT_create(nfeatures=budget).detectAndCompute(gray, mask)
    native_points = (np.asarray([p.pt for p in keypoints], float).reshape(-1, 2)+.5)*np.asarray(native)/dims-.5
    points = spaces.convert(native_points, 'native', 'working', frame['id'])
    valid = np.isfinite(points).all(axis=1)
    quality = dict(sharpness_laplacian_variance=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        mean_gray=float(gray.mean()), dark_fraction=float((gray <= 5).mean()), bright_fraction=float((gray >= 250).mean()),
        quality_domain='whole decoded 8-bit BGR-to-gray image; clipping proxy, not original sensor Y/noise')
    return dict(points=points[valid], descriptors=descriptors[valid] if descriptors is not None else None,
        image_size=list(dims), feature_count=int(valid.sum()), quality=quality,
        resized=bool(dims != native),
        region='recorded ROI (advisory; not an object mask)' if roi else 'whole image (background/hand may contribute)')


def _registration(first, second, threshold=1.5):
    d0, d1 = first['descriptors'], second['descriptors']
    if d0 is None or d1 is None or len(d0) < 2 or len(d1) < 2:
        return dict(matches=0, status='insufficient_features')
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d0, d1, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < .75*m[1].distance]
    if len(good) < 8:
        return dict(matches=len(good), status='insufficient_matches')
    p = first['points'][[m.queryIdx for m in good]]
    q = second['points'][[m.trainIdx for m in good]]
    cv2.setRNGSeed(0)
    F, inliers = cv2.findFundamentalMat(p, q, cv2.FM_RANSAC, threshold, .99, 2000)
    if F is None or F.shape != (3, 3) or inliers is None:
        return dict(matches=len(good), status='epipolar_fit_unavailable')
    x, y = np.c_[p, np.ones(len(p))], np.c_[q, np.ones(len(q))]
    Fx, Fty = x @ F.T, y @ F
    den = Fx[:, 0]**2 + Fx[:, 1]**2 + Fty[:, 0]**2 + Fty[:, 1]**2
    residual = np.sqrt(np.divide(np.sum(y*Fx, axis=1)**2, den, out=np.full(len(p), np.nan), where=den > 1e-20))
    keep = inliers.ravel().astype(bool) & np.isfinite(residual)
    return dict(matches=len(good), inliers=int(keep.sum()), inlier_fraction=float(keep.mean()),
        sampson_residual_native_px=_summary(residual[keep]), F_common_native_pixels=F.ravel().tolist(),
        ransac_threshold_native_px=threshold, status='diagnostic_fit' if keep.sum() >= 12 else 'minimal_fit_insufficient_validation',
        residual_scope='fitted inliers, not held-out registration error; degeneracy not independently tested',
        interpretation='feature/epipolar consistency only; scene motion/planarity can be degenerate; no camera pose or physical accuracy claim')


def _run_benchmark(source, output, *, max_pairs, downsample_side, feature_budget, output_created):
    started = time.perf_counter()
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite benchmark output: {output}')
    if output.is_relative_to(source):
        raise ToolError('Benchmark output must be outside the source recording/job')
    if not 1 <= max_pairs <= 12 or not 32 <= downsample_side <= 4096 or not 32 <= feature_budget <= 5000:
        raise ValueError('Use 1..12 pairs, 32..4096 downsample side, 32..5000 features')
    root = _recording(source)
    before = _hashes(root)
    bundle = Bundle.load(root)
    verification = bundle.verify(decode_depth=False)
    if verification['checksums']['mismatched'] or verification['checksums']['missing_files']:
        raise ToolError('Source checksum mismatch; benchmark will not consume damaged observations')
    if not bundle.rgb_format:
        raise ToolError('Source has no calibrated RGB dimensions')
    native = (bundle.rgb_format['width'], bundle.rgb_format['height'])
    cam, data = a.build_camera(bundle, Settings(hh_max_side=max(native), hh_track_side=downsample_side))
    spaces = a.CoordinateSpaces(data)
    resolver = calibration.CalibrationResolver(bundle)
    rows = [f for f in bundle.frames if 'seg' in f]  # capture order exposes backwards/duplicate timestamps
    anchors = np.unique(np.linspace(0, max(0, len(rows)-2), min(max_pairs, max(0, len(rows)-1)), dtype=int))
    pairs = [(rows[i], rows[i+1]) for i in anchors]
    boundaries = [dict(first=f['id'], second=g['id'], gap_s=g['t_rgb']-f['t_rgb'], status='segment_boundary_no_registration')
                  for f, g in pairs if not 0 < g['t_rgb']-f['t_rgb'] <= .2+1e-9]
    pairs = [(f, g) for f, g in pairs if 0 < g['t_rgb']-f['t_rgb'] <= .2+1e-9]
    selected = {f['id']: f for pair in pairs for f in pair}
    output.mkdir(parents=True, exist_ok=False)
    output_created()
    (output / 'native').mkdir()
    observations, features = {}, {}
    warnings = []
    if downsample_side >= max(native):
        warnings.append('Downsample side does not reduce native dimensions: arms have identical image grids, so this run cannot assess a resolution benefit.')
    for id, image in a.decode_rgb(bundle, warnings=warnings):
        if id not in selected:
            continue
        row = selected[id]
        if image.shape[1::-1] != native:
            raise ToolError('Decoded original RGB dimensions differ from calibration')
        path = output / 'native' / f'f_{id:06d}.png'
        if not cv2.imwrite(str(path), image):
            raise OSError(f'Failed to write diagnostic native image: {path}')
        arms = {name: _features(image, row, spaces, side, feature_budget)
                for name, side in [('native', None), ('downsampled', downsample_side)]}
        features[id] = arms
        pair = resolver.depth_for_rgb(row)
        observations[str(id)] = dict(t_rgb=row['t_rgb'], source_segment=row['seg'], source_decode_index=row['seg_frame'],
            native_file=path.relative_to(output).as_posix(), native_png_sha256=sha256(path),
            decoded_native_pixels_sha256=hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest(),
            native_color=row.get('color'), wb_provenance=row.get('wb_provenance'), calibration=cam['frames'][str(id)],
            native_ray=native_ray_diagnostic(bundle, row, pair, cam, spaces, resolver) if pair else None,
            arms={name: {k: v for k, v in arm.items() if k not in ('points', 'descriptors')} for name, arm in arms.items()})
    registration = []
    for f, g in pairs:
        if f['id'] not in features or g['id'] not in features:
            warnings.append(f"Selected pair {f['id']}/{g['id']} was not fully decoded")
            continue
        registration.append(dict(first=f['id'], second=g['id'], gap_s=g['t_rgb']-f['t_rgb'],
            arms={name: _registration(features[f['id']][name], features[g['id']][name]) for name in ('native', 'downsampled')}))
    after = _hashes(root)
    if after != before:
        raise ToolError('Source recording changed during read-only benchmark')
    quality_fields = ('exposure_s', 'iso', 'lens_position', 'roi_sharpness_laplacian_variance',
                      'roi_flow_px_per_s', 'roi_predicted_blur_px', 'roi_luma_mean_code',
                      'roi_dark_fraction', 'roi_bright_fraction', 'roi_distance_m')
    def quality(rows):
        return {field: _summary([f[field] for f in rows if isinstance(f.get(field), (int, float))]) for field in quality_fields}
    quality_summary = quality(bundle.frames)
    raw_rgb = bundle.manifest.get('rgb_format')
    raw_locks = raw_rgb.get('locks') if isinstance(raw_rgb, dict) else None
    verified = raw_locks.get('t_verified') if isinstance(raw_locks, dict) else None
    if isinstance(verified, bool):
        verified = None
    quality_by_phase = [dict(name=p['name'], t0=p['t0'], t1=p['t1'],
        summary=quality([f for f in bundle.frames if 't_rgb' in f and p['t0'] <= f['t_rgb'] < p['t1']])) for p in bundle.phases]
    scan_quality = [dict(t0=max(p['t0'], verified), t1=p['t1'],
        summary=quality([f for f in bundle.frames if 't_rgb' in f and max(p['t0'], verified) <= f['t_rgb'] < p['t1']]))
        for p in bundle.phases if p['name']=='scan' and isinstance(verified, (int,float)) and np.isfinite(verified) and p['t1'] > max(p['t0'], verified)]
    distance_results = [f['roi_depth'] for f in bundle.frames if isinstance(f.get('roi_depth'), dict)]
    report = dict(status='complete', version=1, benchmark_version=BENCHMARK_VERSION, derivation_version=calibration.DERIVATION_VERSION,
        source=str(source), recording=str(root), source_sha256=before, source_unchanged=True,
        code_sha256={Path(p).name: sha256(p) for p in [__file__, a.__file__, calibration.__file__, bundle_module.__file__]},
        runtime=dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__),
        parameters=dict(max_pairs=max_pairs, downsample_side=downsample_side, feature_budget=feature_budget,
                        resolution_comparison_state='native_vs_downsampled' if downsample_side < max(native) else 'identical_image_grids_no_resolution_comparison',
                        maximum_registration_gap_s=.2, feature_method='SIFT; ratio .75; epipolar RANSAC 1.5 common-native px'),
        verification=verification, capture_policy=bundle.manifest.get('capture_policy'),
        camera_setup=bundle.manifest.get('camera_setup'), quality_summary=quality_summary,
        quality_by_phase=quality_by_phase, quality_post_verified_lock_scan=scan_quality,
        live_distance=dict(policy=bundle.manifest.get('live_distance_policy'), samples=len(distance_results),
            states={s:sum(r.get('state')==s for r in distance_results) for s in sorted({str(r.get('state')) for r in distance_results})},
            median_z_m=_summary([r['median_z_m'] for r in distance_results if isinstance(r.get('median_z_m'), (int,float))]),
            interpretation='per-depth-row timestamped results; historical roi_distance_m retains old meaning'),
        workflow=bundle.manifest.get('workflow'), capture_group_id=bundle.manifest.get('capture_group_id'), pass_id=bundle.manifest.get('pass_id'),
        calibration_summary=dict(inline_samples=sum('depth_cal' in f for f in bundle.frames),
            inline_unique_calibrations=len({json.dumps(f['depth_cal'], sort_keys=True) for f in bundle.frames if 'depth_cal' in f}),
            unique_RGB_intrinsics=len({json.dumps(f['K']) for f in bundle.frames if 'K' in f}),
            rgb_format=bundle.manifest.get('rgb_format'), depth_format=bundle.manifest.get('depth_format'),
            derivation='own sample K -> timestamp RGB K + legacy calibration -> labelled first calibration fallback',
            physical_extrinsics_applied_twice=False), observations=observations, registration=registration,
        segment_boundaries=boundaries, warnings=warnings, seconds=time.perf_counter()-started,
        limitations=['No production ingest, pose tracking, fusion, masks, or historical depth restoration',
            'All recorded positive depth is diagnostic evidence, not accepted reconstruction support',
            'Native originals decoded directly from recorded stream; no hh_max_side cap or existing working JPEG input',
            'Features use calibrated point coordinates; exported native PNGs preserve original distortion/mirroring',
            'Noise, physical accuracy and exposure policy promotion require controlled hardware measurements'])
    atomic_json(output / 'camera.json', cam)
    atomic_json(output / 'spaces.json', data)
    report['artifacts_sha256'] = _hashes(output)
    atomic_json(output / 'report.json', report)
    return report


def benchmark_capture(source, output, *, max_pairs=4, downsample_side=640, feature_budget=2000):
    owned = False
    def created():
        nonlocal owned
        owned = True
    try:
        return _run_benchmark(source, output, max_pairs=max_pairs, downsample_side=downsample_side,
                              feature_budget=feature_budget, output_created=created)
    except Exception as e:
        if owned:
            try:
                atomic_json(Path(output) / 'report.json', dict(status='failed_incomplete',
                    benchmark_version=BENCHMARK_VERSION, derivation_version=calibration.DERIVATION_VERSION,
                    error_type=type(e).__name__, error=str(e), source=str(Path(source).resolve()),
                    source_integrity_verification='not_completed; no successful benchmark claim',
                    artifacts_sha256=_hashes(Path(output))))
            except OSError:
                pass  # A full/unwritable disk may prevent even the failure report. Preserve original error.
        raise
