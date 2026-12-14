"""Calibrated handheld inputs, with pixel centres at (0, 0).

Consumer API:
``load_frame_table(job_dir)`` and ``camera(job_dir)`` return JSON dictionaries;
``working_image_path(job_dir, id)`` / ``track_image_path(job_dir, id)`` return Paths
(only use.pose / use.track files exist); ``load_depth(job_dir, id)`` returns a dict
of numpy arrays, or None. Depth is z metres, 0 invalid, in the common RGB camera
at depth resolution. ``provenance`` is a JSON scalar string, readable with
``json.loads(str(depth['provenance']))``; ``source_xy`` gives original stored depth
pixel coordinates (-1 invalid), NOT an invertible RGB coordinate transform.

``spaces(job_dir).convert(points, source, target, frame_id)`` maps Nx2 points,
with NaN for unavailable points; ``convert_point`` returns [x,y] or 'unavailable'.
Spaces: native (stored RGB), unmirrored, rectified, working, tracking, native_norm.
IMPORTANT: bundle native_norm describes UNMIRRORED native pixels, even when stored
RGB is mirrored. Seeds/ROIs must therefore enter via native_norm. Maps never
invent evidence beyond the valid image footprint. ``gravity_in_camera`` returns
a 3-vector or None, using the bundle's one authoritative device rotation.
"""
from __future__ import annotations

import hashlib

import json
import subprocess
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ..config import settings
from scanforge_server.tools import Cancelled, ToolError
from .bundle import Bundle, R_CAM_FROM_DEVICE
from .capture_calibration import CalibrationResolver, DERIVATION_VERSION, RadialLUT, extrinsics_metres, lens_spec, lut_from_spec, pair_depth, rgb_K, scaled_K


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_frame_table(job_dir):
    return _json(Path(job_dir) / 'hh/frames.json')


def working_image_path(job_dir, id):
    return Path(job_dir) / 'images' / f'f_{int(id):06d}.jpg'


def track_image_path(job_dir, id):
    return Path(job_dir) / 'hh/track' / f'f_{int(id):06d}.jpg'


def load_depth(job_dir, id):
    p = Path(job_dir) / 'hh/depth' / f'f_{int(id):06d}.npz'
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def camera(job_dir):
    return _json(Path(job_dir) / 'hh/camera.json')


def spaces(job_dir):
    return CoordinateSpaces(_json(Path(job_dir) / 'hh/spaces.json'))


def gravity_in_camera(frame, camera_position):
    g = Bundle.frame_gravity(frame)
    if g is None:
        return None
    if camera_position not in R_CAM_FROM_DEVICE:
        raise ValueError('camera_position must be back or front')
    return np.asarray(R_CAM_FROM_DEVICE[camera_position], float) @ g


def working_side(size, cfg=settings):
    """The longer side of the working images: hh_max_side, or the native side of a full-resolution recording
    (longer side above hh_max_side and at most hh_full_res_max_side, e.g. 4032x3024)."""
    native = max(size)
    full = getattr(cfg, 'hh_full_res_max_side', None)
    if full and cfg.hh_max_side < native <= full:
        return native
    return cfg.hh_max_side


def fit_size(size, side):
    s = min(1., side / max(size))
    return tuple(max(1, round(v*s)) for v in size)


def _project(points, H):
    p = np.c_[np.asarray(points, float).reshape(-1, 2), np.ones(np.asarray(points).size // 2)] @ np.asarray(H).T
    return p[:, :2] / p[:, 2:3]


def source_K(frame, calibration, size):
    raw = frame.get('K', calibration.get('intrinsics'))
    ref = frame.get('K_ref', calibration.get('intrinsics_reference'))
    if raw is None or ref is None:
        raise ToolError(f"Frame {frame['id']} has no calibrated RGB intrinsics")
    K = rgb_K(frame, calibration, size)
    if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ToolError(f"Frame {frame['id']} has invalid RGB intrinsics")
    if abs(K[0, 1]) > 1e-8 or abs(K[1, 0]) > 1e-8:
        raise ToolError('Skewed calibration cannot be represented by a PINHOLE camera')
    return K


def build_camera(bundle, cfg=settings):
    """Return camera.json + spaces.json data, including per-frame calibrations."""
    fmt, cal = bundle.rgb_format, bundle.calibration or {}
    if not fmt:
        raise ToolError('Recording needs RGB dimensions for calibrated decoding')
    size = (fmt['width'], fmt['height'])
    working = fit_size(size, working_side(size, cfg))
    tracking = fit_size(working, cfg.hh_track_side)
    rows = [f for f in bundle.frames if 'seg' in f]
    ks = {str(f['id']): source_K(f, cal, size) for f in rows}
    locked = fmt['locks']['t_locked']
    stable = [ks[str(f['id'])] for f in rows if locked is None or f['t_rgb'] >= locked]
    if not stable:
        stable = list(ks.values())
    common = scaled_K(np.median(stable, axis=0), size, working)
    lens = lens_spec(cal, size)
    state = lens['state']
    resolver = CalibrationResolver(bundle)
    frame_lenses = {}
    for f in rows:
        frame_cal, lens_source = resolver.rgb_calibration(f)
        try:
            frame_lenses[str(f['id'])] = dict(lens_spec(frame_cal, size), source=lens_source)
        except (TypeError, ValueError, ToolError) as e:
            raise ToolError(f"Unusable RGB observation {f['id']}: invalid associated depth calibration LUT: {e}") from e
    states = {frame_lenses.get(str(f['id']), lens)['state'] for f in rows}
    state = next(iter(states)) if len(states) == 1 else 'per_frame'
    # The encoder writes what the camera delivered; a recording whose video is another size than its rgb_format
    # (AVFoundation may resize output buffers) would be decoded and calibrated wrongly (2026-11-18).
    for seg in bundle.manifest.get('video_segments', []):
        if seg.get('width') and seg.get('height') and (seg['width'], seg['height']) != size:
            raise ToolError(f"Recorded video is {seg['width']}x{seg['height']}, but the recording says {size[0]}x{size[1]}")
    df = bundle.depth_format or {}
    for chunk in bundle.manifest.get('depth_chunks', []):
        if df and (chunk['width'], chunk['height']) != (df['width'], df['height']):
            raise ToolError('Recorded depth dimensions disagree with depth_format calibration')
    registered = df.get('registered_to_rgb') is True
    raw_T = cal.get('depth_to_rgb')
    units = cal.get('depth_to_rgb_units')
    # AVCameraCalibrationData physical extrinsics are mm. Registered identity is
    # a separate image relation and must NEVER acquire the physical translation.
    if raw_T is None:
        raw_T = np.eye(4) if registered else cal.get('extrinsics_3x4')
    if raw_T is None:
        raise ToolError('Unregistered depth has no depth-to-RGB extrinsics')
    if units is None:
        if registered and np.allclose(np.asarray(raw_T).reshape(4, 4), np.eye(4)):
            units = 'm'
        elif bundle.mode.startswith('avf'):
            units = 'mm'
        else:
            raise ToolError('Depth-to-RGB extrinsic translation units are missing')
    direction = cal.get('depth_to_rgb_direction', 'depth_to_rgb')
    if direction != 'depth_to_rgb':
        raise ToolError('Extrinsics direction must be depth_to_rgb')
    T = extrinsics_metres(raw_T, units)
    dk = cal.get('depth_intrinsics')
    dr = cal.get('depth_intrinsics_reference')
    if registered and not np.allclose(T, np.eye(4), atol=1e-8):
        raise ToolError('Registered depth must declare an identity depth-to-RGB image transform')
    if not registered and (dk is None or dr is None):
        raise ToolError('Unregistered depth needs depth intrinsics and reference dimensions')
    has_inline = any('depth_cal' in f for f in bundle.frames)
    depth = dict(intrinsics=None if has_inline else dk, reference=None if has_inline else dr, registered_to_rgb=registered,
                 relation=('same_optical_frame_calibrated_grids' if has_inline else 'same_field_of_view_scaled_K') if registered else 'physical_extrinsics',
                 verified=False, depth_to_rgb=T.ravel().tolist(), direction=direction, units='m',
                 validation='structural_conventions_only; physical_registration_unvalidated',
                 source_units=units, kind='already_registered' if registered else 'physical')
    frame_cameras = {str(f['id']): dict(K=ks[str(f['id'])].ravel().tolist(),
                    reference=list(size), **({'lens': frame_lenses[str(f['id'])]} if str(f['id']) in frame_lenses else {}),
                    source_K=f.get('K', cal.get('intrinsics')),
                    source_reference=f.get('K_ref', cal.get('intrinsics_reference')),
                    K_source=f.get('K_source', 'frame_K' if 'K' in f else 'first_calibration_fallback'),
                    K_pixel_origin=f.get('K_pixel_origin', 'top_left_pixel_centre') if 'K' in f else cal.get('pixel_origin', 'top_left_pixel_centre'),
                    origin_provenance=f.get('K_pixel_origin_provenance', 'historical_untagged_integer_centre_assumption') if 'K' in f else cal.get('pixel_origin_provenance', 'historical_untagged_integer_centre_assumption'),
                    grid_relation=resolver.grid_relation(f, size),
                    warp=(common @ np.linalg.inv(ks[str(f['id'])])).ravel().tolist()) for f in rows}
    cam = dict(version=1, derivation_version=DERIVATION_VERSION, width=working[0], height=working[1], K=common.ravel().tolist(),
               model='PINHOLE', rectified='unavailable' not in states, rectification_state=state,
               camera_position=bundle.orientation['camera_position'],
               source=dict(rgb=dict(intrinsics=cal.get('intrinsics', rows[0].get('K')),
                                    reference=cal.get('intrinsics_reference', rows[0].get('K_ref', list(size))),
                                    summary_source='first_calibration_summary; authoritative_independent_RGB_K_and_origin_in_frames'), depth=depth,
                           lens= lens, physical_extrinsics_3x4=cal.get('extrinsics_3x4'),
                           physical_extrinsics_units='mm' if bundle.mode.startswith('avf') else None),
               common_camera_selection='median_K_after_focus_lock', frames=frame_cameras)
    sp = dict(version=1, pixel_origin='top_left_pixel_centre', native=list(size), working=list(working),
              tracking=list(tracking), mirrored=bundle.orientation['mirrored'], lens=lens,
              K=common.ravel().tolist(), frames=frame_cameras,
              native_norm='unmirrored: x=u*width-0.5; y=v*height-0.5',
              unavailable='outside any valid image/remap footprint',
              chain=[dict(source='native', target='unmirrored', forward='horizontal_flip_if_mirrored', inverse='same'),
                     dict(source='unmirrored', target='rectified', forward='per_frame_inverse_LUT' if frame_lenses else ('inverse_LUT' if state == 'lut_rectified' else 'identity'),
                          inverse='per_frame_LUT' if frame_lenses else ('LUT' if state == 'lut_rectified' else 'identity'), rectification_state=state),
                     dict(source='rectified', target='working', forward='frames[id].warp', inverse='matrix_inverse'),
                     dict(source='working', target='tracking', forward='pixel_centre_resize', inverse='pixel_centre_resize')],
              depth_registration=dict(chain=False, inverse='unavailable', correspondence='hh/depth/f_{id:06d}.npz:source_xy'))
    return cam, sp


@lru_cache(maxsize=4)
def _pixel_grid(w, h):
    """(x, y) of every pixel centre of a w x h image, row by row; read-only, shared by every frame."""
    yy, xx = np.mgrid[:h, :w]
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid.flags.writeable = False
    return grid


_LENS_CACHE: dict = {}
_LENS_LOCK = threading.Lock()


class CoordinateSpaces:
    def __init__(self, data):
        self.data = data
        lens = data['lens']
        self.lut = lut_from_spec(lens)

    def frame_lut(self, frame_id):
        lens = self.data['frames'].get(str(frame_id), {}).get('lens')
        if lens is None or lens.get('source') == 'first_calibration_fallback':
            return self.lut
        return lut_from_spec(lens)

    def _lens(self, p, inverse=False, frame_id=None):
        lut = self.lut if frame_id is None else self.frame_lut(frame_id)
        if lut is None:
            return p.copy()
        # Reuse dense grids only when their input and complete per-frame lens agree.
        key = None
        if len(p) > 4096:
            key = (inverse, hashlib.blake2b(np.ascontiguousarray(p).tobytes(), digest_size=16).digest(),
                   lut.values.tobytes(), lut.center.tobytes(), lut.reference.tobytes(),
                   tuple(self.data['native']), lut.pixel_origin)
            with _LENS_LOCK:
                hit = _LENS_CACHE.get(key)
            if hit is not None:
                return hit.copy()
        out = lut.map_grid(p, np.asarray(self.data['native']), inverse=inverse)
        if key is not None:
            with _LENS_LOCK:   # frames are converted on several threads (ingest, observations)
                _LENS_CACHE[key] = out.copy()
                while len(_LENS_CACHE) > 4:
                    _LENS_CACHE.pop(next(iter(_LENS_CACHE)))
        return out

    def _inside(self, p, size):
        # Whole pixel footprint, including [0,1] normalised image boundaries.
        # Column by column: the same test as reducing an (N, 2) array along its short axis, which numpy
        # does several times slower (half of the time of a full-resolution remap grid was spent here).
        x, y = p[:, 0], p[:, 1]
        return (np.isfinite(x) & np.isfinite(y) & (x >= -.500001) & (y >= -.500001)
                & (x <= size[0]-.499999) & (y <= size[1]-.499999))

    def convert(self, points, source, target, frame_id):
        names = ['native', 'unmirrored', 'rectified', 'working', 'tracking']
        if source not in names+['native_norm'] or target not in names+['native_norm']:
            raise ValueError('Unknown RGB coordinate space')
        p = np.asarray(points, float).reshape(-1, 2).copy()
        size = self.data['native']
        if source == 'native_norm':
            p = p*np.asarray(size)-.5
            source = 'unmirrored'
        target_norm = target == 'native_norm'
        if target_norm:
            target = 'unmirrored'
        dims = [size, size, size, self.data['working'], self.data['tracking']]
        H = np.asarray(self.data['frames'][str(frame_id)]['warp']).reshape(3, 3)
        start, end = names.index(source), names.index(target)
        valid = self._inside(p, dims[start])
        for k in range(start, end, 1 if start < end else -1):
            edge = k if start < end else k-1
            forward = start < end
            if edge == 0:
                if self.data['mirrored']:
                    p[:, 0] = size[0]-1-p[:, 0]
            elif edge == 1:
                p = self._lens(p, inverse=forward, frame_id=frame_id)
            elif edge == 2:
                p = _project(p, H if forward else np.linalg.inv(H))
            else:
                src, dst = (dims[3], dims[4]) if forward else (dims[4], dims[3])
                p = (p+.5)*np.asarray(dst)/src-.5
            valid &= self._inside(p, dims[k+1 if forward else k-1])
        # A working/tracking point can be inside its rectangle but outside the
        # source remap. Check that support even for maps that stay downstream.
        if end >= 2:
            rect = p.copy()
            if end == 4:
                rect = (rect+.5)*np.asarray(dims[3])/dims[4]-.5
            if end >= 3:
                rect = _project(rect, np.linalg.inv(H))
            valid &= self._inside(rect, size) & self._inside(self._lens(rect, frame_id=frame_id), size)
        if target_norm:
            p = (p+.5)/size
        p[~valid] = np.nan
        return p

    def convert_point(self, point, source, target, frame_id):
        q = self.convert([point], source, target, frame_id)[0]
        return q.tolist() if np.isfinite(q).all() else 'unavailable'

    def remap(self, frame_id, target='working'):
        w, h = self.data[target]
        q = self.convert(_pixel_grid(w, h), target, 'native', frame_id)
        q[~np.isfinite(q)] = -10000
        return q[:, 0].reshape(h, w).astype('float32'), q[:, 1].reshape(h, w).astype('float32')


def decode_rgb(bundle, *, warnings=None, cancel=None, wanted_ids=None):
    """Yield (stable id, BGR uint8) in segment decode order, no PTS duplication.

    Only committed metadata rows are emitted. ffmpeg reads every listed segment;
    a partial final segment emits whatever actually decodes, with a warning.
    Frames are intentionally still mirrored/distorted here.
    """
    warnings = warnings if warnings is not None else []
    from .quality import log_to_display
    log = (bundle.manifest.get('rgb_format') or {}).get('encoding') == 'apple_log_10bit_bt2020'
    output = (['-vf', 'scale=in_color_matrix=bt2020:in_range=tv:out_range=full', '-pix_fmt', 'bgr48le']
              if log else ['-pix_fmt', 'bgr24'])
    segments = bundle.manifest.get('video_segments', [])
    for si, seg in enumerate(segments):
        wanted = {f['seg_frame']: f['id'] for f in bundle.frames if f.get('seg') == seg['index']}
        W, H = seg.get('width'), seg.get('height')
        if not W or not H:
            W, H = bundle.rgb_format['width'], bundle.rgb_format['height']
        if log:
            from .source_catalog import probe_video
            streams = probe_video(bundle.root / seg['file']).get('streams', [])
            if not streams or streams[0].get('pix_fmt') not in ('yuv420p10le', 'yuv422p10le'):
                raise ToolError("Could not verify a 10-bit video stream for Apple Log")
        partial = si == len(segments)-1 and not seg.get('complete', False)
        cmd = [settings.ffmpeg, '-hide_banner', '-loglevel', 'error', '-noautorotate',
               '-i', str(bundle.root / seg['file']), '-map', '0:v:0', '-an', '-sn',
               '-fps_mode', 'passthrough', *output, '-f', 'rawvideo', 'pipe:1']
        with tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
            index = 0
            try:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    frame_bytes = W * H * (6 if log else 3)
                    raw = proc.stdout.read(frame_bytes)
                    if len(raw) != frame_bytes:
                        if raw:
                            warnings.append(f"Segment {seg['index']} ended with an incomplete RGB frame.")
                        break
                    if index in wanted and (wanted_ids is None or wanted[index] in wanted_ids):
                        image = np.frombuffer(raw, '<u2' if log else np.uint8).reshape(H, W, 3)
                        yield wanted[index], log_to_display(image) if log else image.copy()
                    index += 1
                code = proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                proc.stdout.close()
            missing = [i for i in wanted if i >= index]
            if partial:
                warnings.append(f"Non-finalised last segment {seg['index']}: used {index} decoded frames; {len(missing)} committed RGB frames unavailable.")
            elif code or missing or index != int(seg.get('frames', index)):
                err.seek(0)
                raise ToolError(f"RGB decode failed for {seg['file']} ({index} frames): {err.read(2000).decode(errors='replace')}")


def depth_to_z(depth, K, kind='z', units='m'):
    d = np.asarray(depth, float)
    valid = np.isfinite(d) & (d > 0)
    out = np.zeros_like(d)
    if kind == 'disparity':
        if units != '1/m':
            raise ToolError('Disparity conversion requires inverse-metre (1/m) units')
        np.divide(1, d, out=out, where=valid)
    elif kind in ('z', 'range') and units == 'm':
        out[valid] = d[valid]
        if kind == 'range':
            yy, xx = np.indices(d.shape)
            rays = np.c_[xx.ravel(), yy.ravel(), np.ones(d.size)] @ np.linalg.inv(K).T
            out /= np.linalg.norm(rays, axis=1).reshape(d.shape)
    else:
        raise ToolError(f'Unsupported depth convention: {kind}, {units}')
    return out.astype(np.float32)


def register_depth(depth, K_source, K_target, T, target_size, conf=None, source_xy=None):
    """Forward unproject/transform/project; nearest splat and minimum-z collision.

    No hole filling or interpolation. source_xy is the original depth pixel.
    """
    h, w = depth.shape
    yy, xx = np.indices((h, w))
    valid = np.isfinite(depth) & (depth > 0)
    xyz = (np.c_[xx[valid], yy[valid], np.ones(valid.sum())] @ np.linalg.inv(K_source).T)*depth[valid, None]
    xyz = xyz @ T[:3, :3].T + T[:3, 3]
    keep = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
    xyz = xyz[keep]
    src = np.c_[xx[valid], yy[valid]][keep] if source_xy is None else source_xy[valid][keep]
    confidence = conf[valid][keep] if conf is not None else None
    uvz = xyz @ K_target.T
    uv = np.floor(uvz[:, :2]/uvz[:, 2:3]+.5).astype(int)
    W, H = target_size
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    uv, xyz, src = uv[inside], xyz[inside], src[inside]
    flat = uv[:, 1]*W+uv[:, 0]
    order = np.argsort(xyz[:, 2], kind='stable')
    _, first = np.unique(flat[order], return_index=True)
    take = order[first]
    out = np.zeros(H*W, np.float32)
    correspond = np.full((H*W, 2), -1, np.int32)
    out[flat[take]] = xyz[take, 2]
    correspond[flat[take]] = src[take]
    result = dict(depth=out.reshape(H, W), valid=(out > 0).reshape(H, W), K=np.asarray(K_target, float),
                  source_xy=correspond.reshape(H, W, 2))
    if confidence is not None:
        c = np.zeros(H*W, np.uint8)
        c[flat[take]] = confidence[inside][take]
        result['conf'] = c.reshape(H, W)
    return result


def adapt_depth(bundle, frame, pair, cam, coordinate_spaces, clock_bound_ms=2.):
    raw = bundle.depth(pair)
    if raw is None:
        return None
    conf = bundle.confidence(pair)
    h, w = raw.shape
    yy, xx = np.indices((h, w))
    source_xy = np.stack([xx, yy], axis=-1).astype(np.int32)
    if bundle.orientation['mirrored']:
        raw, source_xy = np.fliplr(raw), np.fliplr(source_xy)
        if conf is not None:
            conf = np.fliplr(conf)
    spec = cam['source']['depth']
    resolver = getattr(bundle, '_capture_calibration_resolver', None)
    if resolver is None:
        resolver = bundle._capture_calibration_resolver = CalibrationResolver(bundle)
    depth_frame = resolver.rows[pair['frame_id']]
    resolved = resolver.depth(depth_frame, (w, h))
    K = resolved['K']
    size = coordinate_spaces.data['native']
    depth_cal = resolved['calibration']
    if resolved['inline']:
        spec = dict(spec, relation='registered_sample_calibration' if spec['registered_to_rgb'] else 'physical_extrinsics')
        T = extrinsics_metres(depth_cal['depth_to_rgb'], depth_cal['depth_to_rgb_units'])
        if spec['registered_to_rgb'] and not np.allclose(T, np.eye(4), atol=1e-8):
            raise ToolError(f"Unusable depth observation {depth_frame['id']}: registered image transform must be identity")
        spec['depth_to_rgb'] = T.ravel().tolist()
    elif spec['registered_to_rgb'] and spec['intrinsics'] is not None:
        explicit = scaled_K(spec['intrinsics'], spec['reference'], (w, h))
        if not np.allclose(explicit, K, atol=1e-4):
            raise ToolError('Registered depth intrinsics disagree with the declared scaled RGB relation')
    df = bundle.depth_format or {'type': 'z', 'units': 'm'}
    # Rectify native depth categorically. Convert range after rectification so
    # the radial ray length uses its rectilinear pixel, not its distorted pixel.
    lens = lens_spec(depth_cal, size)
    depth_lut = lut_from_spec(lens)
    if depth_lut is not None:
        q = depth_lut.map_grid(np.c_[xx.ravel(), yy.ravel()], (w, h))
        mx, my = q[:, 0].reshape(h, w).astype('float32'), q[:, 1].reshape(h, w).astype('float32')
        raw = cv2.remap(raw, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        source_xy = cv2.remap(source_xy.astype('float32'), mx, my, cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(-1, -1)).astype(np.int32)
        if conf is not None:
            conf = cv2.remap(conf, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    z = depth_to_z(raw, K, df['type'], df['units'])
    target_K = scaled_K(cam['K'], (cam['width'], cam['height']), (w, h))
    result = register_depth(z, K, target_K, np.asarray(spec['depth_to_rgb']).reshape(4, 4), (w, h), conf, source_xy)
    result.update(t=np.float64(pair['t']), dt_ms=np.float64(pair['dt_ms']),
                  t_unc_ms=np.float64(abs(pair['dt_ms'])+max(0., frame.get('exposure_s', 0))*500+clock_bound_ms),
                  provenance=np.array(json.dumps(dict(chunk=pair['chunk'], chunk_frame=pair['chunk_frame'],
                    frame_id=pair['frame_id'], conversion=f"{df['type']}:{df['units']} -> z:m",
                    registration=spec['relation'], rectification=lens['state'],
                    depth_K_source=resolved['depth_K_source'], association=resolved['association'],
                    derivation_version=DERIVATION_VERSION, K_depth=K.ravel().tolist(),
                    K_depth_reference=[w, h], K_rgb_reference=list(size),
                    K_rgb=cam['frames'][str(frame['id'])]['K'],
                    grid_relation=cam['frames'][str(frame['id'])]['grid_relation'],
                    depth_observation=depth_frame.get('depth_observation'),
                    resampling='nearest + minimum-z z-buffer', source_xy_space='stored_depth_pixels'))))
    return result


def _roi_iou(a, b):
    if a is None or b is None:
        return 0.
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0., x1-x0)*max(0., y1-y0)
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union > 0 else 0.




def _motion(frame):
    own = frame.get('flow_object_px')
    flow = (frame.get('flow_px') or 0.) if own is None else own
    dt = frame.get('source_interval_s')
    if frame.get('target_rgb_fps') == 15 and type(dt) in (int, float) and 0.04 < dt < 0.09:
        return flow / (30 * dt)
    return flow


def _capture_quality(frame):
    """Optional v1 centre measurements. Never promote a phone box to an object mask."""
    q = frame.get("frame_quality")
    if (not isinstance(q, dict) or q.get("version") != 1
            or q.get("scope") not in ("tracked_core", "scene")):
        return None

    def valid(key, limit):
        v = q.get(key)
        return type(v) in (float, int) and 0 <= v <= limit

    if not (all(valid(k, 255) for k in ("p95", "subject_p95", "mean", "subject_mean"))
            and all(valid(k, 1) for k in ("bright", "subject_bright"))
            and valid("laplacian_variance", 1020**2)):
        return None
    # Both crops must agree. A lamp just behind the object can saturate the centre.
    extreme = (max(q["p95"], q["subject_p95"]) < 40
               or (min(q["mean"], q["subject_mean"]) > 185
                   and min(q["bright"], q["subject_bright"]) > 0.08))
    # The 4-neighbour Laplacian amplifies white noise variance by 4² + 4.
    # This is a proxy on processed Y. Never let it dominate the motion ranking.
    noise = q["flat_noise_rms"] if valid("flat_noise_rms", 255) else None
    detail = max(0., q["laplacian_variance"] - 20 * noise**2) if noise is not None else None
    return extreme, detail


def _working_frame(fs, part):
    def legacy(i):
        return _motion(fs[i]), -(fs[i].get("sharpness") or 0.), i

    quality = {i: _capture_quality(fs[i]) for i in part}
    # Discard distant motion outliers before checking whether the remaining
    # candidates have comparable measurements. An untracked but much faster
    # frame shouldn't disable a valid comparison between two steady ones.
    fastest = min(part, key=legacy)
    limit = _motion(fs[fastest]) + 0.05
    candidates = [i for i in part if _motion(fs[i]) <= limit]
    if any(quality[i] is None for i in candidates):
        return fastest
    # Retain every time bin, even when the whole bin is poor. Only trade motion
    # for better detail within 0.05 thumbnail pixels (~0.6 px at 1920).
    extreme = min(quality[i][0] for i in candidates)
    tied = [i for i in candidates if quality[i][0] == extreme]
    best = min(tied, key=legacy)
    if any(quality[i][1] is None for i in tied):
        return best
    strongest = max(tied, key=lambda i: (quality[i][1], -_motion(fs[i]), -i))
    return strongest if quality[strongest][1] > max(4., 1.5 * quality[best][1]) else best


def view_bins(fs, scan, cap, stationary):
    """Give a stationary orbit more slots where the view changes, with a time floor.

    A turning object can move independently of phone attitude. Its bins and all
    recordings without the new quality telemetry retain their original spacing.
    """
    slots = min(cap, len(scan))
    if stationary and slots >= 2 and len(scan) >= 2*slots and any(fs[i].get("frame_quality") for i in scan):
        try:
            q = np.asarray([fs[i].get("attitude") for i in scan], dtype=float)
        except (ValueError, TypeError):
            q = None
        if q is not None and q.shape == (len(scan), 4) and np.all(np.abs(np.linalg.norm(q, axis=1)-1) < 0.02):
            q /= np.linalg.norm(q, axis=1)[:, None]
            x, y, z, w = q.T
            axis = np.stack((2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), axis=1)
            arc = np.linalg.norm(np.diff(axis, axis=0), axis=1)
            # Keep at least half the normal time density. Limit the contribution
            # of isolated jumps, shake and timestamp gaps to one normal interval.
            weight = 1 + np.clip((np.r_[0., arc] - 0.001) / 0.012, 0, 1)
            cumulative = np.cumsum(weight)
            cuts = np.searchsorted(cumulative, cumulative[-1] * np.arange(1, slots) / slots) + 1
            return np.split(np.asarray(scan), cuts)
    return np.array_split(np.asarray(scan), slots)


def working_frames(fs, chosen, seed, cap, min_scan=20, stationary=False):
    """Full-resolution frames for reconstruction: the scan phase only, the steadiest of each time bin.

    The recording starts before the tap (aiming, focus lock, countdown); reconstruction reads the
    scan. Spreading the budget over the whole recording spent a fifth of it on pre-roll and left the
    scan sampled every 0.27 s while the object turned 34 deg/s. The scan is cut into bounded
    bins and each gives a well-exposed steady frame when available, using motion of the object in the image
    (``flow_object_px``: optical flow inside the phone's own tracking box against the previous
    source frame; without a box the whole-image ``flow_px``, which a small object mostly escapes):
    motion during the exposure is what blurs. The tapped frame stays in, as before. None when the
    recording names no scan phase or it holds too few tracked frames."""
    scan=[i for i in chosen if fs[i].get('phase')=='scan' and not fs[i].get('focus_transition')]
    if len(scan)<min_scan:
        return None
    out=set()
    for part in view_bins(fs, scan, cap, stationary):
        out.add(int(_working_frame(fs, part)))
    if seed not in out:
        if len(out)>=cap: out.remove(min(out,key=lambda i:(abs(i-seed),i)))
        out.add(seed)
    return out


def select_route_frames(frames, seed_id, cfg=settings, *, stationary=False):
    """Bounded v2 observations. Selection does not require depth or estimate poses.

    use.track names segmentation images; use.pose is the retained working-image
    compatibility field, not pose validity. All source rows remain in frames.json.
    """
    fs = [dict(f) for f in sorted(frames, key=lambda f:(f['t'],f['id']))]
    ids = [f['id'] for f in fs]
    if not fs or seed_id not in ids:
        raise ToolError('The tapped frame could not be decoded')
    if cfg.hh_track_hard_cap < 1 or cfg.hh_max_pose_frames < 1:
        raise ToolError('Observation budgets must be positive')
    if any(b <= a for a,b in zip(ids,ids[1:])):
        raise ToolError('Frame ids must increase with time')
    def subset(source, cap):
        out = {source[i] for i in np.unique(np.round(np.linspace(0,len(source)-1,min(cap,len(source)))).astype(int))}
        seed=ids.index(seed_id)
        if seed not in out:
            if len(out)>=cap: out.remove(min(out,key=lambda i:abs(i-seed)))
            out.add(seed)
        return out
    chosen=subset(list(range(len(fs))),cfg.hh_track_hard_cap)
    working = working_frames(fs, sorted(chosen), ids.index(seed_id), cfg.hh_max_pose_frames,
                             stationary=stationary)
    if working is None:
        seed_index = ids.index(seed_id)
        stable = sorted(i for i in chosen if not fs[i].get("focus_transition") or i == seed_index)
        working = subset(stable, cfg.hh_max_pose_frames)
    for i,f in enumerate(fs): f['use']={'track':i in chosen,'pose':i in working,'dense':False}
    ts=[fs[i]['t'] for i in sorted(chosen)]
    warnings=[]
    if len(chosen)<len(fs): warnings.append(f'Observation budget: selected {len(chosen)} of {len(fs)} RGB frames; original data retained.')
    if any(b['t']-a['t']>getattr(cfg,'hh_max_track_gap_s',.2) for a,b in zip(fs,fs[1:])):
        warnings.append('Recording has a source timestamp gap; no missing depth was invented.')
    return fs, {'route':'v2','track':len(chosen),'pose':len(working),'dense_hint':0,'stride':None,
        'overflow':False,'thinned':len(chosen)<len(fs),'mandatory_ids':[seed_id],
        'observed_max_gap_s':float(max(np.diff(ts),default=0)),
        'source_gaps':[{'from_id':a['id'],'to_id':b['id'],'dt_s':b['t']-a['t']} for a,b in zip(fs,fs[1:]) if b['t']-a['t']>getattr(cfg,'hh_max_track_gap_s',.2)], 'warnings':warnings}
