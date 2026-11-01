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
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import settings
from ..pipeline.tools import Cancelled, ToolError
from .bundle import Bundle, R_CAM_FROM_DEVICE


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


def scaled_K(K, source_size, target_size):
    """Exact centre-preserving resize: x' = (x + .5) * sx - .5."""
    sx, sy = np.asarray(target_size, float) / source_size
    A = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])
    return A @ np.asarray(K, float).reshape(3, 3)


def fit_size(size, side):
    s = min(1., side / max(size))
    return tuple(max(1, round(v*s)) for v in size)


def _project(points, H):
    p = np.c_[np.asarray(points, float).reshape(-1, 2), np.ones(np.asarray(points).size // 2)] @ np.asarray(H).T
    return p[:, :2] / p[:, 2:3]


@dataclass
class RadialLUT:
    """Apple relative radial magnification in calibration reference pixels.

    lensDistortionLookupTable is RECTIFIED -> DISTORTED (inverse sampling for
    rectification); inverseLensDistortionLookupTable is the opposite direction.
    See Apple WWDC17/507 and AVCameraCalibrationData.h reference implementation.
    Inverting our forward model numerically preserves a precise round trip even
    when Apple's separately sampled inverse table is an approximation.
    """
    values: object
    center: object
    reference: object

    def __post_init__(self):
        self.values = np.asarray(self.values, float)
        self.center = np.asarray(self.center, float)
        self.reference = np.asarray(self.reference, float)
        if self.values.ndim != 1 or len(self.values) < 2 or not np.isfinite(self.values).all():
            raise ToolError('Invalid lens distortion lookup table')
        self.radius = float(np.linalg.norm(np.maximum(self.center, self.reference-self.center)))
        if self.radius <= 0 or not np.isfinite(self.radius):
            raise ToolError('Invalid lens distortion reference dimensions')
        # r*(1+lerp(LUT,r)) must be monotone, including between knots.
        r = np.linspace(0, self.radius, len(self.values))
        slope = np.diff(self.values) / np.diff(r)
        if np.any(1+self.values[:-1]+r[:-1]*slope <= 0) or np.any(1+self.values[1:]+r[1:]*slope <= 0):
            raise ToolError('Lens distortion LUT is not invertible')

    def _radius_map(self, r):
        return r * (1 + np.interp(r/self.radius, np.linspace(0, 1, len(self.values)), self.values))

    def distort(self, points):
        p = np.asarray(points, float).reshape(-1, 2)
        d = p-self.center
        r = np.linalg.norm(d, axis=1)
        return self.center+d*(1+np.interp(r/self.radius, np.linspace(0, 1, len(self.values)), self.values))[:, None]

    def rectify(self, points):
        p = np.asarray(points, float).reshape(-1, 2)
        d = p-self.center
        target = np.linalg.norm(d, axis=1)
        lo = np.zeros_like(target)
        hi = np.maximum(self.radius, target / (1+self.values[-1]))
        for _ in range(45):
            mid = (lo+hi)/2
            smaller = self._radius_map(mid) < target
            lo = np.where(smaller, mid, lo)
            hi = np.where(smaller, hi, mid)
        ratio = np.divide((lo+hi)/2, target, out=np.ones_like(target), where=target > 0)
        return self.center+d*ratio[:, None]


def source_K(frame, calibration, size):
    raw = frame.get('K', calibration.get('intrinsics'))
    ref = frame.get('K_ref', calibration.get('intrinsics_reference'))
    if raw is None or ref is None:
        raise ToolError(f"Frame {frame['id']} has no calibrated RGB intrinsics")
    K = scaled_K(raw, ref, size)
    if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ToolError(f"Frame {frame['id']} has invalid RGB intrinsics")
    if abs(K[0, 1]) > 1e-8 or abs(K[1, 0]) > 1e-8:
        raise ToolError('Skewed calibration cannot be represented by a PINHOLE camera')
    return K


def extrinsics_metres(matrix, units):
    t = np.asarray(matrix, float)
    if t.size == 12:
        t = np.vstack((t.reshape(3, 4), [0, 0, 0, 1]))
    else:
        t = t.reshape(4, 4).copy()
    if units not in ('m', 'mm'):
        raise ToolError('Depth-to-RGB extrinsics need explicit m or mm units')
    if units == 'mm':
        t[:3, 3] *= .001
    R = t[:3, :3]
    if (not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or np.linalg.det(R) < .999):
        raise ToolError('Depth-to-RGB extrinsics must be a rigid transform')
    return t


def build_camera(bundle, cfg=settings):
    """Return camera.json + spaces.json data, including per-frame calibrations."""
    fmt, cal = bundle.rgb_format, bundle.calibration or {}
    if not fmt:
        raise ToolError('Recording needs RGB dimensions for calibrated decoding')
    size = (fmt['width'], fmt['height'])
    working = fit_size(size, cfg.hh_max_side)
    tracking = fit_size(working, cfg.hh_track_side)
    rows = [f for f in bundle.frames if 'seg' in f]
    ks = {str(f['id']): source_K(f, cal, size) for f in rows}
    locked = fmt['locks']['t_locked']
    stable = [ks[str(f['id'])] for f in rows if locked is None or f['t_rgb'] >= locked]
    if not stable:
        stable = list(ks.values())
    common = scaled_K(np.median(stable, axis=0), size, working)
    lut = cal.get('distortion_lut', cal.get('lensDistortionLookupTable'))
    inverse = cal.get('inverse_distortion_lut', cal.get('inverseLensDistortionLookupTable'))
    ref = cal.get('intrinsics_reference', list(size))
    center = cal.get('distortion_center', cal.get('lensDistortionCenter'))
    if lut is not None and not cal.get('rectified', False):
        if center is None:
            raise ToolError('Lens distortion LUT has no distortion center')
        RadialLUT(lut, center, ref)
        state = 'lut_rectified'
    else:
        state = 'already_rectified' if cal.get('rectified', False) else 'unavailable'
    lens = dict(values=lut if state == 'lut_rectified' else None, inverse_values=inverse,
                center=center, reference=list(ref), direction='rectified_to_distorted',
                inverse_direction='distorted_to_rectified', inverse_used='numerical_inverse_of_forward',
                domain='radius/max_radius in reference dimensions', state=state)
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
    depth = dict(intrinsics=dk, reference=dr, registered_to_rgb=registered,
                 relation='same_field_of_view_scaled_K' if registered else 'physical_extrinsics',
                 verified=False, depth_to_rgb=T.ravel().tolist(), direction=direction, units='m',
                 source_units=units, kind='already_registered' if registered else 'physical')
    frame_cameras = {str(f['id']): dict(K=ks[str(f['id'])].ravel().tolist(),
                    reference=list(size), source_K=f.get('K', cal.get('intrinsics')),
                    source_reference=f.get('K_ref', cal.get('intrinsics_reference')),
                    warp=(common @ np.linalg.inv(ks[str(f['id'])])).ravel().tolist()) for f in rows}
    cam = dict(version=1, width=working[0], height=working[1], K=common.ravel().tolist(),
               model='PINHOLE', rectified=state != 'unavailable', rectification_state=state,
               camera_position=bundle.orientation['camera_position'],
               source=dict(rgb=dict(intrinsics=cal.get('intrinsics', rows[0].get('K')),
                                    reference=cal.get('intrinsics_reference', rows[0].get('K_ref', list(size)))), depth=depth,
                           lens= lens, physical_extrinsics_3x4=cal.get('extrinsics_3x4'),
                           physical_extrinsics_units='mm' if bundle.mode.startswith('avf') else None),
               common_camera_selection='median_K_after_focus_lock', frames=frame_cameras)
    sp = dict(version=1, pixel_origin='top_left_pixel_centre', native=list(size), working=list(working),
              tracking=list(tracking), mirrored=bundle.orientation['mirrored'], lens=lens,
              K=common.ravel().tolist(), frames=frame_cameras,
              native_norm='unmirrored: x=u*width-0.5; y=v*height-0.5',
              unavailable='outside any valid image/remap footprint',
              chain=[dict(source='native', target='unmirrored', forward='horizontal_flip_if_mirrored', inverse='same'),
                     dict(source='unmirrored', target='rectified', forward='inverse_LUT' if state == 'lut_rectified' else 'identity',
                          inverse='LUT' if state == 'lut_rectified' else 'identity', rectification_state=state),
                     dict(source='rectified', target='working', forward='frames[id].warp', inverse='matrix_inverse'),
                     dict(source='working', target='tracking', forward='pixel_centre_resize', inverse='pixel_centre_resize')],
              depth_registration=dict(chain=False, inverse='unavailable', correspondence='hh/depth/f_{id:06d}.npz:source_xy'))
    return cam, sp


_LENS_CACHE: dict = {}


class CoordinateSpaces:
    def __init__(self, data):
        self.data = data
        lens = data['lens']
        self.lut = RadialLUT(lens['values'], lens['center'], lens['reference']) if lens['values'] is not None else None

    def _lens(self, p, inverse=False):
        if self.lut is None:
            return p.copy()
        # The lens map does not depend on the frame: a dense grid (a review image maps ~590k
        # pixels, 0.3 s of bisection) is the same for every frame of a recording, so the last
        # few results are reused (exact: keyed by the input bytes and the lens).
        key = None
        if len(p) > 4096:
            key = (inverse, hashlib.blake2b(np.ascontiguousarray(p).tobytes(), digest_size=16).digest(),
                   self.lut.values.tobytes(), self.lut.center.tobytes(), self.lut.reference.tobytes(),
                   tuple(self.data['native']))
            hit = _LENS_CACHE.get(key)
            if hit is not None:
                return hit.copy()
        size, ref = np.asarray(self.data['native']), np.asarray(self.lut.reference)
        # Calibration coordinates share the pixel-centre resize convention.
        p_ref = (p+.5)*ref/size-.5
        q = self.lut.rectify(p_ref) if inverse else self.lut.distort(p_ref)
        out = (q+.5)*size/ref-.5
        if key is not None:
            _LENS_CACHE[key] = out.copy()
            while len(_LENS_CACHE) > 4:
                _LENS_CACHE.pop(next(iter(_LENS_CACHE)))
        return out

    def _inside(self, p, size):
        # Whole pixel footprint, including [0,1] normalised image boundaries.
        return np.isfinite(p).all(axis=1) & (p >= -.500001).all(axis=1) & (p <= np.asarray(size)-.499999).all(axis=1)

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
                p = self._lens(p, inverse=forward)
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
            valid &= self._inside(rect, size) & self._inside(self._lens(rect), size)
        if target_norm:
            p = (p+.5)/size
        p[~valid] = np.nan
        return p

    def convert_point(self, point, source, target, frame_id):
        q = self.convert([point], source, target, frame_id)[0]
        return q.tolist() if np.isfinite(q).all() else 'unavailable'

    def remap(self, frame_id, target='working'):
        w, h = self.data[target]
        yy, xx = np.mgrid[:h, :w]
        q = self.convert(np.c_[xx.ravel(), yy.ravel()], target, 'native', frame_id)
        q[~np.isfinite(q)] = -10000
        return q[:, 0].reshape(h, w).astype('float32'), q[:, 1].reshape(h, w).astype('float32')


def decode_rgb(bundle, *, warnings=None, cancel=None):
    """Yield (stable id, BGR uint8) in segment decode order, no PTS duplication.

    Only committed metadata rows are emitted. ffmpeg reads every listed segment;
    a partial final segment emits whatever actually decodes, with a warning.
    Frames are intentionally still mirrored/distorted here.
    """
    warnings = warnings if warnings is not None else []
    segments = bundle.manifest.get('video_segments', [])
    for si, seg in enumerate(segments):
        wanted = {f['seg_frame']: f['id'] for f in bundle.frames if f.get('seg') == seg['index']}
        W, H = seg.get('width'), seg.get('height')
        if not W or not H:
            W, H = bundle.rgb_format['width'], bundle.rgb_format['height']
        partial = si == len(segments)-1 and not seg.get('complete', False)
        cmd = [settings.ffmpeg, '-hide_banner', '-loglevel', 'error', '-noautorotate',
               '-i', str(bundle.root / seg['file']), '-map', '0:v:0', '-an', '-sn',
               '-fps_mode', 'passthrough', '-pix_fmt', 'bgr24', '-f', 'rawvideo', 'pipe:1']
        with tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
            index = 0
            try:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    raw = proc.stdout.read(W*H*3)
                    if len(raw) != W*H*3:
                        if raw:
                            warnings.append(f"Segment {seg['index']} ended with an incomplete RGB frame.")
                        break
                    if index in wanted:
                        yield wanted[index], np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy()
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


def pair_depth(t, samples, interval):
    if not samples:
        return None
    times = np.fromiter((s['t'] for s in samples), float)
    j = int(np.searchsorted(times, t))
    choices = [i for i in (j-1, j) if 0 <= i < len(samples)]
    i = min(choices, key=lambda x: abs(times[x]-t))
    dt = times[i]-t
    if abs(dt) > interval/2+1e-9:
        return None
    return {**samples[i], 'dt_ms': float(dt*1000)}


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
    # Source depth calibration belongs to the DEPTH sample, not its nearest RGB.
    depth_frame = next(f for f in bundle.frames if f['id'] == pair['frame_id'])
    size = coordinate_spaces.data['native']
    if spec['registered_to_rgb']:
        K = scaled_K(source_K(depth_frame, bundle.calibration or {}, size), size, (w, h))
        if spec['intrinsics'] is not None:
            explicit = scaled_K(spec['intrinsics'], spec['reference'], (w, h))
            if not np.allclose(explicit, K, atol=1e-4):
                raise ToolError('Registered depth intrinsics disagree with the declared scaled RGB relation')
    else:
        K = scaled_K(spec['intrinsics'], spec['reference'], (w, h))
    df = bundle.depth_format or {'type': 'z', 'units': 'm'}
    # Rectify native depth categorically. Convert range after rectification so
    # the radial ray length uses its rectilinear pixel, not its distorted pixel.
    if coordinate_spaces.lut is not None:
        p = (np.c_[xx.ravel(), yy.ravel()]+.5)*np.asarray(size)/(w, h)-.5
        q = coordinate_spaces._lens(p)
        q = (q+.5)*np.array([w, h])/size-.5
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
                    registration=spec['relation'], rectification=cam['rectification_state'],
                    resampling='nearest + minimum-z z-buffer', source_xy_space='stored_depth_pixels'))))
    spec['verified'] = True
    spec['verification'] = 'declared registration, identity extrinsic and scaled intrinsics checked' if spec['registered_to_rgb'] else 'rigid extrinsic and independent depth intrinsics checked'
    return result


def _roi_iou(a, b):
    if a is None or b is None:
        return 0.
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0., x1-x0)*max(0., y1-y0)
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union > 0 else 0.


def _pose_subset(fs, times, chosen, mandatory_pose, cfg):
    """Pose frames (working images) and the dense hint, chosen among the tracking frames."""
    if len(mandatory_pose) > cfg.hh_max_pose_frames:
        raise ToolError(f'Seed and upright phase require {len(mandatory_pose)} pose frames, exceeding pose budget {cfg.hh_max_pose_frames}')
    pose = set(mandatory_pose)
    candidates = sorted(chosen-pose)
    slots = min(cfg.hh_max_pose_frames-len(pose), len(candidates))
    # Time bins (not ID bins); one quality/overlap-ranked choice in each bin.
    edges = np.linspace(times[0], times[-1]+1e-9, slots+1) if slots else []
    for lo, hi in zip(edges, edges[1:]):
        pool = [i for i in candidates if lo <= times[i] < hi]
        if pool:
            best = max(pool, key=lambda i: (fs[i].get('sharpness', 0)*(0.5+0.5*_roi_iou(fs[i].get('roi'), fs[max(0, i-1)].get('roi'))), -abs(times[i]-(lo+hi)/2)))
            pose.add(best)
    # Empty bins are filled by farthest temporal support, with sharpness as tie-break.
    while len(pose) < min(cfg.hh_max_pose_frames, len(chosen)):
        remaining = chosen-pose
        best = max(remaining, key=lambda i: (min(abs(times[i]-times[j]) for j in pose), fs[i].get('sharpness', 0)))
        pose.add(best)
    sorted_pose = sorted(pose)
    dense = {sorted_pose[i] for i in np.linspace(0, len(sorted_pose)-1, min(len(pose), cfg.hh_max_dense_frames), dtype=int)}
    return pose, dense


def select_route_frames(frames, seed_id, cfg=settings):
    """BundleSDF route (docs/BUNDLESDF-ROUTE.md R2): a dense RGB-D stream, not sparse coverage.

    Tracking frames are every RGB frame with paired depth, at most one per depth sample (the
    nearest in time, so the stream never exceeds the recorded depth rate), thinned uniformly
    to hh_track_hard_cap if longer. The seed frame is always kept (masks start there). Below
    bundlesdf_min_fps of RGB-D the recording is refused: BundleSDF tracks frame to frame and
    would otherwise silently bridge large motions. Pose/dense subsets are chosen as in the
    classic route, among the tracking frames.
    """
    fs = [dict(f) for f in sorted(frames, key=lambda f: (f['t'], f['id']))]
    ids = [f['id'] for f in fs]
    if not fs or seed_id not in ids:
        raise ToolError('The tapped frame could not be decoded')
    cap = cfg.hh_track_hard_cap
    if min(cap, cfg.hh_max_pose_frames, cfg.hh_max_dense_frames) < 1:
        raise ToolError('Handheld frame budgets must be positive')
    if any(b <= a for a, b in zip(ids, ids[1:])):
        raise ToolError('Frame ids must increase with time for the BundleSDF video')
    times = np.array([f['t'] for f in fs])
    nearest = {}
    for i, f in enumerate(fs):
        d = f.get('depth')
        if d is None:
            continue
        key = (d.get('chunk'), d.get('chunk_frame')) if 'chunk' in d else ('t', d.get('t'))
        if key not in nearest or abs(d.get('dt_ms', 0)) < abs(fs[nearest[key]]['depth'].get('dt_ms', 0)):
            nearest[key] = i
    paired = sorted(nearest.values())
    if len(paired) < 2:
        raise ToolError('The BundleSDF route needs an RGB-D video, but fewer than two frames have paired depth.')
    seed = ids.index(seed_id)
    chosen, thinned = list(paired), len(paired) > cap
    if thinned:
        chosen = [paired[k] for k in np.unique(np.round(np.linspace(0, len(paired)-1, cap)).astype(int))]
    if seed not in chosen:
        if len(chosen) >= cap:
            chosen.remove(min(chosen, key=lambda i: (abs(times[i]-times[seed]), i)))
        chosen = sorted(chosen + [seed])
    rgbd = [i for i in chosen if fs[i].get('depth') is not None]
    span = float(times[rgbd[-1]]-times[rgbd[0]])
    cadence = (len(rgbd)-1)/span if span > 0 else 0.
    gaps = np.diff(times[rgbd])
    longest = float(gaps.max()) if len(gaps) else 0.
    if cadence < cfg.bundlesdf_min_fps:
        raise ToolError(f'BundleSDF tracking needs at least {cfg.bundlesdf_min_fps:g} RGB-D frames per second, '
                        f'but this recording gives {cadence:.1f} fps ({len(rgbd)} frames with depth over {span:.1f} s). '
                        'Record again with depth enabled for the whole scan.')
    chosen = set(chosen)
    mandatory_pose = {seed} | {i for i in chosen if fs[i].get('phase') == 'upright'}
    # Bound the mandatory working images by the pose budget, keeping the seed.
    if len(mandatory_pose) > cfg.hh_max_pose_frames:
        upright = sorted(mandatory_pose - {seed})
        keep = ([upright[k] for k in np.linspace(0, len(upright)-1, cfg.hh_max_pose_frames-1, dtype=int)]
                if cfg.hh_max_pose_frames > 1 else [])
        mandatory_pose = {seed, *keep}
    pose, dense = _pose_subset(fs, times, chosen, mandatory_pose, cfg)
    for i, f in enumerate(fs):
        f['use'] = dict(track=i in chosen, pose=i in pose, dense=i in dense)
    warnings = []
    if thinned:
        warnings.append(f'Recording longer than the BundleSDF budget: {len(paired)} RGB-D frames thinned uniformly to '
                        f'{len(chosen)} ({cadence:.1f} fps).')
    actual = sorted(chosen)
    return fs, dict(route='bundlesdf', track=len(chosen), pose=len(pose), dense_hint=len(dense), stride=None,
                    overflow=False, rgbd_frames=len(paired), unpaired_rgb=len(fs)-len(paired), thinned=thinned,
                    hard_cap=cap, cadence_fps=cadence, min_fps=cfg.bundlesdf_min_fps, longest_gap_s=longest,
                    observed_max_gap_s=float(max(np.diff(times[actual]), default=0)),
                    mandatory_ids=[fs[i]['id'] for i in sorted(mandatory_pose)], warnings=warnings)


def select_frames(frames, seed_id, cfg=settings):
    """Whole-duration stride, mandatory event neighbours; pose subset by time,
    sharpness and ROI overlap. Capture gaps are reported separately from sampling
    gaps: no selector can manufacture missing observations.
    """
    fs = [dict(f) for f in sorted(frames, key=lambda f: (f['t'], f['id']))]
    if not fs or seed_id not in {f['id'] for f in fs}:
        raise ToolError('The tapped frame could not be decoded')
    if min(cfg.hh_max_track_frames, cfg.hh_track_hard_cap, cfg.hh_max_pose_frames, cfg.hh_max_dense_frames) < 1 or cfg.hh_max_track_gap_s <= 0:
        raise ToolError('Handheld frame budgets and maximum gap must be positive')
    n = len(fs)
    times = np.array([f['t'] for f in fs])
    gaps = np.flatnonzero(np.diff(times) > cfg.hh_max_track_gap_s+1e-6)
    mandatory_pose = {i for i, f in enumerate(fs) if f['id'] == seed_id or f.get('phase') == 'upright'}
    mandatory = mandatory_pose | {0, n-1}
    for i, f in enumerate(fs):
        if f.get('transitions'):
            mandatory.update(range(max(0, i-1), min(n, i+2)))
    for i in gaps:
        mandatory.update([int(i), int(i+1)])
    # Test each stride against actual timestamps, within uninterrupted runs.
    # Mandatory frames can change the count non-monotonically with stride. Check
    # BOTH constraints before falling back to the explicit overflow budget.
    chosen, stride = None, 1
    fallback, fallback_stride, smallest = None, 1, n
    blocks = np.split(np.arange(n), gaps+1)
    for s in range(n, 0, -1):
        ids = set(mandatory)
        good = True
        for block in blocks:
            uniform = list(block[::s])
            if uniform[-1] != block[-1]:
                uniform.append(int(block[-1]))
            ids.update(int(i) for i in uniform)
            covered = sorted(i for i in ids if block[0] <= i <= block[-1])
            if any(times[b]-times[a] > cfg.hh_max_track_gap_s+1e-6 for a, b in zip(covered, covered[1:])):
                good = False
                break
        if good:
            smallest = min(smallest, len(ids))
            if len(ids) <= min(cfg.hh_max_track_frames, cfg.hh_track_hard_cap):
                chosen, stride = ids, s
                break
            if fallback is None and len(ids) <= cfg.hh_track_hard_cap:
                fallback, fallback_stride = ids, s
    if chosen is None:
        chosen, stride = fallback, fallback_stride
    if chosen is None:
        raise ToolError(f'recording too long for the tracking budget: {smallest} required frames exceed hard cap {cfg.hh_track_hard_cap}')
    # A short recording already fits both budgets. Subsampling it merely to
    # satisfy the maximum gap throws away usable motion overlap (and can drop
    # predeclared evaluation/calibration observations). Keep its temporal support;
    # long recordings retain the time/sharpness/ROI policy below.
    if n <= min(cfg.hh_max_track_frames, cfg.hh_track_hard_cap, cfg.hh_max_pose_frames):
        chosen, stride = set(range(n)), 1
    pose, dense = _pose_subset(fs, times, chosen, mandatory_pose, cfg)
    for i, f in enumerate(fs):
        f['use'] = dict(track=i in chosen, pose=i in pose, dense=i in dense)
    warnings = []
    overflow = len(chosen) > cfg.hh_max_track_frames
    if overflow:
        warnings.append(f'Tracking budget explicitly overflowed: {len(chosen)} > {cfg.hh_max_track_frames} (hard cap {cfg.hh_track_hard_cap}); cadence and mandatory frames preserved.')
    if len(gaps):
        warnings.append(f'{len(gaps)} source timestamp gap(s) exceed the tracking gap limit; endpoints kept, missing observations unavailable.')
    actual = sorted(chosen)
    return fs, dict(track=len(chosen), pose=len(pose), dense_hint=len(dense), stride=stride, overflow=overflow,
                    max_track_gap_s=cfg.hh_max_track_gap_s, observed_max_gap_s=float(max(np.diff(times[actual]), default=0)),
                    source_gaps=[dict(before=fs[i]['id'], after=fs[i+1]['id'], seconds=float(times[i+1]-times[i])) for i in gaps],
                    mandatory_ids=[fs[i]['id'] for i in sorted(mandatory)], warnings=warnings)
