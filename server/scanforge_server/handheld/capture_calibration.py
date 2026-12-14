"""Recording-boundary association and calibration, with explicit derivation provenance.

Nearest timestamp pairing and its half-depth-interval tolerance are unchanged. Callback
row identity never establishes physical simultaneity. New inline calibration is strict:
malformed metadata identifies the unusable observation and aborts this derivation.
It never silently substitutes a legacy K or publishes a partially calibrated derivation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scanforge_server.tools import ToolError

DERIVATION_VERSION = 'capture-calibration-v3-origin-aware'


def scaled_K(K, source_size, target_size, pixel_origin='top_left_pixel_centre'):
    ref = np.asarray(source_size, float)
    raw = np.asarray(K, float)
    if (ref.shape != (2,) or not np.isfinite(ref).all() or np.any(ref <= 0)
            or raw.size != 9 or not np.isfinite(raw).all()):
        raise ToolError('Invalid intrinsic matrix or reference dimensions')
    sx, sy = np.asarray(target_size, float) / ref
    if pixel_origin not in ('top_left_pixel_centre', 'top_left_pixel_corner'):
        raise ToolError('Unsupported intrinsic coordinate origin')
    # Corner-origin source: T(-.5) @ scale @ Kraw. Do NOT shift before scaling.
    tx, ty = (-.5, -.5) if pixel_origin == 'top_left_pixel_corner' else ((sx-1)/2, (sy-1)/2)
    A = np.array([[sx, 0, tx], [0, sy, ty], [0, 0, 1.]])
    K = A @ raw.reshape(3, 3)
    if (K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1])
            or abs(K[0, 1]) > 1e-8 or abs(K[1, 0]) > 1e-8):
        raise ToolError('Invalid PINHOLE intrinsics (including skew)')
    return K


def rgb_K(frame, calibration, size):
    origin = frame.get('K_pixel_origin', 'top_left_pixel_centre') if 'K' in frame else calibration.get('pixel_origin', 'top_left_pixel_centre')
    return scaled_K(frame.get('K', calibration.get('intrinsics')),
                    frame.get('K_ref', calibration.get('intrinsics_reference')), size, origin)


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
    pixel_origin: str = 'top_left_pixel_centre'

    def __post_init__(self):
        self.values = np.asarray(self.values, float)
        self.center = np.asarray(self.center, float)
        self.reference = np.asarray(self.reference, float)
        if self.pixel_origin not in ('top_left_pixel_centre', 'top_left_pixel_corner'):
            raise ToolError('Unsupported lens coordinate origin')
        if (self.center.shape != (2,) or self.reference.shape != (2,) or not np.isfinite(self.center).all()
                or not np.isfinite(self.reference).all() or np.any(self.reference <= 0)):
            raise ToolError('Invalid lens distortion center/reference dimensions')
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

    def map_grid(self, points, size, *, inverse=False):
        """Integer-centre grid <-> RAW calibration coordinates, preserving raw LUT radius.

        For Apple's documented corner origin the reference sample centres are
        (p+.5)*ref/size. The raw center and radial domain are never shifted/recomputed.
        """
        shift = 0. if self.pixel_origin == 'top_left_pixel_corner' else .5
        p = (np.asarray(points, float)+.5)*self.reference/size-shift
        q = self.rectify(p) if inverse else self.distort(p)
        return (q+shift)*np.asarray(size)/self.reference-.5


def lut_from_spec(lens):
    return (RadialLUT(lens['values'], lens['center'], lens['reference'], lens.get('pixel_origin', 'top_left_pixel_centre'))
            if lens['values'] is not None else None)


def depth_rays(pixel_xy, size, resolved, *, mirrored=False):
    """Calibrated rays for selected original stored depth pixels, integer-centre inputs."""
    pixels = np.asarray(pixel_xy, float).reshape(-1, 2).copy()
    if mirrored:
        pixels[:, 0] = size[0]-1-pixels[:, 0]
    lut = lut_from_spec(lens_spec(resolved['calibration'], size))
    if lut is not None:
        pixels = lut.map_grid(pixels, size, inverse=True)
    return np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(resolved['K']).T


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


def lens_spec(cal, size):
    lut = cal.get('distortion_lut', cal.get('lensDistortionLookupTable'))
    inverse = cal.get('inverse_distortion_lut', cal.get('inverseLensDistortionLookupTable'))
    ref = cal.get('intrinsics_reference', cal.get('depth_intrinsics_reference', list(size)))
    center = cal.get('distortion_center', cal.get('lensDistortionCenter'))
    origin = cal.get('pixel_origin', 'top_left_pixel_centre')
    if lut is not None and not cal.get('rectified', False):
        if center is None:
            raise ToolError('Lens distortion LUT has no distortion center')
        RadialLUT(lut, center, ref, origin)
        state = 'lut_rectified'
    else:
        state = 'already_rectified' if cal.get('rectified', False) else 'unavailable'
    if inverse is not None:
        RadialLUT(inverse, center, ref, origin)
    return dict(values=lut if state == 'lut_rectified' else None, inverse_values=inverse,
                center=center, reference=list(ref), pixel_origin=origin,
                origin_provenance=cal.get('pixel_origin_provenance', 'historical_untagged_integer_centre_assumption'),
                direction='rectified_to_distorted',
                inverse_direction='distorted_to_rectified', inverse_used='numerical_inverse_of_forward',
                domain='radius/max_radius in reference dimensions', state=state)


class CalibrationResolver:
    def __init__(self, bundle):
        self.bundle = bundle
        self.first_calibration = bundle.calibration or {}
        self.rows = {f['id']: f for f in bundle.frames}
        self.rgb = sorted((f for f in bundle.frames if 't_rgb' in f and 'seg' in f), key=lambda f: f['t_rgb'])
        self.rgb_times = np.asarray([f['t_rgb'] for f in self.rgb], float)
        self.samples = bundle.depth_samples()
        self.sample_times = np.asarray([s["t"] for s in self.samples], float)
        fps = (bundle.depth_format or {}).get('fps')
        self.interval = 1 / fps if fps else (float(np.median(np.diff([s['t'] for s in self.samples]))) if len(self.samples) > 1 else 0.)
        for sample in self.samples:
            self.inline(self.rows[sample['frame_id']])

    def associated_rgb(self, t):
        if not len(self.rgb_times):
            return None
        j = int(np.searchsorted(self.rgb_times, t))
        i = min((i for i in (j-1, j) if 0 <= i < len(self.rgb)), key=lambda i: abs(self.rgb_times[i]-t))
        return self.rgb[i] if abs(self.rgb_times[i]-t) <= self.interval/2+1e-9 else None

    def depth_for_rgb(self, frame):
        return pair_depth(frame['t_rgb'], self.samples, self.interval)

    def inline(self, row):
        if 'depth_cal' not in row:
            return None
        c = row['depth_cal']
        try:
            if not isinstance(c, dict) or type(c.get('version')) is not int or c['version'] not in (1, 2):
                raise ValueError('unsupported depth_cal version')
            origin = 'top_left_pixel_corner' if c['version'] == 2 else 'top_left_pixel_centre'
            if c.get('pixel_origin') != origin:
                raise ValueError('unsupported pixel origin')
            if c['version'] == 2 and c.get('source') != 'AVCameraCalibrationData':
                raise ValueError('corner-origin version 2 requires explicit AVCameraCalibrationData identity')
            if type(c.get('registered_to_rgb')) is not bool:
                raise ValueError('missing registration convention')
            scaled_K(c['depth_intrinsics'], c['depth_intrinsics_reference'], (1, 1), origin)
            if c.get('depth_to_rgb_direction') != 'depth_to_rgb' or c.get('depth_to_rgb_units') not in ('m', 'mm'):
                raise ValueError('missing extrinsic conventions')
            T = np.asarray(c['depth_to_rgb'], float)
            if T.size not in (12, 16) or not np.isfinite(T).all():
                raise ValueError('invalid extrinsic matrix')
            T = extrinsics_metres(T, c['depth_to_rgb_units'])
            if c['registered_to_rgb'] and not np.allclose(T, np.eye(4), atol=1e-8):
                raise ValueError('registered image transform must be identity')
            lens_spec(c, c['depth_intrinsics_reference'])
        except (KeyError, TypeError, ValueError, ToolError) as e:
            raise ToolError(f"Unusable depth observation {row['id']}: invalid depth_cal: {e}") from e
        return c

    def depth(self, row, size):
        c = self.inline(row)
        rgb = self.associated_rgb(row['t_depth']) if 't_depth' in row else None
        association = dict(method='nearest_timestamp_half_depth_interval', tolerance_s=self.interval/2,
            rgb_frame_id=rgb['id'] if rgb else None,
            rgb_minus_depth_s=float(rgb['t_rgb']-row['t_depth']) if rgb else None,
            callback_frame_id=row['id'])
        legacy = self.first_calibration
        registered = (self.bundle.depth_format or {}).get('registered_to_rgb') is True
        if c is not None:
            if c['registered_to_rgb'] != registered:
                raise ToolError(f"Unusable depth observation {row['id']}: inconsistent registration convention")
            K = scaled_K(c['depth_intrinsics'], c['depth_intrinsics_reference'], size, c['pixel_origin'])
            source = 'depth_sample.depth_cal'
        elif not registered and legacy.get('depth_intrinsics') is not None:
            c = legacy
            K = scaled_K(c['depth_intrinsics'], c['depth_intrinsics_reference'], size, c.get('pixel_origin', 'top_left_pixel_centre'))
            source = 'first_calibration.depth_intrinsics'
        elif rgb is not None and 'K' in rgb and 'K_ref' in rgb:
            c = legacy
            K = scaled_K(rgb['K'], rgb['K_ref'], size, rgb.get('K_pixel_origin', 'top_left_pixel_centre'))
            source = 'timestamp_associated_rgb.K_plus_legacy_calibration'
        else:
            c = legacy
            K = scaled_K(c.get('intrinsics'), c.get('intrinsics_reference'), size, c.get('pixel_origin', 'top_left_pixel_centre'))
            source = 'first_calibration_fallback'
        return dict(K=K, calibration=c, depth_K_source=source, association=association,
                    derivation_version=DERIVATION_VERSION, inline='depth_cal' in row)

    def rgb_calibration(self, row):
        sample = self.depth_for_rgb(row)
        if sample is not None:
            c = self.inline(self.rows[sample['frame_id']])
            if c is not None:
                return c, 'timestamp_associated_depth_cal'
        # At lower depth cadence a frame in between can borrow a nearby lens
        # map from the same settled focus, never a depth value or a camera K.
        if (row.get('target_depth_fps') == 15 or row.get('focus_group')) and not row.get('focus_transition'):
            t = row['t_rgb']
            j = int(np.searchsorted(self.sample_times, t))
            for i in sorted(range(max(0, j-2), min(j+2, len(self.samples))),
                            key=lambda k: abs(t - self.sample_times[k])):
                candidate = self.rows[self.samples[i]['frame_id']]
                if abs(t - self.sample_times[i]) > 0.08 or candidate.get('focus_transition'):
                    continue
                if candidate.get('focus_group', 0) != row.get('focus_group', 0):
                    continue
                c = self.inline(candidate)
                if c is not None:
                    return c, 'nearby_same_focus_lens_only'
        return self.first_calibration, 'first_calibration_fallback'

    def grid_relation(self, rgb_row, size):
        sample = self.depth_for_rgb(rgb_row)
        if sample is None:
            return dict(state='no_timestamp_associated_depth')
        resolved = self.depth(self.rows[sample['frame_id']], size)
        K_rgb = rgb_K(rgb_row, self.first_calibration, size)
        H = K_rgb @ np.linalg.inv(resolved['K'])
        w, h = size
        points = np.array([[0, 0, 1], [w-1, 0, 1], [0, h-1, 1], [w-1, h-1, 1], [(w-1)/2, (h-1)/2, 1.]])
        mapped = points @ H.T
        displacement = np.linalg.norm(mapped[:, :2]/mapped[:, 2:]-points[:, :2], axis=1)
        return dict(state='diagnostic_only', depth_frame_id=sample['frame_id'],
            H_depth_rectified_to_RGB_rectified=H.ravel().tolist(), reference=list(size),
            max_sampled_grid_disagreement_px=float(displacement.max()),
            provisional_advisory_over_1_native_pixel=bool(displacement.max() > 1),
            interpretation='rectified pinhole-grid relation ONLY; each raw grid uses its own lens map; not proof of physical registration')
