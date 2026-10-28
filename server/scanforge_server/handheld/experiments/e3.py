"""E3 measured depth bias and withheld-dimension similarity scale.

python -m scanforge_server.handheld.experiments.e3 {depth,similarity} INPUT.json --out REPORT
    [--table EXTERNAL_CALIBRATION_TABLE]
Real recordings are pending. Synthetic tests do not certify a phone's calibration.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .. import calibration
from ..provenance import atomic_json


def calibrate_depth(recorded_z_m, reference_z_m, *, device_model, depth_format,
                    distance_band_m, references, table_path=None):
    """Fit reference = scale * recorded + offset to CALIPERED measurements.

    One row per independent measurement (not thousands of correlated depth pixels).
    The caller must separate distance bands/devices/formats and supply measured references.
    """
    x, y = np.asarray(recorded_z_m, float), np.asarray(reference_z_m, float)
    if (x.ndim != 1 or x.shape != y.shape or len(x) < 3 or not np.isfinite(x).all()
            or not np.isfinite(y).all() or np.any(x <= 0) or np.any(y <= 0)):
        raise ValueError('At least three positive finite paired reference measurements required')
    lo, hi = distance_band_m
    if np.any((x < lo) | (x >= hi)):
        raise ValueError('Recorded measurements must lie in the declared distance band')
    A = np.column_stack([x, np.ones_like(x)])
    fit, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    if rank < 2:
        raise ValueError('Depth bias slope unobservable: vary calibration distances')
    residual = y - A@fit
    entry = {'device_model': device_model, 'depth_format': depth_format,
             'distance_band_m': list(distance_band_m),
             'bias': {'scale_factor': float(fit[0]), 'offset_m': float(fit[1])},
             'uncertainty_m': float(np.sqrt(np.sum(residual**2)/(len(x)-2))),
             'reference_count': len(references), 'references': references,
             'date': datetime.now(timezone.utc).isoformat(), 'source': 'E3',
             'fit': {'samples': len(x), 'convention': 'corrected_z_m = scale_factor * recorded_z_m + offset_m',
                     'residual_max_m': float(np.max(np.abs(residual)))}}
    calibration.validate({'version': 1, 'entries': {
        calibration.entry_key(device_model, depth_format, distance_band_m): entry}})
    if table_path is not None:
        calibration.save_entry(entry, table_path)
    return entry


def evaluate_similarity(model_depth, measured_depth_m, frame_ids, calibration_frames, withheld_dimensions):
    x, y, ids = np.asarray(model_depth, float), np.asarray(measured_depth_m, float), np.asarray(frame_ids)
    if x.ndim != 1 or x.shape != y.shape or x.shape != ids.shape:
        raise ValueError('Depth/frame arrays must have matching one-dimensional shapes')
    good = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    train = good & np.isin(ids, calibration_frames)
    holdout = good & ~np.isin(ids, calibration_frames)
    if not train.any() or not holdout.any() or not withheld_dimensions:
        raise ValueError('Require calibration frames, withheld frames and withheld caliper dimensions')
    # Balanced per frame; large foreground pixel counts must not dominate the fit.
    scale = float(np.median([np.median(y[train & (ids == i)]/x[train & (ids == i)])
                            for i in np.unique(ids[train])]))
    dimensions = {}
    for name, row in withheld_dimensions.items():
        measured, model = float(row['measured_m']), float(row['model'])
        if not np.isfinite([measured, model]).all() or measured <= 0 or model <= 0:
            raise ValueError('Withheld dimensions must be positive finite caliper measurements')
        dimensions[name] = {'estimated_m': model*scale, 'measured_m': measured,
                            'relative_error': abs(model*scale/measured-1)}
    maximum = max(r['relative_error'] for r in dimensions.values())
    return {'meters_per_unit': scale, 'calibration_frames': sorted(int(i) for i in np.unique(ids[train])),
            'withheld_frames': sorted(int(i) for i in np.unique(ids[holdout])),
            'withheld_depth_median_error_m': float(np.median(np.abs(x[holdout]*scale-y[holdout]))),
            'dimensions': dimensions, 'max_relative_error': maximum,
            'scale_status': 'metric' if maximum <= .01 else 'unscaled',
            'note': 'Manufacturing errors belong to reference metadata, not sensor-bias residuals.'}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['depth', 'similarity'])
    p.add_argument('input', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--table', type=Path)
    a = p.parse_args(argv)
    data = json.loads(a.input.read_text(encoding='utf-8'))
    report = calibrate_depth(**data, table_path=a.table) if a.action == 'depth' else evaluate_similarity(**data)
    atomic_json(a.out, report)
    print(a.out)


if __name__ == '__main__':
    main()
