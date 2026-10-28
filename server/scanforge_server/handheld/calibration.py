"""Measured E3 depth calibration; an absent table is the normal, uncalibrated state.

``load(path=None)`` / ``save(table, path=None)`` use
``settings.data / 'calibration/depth_calibration.json'``. ``validate`` raises
ValueError on invalid data. ``save_entry(entry, path=None)`` inserts/replaces one
entry. ``lookup(device, depth_format, distance_m, *, table=None, path=None)``
returns an entry or None. Device is a model string or a manifest device dict;
depth_format must include manifest ``mode`` as well as width, height, filtered.

Table: {version: 1, entries: {entry_key(...): entry}}. Entry fields:
device_model, depth_format, distance_band_m [inclusive low, exclusive high],
bias {scale_factor, offset_m}, uncertainty_m (absolute depth uncertainty),
reference_count, date (ISO date/time), source 'E3', references. Each reference
has id, kind, measurement_method 'calipers', measured_dimensions_m (name:value).
Printed references additionally require manufacturing_error_m (name:value,
measured minus nominal), kept separate from sensor uncertainty. No nominal CAD
dimensions are accepted as measured references. Bias convention is explicit:
corrected_z_m = scale_factor * recorded_z_m + offset_m.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

from ..config import settings
from .provenance import atomic_json


def table_path() -> Path:
    return settings.data / "calibration" / "depth_calibration.json"


def _number(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Calibration numbers must be finite")
    if positive and value <= 0:
        raise ValueError("Calibration dimensions and scale factors must be positive")
    return float(value)


def format_key(depth_format: dict) -> dict:
    """Calibration identity uses source mode, native depth resolution and filtering."""
    if not isinstance(depth_format, dict):
        raise ValueError("depth_format must be a dictionary")
    mode = depth_format.get("mode")
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError("depth_format.mode is required")
    result = {"mode": mode}
    for k in ("width", "height"):
        value = depth_format.get(k)
        if type(value) is not int or value < 1:
            raise ValueError(f"depth_format.{k} must be a positive integer")
        result[k] = value
    if type(depth_format.get("filtered")) is not bool:
        raise ValueError("depth_format.filtered must be a boolean")
    result["filtered"] = depth_format["filtered"]
    return result


def _device_model(device):
    model = device.get("model") if isinstance(device, dict) else device
    if not isinstance(model, str) or not model.strip():
        raise ValueError("device_model is required")
    return model


def entry_key(device, depth_format, distance_band_m) -> str:
    return json.dumps([_device_model(device), format_key(depth_format),
                       [float(x) for x in distance_band_m]], sort_keys=True, separators=(",", ":"))


def validate(table: dict) -> dict:
    if not isinstance(table, dict) or type(table.get("version")) is not int or table["version"] != 1:
        raise ValueError("Unsupported depth calibration table version")
    if not isinstance(table.get("entries"), dict):
        raise ValueError("Calibration entries must be keyed objects")
    bands = {}
    for key, entry in table["entries"].items():
        try:
            model, fmt = _device_model(entry["device_model"]), format_key(entry["depth_format"])
            band = entry["distance_band_m"]
            if not isinstance(band, list) or len(band) != 2:
                raise ValueError("distance_band_m must be [low, high]")
            lo, hi = [_number(x) for x in band]
            if not 0 <= lo < hi:
                raise ValueError("Invalid distance band")
            if key != entry_key(model, fmt, band):
                raise ValueError("Calibration entry key disagrees with entry")
            bias = entry["bias"]
            factor = _number(bias["scale_factor"], positive=True)
            offset = _number(bias["offset_m"])
            if factor * lo + offset < 0 or factor * hi + offset <= 0:
                raise ValueError("Bias correction produces nonpositive depth in its band")
            if _number(entry["uncertainty_m"]) < 0:
                raise ValueError("uncertainty_m must be nonnegative")
            datetime.fromisoformat(entry["date"].replace("Z", "+00:00"))
            if entry["source"] != "E3":
                raise ValueError("Calibration must identify E3 reference measurements")
            refs = entry["references"]
            if not isinstance(refs, list) or not refs:
                raise ValueError("Measured references are required")
            if type(entry["reference_count"]) is not int or entry["reference_count"] != len(refs):
                raise ValueError("reference_count must equal the number of reference objects")
            ids = set()
            for ref in refs:
                if not isinstance(ref["id"], str) or not ref["id"] or ref["id"] in ids:
                    raise ValueError("Reference ids must be unique nonempty strings")
                ids.add(ref["id"])
                if ref["measurement_method"] != "calipers":
                    raise ValueError("References must be measured with calipers")
                if ref["kind"] not in ("printed", "reference"):
                    raise ValueError("Reference kind must be printed or reference")
                dims = ref["measured_dimensions_m"]
                if not isinstance(dims, dict) or not dims:
                    raise ValueError("Measured reference dimensions are required")
                for value in dims.values():
                    _number(value, positive=True)
                if ref["kind"] == "printed":
                    errors = ref["manufacturing_error_m"]
                    if not isinstance(errors, dict) or set(errors) != set(dims):
                        raise ValueError("Printed dimensions require separate manufacturing errors")
                    for value in errors.values():
                        _number(value)
            identity = entry_key(model, fmt, [])
            for other_lo, other_hi in bands.setdefault(identity, []):
                if max(lo, other_lo) < min(hi, other_hi):
                    raise ValueError("Calibration distance bands must not overlap")
            bands[identity].append((lo, hi))
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Malformed calibration entry: {exc}") from exc
    return table


def load(path=None) -> dict:
    path = Path(path) if path is not None else table_path()
    if not path.exists():
        return {"version": 1, "entries": {}}
    return validate(json.loads(path.read_text(encoding="utf-8")))


def save(table: dict, path=None) -> Path:
    path = Path(path) if path is not None else table_path()
    atomic_json(path, validate(table))
    return path


def save_entry(entry: dict, path=None) -> Path:
    table = load(path)
    key = entry_key(entry["device_model"], entry["depth_format"], entry["distance_band_m"])
    table["entries"][key] = entry
    return save(table, path)


def fingerprint() -> str | None:
    """External dependency digest for job-local stage provenance (including absence)."""
    path = table_path()
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def lookup(device, depth_format, distance_m, *, table=None, path=None) -> dict | None:
    table = load(path) if table is None else validate(table)
    try:
        model, fmt = _device_model(device), format_key(depth_format)
        distance = _number(distance_m, positive=True)
    except ValueError:
        return None
    for entry in table["entries"].values():
        lo, hi = entry["distance_band_m"]
        if (entry["device_model"] == model and format_key(entry["depth_format"]) == fmt
                and lo <= distance < hi):
            return entry
    return None
