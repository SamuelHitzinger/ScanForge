"""The normalised reconstruction request at the server boundary (docs/SCAN-MODES.md, milestone 1).

A scan request says what the user asked for: one of five modes, the rigid target, the selections drawn on the phone
(each with its own tracking and output roles) and the calibration groups the frames belong to. It records intent,
never conclusions: whether the target really moved rigidly is for the reconstruction to establish.

Where a request comes from:

- ``manifest.json`` of the recording, key ``scan_request`` (the phone's mode-and-selection record);
- the create-job API body, key ``scan_request`` (for imported recordings), stored on the job as ``scan_request_api``;
- neither: a legacy single-tap recording. Its tap (``manifest.seed``) becomes a normal-object request with one
  whole-object tap that serves tracking and output, one rigid target and one calibration group (the pass).

When both sources carry a request they must agree exactly (409 otherwise); neither silently wins.

Milestone 1 builds no new behaviour. A request is accepted only when the unchanged v2 pipeline already does what it
asks (one whole-object tap that equals the recording's seed, normal object, one calibration group of this recording);
everything else is refused before ingest, with a stable code: 400 malformed, 409 conflicting, 422 not supported yet.
The legacy ``reconstruction.segment`` choice (focus / background / occluder) stays where it was and means what it
meant; an explicit request keeps the focus segment.

Not stage code, on purpose: only ``app.py``, ``jobs.py`` and ``cli.py`` import this module, so it lies outside every
stage's code fingerprint (provenance.code_closure), and the accepted request is stored in ``job.json`` under fields
no stage reads. A stored job therefore keeps its stage fingerprints, its dataset and model revisions and its caches.
When a later milestone lets a request change processing, the fields it uses must enter that stage's fingerprint.

Semantics fixed with the user (SCAN-MODES.md section 6, 2026-11-19):
- every tapped object of a request together is ONE rigid target (they move together);
- a lasso of ``scope: "part"`` selects the whole physical part, back and thickness included, not only the visible
  surface;
- tracking may use automatically found whole-object pixels while only the selected part is output (a selection's
  roles say which it serves);
- surface mode is for flat regions.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

SCHEMA = "scanforge-scan-request-v1"
MANIFEST_KEY = "scan_request"     # in the recording's manifest.json
API_KEY = "scan_request_api"      # on the job: the request the create-job body carried, parsed
JOB_KEY = "scan_request"          # on the job: the resolved request and its admission

MODES = ("small_object", "normal_object", "large_object", "scene", "surface")
OBJECT_MODES = ("small_object", "normal_object", "large_object")
MODE_NAMES = {"small_object": "Small object", "normal_object": "Normal object", "large_object": "Large object",
              "scene": "Scene", "surface": "Surface"}
KINDS = ("tap", "lasso", "rectangle")
MODE_KINDS = {"small_object": ("tap", "lasso"), "normal_object": ("tap", "lasso"), "large_object": ("tap", "lasso"),
              "scene": (), "surface": ("rectangle",)}
ROLES = ("output", "tracking")
OPERATIONS = ("include", "exclude")
SCOPES = ("whole_object", "part", "region")
KIND_SCOPES = {"tap": ("whole_object",), "lasso": ("whole_object", "part", "region"), "rectangle": ("region",)}
TARGET_KINDS = ("rigid_object", "static_world")
# Where the poses come from. "selections": the included selections with the tracking role; "automatic_whole_object":
# whole-object pixels found automatically (a partial selection is then output only, user answer 2026-11-19);
# "static_world": everything that stands still (Scene, Surface).
TRACKING_SOURCES = {"small_object": ("selections", "automatic_whole_object"),
                    "normal_object": ("selections", "automatic_whole_object"),
                    "large_object": ("selections", "automatic_whole_object"),
                    "scene": ("static_world",), "surface": ("static_world",)}
CAMERAS = ("back", "front")
EVIDENCE = ("mask", "depth", "rays")

MAX_SELECTIONS = 64
MAX_TAPS = 8                      # whole-object taps this server segments (one tracker run each)
MAX_VERTICES = 4096
MAX_GROUPS = 64
MIN_AREA = 1e-6                   # normalised image area of a lasso or rectangle: below it the drawing is a line
SEED_TOLERANCE = 1e-6             # the accepted tap must be the recording's seed (normalised units)
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PATH = re.compile(r"^(?!/)(?!.*(?:^|/)\.\.(?:/|$))[A-Za-z0-9_./-]{1,200}$")


class RequestError(Exception):
    """A request the server will not run. ``status`` is the HTTP status, ``code`` a stable reason."""

    MALFORMED, CONFLICT, UNSUPPORTED = 400, 409, 422

    def __init__(self, status: int, code: str, message: str, path: str | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.path = status, code, message, path

    def record(self, source: str | None) -> dict:
        return {"status": "refused", "code": self.code, "http_status": self.status, "reason": self.message,
                "field": self.path, "source": source}


def _malformed(path: str, problem: str) -> RequestError:
    return RequestError(RequestError.MALFORMED, "malformed", f"The scan request is malformed: {path} {problem}.", path)


def _unsupported(code: str, message: str) -> RequestError:
    return RequestError(RequestError.UNSUPPORTED, code, message)


# --------------------------------------------------------------------------- typed reading

def _number(value, path: str, *, low=None, high=None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _malformed(path, "must be a finite number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise _malformed(path, f"must lie between {low} and {high}")
    return float(value)


def _integer(value, path: str, *, low=0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise _malformed(path, f"must be an integer of at least {low}")
    return value


def _choice(value, options, path: str) -> str:
    if value not in options:
        raise _malformed(path, "must be one of " + ", ".join(options))
    return value


def _identifier(value, path: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise _malformed(path, "must be an identifier (letters, digits, _ . : -, at most 64)")
    return value


def _object(value, path: str, allowed: tuple[str, ...]) -> dict:
    if not isinstance(value, dict):
        raise _malformed(path, "must be an object")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise _malformed(f"{path}.{unknown[0]}", "is not a known field")
    return value


def _text(value, path: str, limit: int = 200) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _malformed(path, "must be text")
    return value.strip()[:limit] or None


def _point(value, path: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise _malformed(path, "must be [x, y]")
    return [_number(value[0], f"{path}[0]", low=0.0, high=1.0), _number(value[1], f"{path}[1]", low=0.0, high=1.0)]


def _polygon(value, path: str, *, exactly: int | None = None) -> list[list[float]]:
    if not isinstance(value, (list, tuple)) or not 3 <= len(value) <= MAX_VERTICES:
        raise _malformed(path, f"must be a list of 3 to {MAX_VERTICES} points")
    if exactly is not None and len(value) != exactly:
        raise _malformed(path, f"must have exactly {exactly} corners")
    points = [_point(p, f"{path}[{i}]") for i, p in enumerate(value)]
    if abs(_area(points)) < MIN_AREA:
        raise _malformed(path, "encloses no area")
    return points


def _area(points) -> float:
    return 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))


def _convex(points) -> bool:
    signs = set()
    n = len(points)
    for i in range(n):
        a, b, c = points[i], points[(i + 1) % n], points[(i + 2) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cross) > 1e-12:
            signs.add(cross > 0)
    return len(signs) == 1


def _box(value, path: str) -> list[float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise _malformed(path, "must be [x0, y0, x1, y1]")
    box = [_number(v, f"{path}[{i}]", low=0.0, high=1.0) for i, v in enumerate(value)]
    if box[0] >= box[2] or box[1] >= box[3]:
        raise _malformed(path, "must have x0 < x1 and y0 < y1")
    return box


# --------------------------------------------------------------------------- parts of a request

def _plane(value, path: str) -> dict | None:
    """The phone's plane fit under a rectangle: an anchor the PC refines, in the camera frame of its image."""
    if value is None:
        return None
    raw = _object(value, path, ("frame", "normal", "offset_m", "rms_m", "inlier_fraction", "points"))
    normal = raw.get("normal")
    if not isinstance(normal, (list, tuple)) or len(normal) != 3:
        raise _malformed(f"{path}.normal", "must be [x, y, z]")
    normal = [_number(v, f"{path}.normal[{i}]") for i, v in enumerate(normal)]
    if abs(math.sqrt(sum(v * v for v in normal)) - 1.0) > 1e-3:
        raise _malformed(f"{path}.normal", "must be a unit vector")
    return {"frame": _choice(raw.get("frame", "camera"), ("camera",), f"{path}.frame"),
            "normal": normal,
            "offset_m": _number(raw.get("offset_m"), f"{path}.offset_m"),
            "rms_m": _number(raw.get("rms_m"), f"{path}.rms_m", low=0.0),
            "inlier_fraction": _number(raw.get("inlier_fraction"), f"{path}.inlier_fraction", low=0.0, high=1.0),
            "points": _integer(raw.get("points"), f"{path}.points", low=3)}


def _geometry(kind: str, value, path: str) -> dict:
    if kind == "tap":
        raw = _object(value, path, ("point",))
        return {"point": _point(raw.get("point"), f"{path}.point")}
    if kind == "lasso":
        raw = _object(value, path, ("polygon",))
        return {"polygon": _polygon(raw.get("polygon"), f"{path}.polygon")}
    raw = _object(value, path, ("corners", "plane"))
    corners = _polygon(raw.get("corners"), f"{path}.corners", exactly=4)
    if not _convex(corners):
        raise _malformed(f"{path}.corners", "must form a convex quadrilateral")
    return {"corners": corners, "plane": _plane(raw.get("plane"), f"{path}.plane")}


def _evidence(value, path: str) -> dict | None:
    """References to what the phone measured under a selection (its mask, depth and rays): files of the recording."""
    if value is None:
        return None
    raw = _object(value, path, EVIDENCE)
    out = {}
    for name in EVIDENCE:
        if raw.get(name) is None:
            continue
        item = _object(raw[name], f"{path}.{name}", ("path", "sha256"))
        file = item.get("path")
        if not isinstance(file, str) or not _PATH.fullmatch(file):
            raise _malformed(f"{path}.{name}.path", "must be a relative path inside the recording")
        digest = item.get("sha256")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise _malformed(f"{path}.{name}.sha256", "must be a lowercase SHA-256")
        out[name] = {"path": file, "sha256": digest}
    return out or None


_SELECTION_FIELDS = ("id", "kind", "group", "frame_id", "t", "space", "image_revision", "geometry", "operation",
                     "roles", "scope", "prompt", "roi", "evidence")


def _selection(value, path: str) -> dict:
    raw = _object(value, path, _SELECTION_FIELDS)
    kind = _choice(raw.get("kind"), KINDS, f"{path}.kind")
    roles = raw.get("roles")
    if (not isinstance(roles, (list, tuple)) or not roles or not all(isinstance(r, str) for r in roles)
            or len(set(roles)) != len(roles)):
        raise _malformed(f"{path}.roles", "must be a non-empty list of distinct roles")
    roles = sorted(_choice(r, ROLES, f"{path}.roles") for r in roles)
    group = raw.get("group")
    operation = _choice(raw.get("operation", "include"), OPERATIONS, f"{path}.operation")
    scope = _choice(raw.get("scope", KIND_SCOPES[kind][0]), SCOPES, f"{path}.scope")
    if scope not in KIND_SCOPES[kind]:
        raise _malformed(f"{path}.scope", f"of a {kind} must be one of " + ", ".join(KIND_SCOPES[kind]))
    t = raw.get("t")
    return {
        "id": _identifier(raw.get("id"), f"{path}.id"),
        "kind": kind,
        # the calibration group (pass) whose frame and image the geometry is drawn on; required with several groups,
        # since two recordings both have a frame 5
        "group": None if group is None else _identifier(group, f"{path}.group"),
        "frame_id": _integer(raw.get("frame_id"), f"{path}.frame_id"),
        "t": None if t is None else _number(t, f"{path}.t", low=0.0),
        "space": _choice(raw.get("space", "native_norm"), ("native_norm",), f"{path}.space"),
        "image_revision": _text(raw.get("image_revision", "native-v1"), f"{path}.image_revision", 80) or "native-v1",
        "geometry": _geometry(kind, raw.get("geometry"), f"{path}.geometry"),
        "operation": operation,
        "roles": roles,
        "scope": scope,
        "prompt": _text(raw.get("prompt"), f"{path}.prompt"),
        "roi": _box(raw.get("roi"), f"{path}.roi"),
        "evidence": _evidence(raw.get("evidence"), f"{path}.evidence"),
    }


def _group(value, path: str) -> dict:
    """Frames that share one calibration: one pass of one recording at one focus setting."""
    raw = _object(value, path, ("id", "pass_id", "camera", "focus", "frames"))
    frames = raw.get("frames", "all")
    if frames != "all":
        span = _object(frames, f"{path}.frames", ("first_id", "last_id"))
        first = _integer(span.get("first_id"), f"{path}.frames.first_id")
        last = _integer(span.get("last_id"), f"{path}.frames.last_id")
        if last < first:
            raise _malformed(f"{path}.frames", "must have first_id <= last_id")
        frames = {"first_id": first, "last_id": last}
    focus = raw.get("focus")
    if focus is not None:
        focus_raw = _object(focus, f"{path}.focus", ("locked", "lens_position"))
        locked = focus_raw.get("locked")
        if locked is not None and not isinstance(locked, bool):
            raise _malformed(f"{path}.focus.locked", "must be true or false")
        lens = focus_raw.get("lens_position")
        focus = {"locked": locked,
                 "lens_position": None if lens is None else _number(lens, f"{path}.focus.lens_position", low=0.0, high=1.0)}
    pass_id = raw.get("pass_id")
    if pass_id is not None and not isinstance(pass_id, str):
        raise _malformed(f"{path}.pass_id", "must be text")
    camera = raw.get("camera")
    return {"id": _identifier(raw.get("id"), f"{path}.id"),
            "pass_id": (pass_id or "").strip().lower()[:80] or None,
            "camera": None if camera is None else _choice(camera, CAMERAS, f"{path}.camera"),
            "focus": focus,
            "frames": frames}


def parse(raw, where: str = "scan_request") -> dict:
    """The canonical form of a request, or RequestError(400). Checks structure and the rules that hold in every
    milestone (which tools a mode has, roles, distinct ids, non-overlapping calibration groups); what this server
    can run is a separate question (``check_intent``, ``check_recording``). Never raises anything else: a value of an
    unexpected type anywhere is a malformed request."""
    try:
        return _parse(raw, where)
    except RequestError:
        raise
    except (TypeError, ValueError, KeyError, AttributeError, IndexError, RecursionError) as exc:
        raise _malformed(where, f"cannot be read ({type(exc).__name__})") from exc


def _parse(raw, where: str) -> dict:
    raw = _object(raw, where, ("schema", "mode", "target", "tracking", "selections", "calibration_groups"))
    if raw.get("schema") != SCHEMA:
        raise _malformed(f"{where}.schema", f"must be {SCHEMA!r}")
    mode = _choice(raw.get("mode"), MODES, f"{where}.mode")
    target = _object(raw.get("target"), f"{where}.target", ("id", "kind"))
    target = {"id": _identifier(target.get("id"), f"{where}.target.id"),
              "kind": _choice(target.get("kind"), TARGET_KINDS, f"{where}.target.kind")}
    wanted = "rigid_object" if mode in OBJECT_MODES else "static_world"
    if target["kind"] != wanted:
        raise _malformed(f"{where}.target.kind", f"of {MODE_NAMES[mode]} mode must be {wanted!r}")

    tracking = _object(raw.get("tracking", {}), f"{where}.tracking", ("source",))
    tracking = {"source": _choice(tracking.get("source", TRACKING_SOURCES[mode][0]), TRACKING_SOURCES[mode],
                                  f"{where}.tracking.source")}

    items = raw.get("selections", [])
    if not isinstance(items, list) or len(items) > MAX_SELECTIONS:
        raise _malformed(f"{where}.selections", f"must be a list of at most {MAX_SELECTIONS}")
    selections = [_selection(s, f"{where}.selections[{i}]") for i, s in enumerate(items)]
    for i, s in enumerate(selections):
        if s["kind"] not in MODE_KINDS[mode]:
            raise _malformed(f"{where}.selections[{i}].kind",
                             f"{s['kind']} is not a selection tool of {MODE_NAMES[mode]} mode")
    included = [s for s in selections if s["operation"] == "include"]
    needed = (["output"] if mode != "scene" else []) + (["tracking"] if tracking["source"] == "selections" else [])
    for role in needed:
        if not any(role in s["roles"] for s in included):
            raise _malformed(f"{where}.selections", f"need an included selection with the {role} role")
    if mode == "surface" and len(included) != 1:
        raise _malformed(f"{where}.selections", "of Surface mode must include exactly one rectangle")

    groups_raw = raw.get("calibration_groups")
    if not isinstance(groups_raw, list) or not 1 <= len(groups_raw) <= MAX_GROUPS:
        raise _malformed(f"{where}.calibration_groups", f"must be a list of 1 to {MAX_GROUPS} groups")
    groups = [_group(g, f"{where}.calibration_groups[{i}]") for i, g in enumerate(groups_raw)]
    for name, ids in (("selections", [s["id"] for s in selections]), ("calibration_groups", [g["id"] for g in groups])):
        if len(set(ids)) != len(ids):
            raise _malformed(f"{where}.{name}", "must have distinct ids")
    by_pass: dict = {}
    for g in groups:
        by_pass.setdefault(g["pass_id"], []).append(g)
    for members in by_pass.values():
        if len(members) > 1 and any(g["frames"] == "all" for g in members):
            raise _malformed(f"{where}.calibration_groups", "of one pass must split its frames; 'all' leaves no room")
        spans = sorted((g["frames"]["first_id"], g["frames"]["last_id"]) for g in members if g["frames"] != "all")
        if any(b[0] <= a[1] for a, b in zip(spans, spans[1:])):
            raise _malformed(f"{where}.calibration_groups", "of one pass must not overlap")
    group_ids = {g["id"] for g in groups}
    for i, s in enumerate(selections):
        if s["group"] is None and len(groups) > 1:
            raise _malformed(f"{where}.selections[{i}].group", "must name its calibration group when there are several")
        if s["group"] is not None and s["group"] not in group_ids:
            raise _malformed(f"{where}.selections[{i}].group", "names no calibration group of the request")
    return {"schema": SCHEMA, "mode": mode, "target": target, "tracking": tracking, "selections": selections,
            "calibration_groups": groups}


# --------------------------------------------------------------------------- legacy recordings

def from_legacy(seed: dict, capture: dict | None, orientation: dict | None = None,
                rgb_format: dict | None = None) -> dict:
    """The request a single-tap recording always meant: a normal object, the tapped one, tracked and output whole,
    from one pass at one calibration. ``seed`` is bundle.Bundle.seed (already typed and in native coordinates)."""
    locks = ((rgb_format or {}).get("locks") or {}) if isinstance(rgb_format, dict) else {}
    focus_locked = locks.get("focus") if isinstance(locks, dict) else None
    selection = {
        "id": "s1", "kind": "tap", "group": "g1", "frame_id": seed["frame_id"], "t": seed.get("t"), "space": "native_norm",
        "image_revision": seed.get("image_revision") or "native-v1",
        "geometry": {"point": [float(seed["x"]), float(seed["y"])]},
        "operation": "include", "roles": list(ROLES), "scope": "whole_object",
        "prompt": seed.get("prompt"), "roi": seed.get("roi"), "evidence": None,
    }
    camera = (orientation or {}).get("camera_position")
    group = {"id": "g1", "pass_id": (capture or {}).get("pass_id"),
             "camera": camera if camera in CAMERAS else None,
             "focus": {"locked": focus_locked, "lens_position": None} if isinstance(focus_locked, bool) else None,
             "frames": "all"}
    return parse({"schema": SCHEMA, "mode": "normal_object", "target": {"id": "target-1", "kind": "rigid_object"},
                  "tracking": {"source": "selections"}, "selections": [selection], "calibration_groups": [group]},
                 "legacy request")


# --------------------------------------------------------------------------- sources

def _differences(a, b, path="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in _differences(a.get(k), b.get(k), f"{path}.{k}" if path else k)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _differences(x, y, f"{path}[{i}]")]
    return [] if a == b else [path or "(request)"]


def explicit(api_request: dict | None, manifest: dict | None) -> tuple[dict | None, str | None]:
    """(request, source) of an explicitly stated request, or (None, None) for a legacy recording. Both sources must
    agree when both exist."""
    from_manifest = None
    if isinstance(manifest, dict) and manifest.get(MANIFEST_KEY) is not None:
        from_manifest = parse(manifest[MANIFEST_KEY], f"manifest.{MANIFEST_KEY}")
    from_api = parse(api_request, f"job.{API_KEY}") if api_request is not None else None
    if from_manifest is not None and from_api is not None:
        differ = _differences(from_manifest, from_api)
        if differ:
            raise RequestError(RequestError.CONFLICT, "sources_disagree",
                               "The recording and the job state different scan requests (they differ in "
                               + ", ".join(differ[:5]) + "). Send one request or make them equal.", differ[0])
        return from_manifest, "manifest+api"
    if from_manifest is not None:
        return from_manifest, "manifest"
    if from_api is not None:
        return from_api, "api"
    return None, None


# --------------------------------------------------------------------------- what this server runs

def multi_tap_enabled() -> bool:
    """Several tapped objects are an experiment until the rigidity check is proven (SCANFORGE_HH_MULTI_TAP)."""
    from ..config import settings

    return bool(getattr(settings, "hh_multi_tap", False))


def modes_enabled() -> set[str]:
    """The new modes this server runs (SCANFORGE_HH_MODES, experiment only): names from EXPERIMENTS."""
    from ..config import settings

    raw = getattr(settings, "hh_modes", "") or ""
    return {name.strip().lower() for name in str(raw).split(",") if name.strip()}


EXPERIMENTS = ("surface", "part_lasso", "flip_join", "small_object", "large_object", "scene")


def _check_surface(request: dict) -> None:
    """Surface (milestone 3): one included rectangle that serves tracking and output, posed from the static world,
    from one calibration group (one pass). The rectangle is drawn on the recorded frame the phone also states as its
    seed (the seed tap at the rectangle's centre keeps ingest's frame choice unchanged)."""
    selections = request["selections"]
    if (len(selections) != 1 or selections[0]["kind"] != "rectangle" or selections[0]["operation"] != "include"
            or selections[0]["roles"] != sorted(ROLES) or selections[0]["scope"] != "region"):
        raise _unsupported("selection_unsupported",
                           "Surface mode takes one rectangle that serves tracking and output; exclusions and separate "
                           "tracking or output regions are not supported yet.")
    groups = request["calibration_groups"]
    if len(groups) != 1 or groups[0]["frames"] != "all":
        raise _unsupported("calibration_groups_unsupported",
                           "Joint reconstruction across passes or calibration groups is not supported for surfaces yet; "
                           "each recording is processed on its own.")


def _check_lassos(request: dict) -> None:
    """Lassos in an object mode (milestone 3), one rigid target from one image:

    - a whole-object lasso that serves tracking and output is a tap (the seed lies inside it);
    - a tap that tracks, with lassos round parts that are output (the seed is the tap);
    - lassos round parts alone, tracked by the automatically found whole object under the seed (which lies inside
      the first lasso; user answer 2).

    A part is the whole physical part, back and thickness included (user answer 1). Exclusions are not supported."""
    selections = request["selections"]
    if any(s["operation"] != "include" for s in selections):
        raise _unsupported("selection_unsupported", "Exclusions are not supported yet.")
    taps = [s for s in selections if s["kind"] == "tap"]
    lassos = [s for s in selections if s["kind"] == "lasso"]
    whole = [s for s in lassos if s["scope"] == "whole_object"]
    parts = [s for s in lassos if s["scope"] != "whole_object"]
    if len({s["frame_id"] for s in selections}) != 1:
        raise _unsupported("selection_unsupported", "All selections must be drawn on the same image.")
    both = sorted(ROLES)
    if whole and (parts or taps or len(whole) > 1 or whole[0]["roles"] != both):
        raise _unsupported("selection_unsupported",
                           "A lasso round a whole object stands for a tap: use one, serving tracking and output.")
    if parts:
        if any(s["roles"] != ["output"] for s in parts):
            raise _unsupported("selection_unsupported",
                               "A lasso round part of an object is output only; the whole object is tracked.")
        source = request["tracking"]["source"]
        if taps:
            if (len(taps) != 1 or source != "selections" or "tracking" not in taps[0]["roles"]
                    or taps[0]["scope"] != "whole_object"):
                raise _unsupported("selection_unsupported",
                                   "With a lassoed part, tap the one object it belongs to (the tap tracks it).")
        elif source != "automatic_whole_object":
            raise _unsupported("selection_unsupported",
                               "A lassoed part without a tap is tracked by its whole object: state tracking source "
                               "automatic_whole_object.")
    groups = request["calibration_groups"]
    if len(groups) != 1 or groups[0]["frames"] != "all":
        raise _unsupported("calibration_groups_unsupported",
                           "Joint reconstruction across passes or calibration groups is not supported with lassos yet.")


def _check_scene(request: dict) -> None:
    """Scene (milestone 7): no selection at all; everything static is kept, posed from the static world, from one
    recording. The phone states a seed only as the recording's anchor frame (the first recorded frame's centre), so
    that ingest prepares its frames as for any recording; it names no object."""
    if request["selections"]:
        raise _unsupported("selection_unsupported", "Scene mode keeps everything static; it takes no selection.")
    groups = request["calibration_groups"]
    if len(groups) != 1 or groups[0]["frames"] != "all":
        raise _unsupported("calibration_groups_unsupported",
                           "Joining several recordings of a scene is not supported yet; each is processed on its own.")


def check_intent(request: dict) -> None:
    """Refuse (422) what no recording can make runnable on this server; needs no recording."""
    mode = request["mode"]
    if mode == "scene" and "scene" in modes_enabled():
        _check_scene(request)
        return
    if mode == "surface" and "surface" in modes_enabled():
        _check_surface(request)
        return
    if mode in ("small_object", "large_object") and mode in modes_enabled():
        # The object path with its own settings (recon/pipeline.PROFILES); the same selections as Normal.
        if any(s["kind"] == "lasso" for s in request["selections"]):
            if "part_lasso" not in modes_enabled():
                raise _unsupported("selection_unsupported", "Lassos need the part_lasso experiment as well.")
            _check_lassos(request)
            return
        _check_taps(request)
        return
    if (mode == "normal_object" and "part_lasso" in modes_enabled()
            and any(s["kind"] == "lasso" for s in request["selections"])):
        _check_lassos(request)
        return
    if mode != "normal_object":
        raise _unsupported("mode_unsupported",
                           f"{MODE_NAMES[mode]} mode is not supported yet; this server builds normal-object models only.")
    _check_taps(request)


def _check_taps(request: dict) -> None:
    """One to MAX_TAPS whole-object taps on one image, one rigid target, one calibration group (milestones 1, 2)."""
    selections = request["selections"]
    if (not 1 <= len(selections) <= MAX_TAPS
            or any(s["kind"] != "tap" or s["operation"] != "include" or s["roles"] != sorted(ROLES)
                   or s["scope"] != "whole_object" for s in selections)):
        raise _unsupported("selection_unsupported",
                           f"This server supports 1 to {MAX_TAPS} whole-object taps that serve tracking and output (all "
                           "tapped objects are one rigid object); lassos, rectangles, exclusions and separate tracking or "
                           "output regions are not supported yet.")
    if len(selections) > 1 and not multi_tap_enabled():
        raise _unsupported("selection_unsupported",
                           "Several tapped objects are not supported yet: the server cannot yet verify that they moved "
                           "together. Tap one object.")
    if len({s["frame_id"] for s in selections}) != 1:
        raise _unsupported("selection_unsupported",
                           "All taps must be made on the same image; taps on different images are not supported yet.")
    if request["tracking"]["source"] != "selections":
        raise _unsupported("selection_unsupported",
                           "Tracking from automatically found object pixels is not supported yet; the tap must serve "
                           "tracking and output.")
    groups = request["calibration_groups"]
    if len(groups) != 1 or groups[0]["frames"] != "all":
        raise _unsupported("calibration_groups_unsupported",
                           "Joint reconstruction across passes or calibration groups (a flip pass, a focus change) is "
                           "not supported yet; each recording is processed on its own.")


def _differs(a, b, tolerance: float = 0.0) -> bool:
    if a is None or b is None:
        return a is not b
    if isinstance(a, (list, tuple)):
        return len(a) != len(b) or any(_differs(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) > tolerance
    return a != b


def _conflict(path: str, what: str) -> RequestError:
    return RequestError(RequestError.CONFLICT, "recording_disagrees",
                        f"The scan request's {what} is not what the recording holds; the server would scan something "
                        "else than the request states.", path)


def check_recording(request: dict, *, seed: dict | None, pass_id: str | None, frame_ids: set[int] | None,
                    camera: str | None = None, focus_locked: bool | None = None,
                    lens_positions: dict | None = None, folder: Path | None = None) -> None:
    """Bind the request to its recording. Every field the request states must be what the unchanged pipeline will
    use: its frames exist (400), its group is this pass (422), its tap is the seed with the seed's prompt, image
    revision, region and time, its camera and focus lock are the recording's (409), and the evidence it names is in
    the recording with that hash (400). Optional fields left out are not checked."""
    where = "scan_request"
    if frame_ids is not None:
        for i, s in enumerate(request["selections"]):
            if s["frame_id"] not in frame_ids:
                raise _malformed(f"{where}.selections[{i}].frame_id",
                                 f"names frame {s['frame_id']}, which the recording does not have")
    for i, g in enumerate(request["calibration_groups"]):
        path = f"{where}.calibration_groups[{i}]"
        if g["pass_id"] is not None and pass_id is not None and g["pass_id"] != pass_id:
            raise _unsupported("calibration_groups_unsupported",
                               f"Calibration group {g['id']} belongs to another recording (pass {g['pass_id']}); joining "
                               "recordings is not supported yet.")
        if g["camera"] is not None and camera is not None and g["camera"] != camera:
            raise _conflict(f"{path}.camera", "camera")
        focus = g["focus"] or {}
        if focus.get("locked") is not None and focus_locked is not None and focus["locked"] != focus_locked:
            raise _conflict(f"{path}.focus.locked", "focus lock")
        if focus.get("lens_position") is not None and lens_positions:
            recorded = [v for v in lens_positions.values() if v is not None]
            if recorded and min(abs(focus["lens_position"] - v) for v in recorded) > 0.01:
                raise _conflict(f"{path}.focus.lens_position", "lens position")
    for i, s in enumerate(request["selections"]):
        for name, item in (s["evidence"] or {}).items():
            path = f"{where}.selections[{i}].evidence.{name}"
            if folder is None:
                continue
            file = (Path(folder) / item["path"]).resolve()
            if not file.is_relative_to(Path(folder).resolve()) or not file.is_file():
                raise _malformed(path, "names a file the recording does not have")
            if hashlib.sha256(file.read_bytes()).hexdigest() != item["sha256"]:
                raise _malformed(path, "does not match the file's SHA-256")
    if request["selections"] and request["selections"][0]["kind"] == "rectangle":
        _bind_rectangle(request["selections"][0], seed, f"{where}.selections[0]")
        return
    no_tap = not any(s["kind"] == "tap" for s in request["selections"])
    if request["selections"] and no_tap and request["selections"][0]["kind"] == "lasso":
        _bind_lasso(request["selections"][0], seed, f"{where}.selections[0]")
        return
    first = next((i for i, s in enumerate(request["selections"]) if s["kind"] == "tap"), None)
    if first is None:
        return
    tap = request["selections"][first]                    # the first tap is the recording's seed
    path = f"{where}.selections[{first}]"
    for i, other in enumerate(request["selections"]):
        if i == first:
            continue
        if other["kind"] == "tap" and other["image_revision"] != tap["image_revision"]:
            raise _conflict(f"{where}.selections[{i}].image_revision", "image revision")
    point = tap["geometry"]["point"]
    if (seed is None or seed.get("frame_id") != tap["frame_id"]
            or abs(seed["x"] - point[0]) > SEED_TOLERANCE or abs(seed["y"] - point[1]) > SEED_TOLERANCE):
        raise RequestError(RequestError.CONFLICT, "seed_disagrees",
                           "The scan request's tap is not the recording's tap (seed); the server would scan another "
                           "object than the request names.", path)
    if tap["image_revision"] != (seed.get("image_revision") or "native-v1"):
        raise _conflict(f"{path}.image_revision", "image revision")
    if _differs(tap["prompt"], seed.get("prompt")):
        raise _conflict(f"{path}.prompt", "prompt")
    if tap["roi"] is not None and _differs(tap["roi"], seed.get("roi"), SEED_TOLERANCE):
        raise _conflict(f"{path}.roi", "region of interest")
    if tap["t"] is not None and seed.get("t") is not None and abs(tap["t"] - seed["t"]) > 1e-3:
        raise _conflict(f"{path}.t", "tap time")


def inside_polygon(point, polygon) -> bool:
    """Whether ``point`` lies inside (or on) the simple polygon (even-odd rule, normalised units)."""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        (x0, y0), (x1, y1) = polygon[i], polygon[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _bind_rectangle(rectangle: dict, seed: dict | None, path: str) -> None:
    """A surface rectangle is drawn on the recording's seed frame, and the seed (which the phone puts at the
    rectangle's centre) lies inside it: ingest picks its frames round the seed, so a seed elsewhere would prepare
    other frames than the ones the rectangle was drawn on."""
    if seed is None or seed.get("frame_id") != rectangle["frame_id"]:
        raise RequestError(RequestError.CONFLICT, "seed_disagrees",
                           "The surface rectangle is not drawn on the recording's seed frame; the phone states the "
                           "frame of the rectangle as its seed.", f"{path}.frame_id")
    if not inside_polygon((seed["x"], seed["y"]), rectangle["geometry"]["corners"]):
        raise RequestError(RequestError.CONFLICT, "seed_disagrees",
                           "The recording's seed lies outside the surface rectangle.", f"{path}.geometry.corners")
    if rectangle["image_revision"] != (seed.get("image_revision") or "native-v1"):
        raise _conflict(f"{path}.image_revision", "image revision")
    if rectangle["t"] is not None and seed.get("t") is not None and abs(rectangle["t"] - seed["t"]) > 1e-3:
        raise _conflict(f"{path}.t", "drawing time")


def _bind_lasso(lasso: dict, seed: dict | None, path: str) -> None:
    """Without a tap, the recording's seed is the tracking prompt of the lassoed object: it lies inside the first
    lasso, on its frame (the phone puts it at the lasso's most interior point)."""
    if seed is None or seed.get("frame_id") != lasso["frame_id"]:
        raise RequestError(RequestError.CONFLICT, "seed_disagrees",
                           "The lasso is not drawn on the recording's seed frame.", f"{path}.frame_id")
    if not inside_polygon((seed["x"], seed["y"]), lasso["geometry"]["polygon"]):
        raise RequestError(RequestError.CONFLICT, "seed_disagrees",
                           "The recording's seed lies outside the lasso.", f"{path}.geometry.polygon")
    if lasso["image_revision"] != (seed.get("image_revision") or "native-v1"):
        raise _conflict(f"{path}.image_revision", "image revision")


def static_world(job: dict) -> dict | None:
    """The accepted request of a static-world mode (surface, scene) as plain data for the stages, else None."""
    stored = job.get(JOB_KEY)
    if not isinstance(stored, dict) or stored.get("status") != "accepted":
        return None
    request = stored.get("request") or {}
    return request if request.get("mode") in ("surface", "scene") else None


def effective_segment(job: dict, segment: str | None = None) -> str:
    """The segment a model of the job would be built from: the one asked for, else the job's stored choice."""
    if segment is not None:
        return segment
    block = job.get("reconstruction") if isinstance(job.get("reconstruction"), dict) else {}
    return block.get("segment") if block.get("segment") in ("focus", "background", "occluder") else "focus"


def _stored(job: dict) -> dict:
    stored = job.get(JOB_KEY)
    return stored if isinstance(stored, dict) else {}


def _stated(job: dict) -> bool:
    return job.get(API_KEY) is not None or _stored(job).get("source") not in (None, "legacy")


def _stored_refusal(job: dict) -> RequestError | None:
    stored = _stored(job)
    if stored.get("status") != "refused":
        return None
    return RequestError(stored.get("http_status") or RequestError.UNSUPPORTED, stored.get("code") or "refused",
                        stored.get("reason") or "The scan request was refused.", stored.get("field"))


def _segment_refusal() -> RequestError:
    return _unsupported("segment_unsupported",
                        "A scan with a stated request is reconstructed as its focus object; the background and occluder "
                        "segments are only offered for single-tap recordings.")


def check_model_request(job: dict, segment: str | None) -> None:
    """Rebuilding the model of a job keeps its request: an explicit request is reconstructed as its focus segment
    only (background and occluder are legacy compatibility choices of single-tap recordings). ``segment`` None means
    the job's stored choice."""
    refusal = _stored_refusal(job)
    if refusal is not None:
        raise refusal
    if _stated(job) and effective_segment(job, segment) != "focus":
        raise _segment_refusal()


# --------------------------------------------------------------------------- admission of a job

def _recording(job: dict, job_dir: Path):
    """(manifest dict or None, recording folder or None) of an unpacked recording."""
    root = (job.get("recording") or {}).get("root")
    if not root:
        return None, None
    folder = Path(job_dir) / root
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, folder
    return (manifest if isinstance(manifest, dict) else None), folder


def _bind(request: dict, manifest: dict, folder: Path) -> None:
    from . import bundle as hb, passes as hp

    b = hb.Bundle.load(folder)
    rgb = b.rgb_format or {}
    lens = {f["id"]: f["lens_position"] for f in b.frames
            if isinstance(f.get("lens_position"), (int, float)) and not isinstance(f.get("lens_position"), bool)}
    check_recording(request, seed=b.seed, pass_id=hp.capture_identity(manifest).get("pass_id"),
                    frame_ids={f["id"] for f in b.frames}, camera=b.orientation.get("camera_position"),
                    focus_locked=(rgb.get("locks") or {}).get("focus"), lens_positions=lens, folder=folder)


def resolve(job: dict, job_dir: Path) -> tuple[dict | None, str | None]:
    """(request, source) of a job, checked for this server and bound to its recording; RequestError when it must not
    run. A legacy job (no stated request) is resolved from its seed; when its recording cannot be read it resolves to
    (None, "legacy") and the unchanged pipeline reports that problem itself."""
    from . import bundle as hb, passes as hp

    manifest, folder = _recording(job, job_dir)
    request, source = explicit(job.get(API_KEY), manifest)
    if request is None:
        if folder is None or manifest is None:
            return None, "legacy"
        try:
            b = hb.Bundle.load(folder)
            seed = b.seed
        except Exception:                         # the unchanged checks report an unreadable recording
            return None, "legacy"
        if seed is None:
            return None, "legacy"
        return from_legacy(seed, hp.capture_identity(manifest), b.orientation, b.rgb_format), "legacy"
    check_intent(request)
    if folder is not None and manifest is not None:
        try:
            _bind(request, manifest, folder)
        except RequestError:
            raise
        except Exception as exc:                  # a stated request must be checked before it runs
            raise RequestError(RequestError.MALFORMED, "recording_unreadable",
                               f"The recording could not be read to check the scan request ({type(exc).__name__}).") from exc
    return request, source


def admit(store, job_id: str) -> bool:
    """After the unchanged upload check passed: resolve the job's request, store it, and refuse what this server
    cannot run before anything is queued. True when the job may be queued. A stated request builds the focus
    object, whatever the server's default segment is."""
    job = store.get(job_id)
    try:
        request, source = resolve(job, store.dir(job_id))
    except RequestError as exc:
        refuse(store, job_id, exc, source=_stated_source(job, store.dir(job_id)))
        return False

    def accept(job):
        route = "v2 (unchanged)" if request is None or request["mode"] == "normal_object" else \
            f"v2 {request['mode']} (experiment)"
        job[JOB_KEY] = {"status": "accepted", "source": source, "route": route, "request": request}
        if source != "legacy" and isinstance(job.get("reconstruction"), dict):
            job["reconstruction"]["segment"] = "focus"

    store.mutate(job_id, accept)
    return True


def _stated_source(job: dict, job_dir: Path) -> str | None:
    """Where a refused request came from, for the record (not validated)."""
    manifest, _ = _recording(job, job_dir)
    stated = [name for name, present in (("manifest", isinstance(manifest, dict) and manifest.get(MANIFEST_KEY) is not None),
                                         ("api", job.get(API_KEY) is not None)) if present]
    return "+".join(stated) or "legacy"


def refuse(store, job_id: str, exc: RequestError, *, source: str | None = None) -> None:
    """Fail the job with the request's reason. Nothing it already holds (recording, dataset, model) is touched;
    a retry checks the request again."""
    store.update(job_id, {"status": "failed", "stage": None, "operation": None,
                          "error": "Couldn't use the scan request: " + exc.message,
                          JOB_KEY: exc.record(source)})


def prepare_and_admit(store, job_id: str, prepare) -> bool:
    """``prepare`` (handheld/stages.py, unchanged) then ``admit``. When the upload check fails on a recording whose
    stated request this server could not run anyway, the request's reason replaces the check's (a scene recording
    has no tap, and "no tap" would send the user the wrong way)."""
    if prepare(store, job_id):
        return admit(store, job_id)
    job = store.get(job_id)
    try:
        manifest, _ = _recording(job, store.dir(job_id))
        request, _ = explicit(job.get(API_KEY), manifest)
        if request is not None:
            check_intent(request)
    except RequestError as exc:
        refuse(store, job_id, exc, source=_stated_source(job, store.dir(job_id)))
    return False


def gate(job: dict, job_dir: Path) -> RequestError | None:
    """The worker's check before it touches a job (restart, CLI, direct runs): the reason the job must not run, or
    None. Repeats admission (a job queued before a restart was admitted by older code, or not at all) and checks the
    segment the model would be built from. A legacy job (no stated request) is never stopped here and costs one read
    of its manifest. Never raises."""
    try:
        refusal = _stored_refusal(job)
        if refusal is not None:
            return refusal
        manifest, _ = _recording(job, job_dir)
        if job.get(API_KEY) is None and not (isinstance(manifest, dict) and manifest.get(MANIFEST_KEY) is not None):
            return None
        resolve(job, job_dir)
        if effective_segment(job) != "focus":
            return _segment_refusal()
    except RequestError as exc:
        return exc
    except Exception as exc:                      # never let the check itself leave a job stuck in the queue
        return RequestError(RequestError.MALFORMED, "check_failed",
                            f"The scan request could not be checked ({type(exc).__name__}: {exc}).")
    return None
