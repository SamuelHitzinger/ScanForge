"""Printable benchmark objects: 20 solids whose CAD mesh is the truth a scan is compared with.

    python server/benchmarks/make_print_models.py OUT [--only step_gauge,ball_bar] [--quality 1.0]
        [--no-previews] [--list]

Each object isolates one thing that makes scanning hard or one quantity a scan must get right
(docs/PRINT-BENCHMARK.md says which, and how to print, scan and score them). Everything is
procedural and deterministic: exact Booleans (manifold3d) for parts with sharp edges and known
dimensions, a signed field meshed by marching cubes for the free-form ones. Model units are
millimetres, +Z is up, the object stands on z = 0 in the orientation it is printed in.

OUT receives
    stl/NN_name.stl          millimetres, for the slicer
    reference/NN_name.ply    the same surface in METRES, the reference of compare_models.py
    previews/NN_name.png     two shaded views; contact_sheet.png shows all objects
    manifest.json            per object: aspect, datums (named true dimensions in mm), features
                             (planes, spheres, regions ... in the model frame), print notes,
                             measured volume / area / box / overhang, SHA-256 of the STL
    inspection_sheet.csv     the dimensions to check on each print with calipers, nominal values
                             filled in: the CAD is the truth only as far as the print matches it

``--scale`` sets the printed size relative to the design numbers in the builders (default 1.5:
largest object 128 mm); every length in the meshes, the manifest and its texts follows it.
``--quality`` scales the mesh resolution (1 = print quality, 3 = fast draft for tests). ``--only``
rebuilds some objects and updates their entries in the folder's manifest; it refuses a folder that
holds another set version, quality or scale, so a manifest never describes files it was not written with.
The checks at the end of every build are hard errors: one closed solid, inside the size limit (90 mm x scale),
standing on a flat base with the centre of mass above it, no edge shorter than a micrometre,
no part that starts in mid-air when printed in layers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import manifold3d as m3
from manifold3d import CrossSection, Manifold

SET_VERSION = 'print-benchmark-v3'
SCALE = 1.5                     # printed size relative to the design numbers in the builders
OVERHANG_LIMIT_DEG = 45.0
MIN_EDGE_MM = 1e-3
WELD_MOVE_MAX_MM = 5e-3
DENT_MIN_MM = 0.05


# ---------------------------------------------------------------- size

def set_scale(scale: float):
    global SCALE
    SCALE = float(scale)


def mm(*design):
    """Design length(s) at the printed size: one number, or a list for several."""
    values = [round(v * SCALE, 9) for v in design]
    return values[0] if len(values) == 1 else values


def L(design) -> str:
    """A design length at the printed size, as text."""
    return f'{round(design * SCALE, 2):g}'


def step() -> float:
    """The grid every ladder height lies on: 0.2 mm in the design."""
    return round(0.2 * SCALE, 9)


def layer_heights():
    """Common layer heights that divide the height grid, largest first."""
    return [h for h in (0.3, 0.28, 0.24, 0.2, 0.16, 0.15, 0.12, 0.1) if abs(step() / h - round(step() / h)) < 1e-6]


def layer_note() -> str:
    return (f'Every height is a multiple of {step():g} mm: print with a layer height that divides it '
            f'({", ".join(f"{h:g}" for h in layer_heights())} mm).')


def max_size() -> float:
    return 90.0 * SCALE


# ---------------------------------------------------------------- geometry kernel

def set_quality(q: float):
    m3.set_min_circular_angle(2.0 * q)
    m3.set_min_circular_edge_length(0.3 * q * SCALE)


def box(sx, sy, sz, x=0.0, y=0.0, z=0.0):
    """Box centred on (x, y) whose underside is at height z."""
    return Manifold.cube((sx, sy, sz)).translate((x - sx / 2, y - sy / 2, z))


def cyl(r, h, x=0.0, y=0.0, z=0.0, r_top=None):
    """Vertical cylinder or cone frustum standing on height z."""
    return Manifold.cylinder(h, r, r if r_top is None else r_top).translate((x, y, z))


def ball(r, x=0.0, y=0.0, z=0.0):
    return Manifold.sphere(r).translate((x, y, z))


def _ccw(points):
    p = np.asarray(points, float)
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    return p if area > 0 else p[::-1]


def prism(points_xy, h, z=0.0):
    """Polygon in the xy plane extruded upwards."""
    return CrossSection([_ccw(points_xy)]).extrude(h).translate((0, 0, z))


def prism_y(points_xz, length, y=0.0):
    """Polygon in the xz plane extruded along y, centred on y."""
    p = np.asarray(points_xz, float)
    solid = CrossSection([_ccw(np.c_[p[:, 0], p[:, 1]])]).extrude(length)
    return solid.rotate((90, 0, 0)).translate((0, y + length / 2, 0))


def revolve(profile_rz):
    """Closed profile (radius, height) turned about the z axis."""
    return CrossSection([_ccw(profile_rz)]).revolve()


def union(parts):
    return Manifold.batch_boolean(list(parts), m3.OpType.Add)


def keep_below(solid, normal, d):
    """Keep the part where normal . p <= d (normal need not be a unit vector)."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    return solid.trim_by_plane(tuple(-n), -d)


def along(solid, polar_deg, azimuth_deg, at):
    """Turn a part built along +z to the direction (polar from +z, azimuth about z), move it to ``at``."""
    return solid.rotate((0, polar_deg, 0)).rotate((0, 0, azimuth_deg)).translate(tuple(at))


def direction(polar_deg, azimuth_deg):
    p, a = math.radians(polar_deg), math.radians(azimuth_deg)
    return np.array([math.sin(p) * math.cos(a), math.sin(p) * math.sin(a), math.cos(p)])


def from_field(field, lo, hi, h, fill_down_to=None):
    """Solid where field(X, Y, z) < 0, by marching cubes on a grid of pitch h.

    ``field`` gets two 2-D coordinate arrays and one height and returns the slice; it has to be
    positive on the border of the box lo..hi grown by two cells (checked), so the surface closes.
    With ``fill_down_to`` every point below material becomes material, down to that height: the
    solid then has no surface that faces down and no part that starts in mid-air when printed.
    """
    from skimage.measure import marching_cubes

    lo = np.asarray(lo, float) - 2 * h
    hi = np.asarray(hi, float) + 2 * h
    n = np.ceil((hi - lo) / h).astype(int) + 1
    ax = [lo[i] + h * np.arange(n[i]) for i in range(3)]
    X, Y = np.meshgrid(ax[0], ax[1], indexing='ij')
    vol = np.empty(n, np.float32)
    for k, z in enumerate(ax[2]):
        vol[:, :, k] = field(X, Y, z)
    if fill_down_to is not None:
        vol = np.minimum.accumulate(vol[:, :, ::-1], axis=2)[:, :, ::-1]
        vol = np.maximum(vol, (fill_down_to - ax[2]).astype(np.float32)[None, None, :])
    border = min(vol[0].min(), vol[-1].min(), vol[:, 0].min(), vol[:, -1].min(),
                 vol[:, :, 0].min(), vol[:, :, -1].min())
    if border <= 0:
        raise ValueError('Field is not positive on the border of its box')
    verts, faces, _, _ = marching_cubes(vol, 0.0, spacing=(h, h, h))
    verts = (verts + lo).astype(np.float32)
    faces = faces.astype(np.uint32)
    solid = Manifold(m3.Mesh(vert_properties=verts, tri_verts=faces))
    if solid.status() != m3.Error.NoError or solid.volume() < 0:
        solid = Manifold(m3.Mesh(vert_properties=verts, tri_verts=faces[:, ::-1].copy()))
    if solid.status() != m3.Error.NoError or solid.volume() <= 0:
        raise ValueError(f'Marching cubes gave no closed solid: {solid.status()}')
    return solid


def smooth_min(a, b, k):
    """Union of two fields with a blend of width k (polynomial smooth minimum)."""
    t = np.clip(k - np.abs(a - b), 0, None) / k
    return np.minimum(a, b) - t * t * k / 4


def ellipsoid_field(X, Y, z, centre, radii):
    """About the distance to an ellipsoid (exact for a sphere)."""
    q = np.sqrt(((X - centre[0]) / radii[0]) ** 2 + ((Y - centre[1]) / radii[1]) ** 2
                + ((z - centre[2]) / radii[2]) ** 2)
    return (q - 1) * min(radii)


def wave_noise(seed, wavelengths, amplitudes, waves=7):
    """Band-limited noise: per octave a few sine waves in random directions (deterministic)."""
    rng = np.random.default_rng(seed)
    terms = []
    for lam, amp in zip(wavelengths, amplitudes):
        for _ in range(waves):
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            terms.append((2 * math.pi / lam * d, rng.uniform(0, 2 * math.pi), amp / math.sqrt(waves)))

    def noise(X, Y, z):
        out = np.zeros_like(X)
        for k, phase, amp in terms:
            out += amp * np.sin(k[0] * X + k[1] * Y + k[2] * z + phase)
        return out
    return noise


def plane(name, normal, d, **more):
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    return {'type': 'plane', 'name': name, 'normal': [round(float(v), 6) for v in n], 'offset_mm': round(float(d), 4), **more}


def region(name, lo, hi, **more):
    return {'type': 'region', 'name': name, 'lo_mm': [round(float(v), 3) for v in lo], 'hi_mm': [round(float(v), 3) for v in hi], **more}


# ---------------------------------------------------------------- the objects
# Every builder returns (solid, spec). spec: aspect (the one thing the object isolates), geometry,
# read (what to measure on a scan besides accuracy / completeness / F-score), datums (true
# dimensions in mm), features (model frame, mm), print (how to print it), inspect (caliper checks:
# label, nominal mm), symmetry (what a registration to the CAD cannot decide, and whether it matters).
# The numbers in the builders are the design at scale 1; mm() and L() apply SCALE, so every length
# in the solid, the spec and its texts is the printed one.
# Filament goes into surface, so what merely carries the features is kept small: every plate, and
# every floor under a groove, slot, hole or pocket, is BASE thick (two skins and little between).

BASE = 2.0


def step_gauge(q):
    run, width = mm(11.0), mm(36.0)
    tops = mm(2.0, 3.0, 5.0, 9.0, 15.0, 23.0, 33.0)
    x0 = -run * len(tops) / 2
    solid = union(box(run * (len(tops) - i), width, t, x=x0 + run * i + run * (len(tops) - i) / 2)
                  for i, t in enumerate(tops))
    feats = [plane(f'tread_{i}', (0, 0, 1), t, lo_mm=[x0 + run * i, -width / 2], hi_mm=[x0 + run * (i + 1), width / 2])
             for i, t in enumerate(tops)]
    feats += [plane(f'riser_{i}', (-1, 0, 0), -(x0 + run * i)) for i in range(1, len(tops))]
    risers = [round(b - a, 3) for a, b in zip(tops, tops[1:])]
    return solid, {
        'aspect': 'Metric scale and step heights',
        'geometry': f'Staircase of seven flat treads, {L(11)} mm deep and {L(36)} mm wide, with risers of {", ".join(f"{r:g}" for r in risers[:-1])} and {risers[-1]:g} mm.',
        'read': ['height of every tread above the first (plane to plane)', 'tread depth riser to riser',
                 'overall length, width and height: scale error per axis'],
        'datums': {'length': run * len(tops), 'width': width, 'height': tops[-1], 'tread_depth': run,
                   'riser_heights': risers, 'tread_heights': tops},
        'features': feats,
        'print': f'Flat on the bed as modelled. No supports. {layer_note()}',
        'inspect': [(f'riser {i + 1} height', r) for i, r in enumerate(risers)],
        'symmetry': 'None (mirror plane only).',
    }


def ball_bar(q):
    plate = mm(BASE)
    spheres = [('a', mm(14.0), mm(-24.0), mm(-12.0)), ('b', mm(11.0), mm(24.0), mm(-10.0)), ('c', mm(8.0), mm(2.0), mm(24.0))]
    parts = [CrossSection.batch_hull([CrossSection.circle(0.4 * r + mm(3)).translate((x, y)) for _, r, x, y in spheres]).extrude(plate)]
    feats, centres = [], {}
    for name, r, x, y in spheres:
        stem, rim = 0.4 * r, r / math.sqrt(2)          # a 45 degree cone meets the sphere tangentially
        zc = plate + (rim - stem) + rim
        parts += [cyl(stem, rim - stem + 0.01, x, y, plate - 0.005, r_top=rim), ball(r, x, y, zc)]
        centres[name] = np.array([x, y, zc])
        feats.append({'type': 'sphere', 'name': f'sphere_{name}', 'centre_mm': [x, y, round(zc, 4)], 'radius_mm': r,
                      'usable_above_z_mm': round(zc - rim + mm(0.5), 3)})
    dist = {f'centre_distance_{a}{b}': round(float(np.linalg.norm(centres[a] - centres[b])), 4)
            for a, b in (('a', 'b'), ('a', 'c'), ('b', 'c'))}
    return union(parts), {
        'aspect': 'Sphere form, size and spacing',
        'geometry': f'Three spheres of {L(28)}, {L(22)} and {L(16)} mm diameter on 45 degree cone stems over a {L(BASE)} mm plate, centres on a scalene triangle at three heights.',
        'read': ['radius of a sphere fitted to each ball: size error', 'RMS and range of the residuals of that fit: form error',
                 'distance between fitted centres: spacing error (the length measure of VDI/VDE 2634 part 2/3)'],
        'datums': {'diameters': {n: 2 * r for n, r, _, _ in spheres}, **dist, 'plate_thickness': plate},
        'features': feats,
        'print': 'Flat on the bed. No supports: the stems are 45 degree cones tangent to the balls. Fine layers (0.1-0.15 mm) improve the ball tops.',
        'inspect': [(f'ball {n} diameter', 2 * r) for n, r, _, _ in spheres] + [('plate thickness', plate)],
        'symmetry': 'None.',
    }


def angle_block(q):
    height = mm(22.0)
    faces = [('side_90', 0.0, 90.0, mm(27.0)), ('side_75', 68.0, 75.0, mm(27.0)), ('side_60', 140.0, 60.0, mm(31.0)),
             ('side_45', 212.0, 45.0, mm(36.0)), ('side_30', 288.0, 30.0, mm(46.0))]
    solid = box(mm(200), mm(200), height)
    feats = [plane('base', (0, 0, -1), 0.0), plane('top', (0, 0, 1), height)]
    normals = {'base': np.array([0, 0, -1.0]), 'top': np.array([0, 0, 1.0])}
    for name, az, slope, d in faces:
        n = direction(slope, az)                     # outward normal: tilted ``slope`` away from +z
        solid = keep_below(solid, n, d * math.sin(math.radians(slope)))
        feats.append(plane(name, n, d * math.sin(math.radians(slope))))
        normals[name] = n
    names = [f[0] for f in faces]
    dihedral = {f'{a}|{b}': round(180 - math.degrees(math.acos(float(np.clip(normals[a] @ normals[b], -1, 1)))), 3)
                for a, b in zip(names, names[1:] + names[:1])}
    dihedral.update({f'{a}|base': s for a, _, s, _ in faces})
    return solid, {
        'aspect': 'Flatness and angles between planes',
        'geometry': f'Irregular five-sided frustum, {L(22)} mm high: side faces rise at 90, 75, 60, 45 and 30 degrees from the base, at uneven azimuths, under a flat top.',
        'read': ['RMS distance of the scan from each fitted plane: flatness / noise on untextured planes',
                 'angle between fitted planes against dihedral_deg', 'rounding of the edges between faces'],
        'datums': {'height': height, 'dihedral_deg': dihedral},
        'features': feats,
        'print': 'Flat on the bed, widest face down. No supports (all sides lean inwards).',
        'inspect': [],
        'symmetry': 'None.',
    }


def _fan(angles, cap_width, cap_size):
    """Width and height (or depth) of a ridge / groove per apex angle: as tall as allowed, never wider than the cap."""
    out = []
    for a in angles:
        t = math.tan(math.radians(a) / 2)
        size = math.floor(min(cap_size, cap_width / 2 / t) / step() + 1e-9) * step()          # on the height grid
        out.append((a, 2 * size * t, size))
    return out


def ridge_fan(q):
    base, length, depth, margin = mm(BASE), mm(80.0), mm(38.0), mm(4.0)
    fan = _fan([120, 90, 60, 45, 30, 20], mm(14.0), mm(12.0))
    gap = (length - sum(w for _, w, _ in fan)) / (len(fan) + 1)
    parts, feats, datums, x = [box(length, depth, base)], [], {}, -length / 2 + gap
    for a, w, h in fan:
        c = x + w / 2
        sink = 0.01 * w / 2 / h                           # the flanks run on 0.01 mm into the plate: same angle, same width
        parts.append(prism_y([(x - sink, base - 0.01), (x + w + sink, base - 0.01), (c, base + h)], depth - margin))
        feats.append({'type': 'edge', 'name': f'ridge_{a}', 'apex_angle_deg': a, 'convex': True,
                      'from_mm': [round(c, 4), -(depth - margin) / 2, round(base + h, 4)], 'to_mm': [round(c, 4), (depth - margin) / 2, round(base + h, 4)]})
        datums[f'ridge_{a}'] = {'apex_angle_deg': a, 'width': round(w, 3), 'height': round(h, 3), 'x': round(c, 3)}
        x += w + gap
    return union(parts), {
        'aspect': 'Sharp convex edges',
        'geometry': f'Six straight roof ridges with apex angles of 120, 90, 60, 45, 30 and 20 degrees, {L(34)} mm long, on a {L(80)} x {L(38)} x {L(BASE)} mm plate.',
        'read': ['height of each apex above the plate against its datum: how much a method rounds an edge',
                 'angle between the two flanks fitted as planes', 'the smallest apex angle that survives'],
        'datums': {'plate': [length, depth, base], 'ridge_length': depth - margin, **datums},
        'features': feats,
        'print': 'Flat on the bed, ridges up. No supports. A 0.4 mm nozzle rounds every apex to about 0.2-0.3 mm radius: measure the print or accept that as the floor.',
        'inspect': [('plate thickness', base)] + [(f'ridge {a} deg: top above bed', round(base + h, 3)) for a, _, h in fan],
        'symmetry': 'None.',
    }


def groove_fan(q):
    length, depth, height, margin = mm(80.0), mm(40.0), mm(10.0 + BASE), mm(10.0)
    fan = _fan([120, 90, 60, 45, 30, 20], mm(14.0), mm(10.0))
    gap = (length - sum(w for _, w, _ in fan)) / (len(fan) + 1)
    solid, feats, datums, x = box(length, depth, height), [], {}, -length / 2 + gap
    for a, w, d in fan:
        c = x + w / 2
        rise = 0.01 * w / 2 / d                           # the flanks run on 0.01 mm above the block
        solid -= prism_y([(x - rise, height + 0.01), (x + w + rise, height + 0.01), (c, height - d)], depth - margin)
        feats.append({'type': 'edge', 'name': f'groove_{a}', 'apex_angle_deg': a, 'convex': False,
                      'from_mm': [round(c, 4), -(depth - margin) / 2, round(height - d, 4)], 'to_mm': [round(c, 4), (depth - margin) / 2, round(height - d, 4)]})
        datums[f'groove_{a}'] = {'apex_angle_deg': a, 'width': round(w, 3), 'depth': round(d, 3), 'x': round(c, 3)}
        x += w + gap
    return solid, {
        'aspect': 'Concave edges no silhouette shows',
        'geometry': f'Six V-grooves with opening angles of 120, 90, 60, 45, 30 and 20 degrees, {L(30)} mm long with closed ends, cut into the top of a {L(80)} x {L(40)} x {L(10 + BASE)} mm block.',
        'read': ['recovered depth of each groove against its datum', 'the narrowest opening angle whose floor is still found',
                 'share of each groove a method leaves filled (a visual hull fills all of them)'],
        'datums': {'block': [length, depth, height], 'groove_length': depth - margin, **datums},
        'features': feats,
        'print': 'Flat on the bed, grooves up. No supports.',
        'inspect': [('block height', height)] + [(f'groove {a} deg: width at the top', round(w, 3)) for a, w, _ in fan],
        'symmetry': 'None.',
    }


def hole_ladder(q):
    length, depth, height, row = mm(84.0), mm(40.0), mm(20.0 + BASE), mm(9.0)
    diameters, fixed_depth = mm(3.0, 4.0, 6.0, 8.0, 10.0, 14.0), mm(12.0)
    depths, fixed_diameter = mm(2.0, 4.0, 8.0, 12.0, 16.0, 20.0), mm(10.0)
    solid, feats = box(length, depth, height), []
    gap = (length - sum(diameters)) / (len(diameters) + 1)
    x = -length / 2 + gap
    for d in diameters:
        c = x + d / 2
        solid -= cyl(d / 2, fixed_depth + 0.01, c, row, height - fixed_depth)
        feats.append({'type': 'hole', 'name': f'diameter_{d:g}', 'axis_mm': [round(c, 4), row], 'diameter_mm': d, 'depth_mm': fixed_depth})
        x += d + gap
    for i, dp in enumerate(depths):
        c = mm(-32.5) + mm(13.0) * i
        solid -= cyl(fixed_diameter / 2, dp + 0.01, c, -row, height - dp)
        feats.append({'type': 'hole', 'name': f'depth_{dp:g}', 'axis_mm': [c, -row], 'diameter_mm': fixed_diameter, 'depth_mm': dp})
    return solid, {
        'aspect': 'Blind holes: depth against opening',
        'geometry': f'Block {L(84)} x {L(40)} x {L(20 + BASE)} mm. Row one: flat-bottomed holes {L(12)} mm deep with diameters {L(3)} to {L(14)} mm (depth / diameter 4 down to 0.86). Row two: {L(10)} mm holes with depths {L(2)} to {L(20)} mm.',
        'read': ['recovered floor depth of every hole against its datum', 'recovered diameter at the rim',
                 'the largest depth / diameter ratio still measured to within 1 mm'],
        'datums': {'block': [length, depth, height], 'row_diameter': {'diameters': diameters, 'depth': fixed_depth},
                   'row_depth': {'diameter': fixed_diameter, 'depths': depths}},
        'features': feats,
        'print': 'Flat on the bed, holes up. No supports.',
        'inspect': [('block height', height)] + [(f'row 1 hole diameter {d:g}', d) for d in diameters] + [(f'row 2 hole depth {d:g}', d) for d in depths],
        'symmetry': 'None.',
    }


def wedge_slots(q):
    length, depth, height, x0, x1, w0, w1 = mm(80.0), mm(40.0), mm(18.0 + BASE), mm(-34.0), mm(34.0), mm(1.0), mm(8.0)
    slots = (('deep', mm(9.0), mm(18.0)), ('shallow', mm(-9.0), mm(8.0)))
    solid, feats = box(length, depth, height), []
    for name, y, d in slots:
        solid -= prism([(x0, y - w0 / 2), (x1, y - w1 / 2), (x1, y + w1 / 2), (x0, y + w0 / 2)], d + 0.01, height - d)
        feats.append({'type': 'tapered_slot', 'name': name, 'centre_y_mm': y, 'depth_mm': d, 'x_mm': [x0, x1], 'width_mm': [w0, w1],
                      'width_per_mm': round((w1 - w0) / (x1 - x0), 6)})
    return solid, {
        'aspect': 'Narrow gaps',
        'geometry': f'Block {L(80)} x {L(40)} x {L(18 + BASE)} mm with two straight-walled slots whose width grows linearly from {L(1)} to {L(8)} mm over {L(68)} mm; one is {L(18)} mm deep, the other {L(8)} mm. Both ends are closed.',
        'read': ['recovered floor depth along each slot as a function of the local width',
                 'the width at which the recovered depth falls below half the true depth (one number per slot)'],
        'datums': {'block': [length, depth, height], 'slot_length': x1 - x0, 'width_narrow': w0, 'width_wide': w1, 'depths': {name: d for name, _, d in slots}},
        'features': feats,
        'print': 'Flat on the bed, slots up. No supports. Check the narrow ends for strings and fused walls before scanning.',
        'inspect': [('slot width, narrow end', w0), ('slot width, wide end', w1), ('deep slot depth', slots[0][2]), ('shallow slot depth', slots[1][2])],
        'symmetry': 'None.',
    }


def open_cup(q):
    r0, r1, h, wall, floor, ledge_z, ledge = mm(24.0), mm(31.0), mm(72.0), mm(2.4), mm(4.0), mm(24.0), mm(3.0)
    rib_t, rib_top, rib_from, cut = mm(2.4), mm(40.0), mm(10.0), mm(62.0)
    ro = lambda z: r0 + (r1 - r0) * z / h
    solid = revolve([(0, 0), (r0, 0), (r1, h), (r1 - wall, h), (ro(ledge_z) - wall, ledge_z),
                     (ro(ledge_z) - wall - ledge, ledge_z), (ro(floor) - wall - ledge, floor), (0, floor)])
    rib = box(rib_t, mm(22.0), rib_top - floor + 0.5, x=0.0, y=mm(21.0), z=floor - 0.5) ^ cyl(r0, h, r_top=r1)      # from rib_from off the axis out into the wall
    tilt = math.radians(10.0)
    rim = (math.sin(tilt), 0.0, math.cos(tilt))
    solid = keep_below(solid + rib, rim, cut * math.cos(tilt))
    V = arrays(solid)[0]
    rim_z = V[np.abs(V @ np.array(rim) - cut * math.cos(tilt)) < 1e-4][:, 2]
    slant = math.cos(math.atan((r1 - r0) / h))
    return solid, {
        'aspect': 'Deep interior seen only through the opening',
        'geometry': f'Cup {L(48)} mm wide at the foot and about {L(60)} mm at the rim, {rim_z.min():.0f} to {rim_z.max():.0f} mm high (rim cut at 10 degrees). Wall {L(2.4)} mm above an inner ledge at {L(24)} mm and {L(5.4)} mm below it, floor {L(4)} mm, one inner rib.',
        'read': ['completeness and accuracy of the inside surface alone', 'wall thickness: outside against inside surface',
                 'depth of the floor and height of the ledge below the rim plane'],
        'datums': {'wall_above_ledge': wall, 'wall_below_ledge': round(wall + ledge, 6),
                   'wall_note': 'measured horizontally (radially); across the wall, normal to it, both are smaller by the factor wall_normal_factor',
                   'wall_normal_factor': round(slant, 5), 'floor_thickness': floor, 'ledge_height': ledge_z, 'ledge_width': ledge,
                   'foot_diameter': 2 * r0, 'outer_diameter_at_rim_cut_height': round(2 * ro(cut), 3), 'rim_cut_height_on_axis': cut, 'rim_tilt_deg': 10.0,
                   'rim_height_low_high': [round(float(rim_z.min()), 3), round(float(rim_z.max()), 3)],
                   'rib_thickness': rib_t, 'rib_top': rib_top, 'rib_from_axis': rib_from},
        'features': [plane('floor', (0, 0, 1), floor), plane('ledge', (0, 0, 1), ledge_z), plane('rim', rim, cut * math.cos(tilt)),
                     {'type': 'cone', 'name': 'outer_wall', 'axis': 'z', 'radius_at_foot_mm': r0, 'radius_at_height_mm': [r1, h]},
                     region('inside', (-r1, -r1, floor), (r1, r1, h), note='points with radius below the outer wall minus half the upper wall')],
        'print': f'Flat on the bed, opening up. No supports. The upper wall is {L(2.4)} mm: fill it with perimeters.',
        'inspect': [('wall thickness at the rim', round(wall * slant, 2)), ('foot diameter', 2 * r0), ('ledge above floor', ledge_z - floor), ('rib thickness', rib_t)],
        'symmetry': 'None: the tilted rim and the rib fix the rotation about the axis.',
    }


def fin_comb(q):
    length, depth, base, height, fin_len, gap = mm(56.0), mm(32.0), mm(BASE), mm(24.0), mm(28.0), mm(6.0)
    thick = mm(0.8, 1.2, 1.6, 2.0, 2.4, 3.2, 4.0)
    x = -(sum(thick) + gap * (len(thick) - 1)) / 2
    parts, feats = [box(length, depth, base)], []
    for t in thick:
        parts.append(box(t, fin_len, height + 0.01, x=x + t / 2, z=base - 0.01))
        feats.append(region(f'fin_{t:g}', (x, -fin_len / 2, base), (x + t, fin_len / 2, base + height), thickness_mm=t))
        x += t + gap
    return union(parts), {
        'aspect': 'Thin walls',
        'geometry': f'Seven upright fins {L(24)} mm high and {L(28)} mm long, {L(0.8)} to {L(4.0)} mm thick, {L(6)} mm apart, on a {L(56)} x {L(32)} x {L(BASE)} mm plate.',
        'read': ['thickness of each fin: distance between its two fitted faces', 'share of each fin present at all',
                 'the thinnest fin a method keeps as two separate surfaces'],
        'datums': {'plate': [length, depth, base], 'fin_height': height, 'fin_length': fin_len, 'gap': gap, 'thicknesses': thick},
        'features': feats,
        'print': f'Flat on the bed, fins up. No supports. The thinnest fin is {L(0.8)} mm ({thick[0] / 0.4:g} lines of a 0.4 mm nozzle); print slowly, the thin fins flex.',
        'inspect': [(f'fin thickness {t:g}', t) for t in thick] + [('gap between fins', gap), ('fin top above bed', base + height)],
        'symmetry': 'None.',
    }


def pin_array(q):
    length, depth, base, height, row, tip = mm(72.0), mm(30.0), mm(BASE), mm(30.0), mm(8.0), mm(1.0)
    diameters = mm(2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
    cones = [(mm(6.0), mm(-30.0)), (mm(8.0), mm(-12.0)), (mm(10.0), mm(7.0)), (mm(12.0), mm(28.0))]
    parts, feats = [box(length, depth, base)], []
    for i, d in enumerate(diameters):
        x = mm(-30.0) + mm(10.0) * i
        parts.append(cyl(d / 2, height + 0.01, x, row, base - 0.01))
        feats.append({'type': 'cylinder', 'name': f'pin_{d:g}', 'axis_mm': [x, row], 'diameter_mm': d, 'z_mm': [base, base + height]})
    for d, x in cones:
        parts.append(cyl(d / 2, height + 0.01, x, -row, base - 0.01, r_top=tip / 2))
        feats.append({'type': 'cone', 'name': f'cone_{d:g}', 'axis_mm': [x, -row], 'base_diameter_mm': d, 'tip_diameter_mm': tip, 'z_mm': [base, base + height]})
    return union(parts), {
        'aspect': 'Thin rods and tips',
        'geometry': f'Seven upright pins {L(30)} mm tall with diameters {L(2)} to {L(8)} mm, and four cones {L(30)} mm tall tapering from {L(6)}, {L(8)}, {L(10)} and {L(12)} mm to a {L(1)} mm tip, on a {L(72)} x {L(30)} x {L(BASE)} mm plate.',
        'read': ['diameter and recovered length of every pin', 'the thinnest pin present over its full length',
                 'height at which each cone is cut off: the diameter below which a method loses a rod'],
        'datums': {'plate': [length, depth, base], 'pin_height': height, 'pin_diameters': diameters,
                   'cone_base_diameters': [d for d, _ in cones], 'cone_tip_diameter': tip},
        'features': feats,
        'print': 'Flat on the bed, pins up. No supports. Slow down and cool well; the two thinnest pins are fragile (resin prints them better).',
        'inspect': [(f'pin diameter {d:g}', d) for d in diameters] + [('pin top above bed', base + height)],
        'symmetry': 'None.',
    }


def chirp_phase(x, x0, span, lam0, lam1):
    """Phase of a wave whose wavelength goes exponentially from lam0 at x0 to lam1 at x0 + span."""
    ratio = lam1 / lam0
    s = np.clip((np.asarray(x, float) - x0) / span, 0, 1)
    return 2 * math.pi * span / lam0 * (1 - ratio ** (-s)) / math.log(ratio)


def chirp_wall(q):
    length, thick, height, x0, span, lam0, lam1, taper = mm(84.0), mm(12.0), mm(44.0), mm(-38.0), mm(76.0), mm(20.0), mm(3.0), mm(3.0)
    amp_front, amp_back = mm(1.0), mm(0.5)
    x = np.linspace(-length / 2, length / 2, int(84.0 / (0.04 * q)) + 1)
    window = np.clip(np.minimum(x - x0, x0 + span - x) / taper, 0, 1)
    window = 0.5 - 0.5 * np.cos(math.pi * window)
    wave = window * np.sin(chirp_phase(x, x0, span, lam0, lam1))
    front = np.c_[x, -thick / 2 - amp_front * wave]
    back = np.c_[x, thick / 2 + amp_back * wave][::-1]
    solid = prism(np.r_[front, back], height)
    chirp = {'x0_mm': x0, 'span_mm': span, 'wavelength_start_mm': lam0, 'wavelength_end_mm': lam1, 'taper_mm': taper,
             'law': 'wavelength(x) = start * (end / start) ** ((x - x0) / span); offset = amplitude * window * sin(phase), see chirp_phase'}
    return solid, {
        'aspect': 'How fine a smooth ripple a method resolves',
        'geometry': f'Upright wall {L(84)} x {L(12)} x {L(44)} mm. Both large faces carry a vertical sinusoidal ripple whose wavelength falls from {L(20)} to {L(3)} mm along the wall; amplitude {L(1.0)} mm on the front, {L(0.5)} mm on the back.',
        'read': ['amplitude of the recovered ripple divided by the true amplitude, per wavelength: a transfer function of surface detail',
                 'the wavelength where that ratio falls to one half, for each amplitude'],
        'datums': {'length': length, 'thickness': thick, 'height': height, 'amplitude_front': amp_front, 'amplitude_back': amp_back, **chirp},
        'features': [{'type': 'chirp', 'name': 'front', 'mean_plane_y_mm': -thick / 2, 'outward': [0, -1, 0], 'amplitude_mm': amp_front, **chirp},
                     {'type': 'chirp', 'name': 'back', 'mean_plane_y_mm': thick / 2, 'outward': [0, 1, 0], 'amplitude_mm': amp_back, **chirp}],
        'print': f'Standing on its {L(84)} x {L(12)} mm foot as modelled, so the ripple is drawn by the nozzle in the layer plane and not staircased. No supports; a brim helps.',
        'inspect': [('thickness at either flat end', thick)],
        'symmetry': 'None.',
    }


def relief_tile(q):
    length, depth, height, pad = mm(68.0), mm(54.0), mm(2.4 + BASE), mm(8.0)
    bars, bar_h, bar_len = mm(0.8, 1.2, 1.6, 2.4, 3.2), mm(0.8), mm(12.0)
    steps = mm(0.2, 0.4, 0.8, 1.2, 1.6, 2.4)
    bar_y, pocket_y = mm(19.0), mm(-19.0)
    add, cut, feats = [box(length, depth, height)], [], []
    gap = (mm(64.0) - sum(5 * w for w in bars)) / (len(bars) - 1)
    x = mm(-32.0)
    for w in bars:
        for k in range(3):
            add.append(box(w, bar_len, bar_h + 0.01, x=x + w / 2 + 2 * w * k, y=bar_y, z=height - 0.01))
        feats.append(region(f'bars_{w:g}', (x, bar_y - bar_len / 2, height), (x + 5 * w, bar_y + bar_len / 2, height + bar_h),
                            bar_width_mm=w, period_mm=2 * w, height_mm=bar_h))
        x += 5 * w + gap
    for i, s in enumerate(steps):
        x = mm(-27.5) + mm(11.0) * i
        add.append(box(pad, pad, s + 0.01, x=x, y=0.0, z=height - 0.01))
        cut.append(box(pad, pad, s + 0.01, x=x, y=pocket_y, z=height - s))
        feats.append(region(f'pad_+{s:g}', (x - pad / 2, -pad / 2, height), (x + pad / 2, pad / 2, height + s), step_mm=s))
        feats.append(region(f'pad_-{s:g}', (x - pad / 2, pocket_y - pad / 2, height - s), (x + pad / 2, pocket_y + pad / 2, height), step_mm=-s))
    return union(add) - union(cut), {
        'aspect': 'Shallow relief with sharp steps',
        'geometry': f'Tile {L(68)} x {L(54)} x {L(2.4 + BASE)} mm. Top face: five groups of three bars {L(0.8)} mm high with bar width = gap of {L(0.8)} to {L(3.2)} mm; six raised pads and six pockets, {L(8)} x {L(8)} mm, {L(0.2)} to {L(2.4)} mm high or deep.',
        'read': ['height of each pad and depth of each pocket against its datum: the smallest step a method sees',
                 'modulation across each bar group: the narrowest bars still separated', 'RMS noise on the flat top between features'],
        'datums': {'tile': [length, depth, height], 'bar_widths': bars, 'bar_height': bar_h, 'bar_length': bar_len, 'pad_steps': steps, 'pad_size': pad},
        'features': feats + [plane('top', (0, 0, 1), height)],
        'print': f'Flat on the bed, relief up. No supports. {layer_note()} Ironing the top is fine, a textured bed sheet does not matter.',
        'inspect': [('tile thickness', height), ('pad size', pad)] + [(f'bar width {w:g}', w) for w in bars] + [(f'pad height {v:g}', v) for v in steps[2:]],
        'symmetry': 'None.',
    }


def rock(q):
    centre, radii = mm(0.0, 0.0, 13.0), mm(34.0, 26.0, 29.0)
    wavelengths, amplitudes = mm(26.0, 13.0, 6.5, 3.25, 1.8), mm(2.4, 1.2, 0.6, 0.3, 0.15)
    noise = wave_noise(7, wavelengths, amplitudes)
    fade_from, fade_over, pitch = mm(10.0), mm(5.0), mm(0.3) * q

    def field(X, Y, z):
        body = ellipsoid_field(X, Y, z, centre, radii)
        return body + noise(X, Y, z) * np.clip((fade_from - body) / fade_over, 0, 1)      # no noise far outside the body

    solid = from_field(field, mm(-45, -36, -3), mm(45, 36, 52), pitch, fill_down_to=mm(-1.0))
    solid = max(solid.decompose(), key=lambda part: part.volume()).trim_by_plane((0, 0, 1), 0.0)      # noise can leave crumbs
    return solid, {
        'aspect': 'Control object: rough at every scale, nothing hidden',
        'geometry': f'Rock about {L(75)} x {L(57)} x {L(45)} mm: an ellipsoid displaced by five octaves of noise (wavelengths {L(26)} to {L(1.8)} mm, amplitude {L(2.4)} to {L(0.15)} mm), filled straight down to a flat underside, so nothing overhangs.',
        'read': ['plain accuracy / completeness / F-score: every method should do well here, so this is the best case to compare the others with',
                 'accuracy as a function of the reference surface\'s local curvature (how much fine detail is smoothed away)'],
        'datums': {'noise_wavelengths': wavelengths, 'noise_amplitudes': amplitudes,
                   'note': f'the exported mesh is the reference; it follows the noise formula only to about the {pitch:g} mm grid it was meshed on'},
        'features': [plane('base', (0, 0, -1), 0.0)],
        'print': 'Flat side down. No supports: no overhang at all. Fine layers (0.1-0.15 mm) keep the finest octave.',
        'inspect': [],
        'symmetry': 'None.',
    }


BLOB_LOBES = [((0.0, 0.0, 9.0), (31.0, 25.0, 24.0)), ((11.0, 3.0, 36.0), (18.0, 17.0, 19.0)), ((-17.0, -5.0, 28.0), (14.0, 14.0, 16.0))]


def blob_body(X, Y, z):
    """Field of smooth_blob before its dent is pressed in (negative inside, about millimetres)."""
    f = ellipsoid_field(X, Y, z, mm(*BLOB_LOBES[0][0]), mm(*BLOB_LOBES[0][1]))
    for c, r in BLOB_LOBES[1:]:
        f = smooth_min(f, ellipsoid_field(X, Y, z, mm(*c), mm(*r)), mm(12.0))
    return f


def smooth_blob(q):
    body, dent_centre, dent_radius, blend = blob_body, mm(-4.0, 33.0, 27.0), mm(14.0), mm(8.0)

    def field(X, Y, z):
        dent = ellipsoid_field(X, Y, z, dent_centre, (dent_radius,) * 3)
        return -smooth_min(-body(X, Y, z), dent, blend)

    solid = from_field(field, mm(-36, -30, -18), mm(36, 30, 60), mm(0.3) * q).trim_by_plane((0, 0, 1), 0.0)
    # The dent is the surface that lies inside the body as it would be without the dent. A ball round the
    # dent centre that holds all of it is the region to score separately.
    V = arrays(solid)[0]
    below = -body(V[:, 0], V[:, 1], V[:, 2])
    dented = (below > DENT_MIN_MM) & (V[:, 2] > 1e-6)
    reach = math.ceil(float(np.linalg.norm(V[dented] - np.array(dent_centre), axis=1).max()) * 2 + 1) / 2
    return solid, {
        'aspect': 'Smooth surface without texture or edges',
        'geometry': f'Pebble-like body about {L(64)} x {L(50)} x {L(56)} mm blended from three ellipsoids, with one shallow smooth dent on a side and a flat underside. No edge, no flat face besides the underside.',
        'read': ['accuracy over the whole smooth surface: methods that match image detail have none to match here',
                 'depth recovered in the dent region (a concavity no silhouette shows) reported separately',
                 'whether a method refuses the object or returns a model'],
        'datums': {'dent_centre': list(dent_centre), 'dent_cutter_radius': dent_radius, 'dent_blend': blend, 'dent_region_radius': reach,
                   'dent_depth_about': round(float(below[dented].max()), 2)},
        'features': [plane('base', (0, 0, -1), 0.0),
                     {'type': 'ball_region', 'name': 'dent', 'centre_mm': list(dent_centre), 'radius_mm': reach,
                      'note': f'every surface point more than {DENT_MIN_MM} mm inside the undented body lies in this ball; surface outside it is undented'}],
        'print': 'Flat side down. No supports. Print in one plain colour and do not sand or mark it: the missing texture is the test. Scan it a second time after speckling it with paint to see what texture alone buys.',
        'inspect': [],
        'symmetry': 'None in shape; nothing for a feature matcher to hold on to.',
    }


def revolve_vase(q):
    from scipy.interpolate import PchipInterpolator

    zs, rs = mm(0.0, 8.0, 20.0, 36.0, 52.0, 64.0, 72.0), mm(19.0, 24.0, 26.0, 15.0, 11.0, 16.0, 17.0)
    z = np.linspace(0, zs[-1], int(72.0 / (0.25 * q)) + 1)
    r = PchipInterpolator(zs, rs)(z)
    solid = revolve(np.r_[[(0.0, 0.0)], np.c_[r, z], [(0.0, zs[-1])]])
    return solid, {
        'aspect': 'Full rotational symmetry',
        'geometry': f'Solid body of revolution {L(72)} mm high: radius {L(19)} mm at the foot, {L(26)} mm at the belly, {L(11)} mm at the neck, {L(17)} mm at the flat top (monotone cubic through seven points).',
        'read': ['whether a method poses it at all: the turn about the axis cannot be seen in the shape',
                 'radius as a function of height against profile_radius: independent of the unknown turn',
                 'out-of-roundness of horizontal sections (smeared or doubled poses make them oval)'],
        'datums': {'height': zs[-1], 'profile_height': zs, 'profile_radius': rs, 'interpolation': 'scipy PchipInterpolator'},
        'features': [{'type': 'revolution', 'name': 'body', 'axis': 'z', 'height_mm': zs, 'radius_mm': rs}],
        'print': 'Foot down. No supports (no overhang beyond 33 degrees). Seam placement: random or aligned are both fine, note which, an aligned seam is a visible mark.',
        'inspect': [('foot diameter', 2 * rs[0]), (f'belly diameter at {zs[2]:g} mm', 2 * rs[2]), (f'neck diameter at {zs[4]:g} mm', 2 * rs[4]), ('top diameter', 2 * rs[-1])],
        'symmetry': 'Continuous about z: the registration to the CAD is free in that turn, which changes no distance.',
    }


def keyed_prism(q):
    flats, height, key_w, key_d, key_y, key_z0 = mm(46.0), mm(60.0), mm(5.0), mm(2.5), mm(6.0), mm(20.0)
    rc = flats / 2 / math.cos(math.radians(30))
    hexagon = [(rc * math.cos(math.radians(30 + 60 * k)), rc * math.sin(math.radians(30 + 60 * k))) for k in range(6)]
    key = box(key_d + 1.0, key_w, height - key_z0 + 1.0, x=flats / 2 - key_d / 2 + 0.5, y=key_y, z=key_z0)
    solid = prism(hexagon, height) - key
    feats = [plane(f'face_{60 * k}', (math.cos(math.radians(60 * k)), math.sin(math.radians(60 * k)), 0), flats / 2) for k in range(6)]
    feats.append(region('key', (flats / 2 - key_d, key_y - key_w / 2, key_z0), (flats / 2, key_y + key_w / 2, height), depth_mm=key_d, width_mm=key_w))
    return solid, {
        'aspect': 'Six equal faces told apart by one small key',
        'geometry': f'Hexagonal prism {L(46)} mm across flats and {L(60)} mm high. One face has a groove {L(5)} mm wide and {L(2.5)} mm deep, {L(6)} mm off its centre line, from {L(20)} mm up to the top.',
        'read': [f'is the key in the scan, once, at its place and {L(2.5)} mm deep (a pose solve that confuses faces fills, doubles or moves it)',
                 'distance across flats for the three face pairs', 'angles between neighbouring faces (120 degrees)'],
        'datums': {'across_flats': flats, 'height': height, 'key_width': key_w, 'key_depth': key_d, 'key_offset': key_y, 'key_from_z': key_z0,
                   'turns_of_the_body_without_key': 'multiples of 60 degrees about z, and half turns about the six horizontal axes through (0, 0, height / 2) along and between the face normals'},
        'features': feats,
        'print': 'Standing on a hexagonal end, key at the top. No supports.',
        'inspect': [('across flats (three pairs)', flats), ('key width', key_w), ('key depth', key_d)],
        'symmetry': 'Without the key twelve rotations map it onto itself; the key leaves one. A registration by overall fit lands on any of the twelve (compare_models.py did, on a simulated scan): try all twelve and keep the one that fits the key.',
    }


def through_block(q):
    sx, sy, sz, chamfer = mm(50.0), mm(44.0), mm(40.0), mm(12.0)
    hz, hx, hy = mm(4.0, -3.0, 9.0), mm(2.0, 25.0, 7.0), mm(-6.0, 15.0, 9.2)        # (x, y, radius), (y, z, radius), (x, z, half diagonal)
    solid = keep_below(box(sx, sy, sz), (1, 1, 0), (sx / 2 + sy / 2 - chamfer) / math.sqrt(2))
    z_hole = cyl(hz[2], sz + 2, hz[0], hz[1], -1.0)
    x_hole = cyl(hx[2], sx + 2).rotate((0, 90, 0)).translate((-sx / 2 - 1, hx[0], hx[1]))
    diamond = prism([(hy[2], 0), (0, hy[2]), (-hy[2], 0), (0, -hy[2])], sy + 2).rotate((90, 0, 0)).translate((hy[0], sy / 2 + 1, hy[1]))
    solid = solid - z_hole - x_hole - diamond
    square = round(hy[2] * math.sqrt(2), 2)
    return solid, {
        'aspect': 'Through holes and topology',
        'geometry': f'Block {L(50)} x {L(44)} x {L(40)} mm with one upright edge chamfered by {L(12)} mm, pierced by three holes that meet inside: a vertical round one of {L(18)} mm, a horizontal round one of {L(14)} mm and a horizontal square one of {square:g} mm set on its corner.',
        'read': ['genus of the scan against genus in the manifest: are all three tunnels open', 'diameter of each tunnel at both mouths',
                 'completeness of the tunnel walls (seen only at a grazing angle or through another hole)'],
        'datums': {'block': [sx, sy, sz], 'chamfer': chamfer, 'hole_z': {'diameter': 2 * hz[2], 'axis_xy': list(hz[:2])},
                   'hole_x': {'diameter': 2 * hx[2], 'axis_yz': list(hx[:2])}, 'hole_y': {'square_side': square, 'on_corner': True, 'axis_xz': list(hy[:2])}},
        'features': [{'type': 'cylinder', 'name': 'hole_z', 'axis': 'z', 'through_mm': list(hz[:2]), 'diameter_mm': 2 * hz[2]},
                     {'type': 'cylinder', 'name': 'hole_x', 'axis': 'x', 'through_mm': list(hx[:2]), 'diameter_mm': 2 * hx[2]},
                     {'type': 'square_hole', 'name': 'hole_y', 'axis': 'y', 'through_mm': list(hy[:2]), 'side_mm': square},
                     plane('chamfer', (1, 1, 0), (sx / 2 + sy / 2 - chamfer) / math.sqrt(2))],
        'print': f'Flat on the bed as modelled. No supports: the {L(14)} mm round hole bridges its own top and may sag a few tenths; the square hole stands on its corner for that reason.',
        'inspect': [('vertical hole diameter', 2 * hz[2]), ('horizontal round hole diameter', 2 * hx[2]), ('square hole side', square),
                    ('chamfer face width', round(chamfer * math.sqrt(2), 2))],
        'symmetry': 'None: three unequal sides and the chamfer.',
    }


def branch_tree(q):
    base_r, base_h, trunk_h, trunk_r, top_r = mm(20.0), mm(BASE), mm(70.0), mm(5.5, 3.5), mm(4.5)
    branches = [(mm(12.0), 45.0, mm(30.0)), (mm(22.0), 40.0, mm(28.0)), (mm(32.0), 45.0, mm(26.0)),
                (mm(42.0), 35.0, mm(24.0)), (mm(52.0), 40.0, mm(20.0)), (mm(60.0), 30.0, mm(16.0))]
    parts = [cyl(base_r, base_h) - box(mm(10), mm(50), base_h + 2, x=base_r + mm(1.0), z=-1), cyl(trunk_r[0], trunk_h, r_top=trunk_r[1]), ball(top_r, 0, 0, trunk_h)]
    tip_r, branch_r = mm(3.0), mm(2.5, 2.2)        # the ball's lowest point lies inside the branch up to 45 degrees: it never starts in mid-air
    feats = [{'type': 'point', 'name': 'trunk_tip', 'centre_mm': [0, 0, trunk_h], 'radius_mm': top_r}]
    for i, (z, polar, length) in enumerate(branches):
        az = 137.5 * i
        tip = np.array([0, 0, z]) + length * direction(polar, az)
        parts += [along(Manifold.cylinder(length, *branch_r), polar, az, (0, 0, z)), ball(tip_r, *tip)]
        feats.append({'type': 'point', 'name': f'tip_{i}', 'centre_mm': [round(float(v), 4) for v in tip], 'radius_mm': tip_r,
                      'branch_from_mm': [0, 0, z], 'branch_diameter_mm': [2 * r for r in branch_r], 'elevation_deg': 90 - polar})
    return union(parts), {
        'aspect': 'Branches that occlude each other',
        'geometry': f'Trunk {L(70)} mm high ({L(11)} to {L(7)} mm thick) with six branches of {L(5)} to {L(4.4)} mm, {L(16)} to {L(30)} mm long, rising at 45 to 60 degrees around it at the golden angle, each ending in a {L(6)} mm ball; {L(40)} mm foot with one flat.',
        'read': ['position of each ball centre against its datum: do thin parts end where they should', 'number of branches present over their full length',
                 'completeness of the trunk between the branches (hidden from most views)'],
        'datums': {'trunk_height': trunk_h, 'trunk_diameter': [2 * r for r in trunk_r], 'foot_diameter': 2 * base_r, 'foot_thickness': base_h,
                   'branches': [{'from_z': z, 'elevation_deg': 90 - p, 'azimuth_deg': round((137.5 * i) % 360, 1), 'length': l} for i, (z, p, l) in enumerate(branches)]},
        'features': feats,
        'print': 'Foot down. No supports: every branch rises at 45 degrees or steeper. Brim recommended.',
        'inspect': [('trunk diameter at the foot', 2 * trunk_r[0]), ('ball diameter', 2 * tip_r), ('foot diameter', 2 * base_r)],
        'symmetry': 'None.',
    }


def undercut_cap(q):
    flange_r, flange_h, stem_r, stem_top, cap_r, rim_h, top = mm(17.0), mm(BASE), mm(8.0), mm(30.0), mm(30.0), mm(5.0), mm(72.0)
    shift, squash, start = mm(5.0), 0.85, mm(3.0)
    stem = revolve([(0, 0), (flange_r, 0), (flange_r, flange_h), (stem_r, flange_h), (stem_r, stem_top + mm(6)), (0, stem_top + mm(6))])
    z_under = stem_top + (cap_r - start) - (stem_r - start)        # where the 45 degree underside reaches the rim
    z0 = stem_top - (stem_r - start)
    t = np.linspace(0, math.pi / 2, 60)
    dome = np.c_[cap_r * np.cos(t), z_under + rim_h + (top - z_under - rim_h) * np.sin(t)]
    cap = revolve(np.r_[[(0, z0), (start, z0), (cap_r, z_under)], dome]).scale((1.0, squash, 1.0)).translate((shift, 0, 0))
    return stem + cap, {
        'aspect': 'Undercut: surface that faces down',
        'geometry': f'Mushroom {L(72)} mm high: a {L(16)} mm stem on a {L(34)} mm foot under an oval cap of {L(60)} x {L(51)} mm that sits {L(5)} mm off the stem axis. The underside of the cap is an elliptical cone from the stem out to the rim, rising at 45 degrees along the long axis and 49.6 degrees along the short one.',
        'read': ['completeness and accuracy on the underside of the cap and on the stem, separately from the top',
                 'stem diameter (a hull from views above the rim makes it thicker)', 'does the result depend on scanning it standing or in the hand'],
        'datums': {'height': top, 'stem_diameter': 2 * stem_r, 'foot_diameter': 2 * flange_r, 'cap_size': [2 * cap_r, round(2 * cap_r * squash, 2)],
                   'cap_offset_x': shift, 'cap_squash_y': squash, 'rim_from_z': round(z_under, 3), 'rim_height': rim_h,
                   'underside_slope_deg': [45.0, round(math.degrees(math.atan(1 / squash)), 2)], 'underside_from_z': z0, 'underside_start_radius': start,
                   'underside': f'z = {z0:g} + hypot(x - {shift:g}, y / {squash:g}) - {start:g}, between z = {z0:g} and {z_under:g}'},
        'features': [{'type': 'cylinder', 'name': 'stem', 'axis': 'z', 'through_mm': [0, 0], 'diameter_mm': 2 * stem_r, 'z_mm': [flange_h, z0]},
                     region('underside', (-cap_r, -cap_r, flange_h), (cap_r + shift, cap_r, z_under), note='downward-facing surface in this box')],
        'print': 'Foot down. No supports: the underside rises at 45 degrees or steeper everywhere.',
        'inspect': [('stem diameter', 2 * stem_r), ('foot diameter', 2 * flange_r)],
        'symmetry': 'None: the cap is oval and off the stem axis.',
    }


def s_shell(q):
    span, swing, wall, height = mm(70.0), mm(13.0), mm(2.4), mm(52.0)
    x = np.linspace(-span / 2, span / 2, int(70.0 / (0.1 * q)) + 1)
    y = swing * np.sin(2 * math.pi * x / span)
    slope = swing * 2 * math.pi / span * np.cos(2 * math.pi * x / span)
    nx, ny = -slope / np.hypot(slope, 1), 1 / np.hypot(slope, 1)
    left = np.c_[x + nx * wall / 2, y + ny * wall / 2]
    right = np.c_[x - nx * wall / 2, y - ny * wall / 2][::-1]
    tilt = math.radians(10.0)
    top = (math.sin(tilt), 0.0, math.cos(tilt))
    solid = keep_below(prism(np.r_[left, right], height + mm(10)), top, height * math.cos(tilt))
    top_z = arrays(solid)[0][:, 2]
    top_z = top_z[top_z > 1.0]
    return solid, {
        'aspect': 'Thin shell with two sides',
        'geometry': f'Upright sheet {L(2.4)} mm thick bent into one S ({L(70)} mm long, swinging {L(13)} mm to each side), {top_z.min():.0f} to {top_z.max():.0f} mm high with the top cut at 10 degrees.',
        'read': ['thickness: distance between the two recovered sides, along the sheet (too thick: the sides drifted apart; missing: they merged)',
                 'accuracy of each side separately, each lying in a hollow of the S on half its length', 'straightness of the top and end edges'],
        'datums': {'wall': wall, 'span': span, 'swing': swing, 'centre_line': 'y = swing * sin(2 pi x / span)', 'top_tilt_deg': 10.0,
                   'height_low_high': [round(float(top_z.min()), 3), round(float(top_z.max()), 3)]},
        'features': [plane('top', top, height * math.cos(tilt)),
                     {'type': 'sheet', 'name': 'shell', 'thickness_mm': wall, 'centre_line': f'y = {swing:g} sin(2 pi x / {span:g})', 'x_mm': [-span / 2, span / 2]}],
        'print': 'Standing on its S-shaped edge as modelled. No supports. Fill the sheet with perimeters or 100 % infill; a brim keeps it down.',
        'inspect': [('sheet thickness', wall)],
        'symmetry': 'None: the slanted top removes the half turn of the S.',
    }


MODELS = [step_gauge, ball_bar, angle_block, ridge_fan, groove_fan, hole_ladder, wedge_slots, open_cup, fin_comb, pin_array,
          s_shell, chirp_wall, relief_tile, rock, smooth_blob, revolve_vase, keyed_prism, through_block, branch_tree, undercut_cap]


# ---------------------------------------------------------------- checks, export, pictures

def arrays(solid):
    mesh = solid.to_mesh()
    return np.asarray(mesh.vert_properties, np.float64)[:, :3], np.asarray(mesh.tri_verts, np.int64)


def weld(solid, distance=2 * MIN_EDGE_MM):
    """Merge vertices closer than ``distance`` and drop the triangles that collapse.

    Marching cubes leaves edges of a few nanometres where the surface grazes a grid point, Booleans where
    a cut grazes a vertex. A reader that welds close vertices (trimesh does, and the reference is written
    in metres) would tear the surface there. Chains of close vertices merge into one, so a vertex can move
    further than ``distance``; the weld is refused (ValueError) if any vertex moves more than WELD_MOVE_MAX_MM
    or if the genus or the number of pieces changes.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    original, F = arrays(solid)
    V, now = original, np.arange(len(original))            # now: original vertex -> vertex it has become
    for _ in range(8):
        pairs = cKDTree(V).query_pairs(distance, output_type='ndarray')
        if not len(pairs):
            break
        graph = coo_matrix((np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), shape=(len(V), len(V)))
        _, label = connected_components(graph, directed=False)
        _, first = np.unique(label, return_index=True)
        V, F, now = V[first], label[F], label[now]
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    if len(V) == len(original):
        return solid
    moved = float(np.linalg.norm(original - V[now], axis=1).max())
    if moved > WELD_MOVE_MAX_MM:
        raise ValueError(f'Welding close vertices would move one by {moved:.4f} mm')
    welded = Manifold(m3.Mesh(vert_properties=V.astype(np.float32), tri_verts=F.astype(np.uint32)))
    if welded.status() != m3.Error.NoError:
        raise ValueError(f'Welding close vertices broke the solid: {welded.status()}')
    if welded.genus() != solid.genus() or len(welded.decompose()) != len(solid.decompose()):
        raise ValueError('Welding close vertices would close a hole or join two pieces: a feature is smaller than the weld distance')
    return welded


def unsupported_starts(solid, layer=None):
    """Where the print would begin in mid-air: [height, area mm2, distance mm] per piece of a layer that
    does not touch the layer below (grown by half a layer), with its distance to the nearest material there.

    This is what an overhang area cannot show: a bump that hangs down, or the corner between two tunnels,
    starts as an island however small it is. A bridge is not one: it touches material at both ends.
    """
    layer = layer or max(h for h in layer_heights() if h <= 0.2)
    starts, below = [], None
    for k in range(int(solid.bounding_box()[5] / layer)):
        z = (k + 0.5) * layer
        cut = solid.slice(z)
        if below is not None:
            reach = below.offset(layer / 2, m3.JoinType.Round)
            for piece in cut.decompose():
                if piece.area() > 1e-6 and (piece ^ reach).area() <= 0:
                    edge = np.concatenate(below.to_polygons())
                    gap = min(float(np.linalg.norm(edge - point, axis=1).min()) for point in np.concatenate(piece.to_polygons()))
                    starts.append([round(z, 3), round(piece.area(), 4), round(gap, 3)])
        below = cut
    return starts


def analyse(solid) -> dict:
    """Measured properties and the hard checks every object has to pass."""
    import trimesh
    from scipy.spatial import ConvexHull, Delaunay

    V, F = arrays(solid)
    tri = V[F]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    nz = cross[:, 2] / np.maximum(2 * area, 1e-12)
    on_bed = (nz < -0.999) & (tri[:, :, 2].max(axis=1) < 1e-3)
    steep = math.sin(math.radians(OVERHANG_LIMIT_DEG + 2.0))            # two degrees of grace for faces at exactly 45
    overhang = (nz < -steep) & ~on_bed & (area > 0)
    lo, hi = V.min(axis=0), V.max(axis=0)
    shortest = min(float(np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1).min()) for i in range(3))
    mesh = trimesh.Trimesh(V, F, process=False)
    com = mesh.center_mass
    problems = []
    if solid.status() != m3.Error.NoError or solid.is_empty():
        problems.append(f'not a solid: {solid.status()}')
    if len(solid.decompose()) != 1:
        problems.append(f'{len(solid.decompose())} separate pieces')
    if (hi - lo).max() > max_size():
        problems.append(f'larger than {max_size():g} mm: {np.round(hi - lo, 2)}')
    if shortest < MIN_EDGE_MM:
        problems.append(f'an edge of {shortest:.2e} mm: vertices that close are welded by mesh readers')
    starts = unsupported_starts(solid)
    if starts:
        problems.append(f'{len(starts)} part(s) start in mid-air, the first at z = {starts[0][0]} mm, {starts[0][2]} mm from material')
    if abs(lo[2]) > 1e-4:
        problems.append(f'does not stand on z = 0 (lowest point {lo[2]:.4f})')
    if area[on_bed].sum() < 150.0:
        problems.append(f'contact with the bed is only {area[on_bed].sum():.0f} mm2')
    else:
        foot = np.unique(tri[on_bed].reshape(-1, 3)[:, :2].round(4), axis=0)
        if Delaunay(foot[ConvexHull(foot).vertices]).find_simplex(com[:2]) < 0:
            problems.append('centre of mass is not above the foot')
    return {
        'box_mm': [round(float(v), 3) for v in hi - lo],
        'box_min_mm': [round(float(v), 3) for v in lo],
        'volume_cm3': round(solid.volume() / 1000, 3),
        'area_cm2': round(solid.surface_area() / 100, 3),
        'triangles': int(len(F)),
        'genus': int(solid.genus()),
        'shortest_edge_mm': round(shortest, 5),
        'bed_contact_mm2': round(float(area[on_bed].sum()), 1),
        'overhang_beyond_45deg_mm2': round(float(area[overhang].sum()), 1),
        'unsupported_starts': starts,
        'centre_of_mass_mm': [round(float(v), 3) for v in com],
        'problems': problems,
    }


def shade(V, F, azimuth_deg, elevation_deg, size=480, colour=(196, 204, 214), background=(26, 27, 31)):
    """Orthographic two-light picture of a mesh by ray casting (Open3D, CPU)."""
    import cv2
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    centre = (V.min(axis=0) + V.max(axis=0)) / 2
    reach = np.linalg.norm(V - centre, axis=1).max() * 1.04
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    back = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])       # from the object to the eye
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    n = size * 2
    u = (np.arange(n) + 0.5) / n * 2 - 1
    U, W = np.meshgrid(u, -u)
    origin = centre + back * reach * 3 + reach * (U[..., None] * right + W[..., None] * up)
    rays = np.concatenate([origin, np.broadcast_to(-back, origin.shape)], axis=-1).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    depth = hit['t_hit'].numpy()
    normal = hit['primitive_normals'].numpy()
    seen = np.isfinite(depth)
    key = back + 0.55 * up + 0.45 * right
    fill = back - 0.2 * up - 0.7 * right
    light = (0.22 + 0.62 * np.clip(normal @ (key / np.linalg.norm(key)), 0, 1)
             + 0.22 * np.clip(normal @ (fill / np.linalg.norm(fill)), 0, 1))
    image = np.where(seen[..., None], np.clip(light, 0, 1)[..., None] * np.array(colour, float), np.array(background, float))
    return cv2.resize(image.astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)


def preview(solid, title, subtitle, size=480):
    import cv2

    V, F = arrays(solid)
    picture = np.concatenate([shade(V, F, -60, 28, size), shade(V, F, 120, 55, size)], axis=1)
    bar = np.full((54, picture.shape[1], 3), 26, np.uint8)
    bar[:] = (31, 27, 26)
    cv2.putText(bar, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(bar, subtitle, (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 175, 180), 1, cv2.LINE_AA)
    return np.concatenate([bar, picture[:, :, ::-1]], axis=0)


def contact_sheet(pictures, columns=4):
    import cv2

    small = [cv2.resize(p, (p.shape[1] // 2, p.shape[0] // 2), interpolation=cv2.INTER_AREA) for p in pictures]
    while len(small) % columns:
        small.append(np.full_like(small[0], 26))
    rows = [np.concatenate(small[i:i + columns], axis=1) for i in range(0, len(small), columns)]
    return np.concatenate(rows, axis=0)


def inspection_sheet(objects) -> str:
    """CSV of the dimensions to check on every print with calipers before it is scanned."""
    import csv
    import io

    text = io.StringIO()
    sheet = csv.writer(text, lineterminator='\n')
    sheet.writerow(['object', 'dimension', 'nominal_mm', 'measured_mm'])
    for o in objects:
        checks = [(f'overall size along {axis}', size) for axis, size in zip('xyz', o['measured']['box_mm'])] + list(o['inspect'])
        sheet.writerows([f'{o["id"]:02d}_{o["name"]}', label, f'{nominal:g}', ''] for label, nominal in checks)
    return text.getvalue()


def build(names=None, quality=1.0):
    """Yield (index, name, solid, spec, measured) for the chosen objects, in set order."""
    set_quality(quality)
    for index, builder in enumerate(MODELS, start=1):
        if names and builder.__name__ not in names:
            continue
        solid, spec = builder(quality)
        solid = weld(solid)
        yield index, builder.__name__, solid, spec, analyse(solid)


def main(argv=None):
    import cv2
    import trimesh

    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('out', nargs='?', type=Path)
    parser.add_argument('--only', default='', help='comma-separated object names')
    parser.add_argument('--quality', type=float, default=1.0, help='mesh pitch factor: 1 print quality, 3 draft')
    parser.add_argument('--scale', type=float, default=SCALE, help=f'printed size relative to the design (default {SCALE:g})')
    parser.add_argument('--no-previews', action='store_true')
    parser.add_argument('--list', action='store_true', help='print the names and aspects, build nothing')
    args = parser.parse_args(argv)
    names = {n for n in args.only.split(',') if n}
    if not 0.5 <= args.scale <= 3:
        parser.error('--scale must lie between 0.5 and 3')
    set_scale(args.scale)
    unknown = names - {b.__name__ for b in MODELS}
    if unknown:
        parser.error(f'unknown object: {", ".join(sorted(unknown))}')
    if args.list:
        set_quality(4.0)
        for index, builder in enumerate(MODELS, start=1):
            print(f'{index:02d} {builder.__name__:14s} {builder(4.0)[1]["aspect"]}')
        return 0
    if args.out is None:
        parser.error('OUT is required')
    kept = []
    if names and (args.out / 'manifest.json').is_file():
        old = json.loads((args.out / 'manifest.json').read_text(encoding='utf-8'))
        if old.get('set') != SET_VERSION or old.get('quality') != args.quality or old.get('scale') != args.scale:
            parser.error(f'{args.out} holds {old.get("set")} built at quality {old.get("quality")} and scale {old.get("scale")}: '
                         f'rebuild all of it, use those values, or use another folder')
        kept = [o for o in old['objects'] if o['name'] not in names]
    for sub in ('stl', 'reference', 'previews'):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    manifest = {'set': SET_VERSION, 'units': {'stl': 'mm', 'reference': 'm', 'manifest': 'mm'}, 'quality': args.quality,
                'scale': args.scale, 'height_grid_mm': step(), 'layer_heights_mm': layer_heights(),
                'frame': '+Z up, the object stands on z = 0 in print orientation', 'objects': []}
    failed = False
    for index, name, solid, spec, measured in build(names, args.quality):
        stem = f'{index:02d}_{name}'
        V, F = arrays(solid)
        stl = args.out / 'stl' / f'{stem}.stl'
        trimesh.Trimesh(V, F, process=False).export(stl)
        trimesh.Trimesh(V / 1000.0, F, process=False).export(args.out / 'reference' / f'{stem}.ply')
        if args.no_previews:
            (args.out / 'previews' / f'{stem}.png').unlink(missing_ok=True)         # an older picture would show another mesh
        else:
            cv2.imwrite(str(args.out / 'previews' / f'{stem}.png'), preview(solid, f'{index:02d} {name}', spec['aspect']))
        manifest['objects'].append({'id': index, 'name': name, 'stl': f'stl/{stem}.stl', 'reference': f'reference/{stem}.ply',
                                    'stl_sha256': hashlib.sha256(stl.read_bytes()).hexdigest(), **spec, 'measured': measured})
        failed |= bool(measured['problems'])
        print(f'{stem:22s} {"x".join(f"{v:.0f}" for v in measured["box_mm"]):>9s} mm  {measured["volume_cm3"]:6.1f} cm3  '
              f'{measured["triangles"]:7d} tri  genus {measured["genus"]:3d}  overhang {measured["overhang_beyond_45deg_mm2"]:6.0f} mm2'
              + ''.join(f'\n    PROBLEM: {p}' for p in measured['problems']), flush=True)
    # The manifest always describes exactly the files in the folder: with --only the other entries are kept
    # (same set and quality, checked above), or it lists the subset alone if the folder was empty.
    manifest['objects'] = sorted(kept + manifest['objects'], key=lambda o: o['id'])
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    (args.out / 'inspection_sheet.csv').write_text(inspection_sheet(manifest['objects']), encoding='utf-8')
    pictures = [args.out / 'previews' / f'{Path(o["stl"]).stem}.png' for o in manifest['objects']]
    if all(picture.is_file() for picture in pictures):
        cv2.imwrite(str(args.out / 'contact_sheet.png'), contact_sheet([cv2.imread(str(picture)) for picture in pictures]))
    else:
        (args.out / 'contact_sheet.png').unlink(missing_ok=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
