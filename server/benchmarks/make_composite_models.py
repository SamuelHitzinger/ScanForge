"""Composite printable benchmark objects: five hand-sized solids that each combine several hard features.

    python server/benchmarks/make_composite_models.py OUT [--only control,benchy] [--quality 1.0]
        [--benchy PATH] [--no-previews] [--list]

The single-feature set (make_print_models.py, docs/PRINT-BENCHMARK.md) isolates one property per
object. This set is for the development loop instead: print, scan with the phone, compare with the
CAD, improve the pipeline, repeat. Every object fits a hand (largest extent 60 to 95 mm), stands on a
table, has a plain grip zone that the scoring leaves out, and carries many of the features that make
scans fail. It reuses the machinery of make_print_models.py unchanged (Booleans, marching cubes, weld,
the printability checks, previews, inspection sheet); that module and its twenty objects are not touched.

Object 03 is the official 3DBenchy (CreativeTools, CC0 1.0), read unmodified from a local copy of the
official STL (--benchy, default BENCHY_DEFAULT): it is checked against its known SHA-256, parsed as a
mesh only, and copied byte for byte as the plain print. Its reference is the same mesh with the
zero-area triangles of the STL dropped (the only defect it has; see read_benchy).

Unlike the single-feature set the builders here hold the printed size directly (millimetres, no
``--scale``); heights that form a ladder lie on the 0.3 mm grid of make_print_models at its default
scale. Every object also gets an optional second-colour speckle: irregular dots inlaid flush into the
surface for a multi-colour printer, so the tracker has texture without changing the shape.

OUT receives
    stl/NN_name.stl                 the plain body, millimetres: the default print
    stl/NN_name_speckle_dots.stl    the speckle dots alone (second colour), same coordinates
    stl/NN_name_speckle_body.stl    the body with the dot volumes removed (first colour)
    reference/NN_name.ply           the plain surface in METRES: the reference of compare_models.py
    reference/NN_name_speckle.ply   the same surface in metres with the dot outlines imprinted and
                                    per-vertex colours (dot or not), for a synthetic renderer
    previews/NN_name.png, previews/NN_name_speckle.png, contact_sheet.png
    manifest.json                   as in the single-feature set, plus per object the grip region
                                    (excluded from scoring), a filament estimate, the speckle and the
                                    rule exceptions
    inspection_sheet.csv            caliper checks per print
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_print_models as pm                     # noqa: E402  (the shared machinery, used unchanged)
from manifold3d import CrossSection, FillRule      # noqa: E402

SET_VERSION = 'print-benchmark-composite-v2'
PRINT_SCALE = 1.5                 # make_print_models at this scale: 0.3 mm height grid, layer heights 0.3 / 0.15 / 0.1
EXTENT_MM = (60.0, 95.0)          # largest extent of every object: a hand
MIN_WALL_MM = 1.2                 # three lines of a 0.4 mm nozzle; also the narrowest gap
MIN_PIN_MM = 3.0

# Filament estimate, the rule of thumb of the single-feature set: two perimeters and 0.9 mm skins make a
# shell of about 0.9 mm under the whole surface, the rest is 5 % infill. Geometric, not slicer output.
SHELL_MM, INFILL, PLA_G_PER_CM3 = 0.9, 0.05, 1.24
GRAMS_BUDGET = 150.0              # the five plain prints together

SPECKLE = {
    'seed': 20261117,             # plus the object id: a fixed pattern per object
    'depth_mm': 0.6,              # inlaid this deep below the tangent plane at the dot centre
    'radius_mm': (0.8, 1.3),      # base radius of a dot before its outline is made irregular
    'gap_mm': 2.0,                # least distance between the outlines of two dots
    'flat_mm': 0.3,               # the surface under a dot stays within this of its tangent plane
    'tilt_deg': 35.0,             # and its normal within this of the dot axis: no dot over an edge
    'behind_mm': 1.8,             # material left behind a dot: a dot on the far side still leaves 1.2 mm
    'lift_mm': 1.5,               # the cutter reaches this far out of the surface (nothing else may be there)
    'keep_out_mm': 1.0,           # no dot within this of a fine-detail box (the Benchy's small features)
    'min_normal_z': -0.35,        # no dot on a surface facing more than 20 degrees below horizontal: the body round its pocket
                                  # would start in mid-air there
}
BODY_RGB, DOT_RGB = (205, 205, 205), (28, 30, 34)
FACET_OVERHANG_MM2 = 2.0         # stray facets of marching cubes beyond 47 degrees allowed at print quality (grows with pitch squared)
SUPPORT_MARGIN = 0.2             # of a grid cell per layer: the overhang fill of the rock rises at about 51 degrees

BENCHY_DEFAULT = Path.home() / 'ScanForgeServer' / 'data' / 'print_models' / 'sources' / '3dbenchy_official' / '3DBenchy.stl'
BENCHY_SOURCE = {
    'name': '3DBenchy, single-part STL',
    'url': 'https://raw.githubusercontent.com/CreativeTools/3DBenchy/master/Single-part/3DBenchy.stl',
    'repository': 'https://github.com/CreativeTools/3DBenchy (official, Creative Tools; linked from https://www.3dbenchy.com/download/)',
    'commit': 'b542785f9642ab39db8a778a0ccc934b3ebd829a (master, 2016-10-21)',
    'git_blob_sha1': '5a51bb5f3fb335b4617f00b3ae5f3785690e13e5',
    'sha256': '6ab57f1c3f8e86bc3cbd302c6fa6270acf06277c6335454e922419c25d42e97e',
    'bytes': 11285384,
    'licence': 'CC0 1.0 Universal (https://www.3dbenchy.com/license/): public domain; the site asks for credit '
               '(#3DBenchy, 3DBenchy.com) and for the original STL to be used unchanged',
}
benchy_path = BENCHY_DEFAULT       # main() sets it from --benchy
EXACT_WELD_MM = 1e-4               # weld after Booleans on the Benchy: below its closest distinct vertices (> 0.1 um), above Boolean slivers


def L(v) -> str:
    return f'{round(v, 2):g}'


def grip_region(lo, hi, how):
    return pm.region('grip', lo, hi, role='grip', exclude_from_scoring=True,
                     note=f'held here during in-hand scans ({how}); leave every surface point in this box out of the scores')


# ---------------------------------------------------------------- shared shapes

def sampled_field(field, lo, hi, h, support=False, floor=None, cut=None):
    """``field`` sampled on the grid pm.from_field uses, reworked, and handed back as a lookup.

    pm.from_field meshes the result unchanged. The rework, on the whole volume at once:
    ``support``: every overhang beyond 45 degrees is filled by a slope. The layers are worked from the
    top down; each keeps its own material and gains the layer above eroded by one cell (a plus-shaped
    element, never more than a disc of one pitch: 45 degrees) and grown back by SUPPORT_MARGIN of a cell,
    so the fill rises at about 51 degrees and the facets of marching cubes stay within 45 degrees.
    ``cut``: a field (negative inside) removed after the fill: narrow cuts that need no fill (they open upwards
    and outwards). The fill compares values, not signs, so it would close a gap narrower than a few cells.
    ``floor``: nothing below this height.
    """
    from scipy.ndimage import maximum_filter

    lo2 = np.asarray(lo, float) - 2 * h
    hi2 = np.asarray(hi, float) + 2 * h
    n = np.ceil((hi2 - lo2) / h).astype(int) + 1
    ax = [lo2[i] + h * np.arange(n[i]) for i in range(3)]
    X, Y = np.meshgrid(ax[0], ax[1], indexing='ij')
    vol = np.empty(n, np.float32)
    for k, z in enumerate(ax[2]):
        vol[:, :, k] = field(X, Y, z)
    plus = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    if support:
        for k in range(n[2] - 2, -1, -1):
            vol[:, :, k] = np.minimum(vol[:, :, k], maximum_filter(vol[:, :, k + 1], footprint=plus, mode='nearest') - SUPPORT_MARGIN * h)
    if cut is not None:
        for k, z in enumerate(ax[2]):
            vol[:, :, k] = np.maximum(vol[:, :, k], -cut(X, Y, z))
    if floor is not None:
        vol = np.maximum(vol, (floor - ax[2]).astype(np.float32)[None, None, :])

    def lookup(X_, Y_, z):
        return vol[:, :, int(round((z - ax[2][0]) / h))]
    return lookup


def hull_depth(V, points):
    """Depth of each point below the convex hull of V (mm, positive inside)."""
    from scipy.spatial import ConvexHull

    eq = ConvexHull(V).equations
    return -(np.atleast_2d(points) @ eq[:, :3].T + eq[:, 3]).max(axis=1)


def rounded_rect(x0, y0, x1, y1, radii, q=1.0):
    """Rectangle outline (counter-clockwise) with the corners named in ``radii`` rounded:
    keys are (sx, sy) with sx, sy in (-1, +1) for the corner at (x0 or x1, y0 or y1)."""
    pts = []
    for sx, sy, a0 in ((1, -1, -90), (1, 1, 0), (-1, 1, 90), (-1, -1, 180)):
        cx, cy = (x1 if sx > 0 else x0), (y1 if sy > 0 else y0)
        r = radii.get((sx, sy), 0.0)
        if r <= 0:
            pts.append((cx, cy))
            continue
        k = max(4, int(90 / (3.0 * q)))
        for a in np.radians(np.linspace(a0, a0 + 90, k + 1)):
            pts.append((cx - sx * r + r * math.cos(a), cy - sy * r + r * math.sin(a)))
    return pts


def circle(cx, cy, r, q=1.0, start_deg=0.0, end_deg=360.0):
    n = max(24, int((end_deg - start_deg) / (2.0 * q)))
    a = np.radians(np.linspace(start_deg, end_deg, n, endpoint=end_deg - start_deg < 360))
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def teardrop(cx, cz, r, q=1.0):
    """Outline (x, z) of a round hole whose top is a 45 degree point: printable as a horizontal hole."""
    a = np.radians(np.linspace(45, -225, max(24, int(270 / (2.0 * q))) + 1))
    arc = np.c_[cx + r * np.cos(a), cz + r * np.sin(a)]
    return np.r_[arc, [(cx, cz + r * math.sqrt(2))]]


def prism_x(points_yz, length, x=0.0):
    """Polygon in the yz plane extruded along x, centred on x."""
    return pm.prism_y(points_yz, length).rotate((0, 0, 90)).translate((x, 0, 0))     # (x, y) -> (-y, x): the outline's first axis along y


def text_section(text, cap_mm, stroke_mm, centre):
    """Outline of ``text`` (OpenCV Hershey simplex) with letters cap_mm high and strokes stroke_mm wide,
    centred on ``centre`` (x, y), reading along +x; holes kept (even-odd)."""
    import cv2

    px = 40.0                                              # pixels per millimetre
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 1.0
    thick = max(1, int(round(stroke_mm * px)))
    probe = cv2.getTextSize('H', font, 1.0, 1)[0][1]
    scale = (cap_mm - stroke_mm) * px / probe
    (w, h), base = cv2.getTextSize(text, font, scale, thick)
    pad = thick + 10
    canvas = np.zeros((h + base + 2 * pad, w + 2 * pad), np.uint8)
    cv2.putText(canvas, text, (pad, pad + h), font, scale, 255, thick, cv2.LINE_AA)
    canvas = (canvas > 127).astype(np.uint8) * 255
    contours, _ = cv2.findContours(canvas, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    loops = []
    for c in contours:
        c = cv2.approxPolyDP(c, 0.6, True)[:, 0, :].astype(float)
        if len(c) >= 3:
            loops.append(np.c_[c[:, 0] / px, -c[:, 1] / px])
    section = CrossSection(loops, FillRule.EvenOdd)
    lo, hi = np.asarray(section.bounds()[:2]), np.asarray(section.bounds()[2:])
    return section.translate(tuple(np.asarray(centre, float) - (lo + hi) / 2))


# ---------------------------------------------------------------- 1 control

CONTROL = {
    'ellipsoid': ((2.0, -1.0, 0.0), (40.0, 31.0, 54.0)),
    'noise': (23, (40.0, 20.0, 10.0, 5.0, 2.6, 1.8), (2.8, 1.2, 0.55, 0.25, 0.12, 0.06)),       # seed, wavelengths, amplitudes
    'crack': {'centre_xy': (-60.0, 0.0), 'radius': 62.0, 'angles_deg': (-19.0, 17.0), 'floor_z': 30.0, 'width_at_floor': 1.6,
              'flare': 0.12},          # width grows by this per mm above the floor: a V, open upwards
    'slot': {'azimuth_deg': 215.0, 'depth': 9.0, 'floor_z': 16.0, 'width_inside': 1.4, 'flare': 0.3},   # width grows outwards
    'cave': {'centre': (19.5, 22.5, 26.0), 'radii': (8.5, 8.5, 6.5)},
    'crater': {'centre_xy': (18.0, 6.0), 'radius': 13.0, 'depth': 4.5},
}


RIM_BLEND_MM = 2.0


def control_fields():
    """(raw, carved, cuts, crater centre): the noisy rock, the rock with crater and cave (to be filled under
    overhangs), and the field of the crack and the slot (negative inside the cuts), all about millimetres."""
    c = CONTROL
    (centre, radii), (seed, wavelengths, amplitudes) = c['ellipsoid'], c['noise']
    noise = pm.wave_noise(seed, wavelengths, amplitudes)
    grip_top, fade_over = 9.0, 6.0
    k, s, cave, crater = c['crack'], c['slot'], c['cave'], c['crater']
    crater_top = centre[2] + radii[2] * math.sqrt(max(0.0, 1 - ((crater['centre_xy'][0] - centre[0]) / radii[0]) ** 2
                                                      - ((crater['centre_xy'][1] - centre[1]) / radii[1]) ** 2))
    crater_c = (*crater['centre_xy'], crater_top + crater['radius'] - crater['depth'])
    amid, half = math.radians(sum(k['angles_deg']) / 2), math.radians((k['angles_deg'][1] - k['angles_deg'][0]) / 2)
    phi = math.radians(s['azimuth_deg'])
    out, side = np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])

    reach = 1 / math.hypot(out[0] / radii[0], out[1] / radii[1])            # the ellipse radius towards the slot at z = 0

    def raw(X, Y, z):
        body = pm.ellipsoid_field(X, Y, z, centre, radii)
        far = np.clip((10.0 - body) / 5.0, 0, 1)                            # no noise far outside the body
        low = np.clip((z - grip_top) / fade_over, 0, 1)                    # none in the grip band either
        return body + noise(X, Y, z) * far * low

    def carved(X, Y, z):
        f = raw(X, Y, z)
        texture = 0.35 * noise(X, Y, z)                                     # crater and cave keep a weaker texture
        f = -pm.smooth_min(-f, pm.ellipsoid_field(X, Y, z, crater_c, (crater['radius'],) * 3) + texture, RIM_BLEND_MM)     # rounded rims:
        return -pm.smooth_min(-f, pm.ellipsoid_field(X, Y, z, cave['centre'], cave['radii']) + texture, RIM_BLEND_MM)     # no slivers

    def cuts(X, Y, z):
        dx, dy = X - centre[0], Y - centre[1]
        along = dx * out[0] + dy * out[1]
        inside = reach * math.sqrt(max(0.0, 1 - ((z - centre[2]) / radii[2]) ** 2)) - along     # horizontal depth below the smooth ellipsoid
        width = s['width_inside'] + s['flare'] * np.clip(s['depth'] - inside, 0, None)
        slot = np.maximum.reduce([np.abs(dx * side[0] + dy * side[1]) - width / 2, inside - s['depth'], s['floor_z'] - z
                                  + 0 * X, -along])
        rx, ry = X - k['centre_xy'][0], Y - k['centre_xy'][1]
        ang = np.arctan2(ry, rx)
        crack = np.maximum.reduce([np.abs(np.hypot(rx, ry) - k['radius']) - (k['width_at_floor'] + k['flare'] * max(z - k['floor_z'], 0.0)) / 2,
                                   k['floor_z'] - z + 0 * X, (np.abs(ang - amid) - half) * k['radius']])
        return np.minimum(slot, crack)
    return raw, carved, cuts, crater_c


def control(q):
    c = CONTROL
    (centre, radii), (seed, wavelengths, amplitudes) = c['ellipsoid'], c['noise']
    raw, carved, cuts, crater_c = control_fields()
    grip_top, pitch = 9.0, 0.3 * q
    lo, hi = (-44, -36, -3), (48, 34, 62)
    solid = pm.from_field(sampled_field(carved, lo, hi, pitch, support=True, floor=-0.6, cut=cuts), lo, hi, pitch)
    solid = max(solid.decompose(), key=lambda part: part.volume()).trim_by_plane((0, 0, 1), 0.0)
    V = pm.arrays(solid)[0]
    lo, hi = V.min(axis=0), V.max(axis=0)
    # Measured on the mesh: how far the cave and the crater lie below the convex hull (what a visual hull fills).
    cave, crater, k, s = c['cave'], c['crater'], c['crack'], c['slot']
    near_cave = np.linalg.norm((V - cave['centre']) / np.array(cave['radii']), axis=1) < 1.6
    near_crater = np.linalg.norm(V - np.array(crater_c), axis=1) < crater['radius'] + 1.0
    depth = hull_depth(V, V)
    cave_depth, crater_depth = float(depth[near_cave].max()), float(depth[near_crater].max())
    crack_pts = [(k['centre_xy'][0] + k['radius'] * math.cos(math.radians(a)), k['centre_xy'][1] + k['radius'] * math.sin(math.radians(a)))
                 for a in np.linspace(*k['angles_deg'], 7)]
    phi = math.radians(s['azimuth_deg'])
    cave_box = (np.array(cave['centre']) - np.array(cave['radii']) - 1.5, np.array(cave['centre']) + np.array(cave['radii']) + 1.5)
    return solid, {
        'aspect': 'Control: rough at every scale, with a deep crack, a slot, a cave and a crater',
        'geometry': f'Rock about {L(hi[0] - lo[0])} x {L(hi[1] - lo[1])} x {L(hi[2])} mm: a half ellipsoid displaced by six octaves of noise '
                    f'(wavelengths {L(wavelengths[0])} to {L(wavelengths[-1])} mm, amplitude {L(amplitudes[0])} to {L(amplitudes[-1])} mm). '
                    f'A curved crack splits the top down to {L(k["floor_z"])} mm ({L(k["width_at_floor"])} mm wide at its floor, widening upwards); '
                    f'a V-shaped slot {L(s["depth"])} mm deep cuts into one side; a cave {L(cave_depth)} mm deep opens in another side (its ceiling '
                    f'filled to a 51 degree slope); a crater {L(crater["depth"])} mm deep sits on the top, where no outline shows it. '
                    f'The noise fades out below {L(grip_top + 6.0)} mm: the lowest {L(grip_top)} mm are a plain band to hold.',
        'read': ['accuracy / completeness / F-score outside the grip band: the best case among the five; it calibrates the others',
                 'depth recovered in the crack and the slot (narrow, deep: a visual hull and most depth methods bridge them)',
                 'depth recovered in the cave and the crater against hull_depth_mm (a visual hull fills both)',
                 'accuracy against the local curvature of the reference: how much of the fine octaves survives',
                 'size ratio with free scale: the metric scale of the whole pipeline'],
        'datums': {'genus': 0, 'noise_wavelengths': list(wavelengths), 'noise_amplitudes': list(amplitudes), 'noise_seed': seed,
                   'ellipsoid_centre': list(centre), 'ellipsoid_radii': list(radii), 'plain_below_z': grip_top,
                   'crack': {key: (list(v) if isinstance(v, tuple) else v) for key, v in k.items()},
                   'slot': dict(s), 'cave': {'centre': list(cave['centre']), 'radii': list(cave['radii']), 'hull_depth': round(cave_depth, 2)},
                   'crater': {'centre': [round(v, 3) for v in crater_c], 'radius': crater['radius'], 'depth_below_smooth_top': crater['depth'],
                              'hull_depth': round(crater_depth, 2)},
                   'note': f'the exported mesh is the reference; it follows the formulas only to about the {pitch:g} mm grid it was meshed on'},
        'features': [pm.plane('base', (0, 0, -1), 0.0),
                     pm.region('detail', (lo[0], lo[1], grip_top), hi, note='the scored surface: everything above the grip band',
                               octaves_mm=list(wavelengths)),
                     {'type': 'crack', 'name': 'crack', 'centre_line_xy_mm': [[round(a, 3), round(b, 3)] for a, b in crack_pts],
                      'floor_z_mm': k['floor_z'], 'width_at_floor_mm': k['width_at_floor'], 'width_growth_per_mm': k['flare'],
                      'note': 'walls are vertical-ish planes about the arc, the gap widens upwards; the floor is flat at floor_z'},
                     {'type': 'slot', 'name': 'side_slot', 'azimuth_deg': s['azimuth_deg'], 'depth_mm': s['depth'], 'floor_z_mm': s['floor_z'],
                      'width_inside_mm': s['width_inside'], 'width_growth_per_mm': s['flare'],
                      'centre_mm': [round(centre[0] + math.cos(phi) * radii[0] * 0.8, 2), round(centre[1] + math.sin(phi) * radii[1] * 0.8, 2), 30.0],
                      'note': 'vertical V slot in the plane through the axis at this azimuth; depth measured horizontally from the smooth ellipsoid'},
                     {'type': 'ball_region', 'name': 'cave', 'centre_mm': list(cave['centre']), 'radius_mm': max(cave['radii']) + 1.5,
                      'hull_depth_mm': round(cave_depth, 2), 'max_overhang_deg': 45.0,
                      'note': 'ellipsoid pocket in the side; its ceiling is filled to a 51 degree slope, so it is an alcove whose roof slopes down inwards'},
                     pm.region('cave_box', *cave_box),
                     {'type': 'ball_region', 'name': 'crater', 'centre_mm': [round(crater_c[0], 2), round(crater_c[1], 2),
                                                                             round(crater_c[2] - crater['radius'] + crater['depth'] / 2, 2)],
                      'radius_mm': round(math.sqrt(crater['radius'] ** 2 - (crater['radius'] - crater['depth']) ** 2) + 1.0, 2),
                      'hull_depth_mm': round(crater_depth, 2), 'note': 'spherical bowl in the top: a concavity no outline shows'},
                     grip_region((lo[0], lo[1], 0.0), (hi[0], hi[1], grip_top), 'thumb and fingers round the plain band')],
        'print': 'Flat side down. No supports: every overhang of the noise and the cave roof is filled at 45 degrees or steeper; the crack and '
                 'the slot widen upwards and outwards. Fine layers (0.1-0.15 mm) keep the finest octave.',
        'inspect': [('crack width at the top of the rock, about', round(k['width_at_floor'] + k['flare'] * 22.0, 1))],
        'symmetry': 'None.',
        'grip': f'the plain band from the bed to {L(grip_top)} mm',
    }


# ---------------------------------------------------------------- 2 mechanical

def mechanical(q):
    top, hy, x0, x1 = 33.0, 25.0, -31.0, 17.0                                # the body: x0..x1, y -hy..hy
    chamfer, bevel_deg, bevel_drop = 7.5, 30.0, 3.0
    corner_r = {(-1, -1): 8.0, (-1, 1): 3.0}
    edge_r = 4.0                                                           # round over the top edge at x0
    tang = pm.box(16.0, 30.0, 21.0, x=x0 - 8.0)                             # x -47..-31: the grip
    body = pm.prism(rounded_rect(x0, -hy, x1, hy, corner_r, q), top)
    ribs = [(-20.0, 0.6), (-14.0, 0.9), (-8.0, 1.2)]                       # x, height: embossed on the back face
    grooves = [(-20.0, 0.6), (-14.0, 0.9), (-8.0, 1.2)]                    # x, depth: engraved in the front face
    rib_w = groove_w = 2.0
    body = pm.union([body] + [pm.box(rib_w, h + 0.01, top, x=x, y=hy + (h - 0.01) / 2) for x, h in ribs])
    chamfer_d = (hy + top - chamfer) / math.sqrt(2)
    body = pm.keep_below(body, (0, 1, 1), chamfer_d)
    bn = (0.0, -math.sin(math.radians(bevel_deg)), math.cos(math.radians(bevel_deg)))
    bevel_d = bn[1] * -hy + bn[2] * (top - bevel_drop)
    bevel_run = bevel_drop / math.tan(math.radians(bevel_deg))
    body = pm.keep_below(body, bn, bevel_d)
    body -= pm.box(edge_r + 1.0, 2 * hy + 4, edge_r + 1.0, x=x0 + (edge_r - 1.0) / 2, z=top - edge_r) \
        - pm.prism_y(circle(x0 + edge_r, top - edge_r, edge_r, q), 2 * hy + 6)
    cuts = []
    for x, d in grooves:
        cuts.append(pm.box(groove_w, d + 1.0, top + 2, x=x, y=-hy + (d - 1.0) / 2, z=-1.0))
    # Row A: four blind holes, depth over diameter 0.5 to 3.
    row_a, holes = -13.5, [(9.0, 4.5, -21.0), (7.5, 7.5, -10.5), (6.0, 12.0, -1.0), (4.5, 13.5, 7.5)]
    for d, depth, x in holes:
        cuts.append(pm.cyl(d / 2, depth + 0.01, x, row_a, top - depth))
    # Row B: counterbore (through), countersink (blind), through slot.
    row_b = -1.0
    cb = {'x': -21.0, 'bore_d': 10.0, 'bore_depth': 3.0, 'hole_d': 5.0}
    cuts += [pm.cyl(cb['bore_d'] / 2, cb['bore_depth'] + 0.01, cb['x'], row_b, top - cb['bore_depth']),
             pm.cyl(cb['hole_d'] / 2, top + 2, cb['x'], row_b, -1.0)]
    cs = {'x': -8.0, 'top_d': 11.0, 'angle_deg': 90.0, 'hole_d': 5.0, 'depth': 15.0}
    cs_depth = (cs['top_d'] - cs['hole_d']) / 2 / math.tan(math.radians(cs['angle_deg'] / 2))
    cuts += [pm.cyl(cs['hole_d'] / 2, cs_depth + 0.01, cs['x'], row_b, top - cs_depth, r_top=cs['top_d'] / 2 + 0.01),
             pm.cyl(cs['hole_d'] / 2, cs['depth'] + 0.01, cs['x'], row_b, top - cs['depth'])]
    slot = {'x': (1.0, 14.0), 'y': (row_b - 1.5, row_b + 1.5)}
    cuts.append(pm.box(slot['x'][1] - slot['x'][0], slot['y'][1] - slot['y'][0], top + 2, x=sum(slot['x']) / 2, y=sum(slot['y']) / 2, z=-1.0))
    # Row C: a pocket seen only through a narrow slit; a cross hole into a deep blind hole; engraved text.
    row_c = 10.0
    pk = {'x': (-26.0, -12.0), 'slit_w': 2.0, 'chamber_w': 10.0, 'chamber_z': (14.0, 23.0)}
    sw, cw, (cz0, cz1) = pk['slit_w'] / 2, pk['chamber_w'] / 2, pk['chamber_z']
    shoulder_top = cz1 + (cw - sw)                                         # 45 degree shoulders from the chamber to the slit
    pocket_yz = [(row_c - cw, cz0), (row_c + cw, cz0), (row_c + cw, cz1), (row_c + sw, shoulder_top), (row_c + sw, top + 1),
                 (row_c - sw, top + 1), (row_c - sw, shoulder_top), (row_c - cw, cz1)]
    cuts.append(prism_x(pocket_yz, pk['x'][1] - pk['x'][0], x=sum(pk['x']) / 2))
    xh = {'x': 7.0, 'y': row_c, 'd': 6.0, 'floor_z': 12.0, 'cross_d': 5.0, 'cross_z': 17.0}
    cuts.append(pm.cyl(xh['d'] / 2, top - xh['floor_z'] + 0.01, xh['x'], xh['y'], xh['floor_z']))
    cuts.append(pm.prism_y(teardrop(xh['x'], xh['cross_z'], xh['cross_d'] / 2, q), hy + 2 - xh['y'], y=(hy + 2 + xh['y']) / 2))
    text = {'text': 'SF', 'cap': 7.0, 'stroke': 1.4, 'depth': 0.9, 'centre': (-4.0, row_c)}
    letters = text_section(text['text'], text['cap'], text['stroke'], text['centre'])
    cuts.append(letters.extrude(text['depth'] + 1.0).translate((0, 0, top - text['depth'])))
    body -= pm.union(cuts)
    # Stair and ridge on the +x side.
    stair_x0, tread, stair_y = x1, 6.0, (-hy, 6.5)
    treads = [32.4, 31.2, 28.8, 24.0, 14.4]
    xe = stair_x0 + tread * len(treads)
    profile = [(stair_x0, 0.0), (xe, 0.0)]
    for i in range(len(treads) - 1, -1, -1):
        profile += [(stair_x0 + tread * (i + 1), treads[i]), (stair_x0 + tread * i, treads[i])]
    stair = pm.prism_y(profile, stair_y[1] - stair_y[0], y=sum(stair_y) / 2)
    stair_r = 1.5
    stair = stair ^ pm.prism(rounded_rect(stair_x0 - 1, stair_y[0], xe, stair_y[1], {(1, -1): stair_r}, q), top + 1)
    ridge_h, ridge_top, apex, end_deg = 12.0, 24.0, 60.0, 70.0
    ridge_w = 2 * (ridge_top - ridge_h) * math.tan(math.radians(apex / 2))
    ridge_y0 = hy - ridge_w
    ridge = pm.prism_y([(ridge_y0, 0), (hy, 0), (hy, ridge_h), (hy - ridge_w / 2, ridge_top), (ridge_y0, ridge_h)], xe - stair_x0 + 0.02)
    ridge = ridge.rotate((0, 0, 90)).translate((stair_x0 + (xe - stair_x0) / 2 - 0.01, 0, 0))
    en = (math.sin(math.radians(end_deg)), 0.0, math.cos(math.radians(end_deg)))
    ridge = pm.keep_below(ridge, en, en[0] * xe)
    apex_end = xe - ridge_top * en[2] / en[0]
    floor = pm.box(xe - stair_x0, ridge_y0 - stair_y[1] + 0.02, 3.0, x=(stair_x0 + xe) / 2, y=(stair_y[1] + ridge_y0) / 2)
    solid = pm.union([tang, body, stair, ridge, floor])
    risers = [round(a - b, 3) for a, b in zip([top] + treads, treads)]
    top_lo_y = -hy + bevel_run
    feats = [pm.plane('front', (0, -1, 0), hy, lo_mm=[x0 + corner_r[(-1, -1)], 0.0], hi_mm=[xe, top - bevel_drop],
                      note='one plane over body and stair: x, z extent; three engraved grooves cut it'),
             pm.plane('back', (0, 1, 0), hy, lo_mm=[x0 + corner_r[(-1, 1)], 0.0], hi_mm=[x1, top - chamfer], note='body part; x, z extent; three ribs stand on it'),
             pm.plane('top', (0, 0, 1), top, lo_mm=[x0 + edge_r, round(top_lo_y, 3)], hi_mm=[x1, hy - chamfer], note='holes, slot, slit and text cut it'),
             pm.plane('chamfer_45', (0, 1, 1), chamfer_d, leg_mm=chamfer, incline_deg=45.0),
             pm.plane('bevel_30', bn, bevel_d, drop_mm=bevel_drop, run_mm=round(bevel_run, 4), incline_deg=bevel_deg),
             pm.plane('ridge_end_70', en, en[0] * xe, incline_deg=end_deg, note='the +x end of the ridge'),
             pm.plane('end', (1, 0, 0), xe, lo_mm=[stair_y[0] + stair_r, 0.0], hi_mm=[stair_y[1], treads[-1]], note='stair end: y, z extent')]
    feats += [pm.plane(f'tread_{i}', (0, 0, 1), h, lo_mm=[stair_x0 + tread * i, stair_y[0]], hi_mm=[stair_x0 + tread * (i + 1), stair_y[1]],
                       riser_mm=r) for i, (h, r) in enumerate(zip(treads, risers))]
    feats += [{'type': 'hole', 'name': f'hole_{d:g}x{depth:g}', 'axis_mm': [x, row_a], 'top_z_mm': top, 'diameter_mm': d, 'depth_mm': depth,
               'depth_over_diameter': round(depth / d, 3)} for d, depth, x in holes]
    feats += [{'type': 'counterbore', 'name': 'counterbore', 'axis_mm': [cb['x'], row_b], 'top_z_mm': top, 'bore_diameter_mm': cb['bore_d'],
               'bore_depth_mm': cb['bore_depth'], 'hole_diameter_mm': cb['hole_d'], 'through': True},
              {'type': 'countersink', 'name': 'countersink', 'axis_mm': [cs['x'], row_b], 'top_z_mm': top, 'top_diameter_mm': cs['top_d'],
               'included_angle_deg': cs['angle_deg'], 'cone_depth_mm': round(cs_depth, 4), 'hole_diameter_mm': cs['hole_d'], 'depth_mm': cs['depth']},
              pm.region('through_slot', (slot['x'][0], slot['y'][0], 0.0), (slot['x'][1], slot['y'][1], top), width_mm=slot['y'][1] - slot['y'][0],
                        length_mm=slot['x'][1] - slot['x'][0], note='open at the top and on the bed'),
              {'type': 'hole', 'name': f'hole_{xh["d"]:g}x{top - xh["floor_z"]:g}_cross', 'axis_mm': [xh['x'], xh['y']], 'top_z_mm': top,
               'diameter_mm': xh['d'], 'depth_mm': top - xh['floor_z'], 'depth_over_diameter': round((top - xh['floor_z']) / xh['d'], 3),
               'note': 'the cross hole opens into it'},
              {'type': 'teardrop_hole', 'name': 'cross_hole', 'axis': 'y', 'centre_xz_mm': [xh['x'], xh['cross_z']], 'radius_mm': xh['cross_d'] / 2,
               'apex_z_mm': round(xh['cross_z'] + xh['cross_d'] / 2 * math.sqrt(2), 4), 'y_mm': [xh['y'], hy],
               'note': 'from the back face to the axis of the deep blind hole'},
              pm.region('pocket', (pk['x'][0], row_c - cw, cz0), (pk['x'][1], row_c + cw, top), slit_width_mm=pk['slit_w'],
                        chamber_width_mm=pk['chamber_w'], chamber_z_mm=list(pk['chamber_z']), shoulder_top_z_mm=shoulder_top,
                        note='a chamber seen only through the slit in the top; its roof is two 45 degree shoulders'),
              pm.region('text', (*(np.asarray(letters.bounds()[:2])), top - text['depth']), (*(np.asarray(letters.bounds()[2:])), top),
                        text=text['text'], depth_mm=text['depth'], cap_height_mm=text['cap'], stroke_mm=text['stroke'], engraved=True)]
    feats += [pm.region(f'groove_{d:g}', (x - groove_w / 2, -hy, 0.0), (x + groove_w / 2, -hy + d, top - bevel_drop), depth_mm=d,
                        width_mm=groove_w, engraved=True) for x, d in grooves]
    feats += [pm.region(f'rib_{h:g}', (x - rib_w / 2, hy, 0.0), (x + rib_w / 2, hy + h, top - chamfer), height_mm=h, width_mm=rib_w,
                        embossed=True, note='its top follows the 45 degree chamfer') for x, h in ribs]
    feats += [{'type': 'fillet', 'name': 'fillet_r8', 'radius_mm': 8.0, 'axis': 'z', 'centre_xy_mm': [x0 + 8.0, -hy + 8.0], 'z_mm': [0.0, top - bevel_drop]},
              {'type': 'fillet', 'name': 'fillet_r3', 'radius_mm': 3.0, 'axis': 'z', 'centre_xy_mm': [x0 + 3.0, hy - 3.0], 'z_mm': [0.0, top - chamfer]},
              {'type': 'fillet', 'name': 'fillet_r1.5', 'radius_mm': stair_r, 'axis': 'z', 'centre_xy_mm': [xe - stair_r, -hy + stair_r], 'z_mm': [0.0, treads[-1]]},
              {'type': 'fillet', 'name': 'fillet_r4', 'radius_mm': edge_r, 'axis': 'y', 'centre_xz_mm': [x0 + edge_r, top - edge_r],
               'note': 'the top edge above the tang, rounded; the other top edges are sharp'}]
    feats += [{'type': 'edge', 'name': 'ridge_apex', 'apex_angle_deg': apex, 'convex': True,
               'from_mm': [stair_x0, hy - ridge_w / 2, ridge_top], 'to_mm': [round(apex_end, 4), hy - ridge_w / 2, ridge_top]},
              {'type': 'edge', 'name': 'bevel_edge', 'apex_angle_deg': 180.0 - bevel_deg, 'convex': True,
               'from_mm': [x0 + corner_r[(-1, -1)], round(top_lo_y, 4), top], 'to_mm': [x1, round(top_lo_y, 4), top]}]
    feats += [{'type': 'edge', 'name': f'nosing_{i}', 'apex_angle_deg': 90.0, 'convex': True, 'from_mm': [stair_x0 + tread * (i + 1), stair_y[0] + (stair_r if i == 4 else 0), h],
               'to_mm': [stair_x0 + tread * (i + 1), stair_y[1], h]} for i, h in enumerate(treads)]
    feats += [pm.region('ridge_slot', (stair_x0, stair_y[1], 3.0), (xe, ridge_y0, treads[0]), width_mm=round(ridge_y0 - stair_y[1], 4),
                        note='narrow gap between the stair and the ridge block, floor at 3 mm'),
              grip_region((x0 - 16.0, -15.0, 0.0), (x0, 15.0, 21.0), 'the plain tang at the -x end')]
    return solid, {
        'aspect': 'Mechanical: flat faces, sharp edges, fillets, many kinds of hole, a hidden pocket, fine text',
        'geometry': f'Machined-looking part {L(xe - x0 + 16)} x {L(2 * hy)} x {L(top)} mm. A {L(top)} mm block with a 45 degree chamfer ({L(chamfer)} mm) '
                    f'on the back top edge, a 30 degree bevel on the front top edge and a rounded (r {L(edge_r)}) top edge over the tang; vertical fillets '
                    f'of r 8, 3 and 1.5 mm beside sharp corners. In the top: four blind holes (diameter / depth 9/4.5, 7.5/7.5, 6/12, 4.5/13.5 mm), '
                    f'a counterbore (10 x 3 mm, then 5 mm through), a 90 degree countersink (11 to 5 mm, 15 mm deep), a 3 x 13 mm through slot, a deep '
                    f'6 mm blind hole met by a 5 mm cross hole from the back face, a 2 mm slit over a hidden 10 mm chamber, and the letters "SF" '
                    f'engraved {L(text["depth"])} mm deep. Engraved grooves (0.6, 0.9, 1.2 mm deep) in the front face, embossed ribs (0.6, 0.9, 1.2 mm '
                    f'high) on the back. A five-tread stair with risers {", ".join(f"{r:g}" for r in risers)} mm, a 60 degree ridge with a 70 degree end '
                    f'beside a {L(ridge_y0 - stair_y[1])} mm slot, and a plain tang to hold.',
        'read': ['length, width, height: scale error per axis', 'RMS about each fitted plane: noise on faces with nothing to match',
                 'angle of the 30, 45, 60 and 70 degree faces', 'radius recovered per fillet next to the sharp edges (does a sharp edge come back rounded?)',
                 'tread heights plane to plane: the smallest riser seen', 'floor depth per blind hole: the largest depth / diameter ratio still measured',
                 'counterbore step and countersink cone recovered; through slot and through hole open (genus)',
                 'the hidden chamber: surface there is not reachable; does the method invent one or leave it open',
                 'cross hole open into the deep hole (genus)', 'smallest engraved / embossed depth seen (0.6 to 1.2 mm), text legible'],
        'datums': {'genus': 3, 'length': xe - x0 + 16.0, 'width': 2 * hy, 'height': top, 'chamfer_leg': chamfer, 'bevel_deg': bevel_deg,
                   'bevel_drop': bevel_drop, 'edge_fillet_r': edge_r, 'corner_fillet_r': [8.0, 3.0, stair_r], 'tread_depth': tread,
                   'tread_heights': treads, 'riser_heights': risers, 'holes': [{'diameter': d, 'depth': depth, 'x': x, 'y': row_a} for d, depth, x in holes],
                   'counterbore': {**cb, 'y': row_b}, 'countersink': {**cs, 'y': row_b, 'cone_depth': round(cs_depth, 4)},
                   'through_slot': {'x': list(slot['x']), 'y': list(slot['y'])}, 'cross': {**xh}, 'pocket': {**{k: (list(v) if isinstance(v, tuple) else v)
                                                                                                                   for k, v in pk.items()}, 'y': row_c},
                   'text': {k: (list(v) if isinstance(v, tuple) else v) for k, v in text.items()},
                   'grooves': [{'x': x, 'depth': d, 'width': groove_w} for x, d in grooves], 'ribs': [{'x': x, 'height': h, 'width': rib_w} for x, h in ribs],
                   'ridge': {'apex_angle_deg': apex, 'height': ridge_top, 'width': round(ridge_w, 4), 'shoulder_z': ridge_h, 'end_incline_deg': end_deg},
                   'slot_width': round(ridge_y0 - stair_y[1], 4), 'slot_floor_z': 3.0, 'tang': [16.0, 30.0, 21.0]},
        'features': feats,
        'print': f'Flat on the bed as modelled. No supports: the chamfer, bevel and fillets face up, every vertical hole opens upwards, the cross '
                 f'hole is a teardrop, the hidden chamber has 45 degree shoulders. {pm.layer_note()}',
        'inspect': [(f'riser {i + 1} height', r) for i, r in enumerate(risers)] + [(f'hole diameter {d:g}', d) for d, _, _ in holes]
                   + [('counterbore diameter', cb['bore_d']), ('countersink top diameter', cs['top_d']), ('through slot width', slot['y'][1] - slot['y'][0]),
                      ('chamfer face width', round(chamfer * math.sqrt(2), 3)), ('ridge slot width', round(ridge_y0 - stair_y[1], 3)),
                      ('ridge top above bed', ridge_top), ('slit width', pk['slit_w'])],
        'symmetry': 'None.',
        'grip': 'the tang at the -x end, 16 x 30 x 21 mm',
    }


# ---------------------------------------------------------------- 3 benchy

BENCHY_PUBLISHED = {            # https://www.3dbenchy.com/dimensions/ and /features/ (millimetres, degrees)
    'overall_length': 60.0, 'overall_width': 31.0, 'overall_height': 48.0, 'volume_cm3': 15.55,
    'box_top_height': 15.5, 'cargo_box_outside': [12.0, 10.81], 'cargo_box_inside': [8.0, 7.0], 'cargo_box_depth': 9.0,
    'chimney_hole_diameter': 3.0, 'chimney_outer_top_diameter': 7.0, 'chimney_blind_hole_depth': 11.0,
    'hawsepipe_inner_diameter': 4.0, 'hawsepipe_flange_depth': 0.3,
    'bridge_front_window': [10.5, 9.5], 'bridge_rear_window_inner_diameter': 9.0, 'bridge_rear_window_outer_diameter': 12.0,
    'bridge_rear_window_flange_depth': 0.3, 'bridge_roof_length': 23.0, 'bridge_roof_incline_deg': 5.5,
    'bow_overhang_deg_from_horizontal': 40.0, 'nameplate_extrusion': 0.1, 'stern_lettering_height_below': 2.0,
    'stl_max_deviation_from_cad': 0.001,
}

# Boxes of the fine features in the frame of the official STL (bow towards +x, port side +y), from the
# official multi-part files of the same repository and from ray casts on the single-part mesh.
BENCHY_BOXES = {
    'chimney': ((-7.6, -3.6, 36.9), (-0.4, 3.6, 48.0)),
    'cargo_box': ((-18.0, -6.0, 6.5), (-7.0, 6.0, 15.5)),
    'front_window': ((6.0, -6.752, 23.114), (13.432, 6.752, 35.626)),
    'rear_window': ((-7.948, -6.0, 21.232), (-2.0, 6.0, 33.236)),
    'hawsepipe_port': ((22.878, 3.154, 17.842), (27.77, 8.226, 23.37)),
    'hawsepipe_starboard': ((22.878, -8.23, 17.842), (27.77, -3.16, 23.37)),
    'door_port': ((-3.948, 5.28, 8.5), (8.05, 8.666, 33.438)),
    'door_starboard': ((-3.948, -8.666, 8.5), (8.05, -5.28, 33.438)),
    'rod_holder': ((-28.792, -1.954, 3.164), (-22.86, 1.944, 12.932)),
    'name_plate': ((-28.516, -7.002, 5.15), (-27.364, 6.994, 7.998)),
    'bridge_roof': ((-8.946, -9.858, 34.486), (14.158, 9.852, 40.276)),
    'deck': ((-25.86, -11.412, 7.998), (26.994, 11.406, 19.474)),
}
BENCHY_GRIP = ((-22.0, -16.0, 0.0), (12.0, 16.0, 6.0))


def read_benchy(path=None):
    """The official 3DBenchy STL as (raw bytes, solid, repair record).

    The file is untrusted data: it is read as bytes, checked against BENCHY_SOURCE['sha256'], and parsed as a
    binary STL with numpy only. Its one defect: 552 of its 225706 triangles have two bit-identical corners
    (zero area, an edge counted twice); with them in, 493 edges belong to four to eight triangles. Merging
    bit-identical vertices and dropping those triangles leaves a closed 2-manifold in which every edge has
    two triangles of opposite direction. Nothing else is changed: no vertex moves.
    """
    import struct

    import manifold3d as m3

    path = Path(path or benchy_path)
    if not path.is_file():
        raise FileNotFoundError(f'3DBenchy STL not found at {path}: download {BENCHY_SOURCE["url"]} there, or pass --benchy')
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != BENCHY_SOURCE['sha256']:
        raise ValueError(f'{path} is not the official 3DBenchy STL (sha256 {sha}, expected {BENCHY_SOURCE["sha256"]})')
    n = struct.unpack('<I', raw[80:84])[0]
    if len(raw) != 84 + 50 * n:
        raise ValueError('not a binary STL')
    rec = np.frombuffer(raw, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=n, offset=84)
    V, index = np.unique(rec['v'].reshape(-1, 3), axis=0, return_inverse=True)
    F = index.reshape(-1, 3)
    degenerate = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0])
    F = F[~degenerate]
    edges = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
    uses = np.unique(np.unique(edges, axis=0, return_counts=True)[1])
    solid = m3.Manifold(m3.Mesh(vert_properties=V.astype(np.float32), tri_verts=F.astype(np.uint32)))
    if solid.status() != m3.Error.NoError or list(uses) != [2] or len(solid.decompose()) != 1:
        raise ValueError('the 3DBenchy mesh is not one closed solid after dropping its zero-area triangles')
    tri = V[F].astype(np.float64)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    record = {'triangles_in_file': int(n), 'vertices_after_merging_identical': int(len(V)),
              'dropped_triangles_with_two_identical_corners': int(degenerate.sum()), 'triangles_kept': int(len(F)),
              'kept_slivers_of_zero_area': int((area < 1e-9).sum()),
              'moved_vertices': 0, 'edge_uses_after': [int(u) for u in uses], 'genus': int(solid.genus()),
              'note': 'only bit-identical vertices merged (no tolerance) and zero-area triangles with a repeated corner dropped; '
                      'the remaining zero-area slivers have three distinct corners on a line and keep the surface closed'}
    return raw, solid, record


def _box_of(tri, mask, pad=0.5):
    p = tri[mask].reshape(-1, 3)
    return (np.floor((p.min(axis=0) - pad) * 2) / 2).tolist(), (np.ceil((p.max(axis=0) + pad) * 2) / 2).tolist()


def benchy(q):
    raw, solid, record = read_benchy()
    V, F = pm.arrays(solid)
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    ctr = tri.mean(axis=1)
    down = (nrm[:, 2] < -0.5) & (ctr[:, 2] > 0.05)
    bow_box = _box_of(tri, down & (ctr[:, 0] > 13.0) & (ctr[:, 2] < 26.0))
    ceiling_box = _box_of(tri, down & (ctr[:, 2] > 30.0) & (ctr[:, 2] < 37.0) & (np.abs(ctr[:, 1]) < 9.5))
    bow_box[0][0] = max(bow_box[0][0], BENCHY_GRIP[1][0] + 1.0)        # the hull near the grip is held, not scored
    P = BENCHY_PUBLISHED
    b = {k: (list(lo), list(hi)) for k, (lo, hi) in BENCHY_BOXES.items()}
    feats = [pm.plane('bottom', (0, 0, -1), 0.0, note='on the bed'),
             pm.plane('box_top', (0, 0, 1), 15.5, lo_mm=[-18.0, -6.0], hi_mm=[-7.0, 6.0], published_mm=P['box_top_height']),
             {'type': 'pocket', 'name': 'cargo_box', 'opening_x_mm': [-16.0, -9.0], 'opening_y_mm': [-4.0, 4.0], 'top_z_mm': 15.5,
              'depth_mm': 9.0, 'published_inside_mm': P['cargo_box_inside'], 'published_depth_mm': P['cargo_box_depth'],
              'published_outside_mm': P['cargo_box_outside'], 'centre_mm': [-12.5, 0.0, 11.0]},
             {'type': 'hole', 'name': 'chimney_hole', 'axis_mm': [-4.0, 0.0], 'top_z_mm': 48.0, 'diameter_mm': P['chimney_hole_diameter'],
              'depth_mm': P['chimney_blind_hole_depth'], 'depth_over_diameter': round(11.0 / 3.0, 3)},
             pm.plane('chimney_top', (0, 0, 1), 48.0, outer_diameter_mm=P['chimney_outer_top_diameter'], centre_xy_mm=[-4.0, 0.0]),
             pm.region('chimney', *b['chimney'], note='the chimney above the roof'),
             pm.region('front_window', *b['front_window'], opening_y_mm=[-5.25, 5.25], opening_z_mm=[24.75, 34.25],
                       published_mm=P['bridge_front_window'], note='rectangular window in the inclined front wall of the bridge'),
             {'type': 'round_window', 'name': 'rear_window', 'axis': 'x', 'centre_mm': [-5.0, 0.0, 27.234], 'inner_diameter_mm': 9.0,
              'outer_diameter_mm': 12.0, 'flange_depth_mm': 0.3, 'box_lo_mm': b['rear_window'][0], 'box_hi_mm': b['rear_window'][1]},
             pm.region('hawsepipe_port', *b['hawsepipe_port'], inner_diameter_mm=P['hawsepipe_inner_diameter'], flange_depth_mm=0.3),
             pm.region('hawsepipe_starboard', *b['hawsepipe_starboard'], inner_diameter_mm=P['hawsepipe_inner_diameter'], flange_depth_mm=0.3),
             pm.region('door_port', *b['door_port'], opening_x_mm=[-2.25, 6.5], arch_apex_z_mm=31.75, note='door opening with an arched top'),
             pm.region('door_starboard', *b['door_starboard'], opening_x_mm=[-2.25, 6.5], arch_apex_z_mm=31.75),
             pm.region('bridge_roof', *b['bridge_roof'], published_length_mm=P['bridge_roof_length'], incline_deg=P['bridge_roof_incline_deg'],
                       note='front and rear roof faces are parallel, 23 mm apart'),
             pm.region('roof_ceiling', *ceiling_box, max_overhang_deg=90.0, note='downward-facing surface under the bridge roof (a bridge)'),
             pm.region('bow_overhang', *bow_box, incline_deg_from_horizontal=P['bow_overhang_deg_from_horizontal'],
                       note='downward-facing surface of the bow: 40 degrees to the bed, past the 45 degree rule by design'),
             pm.region('rod_holder', *b['rod_holder'], note='very small, slightly slanted blind hole at the stern'),
             pm.region('name_plate', *b['name_plate'], extrusion_mm=P['nameplate_extrusion'], note='stern sign and letters under 2 mm, 0.1 mm proud'),
             pm.region('deck', *b['deck']),
             grip_region(*BENCHY_GRIP, 'pinch the hull sides below the deck')]
    keep_out = [b[k] for k in ('chimney', 'cargo_box', 'front_window', 'rear_window', 'hawsepipe_port', 'hawsepipe_starboard', 'door_port',
                               'door_starboard', 'rod_holder', 'name_plate')] + [((-40.0, -20.0, -1.0), (40.0, 20.0, 0.6))]
    lo, hi = V.min(axis=0), V.max(axis=0)
    return solid, {
        'aspect': '3DBenchy: the official printer torture test as a scan target (overhangs, bridges, holes, small text)',
        'geometry': f'The official 3DBenchy, unmodified, at its native scale: {L(hi[0] - lo[0])} x {L(hi[1] - lo[1])} x {L(hi[2])} mm. Hull with a '
                    f'40 degree bow overhang, deck, cargo box (inside 8 x 7 x 9 mm), bridge with a rectangular front window (10.5 x 9.5 mm), '
                    f'a round rear window (9 mm, 12 mm flange), two arched doors and a roof 23 mm long tilted 5.5 degrees, a chimney with a 3 mm '
                    f'blind hole 11 mm deep, two 4 mm hawsepipes, a slanted fishing-rod holder and a 0.1 mm name plate on the stern.',
        'read': ['whole-object accuracy outside the grip zone against a model everyone knows: compare with other scanners and printers',
                 'the published dimensions (inspect list) measured on the scan: overall size, box top, chimney, windows, roof length',
                 'completeness under the roof and the bow (downward-facing), inside the cargo box and the chimney hole',
                 'genus: are the doors, windows and hawsepipes open (5 through openings)',
                 'smallest detail seen: the 0.3 mm flanges and the 0.1 mm name plate are below what a phone resolves; record whether they show'],
        'datums': {'genus': 5, 'published': P, 'measured': {'box_mm': [round(float(v), 3) for v in hi - lo], 'min_mm': [round(float(v), 3) for v in lo],
                                                             'volume_cm3': round(solid.volume() / 1000, 3)},
                   'source': BENCHY_SOURCE, 'repair': record,
                   'frame': 'the frame of the official STL: bow towards +x, port side +y, keel on z = 0; not moved',
                   'note': 'the mesh is the reference (published to 0.001 mm of the CAD); the plain STL written is the official file, byte for byte'},
        'features': feats,
        'print': 'Keel down, as published: 3DBenchy is designed to print without supports at 1:1 (the bow overhang, the roof and window bridges and '
                 'the door arches are its tests). Print the plain STL; it is the official file.',
        'inspect': [('overall length (published)', P['overall_length']), ('overall width (published)', P['overall_width']),
                    ('overall height (published)', P['overall_height']), ('box top above the bottom', P['box_top_height']),
                    ('cargo box inside length', P['cargo_box_inside'][0]), ('cargo box inside width', P['cargo_box_inside'][1]),
                    ('chimney hole diameter', P['chimney_hole_diameter']), ('chimney outer top diameter', P['chimney_outer_top_diameter']),
                    ('chimney hole depth', P['chimney_blind_hole_depth']), ('hawsepipe inner diameter', P['hawsepipe_inner_diameter']),
                    ('front window width', P['bridge_front_window'][0]), ('front window height', P['bridge_front_window'][1]),
                    ('rear window inner diameter', P['bridge_rear_window_inner_diameter']),
                    ('rear window outer diameter', P['bridge_rear_window_outer_diameter']), ('bridge roof length', P['bridge_roof_length'])],
        'symmetry': 'Mirror symmetric port to starboard (a mirror, not a turn): no rotation maps it onto itself.',
        'grip': 'the lower hull sides between the cargo box and the bow, below 6 mm',
        'rule_exceptions': [
            'overhangs past 45 degrees: the bow (40 degrees to the bed), the roof underside and the window and door tops are bridges; '
            '3DBenchy prints without supports by design, and these are its tests',
            'thin features under the 1.2 mm rule: 0.3 mm flanges on the hawsepipes and the rear window, a 0.1 mm name plate',
            'heights are not on the 0.3 mm grid (box top 15.5 mm, chimney 48 mm): print with any layer height; the published values are the datums',
            'three small islands start up to 0.13 mm from material at z 5.2 and 6.1 mm (the stern sign); they print on the perimeter below',
            'edges down to 0.999 um: the published STL is tessellated to 0.001 mm; no reader merges them in the metre reference (closest '
            'distinct vertices are more than 0.1 um apart), so they are kept',
        ],
        '_waive': ('an edge of', 'start in mid-air', 'overhang beyond 45'),
        '_exact': True,
        '_stl_bytes': raw,
        '_keep_out': keep_out,
    }


# ---------------------------------------------------------------- 4 thin parts

def helix_rib(profile_rw, pitch, turns, z0, q=1.0):
    """A left-handed rib swept along a helix about z: ``profile_rw`` is its outline in (radius, height) at azimuth 0;
    at azimuth -t (radians) it sits pitch * t / 2 pi higher."""
    length = 2 * math.pi * turns
    straight = CrossSection([pm._ccw(profile_rw)]).extrude(length, n_divisions=max(8, int(turns * 360 / (2.0 * q))))

    def wind(P):
        r, w, t = P[:, 0], P[:, 1], P[:, 2]
        return np.c_[r * np.cos(t), -r * np.sin(t), z0 + w + pitch * t / (2 * math.pi)]      # left-handed: this keeps the solid outward
    rib = straight.warp_batch(wind)
    if rib.volume() < 0 or rib.status() != pm.m3.Error.NoError:
        raise ValueError('helix rib is not a solid')
    return rib


def thin_parts(q):
    plate_t, x_lo, x_hi, hy = 3.0, -24.0, 51.0, 22.0
    tab = pm.box(18.0, 28.0, 7.5, x=x_lo - 9.0)                               # x -42..-24: the grip
    plate = pm.box(x_hi - x_lo, 2 * hy, plate_t, x=(x_lo + x_hi) / 2)
    parts, feats, holes = [tab, plate], [], []
    # Fins along x, thinnest first.
    fins, fin_gap, fin_y, fin_h = [1.2, 1.5, 1.8, 2.4, 3.0], 4.5, (9.0, 21.0), 21.0
    x = -22.0
    for t in fins:
        parts.append(pm.box(t, fin_y[1] - fin_y[0], fin_h + 0.01, x=x + t / 2, y=sum(fin_y) / 2, z=plate_t - 0.01))
        feats.append(pm.region(f'fin_{t:g}', (x, fin_y[0], plate_t), (x + t, fin_y[1], plate_t + fin_h), thickness_mm=t))
        x += t + fin_gap
    # Pins and cones in a row.
    row, pin_h, cone_h, tip = 0.0, 18.0, 21.0, 1.5
    pins = [(3.0, -20.0), (4.0, -14.0), (5.0, -7.0)]
    cones = [(6.0, 0.0), (7.5, 8.5)]
    for d, x in pins:
        parts.append(pm.cyl(d / 2, pin_h + 0.01, x, row, plate_t - 0.01))
        feats.append({'type': 'cylinder', 'name': f'pin_{d:g}', 'axis_mm': [x, row], 'diameter_mm': d, 'z_mm': [plate_t, plate_t + pin_h]})
    for d, x in cones:
        parts.append(pm.cyl(d / 2, cone_h + 0.01, x, row, plate_t - 0.01, r_top=tip / 2))
        feats.append({'type': 'cone', 'name': f'cone_{d:g}', 'axis_mm': [x, row], 'base_diameter_mm': d, 'tip_diameter_mm': tip,
                      'z_mm': [plate_t, plate_t + cone_h]})
    # Thin curved wall: a C open towards +x.
    wc, wr, wt, wh, wa = (22.0, 0.0), 7.0, 1.8, 24.0, (60.0, 300.0)
    a = np.radians(np.linspace(wa[0], wa[1], 121))
    outer = np.c_[wc[0] + (wr + wt / 2) * np.cos(a), wc[1] + (wr + wt / 2) * np.sin(a)]
    inner = np.c_[wc[0] + (wr - wt / 2) * np.cos(a), wc[1] + (wr - wt / 2) * np.sin(a)][::-1]
    parts.append(pm.prism(np.r_[outer, inner], wh + 0.01, z=plate_t - 0.01))
    feats.append({'type': 'sheet', 'name': 'c_wall', 'thickness_mm': wt, 'centre_xy_mm': list(wc), 'mid_radius_mm': wr,
                  'angles_deg': list(wa), 'z_mm': [plate_t, plate_t + wh]})
    # Post with a helical rib whose underside slopes at 45 degrees.
    hc, post_r, post_h, pitch, turns = (39.0, 0.0), 4.0, 22.5, 8.0, 2.0
    rib_out, rib_tip = 6.2, 1.4
    rib_profile = [(post_r - 0.4, -0.4), (rib_out, rib_out - post_r), (rib_out, rib_out - post_r + rib_tip), (post_r - 0.4, rib_out - post_r + rib_tip + 1.2)]
    rib_z0 = plate_t - (rib_out - post_r) - 0.2                             # the rib starts inside the plate
    rib = helix_rib(rib_profile, pitch, turns, rib_z0, q).translate((hc[0], hc[1], 0)).trim_by_plane((0, 0, 1), 0.0)
    parts += [pm.cyl(post_r, post_h + 0.01, hc[0], hc[1], plate_t - 0.01), rib]
    feats.append({'type': 'helix', 'name': 'helix_rib', 'axis_mm': list(hc), 'post_diameter_mm': 2 * post_r, 'post_z_mm': [plate_t, plate_t + post_h],
                  'rib_outer_diameter_mm': 2 * rib_out, 'rib_tip_height_mm': rib_tip, 'pitch_mm': pitch, 'turns': turns, 'handed': 'left',
                  'start_angle_deg': 0.0, 'underside_deg_from_horizontal': 45.0, 'profile_rz_mm': [list(map(float, p)) for p in rib_profile],
                  'profile_z0_mm': rib_z0, 'note': 'the profile at azimuth -t degrees sits at height profile_z0 + z + pitch * t / 360'})
    # Lattice: a 2 mm wall with diamond (45 degree) through holes along y.
    lat = {'x': (9.0, 32.0), 'y': 16.0, 't': 2.0, 'top': plate_t + 19.5, 'spacing': 7.0, 'half_diagonal': 2.4}
    lat_wall = pm.box(lat['x'][1] - lat['x'][0], lat['t'], lat['top'] - plate_t + 0.01, x=sum(lat['x']) / 2, y=lat['y'], z=plate_t - 0.01)
    centres = []
    for j, z in enumerate((7.5, 11.0, 14.5, 18.0)):
        xs = (13.5, 20.5, 27.5) if j % 2 == 0 else (17.0, 24.0)
        centres += [(x, z) for x in xs]
    hd = lat['half_diagonal']
    diamonds = [pm.prism_y([(x + hd, z), (x, z + hd), (x - hd, z), (x, z - hd)], lat['t'] + 2.0, y=lat['y']) for x, z in centres]
    parts.append(lat_wall - pm.union(diamonds))
    bar = lat['spacing'] / math.sqrt(2) - hd * math.sqrt(2)
    feats.append({'type': 'lattice', 'name': 'lattice', 'axis': 'y', 'wall_x_mm': list(lat['x']), 'wall_y_mm': [lat['y'] - lat['t'] / 2, lat['y'] + lat['t'] / 2],
                  'z_mm': [plate_t, lat['top']], 'hole_centres_xz_mm': [list(c) for c in centres], 'hole_half_diagonal_mm': hd,
                  'hole_side_mm': round(hd * math.sqrt(2), 4), 'bar_width_mm': round(bar, 4), 'holes': len(centres)})
    # Handle loop with a teardrop through hole along y.
    lx, lw, lz, lr, ly, lyc = 42.5, 17.0, 14.0, 8.5, 6.0, 14.0
    hz, hr = 12.5, 4.5
    t = np.radians(np.linspace(0, 180, 73))
    loop = [(lx - lw / 2, plate_t - 0.01), (lx + lw / 2, plate_t - 0.01)] + [(lx + lr * math.cos(v), lz + lr * math.sin(v)) for v in t]
    parts.append(pm.prism_y(loop, ly, y=lyc))
    holes.append(pm.prism_y(teardrop(lx, hz, hr, q), ly + 2.0, y=lyc))
    feats.append({'type': 'teardrop_hole', 'name': 'loop_hole', 'axis': 'y', 'centre_xz_mm': [lx, hz], 'radius_mm': hr,
                  'apex_z_mm': round(hz + hr * math.sqrt(2), 4), 'through_length_mm': ly, 'y_mm': [lyc - ly / 2, lyc + ly / 2]})
    feats.append({'type': 'sheet', 'name': 'loop_ring', 'note': 'the ring round the hole', 'top_thickness_mm': round(lz + lr - hz - hr * math.sqrt(2), 3),
                  'leg_thickness_mm': round(lw / 2 - hr, 3)})
    # Pointed arch: a thin band over a 45 degree pointed opening.
    ar = {'x': -13.0, 'y': -15.0, 'opening_w': 8.0, 'leg_w': 2.0, 'spring_z': 10.0, 'band': 2.0, 'top_z': 16.2, 'thickness': 2.4}
    half_o = ar['opening_w'] / 2
    apex_in = ar['spring_z'] + half_o
    apex_out = apex_in + ar['band'] * math.sqrt(2)
    half_out = half_o + ar['leg_w']
    spring_out = apex_out - half_out
    cut_half = apex_out - ar['top_z']
    arch_outer = [(ar['x'] - half_out, plate_t - 0.01), (ar['x'] + half_out, plate_t - 0.01), (ar['x'] + half_out, spring_out),
                  (ar['x'] + cut_half, ar['top_z']), (ar['x'] - cut_half, ar['top_z']), (ar['x'] - half_out, spring_out)]
    arch_open = [(ar['x'] - half_o, plate_t - 1.0), (ar['x'] + half_o, plate_t - 1.0), (ar['x'] + half_o, ar['spring_z']), (ar['x'], apex_in),
                 (ar['x'] - half_o, ar['spring_z'])]
    parts.append(pm.prism_y(arch_outer, ar['thickness'], y=ar['y']))
    holes.append(pm.prism_y(arch_open, ar['thickness'] + 2.0, y=ar['y']))
    feats.append({'type': 'arch', 'name': 'pointed_arch', 'axis': 'y', 'centre_x_mm': ar['x'], 'y_mm': [ar['y'] - ar['thickness'] / 2, ar['y'] + ar['thickness'] / 2],
                  'opening_width_mm': ar['opening_w'], 'spring_z_mm': ar['spring_z'], 'opening_apex_z_mm': apex_in, 'leg_width_mm': ar['leg_w'],
                  'band_thickness_mm': ar['band'], 'top_z_mm': ar['top_z'], 'top_width_mm': round(2 * cut_half, 4),
                  'note': 'opening sides rise at 45 degrees to a point: no bridge'})
    # Tapering wall: 3 mm at the plate to 1.2 mm at the top.
    tw = {'x': (-1.0, 13.0), 'y': -15.0, 'base': 3.0, 'top': MIN_WALL_MM, 'height': 21.0}
    parts.append(prism_x([(tw['y'] - tw['base'] / 2, plate_t - 0.01), (tw['y'] + tw['base'] / 2, plate_t - 0.01),
                          (tw['y'] + tw['top'] / 2, plate_t + tw['height']), (tw['y'] - tw['top'] / 2, plate_t + tw['height'])],
                         tw['x'][1] - tw['x'][0], x=sum(tw['x']) / 2))
    feats.append({'type': 'sheet', 'name': 'tapering_wall', 'x_mm': list(tw['x']), 'mid_y_mm': tw['y'], 'z_mm': [plate_t, plate_t + tw['height']],
                  'thickness_at_base_mm': tw['base'], 'thickness_at_top_mm': tw['top'], 'note': 'thickness falls linearly with height'})
    # Thin shelf leaning at 45 degrees.
    sh = {'x0': 17.0, 'y': (-20.0, -10.0), 't': 1.6, 'top_z': 17.4}
    run = sh['top_z'] - plate_t
    dx = sh['t'] * math.sqrt(2)
    shelf_xz = [(sh['x0'], plate_t - 0.01), (sh['x0'] + dx, plate_t - 0.01), (sh['x0'] + dx + run, sh['top_z']), (sh['x0'] + run, sh['top_z'])]
    parts.append(pm.prism_y(shelf_xz, sh['y'][1] - sh['y'][0], y=sum(sh['y']) / 2))
    feats.append({'type': 'sheet', 'name': 'shelf_45', 'thickness_mm': sh['t'], 'incline_deg': 45.0, 'y_mm': list(sh['y']),
                  'z_mm': [plate_t, sh['top_z']], 'lower_face': 'x - z = ' + f'{sh["x0"] + dx - plate_t:g}', 'upper_face': 'x - z = ' + f'{sh["x0"] - plate_t:g}',
                  'note': 'a 1.6 mm plate leaning at 45 degrees: its underside is the overhang limit'})
    solid = pm.union(parts) - pm.union(holes)
    feats += [pm.plane('plate_top', (0, 0, 1), plate_t, lo_mm=[36.0, -21.0], hi_mm=[50.0, -6.0], note='the free corner of the plate'),
              grip_region((-42.0, -14.0, 0.0), (x_lo, 14.0, 7.5), 'the plain tab at the -x end')]
    genus = 2 + len(centres)
    return solid, {
        'aspect': 'Thin parts: fins, pins, cones, walls, a lattice, an arch, a 45 degree shelf, a helix, a loop',
        'geometry': f'Plate {L(x_hi - x_lo)} x {L(2 * hy)} x {L(plate_t)} mm with a 7.5 mm tab to hold. On it: five fins {", ".join(f"{v:g}" for v in fins)} mm '
                    f'thick, {L(fin_h)} mm high; pins of {", ".join(f"{d:g}" for d, _ in pins)} mm; cones from 6 and 7.5 mm to a {L(tip)} mm tip; a C wall '
                    f'{L(wt)} mm thick; a 2 mm lattice wall with {len(centres)} diamond through holes ({L(hd * math.sqrt(2))} mm sides, '
                    f'{L(bar)} mm bars); a post with a two-turn helical rib (pitch {L(pitch)} mm); a pointed arch (8 mm opening, 2 mm band); a wall '
                    f'tapering from {L(tw["base"])} to {L(tw["top"])} mm; a {L(sh["t"])} mm shelf leaning at 45 degrees; a loop with a 9 mm teardrop hole.',
        'read': ['thickness of each fin, and the thinnest kept as two surfaces', 'diameter and recovered length per pin; where each cone is cut off',
                 f'genus {genus}: which lattice holes, the arch and the loop stay open', 'thickness along the tapering wall: where it merges into one sheet',
                 'both faces of the 45 degree shelf, and its underside (seen only from below the horizon)', 'the helix rib: pitch and depth recovered',
                 'both sides of the C wall and its thickness', 'the plate between the parts (hidden from most views)'],
        'datums': {'genus': genus, 'plate': [x_hi - x_lo, 2 * hy, plate_t], 'tab': [18.0, 28.0, 7.5], 'fin_thicknesses': fins, 'fin_gap': fin_gap,
                   'fin_height': fin_h, 'fin_length': fin_y[1] - fin_y[0], 'pin_diameters': [d for d, _ in pins], 'pin_height': pin_h,
                   'cone_base_diameters': [d for d, _ in cones], 'cone_tip_diameter': tip, 'cone_height': cone_h,
                   'wall': {'thickness': wt, 'mid_radius': wr, 'height': wh}, 'loop_hole_diameter': 2 * hr,
                   'lattice': {'holes': len(centres), 'hole_side': round(hd * math.sqrt(2), 4), 'bar_width': round(bar, 4), 'wall_thickness': lat['t']},
                   'helix': {'post_diameter': 2 * post_r, 'rib_outer_diameter': 2 * rib_out, 'pitch': pitch, 'turns': turns},
                   'arch': {'opening_width': ar['opening_w'], 'band': ar['band'], 'thickness': ar['thickness']},
                   'tapering_wall': {'base': tw['base'], 'top': tw['top'], 'height': tw['height']}, 'shelf': {'thickness': sh['t'], 'incline_deg': 45.0}},
        'features': feats,
        'print': f'Flat on the bed, parts up. No supports: the loop hole is a teardrop, the arch and lattice holes are pointed at 45 degrees, the shelf '
                 f'and the helix underside lean at 45 degrees. The cone tips are thinner than {MIN_PIN_MM:g} mm by design (as in pin_array). Print slowly '
                 f'with good cooling. {pm.layer_note()}',
        'inspect': [(f'fin thickness {t:g}', t) for t in fins] + [(f'pin diameter {d:g}', d) for d, _ in pins]
                   + [('C wall thickness', wt), ('loop hole width', 2 * hr), ('fin top above bed', plate_t + fin_h), ('lattice wall thickness', lat['t']),
                      ('tapering wall at the base', tw['base']), ('shelf thickness', sh['t']), ('arch opening width', ar['opening_w']),
                      ('helix rib outer diameter', 2 * rib_out)],
        'symmetry': 'None.',
        'grip': 'the tab at the -x end, 18 x 28 x 7.5 mm',
    }


# ---------------------------------------------------------------- 5 near symmetric

NEAR_PROFILE = ([15.0, 21.0, 30.0, 44.0, 58.0, 70.0, 77.0, 81.0], [10.0, 13.0, 20.5, 29.0, 24.5, 13.5, 15.5, 16.5])
NEAR = {'flutes': 12, 'flute_depth': 2.0, 'flute_band': (17.0, 23.0, 48.0, 56.0),      # depth rises from 0 to full over the first pair, falls over the second
        'wall': 3.0, 'inner_slope': 0.95, 'cavity_floor': 54.0, 'key_w': 3.6, 'key_d': 1.8, 'key_z': 64.2, 'segments_per_flute': 24}


def near_radius(z):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(*NEAR_PROFILE)(z)


def flute_depth(z):
    """Depth of the flutes at height z (0 outside the band, smooth cosine ramps)."""
    a, b, c, d = NEAR['flute_band']
    z = np.asarray(z, float)
    up = 0.5 - 0.5 * np.cos(math.pi * np.clip((z - a) / (b - a), 0, 1))
    down = 0.5 - 0.5 * np.cos(math.pi * np.clip((d - z) / (d - c), 0, 1))
    return NEAR['flute_depth'] * up * down


def flute_shape(theta):
    """0 on the lands, 1 at the bottom of a flute; flutes centred on azimuth 0, 30, 60, ... degrees."""
    return ((1 + np.cos(NEAR['flutes'] * theta)) / 2) ** 2


def cavity_radius(z):
    """Inner radius of the cup at heights z (ascending, from the cavity floor to the top): the profile less the
    wall, but widening downwards by at most NEAR['inner_slope'] per mm, so the inside never overhangs past 45 degrees."""
    z = np.asarray(z, float)
    r = near_radius(z) - NEAR['wall']
    for i in range(len(z) - 2, -1, -1):
        r[i] = min(r[i], r[i + 1] + NEAR['inner_slope'] * (z[i + 1] - z[i]))
    return r


def near_outer_radius(z, theta):
    return near_radius(z) - flute_depth(z) * flute_shape(theta)


def near_symmetric(q):
    foot_r, foot_h, stem_r, stem_top = 24.0, 3.0, 10.0, NEAR_PROFILE[0][0]
    top = NEAR_PROFILE[0][-1]
    n = NEAR
    z = np.linspace(stem_top, top, int((top - stem_top) / (0.25 * q)) + 1)
    r = near_radius(z)
    segments = n['flutes'] * max(8, int(round(n['segments_per_flute'] / q)))
    outline = np.r_[[(0.0, 0.0), (foot_r, 0.0), (foot_r, foot_h), (stem_r, foot_h)], np.c_[r, z], [(0.0, top)]]
    solid = CrossSection([pm._ccw(outline)]).revolve(circular_segments=segments)

    def flute(P):
        rr = np.hypot(P[:, 0], P[:, 1])
        th = np.arctan2(P[:, 1], P[:, 0])
        cut = flute_depth(P[:, 2]) * flute_shape(th) * np.clip(rr / np.maximum(near_radius(np.clip(P[:, 2], stem_top, top)), 1e-9), 0, 1)
        scale = np.where(rr > 1e-9, (rr - cut) / np.maximum(rr, 1e-9), 1.0)
        return np.c_[P[:, 0] * scale, P[:, 1] * scale, P[:, 2]]
    solid = solid.warp_batch(flute)
    zc = np.linspace(n['cavity_floor'], top, int((top - n['cavity_floor']) / (0.25 * q)) + 1)
    rc = cavity_radius(zc)
    cavity = CrossSection([pm._ccw(np.r_[[(0.0, n['cavity_floor'])], np.c_[rc, zc], [(rc[-1], top + 1.0), (0.0, top + 1.0)]])]).revolve(circular_segments=segments)
    solid = solid - cavity
    key_w, key_d, key_z = n['key_w'], n['key_d'], n['key_z']
    zk = np.linspace(key_z - 6, top, int((top - key_z + 6) / (0.25 * q)) + 1)
    floor = pm.revolve(np.r_[[(0.0, key_z - 6)], np.c_[near_radius(zk) - key_d, zk], [(0.0, top + 1.0)]])
    solid = solid - (pm.box(40.0, key_w, top - key_z + 2.0, x=20.0, z=key_z) - floor)
    slope = np.gradient(r, z)
    zf = np.linspace(n['flute_band'][0], n['flute_band'][3], 200)
    slope_bottom = np.gradient(near_radius(zf) - flute_depth(zf), zf)
    return solid, {
        'aspect': 'Near symmetry: a twelve-fluted vase, open at the top, told apart only by one small key',
        'geometry': f'Goblet-like vase {L(top)} mm high: foot {L(2 * foot_r)} x {L(foot_h)} mm, stem {L(2 * stem_r)} mm to {L(stem_top)} mm, belly '
                    f'{L(2 * max(r))} mm with {n["flutes"]} flutes {L(n["flute_depth"])} mm deep from {L(n["flute_band"][0])} to {L(n["flute_band"][3])} mm, '
                    f'neck {L(2 * min(r[z > 50]))} mm, lip {L(2 * r[-1])} mm. It is an open cup: a cavity with {L(n["wall"])} mm walls from '
                    f'{L(n["cavity_floor"])} mm up to the lip, wider inside than the neck. One key: a groove {L(key_w)} mm wide and {L(key_d)} mm deep '
                    f'(radially) at azimuth 0 (+x), from {L(key_z)} mm up through the lip.',
        'read': ['does the pose solve hold when every side looks alike (plain print): a lost or doubled track smears the key or the flutes',
                 'is the key there, once, at azimuth 0, from key_from_z to the top, key_depth deep',
                 'flute depth recovered (the twelve grooves look alike from every side)',
                 f'the cavity: the floor and the inside below the neck, seen only through the {L(2 * float(rc[zc > 60].min()))} mm opening',
                 'radius against height on the lands and in the flutes; out-of-roundness of horizontal sections'],
        'datums': {'genus': 0, 'height': top, 'foot_diameter': 2 * foot_r, 'foot_thickness': foot_h, 'stem_diameter': 2 * stem_r, 'stem_top': stem_top,
                   'profile_height': NEAR_PROFILE[0], 'profile_radius': NEAR_PROFILE[1], 'interpolation': 'scipy PchipInterpolator',
                   'flutes': n['flutes'], 'flute_depth': n['flute_depth'], 'flute_band': list(n['flute_band']),
                   'flute_rule': 'radius(z, azimuth) = profile(z) - depth(z) * ((1 + cos(12 azimuth)) / 2) ** 2; depth(z) rises and falls on cosine '
                                 'ramps over the first and last pair of flute_band',
                   'cavity_floor': n['cavity_floor'], 'wall': n['wall'], 'inner_slope': n['inner_slope'],
                   'cavity_rule': 'inner radius = profile(z) - wall above cavity_floor, then made to widen downwards by at most inner_slope per mm '
                                  '(from the top down, on the profile grid): the wall is thicker where the neck narrows fast',
                   'max_flare_slope_dr_dz': round(float(max(slope.max(), slope_bottom.max())), 3), 'key_width': key_w, 'key_depth': key_d, 'key_from_z': key_z,
                   'key_azimuth_deg': 0.0,
                   'turns_of_the_body_without_key': 'multiples of 30 degrees about z: register the body, then fix the turn by the key'},
        'features': [{'type': 'revolution', 'name': 'body', 'axis': 'z', 'height_mm': NEAR_PROFILE[0], 'radius_mm': NEAR_PROFILE[1],
                      'z_mm': [stem_top, top], 'note': 'the lands; the flutes are cut into it (flute_rule)'},
                     {'type': 'flutes', 'name': 'flutes', 'axis': 'z', 'count': n['flutes'], 'depth_mm': n['flute_depth'], 'centre_azimuth_deg': 0.0,
                      'z_mm': [n['flute_band'][0], n['flute_band'][3]], 'full_depth_z_mm': [n['flute_band'][1], n['flute_band'][2]]},
                     {'type': 'cavity', 'name': 'cup', 'axis': 'z', 'floor_z_mm': n['cavity_floor'], 'wall_mm': n['wall'], 'z_mm': [n['cavity_floor'], top],
                      'opening_diameter_mm': round(2 * float(rc[zc > 60].min()), 2), 'widest_inside_diameter_mm': round(2 * float(rc.max()), 2)},
                     {'type': 'ring', 'name': 'rim', 'z_mm': top, 'inner_radius_mm': round(float(rc[-1]), 3),
                      'outer_radius_mm': round(float(near_radius(top)), 3)},
                     {'type': 'key', 'name': 'key', 'azimuth_deg': 0.0, 'width_mm': key_w, 'radial_depth_mm': key_d, 'z_mm': [key_z, top],
                      'note': 'groove floor at radius profile(z) - radial_depth, side walls at y = +-width / 2'},
                     pm.region('key_box', (float(min(near_radius(np.array([key_z, top])))) - key_d - 0.5, -key_w / 2, key_z),
                               (float(max(near_radius(zk))) + 0.5, key_w / 2, top)),
                     grip_region((-foot_r, -foot_r, 0.0), (foot_r, foot_r, stem_top), 'pinch the stem above the foot')],
        'print': f'Foot down. No supports: the flare above the stem rises at {math.degrees(math.atan(1 / max(slope.max(), slope_bottom.max()))):.0f} degrees '
                 'or steeper, inside and out. Random seam: an aligned seam is a visible mark that breaks the symmetry; note which was used.',
        'inspect': [('foot diameter', 2 * foot_r), ('stem diameter', 2 * stem_r), ('belly diameter (on a land)', round(2 * float(max(r)), 2)),
                    ('rim wall', n['wall']), ('key width', key_w), ('key depth', key_d)],
        'symmetry': 'Twelve-fold about z without the key (turns of 30 degrees); the key leaves one pose. A whole-surface fit lands on any of the twelve: '
                    'fix the turn by the key.',
        'grip': f'the stem and foot, below {L(stem_top)} mm',
    }


MODELS = [control, mechanical, benchy, thin_parts, near_symmetric]


# ---------------------------------------------------------------- speckle

def _dot_outline(rng, k=24):
    """Irregular closed outline of one dot (2-D, centred), and its largest radius."""
    r0 = rng.uniform(*SPECKLE['radius_mm'])
    p = rng.uniform(0, 2 * math.pi, 3)
    a = np.linspace(0, 2 * math.pi, k, endpoint=False)
    r = r0 * (1 + 0.14 * np.cos(2 * a + p[0]) + 0.08 * np.cos(3 * a + p[1]) + 0.04 * np.cos(5 * a + p[2]))
    return np.c_[r * np.cos(a), r * np.sin(a)], float(r.max())


def _basis(n):
    helper = np.where(np.abs(n[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    u = np.cross(helper, n)
    u /= np.linalg.norm(u, axis=1)[:, None]
    return u, np.cross(n, u)


def _islands(solid):
    """Where a print of ``solid`` would begin in mid-air, as points (x, y, z): pm.unsupported_starts with places."""
    layer = max(h for h in pm.layer_heights() if h <= 0.2)
    found, below = [], None
    for k in range(int(solid.bounding_box()[5] / layer)):
        z = (k + 0.5) * layer
        cut = solid.slice(z)
        if below is not None:
            reach = below.offset(layer / 2, pm.m3.JoinType.Round)
            for piece in cut.decompose():
                if piece.area() > 1e-6 and (piece ^ reach).area() <= 0:
                    found.append(np.r_[np.concatenate(piece.to_polygons()).mean(axis=0), z])
        below = cut
    return found


def speckle(solid, seed, keep_out=(), weld_mm=2 * pm.MIN_EDGE_MM):
    """Second-colour dots inlaid flush into the surface of ``solid``.

    Returns (dots, body, info): the dot volumes (one piece per dot) and the body with them removed, which
    together fill exactly the plain solid. Dots are placed by dart throwing on the surface with a fixed
    seed; a dot is kept only where the surface under it is flat to SPECKLE['flat_mm'] and tilted less than
    SPECKLE['tilt_deg'] (so no dot crosses an edge or a groove), where nothing else lies within lift_mm
    above it, where the surface does not face down past min_normal_z, where at least depth_mm + behind_mm of material lies behind it (so no dot cuts through a
    thin part, even with another dot on the far side), and, if ``keep_out`` boxes are given, where the dot
    stays keep_out_mm clear of every box (fine details). ``weld_mm``: the weld distance for the two results
    (smaller for a mesh that is kept exactly, whose own vertices can lie 1 um apart).
    """
    import open3d as o3d

    s = SPECKLE
    rng = np.random.default_rng(seed)
    V, F = pm.arrays(solid)
    tri = V[F]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    normal = cross / np.maximum(2 * area, 1e-12)[:, None]
    count = int(area.sum() / 0.6)
    face = rng.choice(len(F), count, p=area / area.sum())
    a, b = rng.random((2, count))
    fold = a + b > 1
    a[fold], b[fold] = 1 - a[fold], 1 - b[fold]
    P = tri[face, 0] + a[:, None] * (tri[face, 1] - tri[face, 0]) + b[:, None] * (tri[face, 2] - tri[face, 0])
    N = normal[face]
    U, W = _basis(N)
    outlines = [_dot_outline(rng) for _ in range(count)]
    reach = np.array([r for _, r in outlines])

    # Probe each candidate with rays straight down its axis: centre, a ring at half the reach, a ring beyond the outline.
    ring = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    probe = [(0.0, 0.0)] + [(0.5 * math.cos(t), 0.5 * math.sin(t)) for t in ring[::2]] + [(math.cos(t), math.sin(t)) for t in ring]
    probe = np.array(probe)
    R = (reach + 0.3)[:, None, None] * probe[None]                                         # count x probes x 2
    Q = P[:, None] + R[..., :1] * U[:, None] + R[..., 1:] * W[:, None]
    start = s['lift_mm'] + 0.5
    origin = Q + N[:, None] * start
    direction = np.broadcast_to(-N[:, None], origin.shape)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    first = scene.cast_rays(o3d.core.Tensor(np.concatenate([origin, direction], -1).reshape(-1, 6).astype(np.float32)))
    t1 = first['t_hit'].numpy().reshape(count, -1)
    n1 = first['primitive_normals'].numpy().reshape(count, len(probe), 3)
    height = start - t1                                                                    # surface above (+) or below the tangent plane
    hit = origin + direction * np.where(np.isfinite(t1), t1, 0)[..., None]
    second = scene.cast_rays(o3d.core.Tensor(np.concatenate([hit - N[:, None] * 1e-3, direction], -1).reshape(-1, 6).astype(np.float32)))
    t2 = second['t_hit'].numpy().reshape(count, -1)
    flat = np.isfinite(t1) & (np.abs(height) <= s['flat_mm'])
    upright = np.einsum('cpk,ck->cp', n1, N) >= math.cos(math.radians(s['tilt_deg']))
    thick = np.isfinite(t2) & (t2 >= height + s['depth_mm'] + s['behind_mm'])
    ok = (flat & upright & thick).all(axis=1) & (N[:, 2] >= s['min_normal_z'])
    for lo, hi in keep_out:
        grow = (reach + s['keep_out_mm'])[:, None]
        ok &= ~np.all((P > np.asarray(lo) - grow) & (P < np.asarray(hi) + grow), axis=1)
    good = np.flatnonzero(ok)

    chosen = []
    centres = np.empty((0, 3))
    radii = np.empty(0)
    for i in good:
        if len(chosen) and (np.linalg.norm(centres - P[i], axis=1) < radii + reach[i] + s['gap_mm']).any():
            continue
        chosen.append(i)
        centres = np.vstack([centres, P[i]])
        radii = np.append(radii, reach[i])
    # Cut the dots; where the body round a pocket would start in mid-air (a dot where a flute or a curve turns
    # under), drop the dots next to that island and cut again. Islands the solid has itself are left alone.
    own = _islands(solid)
    dropped = 0
    for _ in range(5):
        cutters = []
        for i in chosen:
            shape = CrossSection([outlines[i][0]]).extrude(s['depth_mm'] + s['lift_mm']).translate((0, 0, -s['depth_mm']))
            m = np.c_[U[i], W[i], N[i], P[i]]                                               # local x, y, z axes and origin
            cutters.append(shape.transform(m))
        cut = pm.union(cutters)
        dots = pm.weld(solid ^ cut, weld_mm)
        body = pm.weld(solid - cut, weld_mm)
        new = [p for p in _islands(body) if not any(np.linalg.norm(p - q) < 1.0 for q in own)]
        if not new:
            break
        keep = [i for i in chosen if min(np.linalg.norm(P[i] - p) for p in new) > reach[i] + 2.0]
        dropped += len(chosen) - len(keep)
        chosen = keep
    else:
        raise ValueError('speckle: the dots keep leaving parts of the body in mid-air')
    centres, radii = P[chosen], reach[chosen]
    equivalent = [2 * math.sqrt(CrossSection([outlines[i][0]]).area() / math.pi) for i in chosen]
    across = [2 * reach[i] for i in chosen]
    from scipy.spatial import cKDTree
    d, j = cKDTree(centres).query(centres, k=2)
    gaps = d[:, 1] - radii - radii[j[:, 1]]                                                 # lower bound of the gap to the nearest dot
    info = {'seed': int(seed), 'dots': len(chosen), 'dropped_for_islands': dropped, 'depth_mm': s['depth_mm'],
            'equivalent_diameter_mm': [round(min(equivalent), 2), round(float(np.median(equivalent)), 2), round(max(equivalent), 2)],
            'largest_across_mm': round(max(across), 2),
            'nearest_gap_mm': [round(float(gaps.min()), 2), round(float(np.median(gaps)), 2), round(float(np.percentile(gaps, 95)), 2)],
            'rules': {k: v for k, v in s.items() if k != 'seed'},
            'keep_out_boxes_mm': [[list(map(float, lo)), list(map(float, hi))] for lo, hi in keep_out],
            'centres_mm': np.round(centres, 3).tolist()}
    return dots, body, info
def coloured_surface(dots, body):
    """The plain surface with the dot outlines imprinted: (V, F, is_dot per face).

    The speckled body and the dots share their inner faces (the pocket of each dot); every other face of
    the two lies on the plain surface. Those are kept. Vertices are not shared between a dot and the body
    around it, so every vertex has one colour and the outlines stay sharp.
    """
    import open3d as o3d

    meshes = {False: pm.arrays(body), True: pm.arrays(dots)}
    parts = []
    for is_dot, (V, F) in meshes.items():
        other = meshes[not is_dot]
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(other[0].astype(np.float32)), o3d.core.Tensor(other[1].astype(np.uint32)))
        shared = scene.compute_distance(o3d.core.Tensor(V[F].mean(axis=1).astype(np.float32))).numpy() < 0.01     # both welded: a few um apart
        used, Fk = np.unique(F[~shared], return_inverse=True)
        parts.append((V[used], Fk.reshape(-1, 3), np.full(int((~shared).sum()), is_dot)))
    offset = len(parts[0][0])
    return (np.r_[parts[0][0], parts[1][0]], np.r_[parts[0][1], parts[1][1] + offset], np.r_[parts[0][2], parts[1][2]])


# ---------------------------------------------------------------- measures, pictures

def filament(volume_cm3, area_cm2) -> dict:
    shell = min(volume_cm3, area_cm2 * SHELL_MM / 10)
    grams = (shell + INFILL * (volume_cm3 - shell)) * PLA_G_PER_CM3
    return {'grams_estimate': round(grams, 1), 'shell_cm3': round(shell, 2), 'core_cm3': round(volume_cm3 - shell, 2),
            'rule': f'{SHELL_MM:g} mm shell under the whole surface (two perimeters, {SHELL_MM:g} mm skins) + {INFILL:.0%} of the rest, '
                    f'PLA {PLA_G_PER_CM3:g} g/cm3; geometric, not slicer output'}


def composite_problems(measured, spec, quality=1.0) -> list:
    """The checks of this set on top of pm.analyse; the problems an object waives by design (spec['_waive'],
    explained in spec['rule_exceptions']) move to measured['waived']."""
    problems = list(measured['problems'])
    if measured['genus'] != spec['datums']['genus']:
        problems.append(f'genus {measured["genus"]}, designed {spec["datums"]["genus"]}')
    if not any(f.get('exclude_from_scoring') for f in spec['features']):
        problems.append('no grip region')
    largest = max(measured['box_mm'])
    if not EXTENT_MM[0] <= largest <= EXTENT_MM[1]:
        problems.append(f'largest extent {largest:.1f} mm is outside {EXTENT_MM[0]:g}-{EXTENT_MM[1]:g} mm')
    if measured['overhang_beyond_45deg_mm2'] > FACET_OVERHANG_MM2 * quality ** 2:
        problems.append(f'{measured["overhang_beyond_45deg_mm2"]} mm2 overhang beyond 45 degrees')
    waive = spec.get('_waive', ())
    measured['waived'] = [p for p in problems if any(w in p for w in waive)]
    return [p for p in problems if not any(w in p for w in waive)]


def shade_coloured(V, F, face_rgb, azimuth_deg, elevation_deg, size=480, background=(26, 27, 31)):
    """pm.shade with a colour per face (the speckle picture)."""
    import cv2
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    centre = (V.min(axis=0) + V.max(axis=0)) / 2
    reach = np.linalg.norm(V - centre, axis=1).max() * 1.04
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    back = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    n = size * 2
    u = (np.arange(n) + 0.5) / n * 2 - 1
    Uu, Ww = np.meshgrid(u, -u)
    origin = centre + back * reach * 3 + reach * (Uu[..., None] * right + Ww[..., None] * up)
    rays = np.concatenate([origin, np.broadcast_to(-back, origin.shape)], axis=-1).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    seen = np.isfinite(hit['t_hit'].numpy())
    normal = hit['primitive_normals'].numpy()
    ids = np.where(seen, hit['primitive_ids'].numpy(), 0).astype(np.int64)
    key, fill = back + 0.55 * up + 0.45 * right, back - 0.2 * up - 0.7 * right
    light = (0.22 + 0.62 * np.clip(normal @ (key / np.linalg.norm(key)), 0, 1) + 0.22 * np.clip(normal @ (fill / np.linalg.norm(fill)), 0, 1))
    colour = np.asarray(face_rgb, float)[ids]
    image = np.where(seen[..., None], np.clip(light, 0, 1)[..., None] * colour, np.array(background, float))
    return cv2.resize(np.clip(image, 0, 255).astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)


def preview_coloured(V, F, face_rgb, title, subtitle, size=480):
    import cv2

    picture = np.concatenate([shade_coloured(V, F, face_rgb, -60, 28, size), shade_coloured(V, F, face_rgb, 120, 55, size)], axis=1)
    bar = np.full((54, picture.shape[1], 3), 26, np.uint8)
    bar[:] = (31, 27, 26)
    cv2.putText(bar, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(bar, subtitle, (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 175, 180), 1, cv2.LINE_AA)
    return np.concatenate([bar, picture[:, :, ::-1]], axis=0)


# ---------------------------------------------------------------- build

def build(names=None, quality=1.0, with_speckle=True):
    """Yield one dict per chosen object, in set order: index, name, solid, spec, measured, and the speckle parts."""
    pm.set_scale(PRINT_SCALE)
    pm.set_quality(quality)
    for index, builder in enumerate(MODELS, start=1):
        if names and builder.__name__ not in names:
            continue
        solid, spec = builder(quality)
        if not spec.get('_exact'):
            solid = pm.weld(solid)                  # the Benchy is kept exactly as published
        measured = pm.analyse(solid)
        measured['problems'] = composite_problems(measured, spec, quality)
        measured['filament'] = filament(measured['volume_cm3'], measured['area_cm2'])
        out = {'index': index, 'name': builder.__name__, 'solid': solid, 'spec': spec, 'measured': measured}
        if with_speckle:
            dots, body, info = speckle(solid, SPECKLE['seed'] + index, spec.get('_keep_out', ()),
                                       EXACT_WELD_MM if spec.get('_exact') else 2 * pm.MIN_EDGE_MM)
            if body.status() != pm.m3.Error.NoError or len(body.decompose()) != 1 or body.genus() != solid.genus():
                measured['problems'].append('the speckled body is not one solid of the same genus')
            if len(dots.decompose()) != info['dots']:
                measured['problems'].append(f'{len(dots.decompose())} dot pieces for {info["dots"]} dots')
            info['dot_volume_cm3'] = round(dots.volume() / 1000, 3)
            out.update(dots=dots, speckled_body=body, speckle=info)
        yield out


def main(argv=None):
    import cv2
    import trimesh

    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('out', nargs='?', type=Path)
    parser.add_argument('--only', default='', help='comma-separated object names')
    parser.add_argument('--quality', type=float, default=1.0, help='mesh pitch factor: 1 print quality, 3 draft')
    parser.add_argument('--no-previews', action='store_true')
    parser.add_argument('--list', action='store_true', help='print the names, build nothing')
    parser.add_argument('--benchy', type=Path, default=BENCHY_DEFAULT, help='local copy of the official 3DBenchy STL (checked by SHA-256)')
    args = parser.parse_args(argv)
    global benchy_path
    benchy_path = args.benchy
    names = {n for n in args.only.split(',') if n}
    unknown = names - {b.__name__ for b in MODELS}
    if unknown:
        parser.error(f'unknown object: {", ".join(sorted(unknown))}')
    if args.list:
        for index, builder in enumerate(MODELS, start=1):
            print(f'{index:02d} {builder.__name__}')
        return 0
    if args.out is None:
        parser.error('OUT is required')
    kept = []
    if names and (args.out / 'manifest.json').is_file():
        old = json.loads((args.out / 'manifest.json').read_text(encoding='utf-8'))
        if old.get('set') != SET_VERSION or old.get('quality') != args.quality:
            parser.error(f'{args.out} holds {old.get("set")} built at quality {old.get("quality")}: rebuild all of it, use that quality, or use another folder')
        kept = [o for o in old['objects'] if o['name'] not in names]
    for sub in ('stl', 'reference', 'previews'):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    manifest = {'set': SET_VERSION, 'units': {'stl': 'mm', 'reference': 'm', 'manifest': 'mm'}, 'quality': args.quality,
                'height_grid_mm': pm.step(), 'layer_heights_mm': pm.layer_heights(), 'extent_range_mm': list(EXTENT_MM),
                'frame': '+Z up, the object stands on z = 0 in print orientation',
                'scoring': 'leave out every feature whose exclude_from_scoring is true (the grip region): fingers cover it in hand-held scans',
                'speckle': {'rules': {k: v for k, v in SPECKLE.items()}, 'body_rgb': BODY_RGB, 'dot_rgb': DOT_RGB,
                            'files': 'stl/NN_name_speckle_body.stl (colour 1) + stl/NN_name_speckle_dots.stl (colour 2) fill exactly the plain '
                                     'stl/NN_name.stl; reference/NN_name_speckle.ply is the plain surface in metres with per-vertex colours'},
                'objects': []}
    failed = False
    for o in build(names, args.quality):
        stem = f'{o["index"]:02d}_{o["name"]}'
        V, F = pm.arrays(o['solid'])
        files = {'stl': f'stl/{stem}.stl', 'reference': f'reference/{stem}.ply', 'speckle_dots_stl': f'stl/{stem}_speckle_dots.stl',
                 'speckle_body_stl': f'stl/{stem}_speckle_body.stl', 'speckle_reference': f'reference/{stem}_speckle.ply'}
        if '_stl_bytes' in o['spec']:
            (args.out / files['stl']).write_bytes(o['spec']['_stl_bytes'])          # the official file, byte for byte
        else:
            trimesh.Trimesh(V, F, process=False).export(args.out / files['stl'])
        trimesh.Trimesh(V / 1000.0, F, process=False).export(args.out / files['reference'])
        for key, piece in (('speckle_dots_stl', o['dots']), ('speckle_body_stl', o['speckled_body'])):
            trimesh.Trimesh(*pm.arrays(piece), process=False).export(args.out / files[key])
        Vc, Fc, is_dot = coloured_surface(o['dots'], o['speckled_body'])
        vertex_dot = np.zeros(len(Vc), bool)
        vertex_dot[Fc[is_dot].ravel()] = True
        rgb = np.where(vertex_dot[:, None], DOT_RGB, BODY_RGB)
        trimesh.Trimesh(Vc / 1000.0, Fc, vertex_colors=np.c_[rgb, np.full(len(Vc), 255)].astype(np.uint8),
                        process=False).export(args.out / files['speckle_reference'])
        o['speckle']['dot_area_share'] = round(float(trimesh.Trimesh(Vc, Fc, process=False).area_faces[is_dot].sum()
                                                     / trimesh.Trimesh(Vc, Fc, process=False).area), 4)
        spec = {k: v for k, v in o['spec'].items() if not k.startswith('_')}
        if args.no_previews:
            for suffix in ('', '_speckle'):
                (args.out / 'previews' / f'{stem}{suffix}.png').unlink(missing_ok=True)
        else:
            cv2.imwrite(str(args.out / 'previews' / f'{stem}.png'), pm.preview(o['solid'], f'{o["index"]:02d} {o["name"]}', spec['aspect'][:70]))
            face_rgb = np.where(is_dot[:, None], DOT_RGB, BODY_RGB)
            cv2.imwrite(str(args.out / 'previews' / f'{stem}_speckle.png'),
                        preview_coloured(Vc, Fc, face_rgb, f'{o["index"]:02d} {o["name"]} speckled',
                                         f'{o["speckle"]["dots"]} dots, {o["speckle"]["dot_area_share"]:.0%} of the surface'))
        sha = {k: hashlib.sha256((args.out / v).read_bytes()).hexdigest() for k, v in files.items() if k.endswith('stl')}
        manifest['objects'].append({'id': o['index'], 'name': o['name'], **files, 'stl_sha256': sha['stl'],
                                    'speckle_sha256': {k: v for k, v in sha.items() if k != 'stl'}, **spec,
                                    'measured': o['measured'], 'speckle': o['speckle']})
        m = o['measured']
        failed |= bool(m['problems'])
        print(f'{stem:20s} {"x".join(f"{v:.1f}" for v in m["box_mm"]):>16s} mm  {m["volume_cm3"]:6.1f} cm3  ~{m["filament"]["grams_estimate"]:5.1f} g  '
              f'{m["triangles"]:7d} tri  genus {m["genus"]}  overhang {m["overhang_beyond_45deg_mm2"]:5.1f} mm2  {o["speckle"]["dots"]} dots'
              + ''.join(f'\n    PROBLEM: {p}' for p in m['problems']), flush=True)
    manifest['objects'] = sorted(kept + manifest['objects'], key=lambda o: o['id'])
    manifest['grams_estimate_total'] = round(sum(o['measured']['filament']['grams_estimate'] for o in manifest['objects']), 1)
    manifest['grams_budget'] = GRAMS_BUDGET
    if manifest['grams_estimate_total'] > GRAMS_BUDGET:
        print(f'PROBLEM: the five plain prints need about {manifest["grams_estimate_total"]} g, over the {GRAMS_BUDGET:g} g budget')
        failed = True
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    (args.out / 'inspection_sheet.csv').write_text(pm.inspection_sheet(manifest['objects']), encoding='utf-8')
    pictures = [args.out / 'previews' / f'{Path(o["stl"]).stem}{suffix}.png' for o in manifest['objects'] for suffix in ('', '_speckle')]
    if all(picture.is_file() for picture in pictures):
        cv2.imwrite(str(args.out / 'contact_sheet.png'), pm.contact_sheet([cv2.imread(str(p)) for p in pictures], columns=2))
    else:
        (args.out / 'contact_sheet.png').unlink(missing_ok=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
