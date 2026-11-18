"""The composite printable benchmark set (benchmarks/make_composite_models.py): five hand-sized solids
that combine many hard features, each with a grip zone and an optional inlaid speckle. Object 03 is the
official 3DBenchy, read from a local copy (skipped when it is not there)."""
import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('manifold3d')
pytest.importorskip('skimage')
pytest.importorskip('open3d')

_root = Path(__file__).resolve().parents[1] / 'benchmarks'
sys.path.insert(0, str(_root))
_spec = importlib.util.spec_from_file_location('make_composite_models', _root / 'make_composite_models.py')
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)
pm = cm.pm

if not cm.BENCHY_DEFAULT.is_file():
    pytest.skip(f'the official 3DBenchy STL is not at {cm.BENCHY_DEFAULT} (see BENCHY_SOURCE)', allow_module_level=True)

DRAFT = 2.0
NAMES = ['control', 'mechanical', 'benchy', 'thin_parts', 'near_symmetric']


@pytest.fixture(scope='module')
def draft():
    return {o['name']: o for o in cm.build(quality=DRAFT)}


def _mesh(solid):
    import trimesh

    return trimesh.Trimesh(*pm.arrays(solid), process=False)


def _scene(solid):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    V, F = pm.arrays(solid)
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    return scene


def _cast(scene, origins, direction):
    import open3d as o3d

    origins = np.atleast_2d(np.asarray(origins, float))
    rays = np.c_[origins, np.broadcast_to(np.asarray(direction, float), origins.shape)].astype(np.float32)
    return scene.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()


def _box_overlap(lo1, hi1, lo2, hi2):
    return all(a < d and c < b for a, b, c, d in zip(lo1, hi1, lo2, hi2))


def _feature(spec, name):
    return next(f for f in spec['features'] if f['name'] == name)


def test_the_set_is_five_hand_sized_printable_solids(draft):
    assert [b.__name__ for b in cm.MODELS] == NAMES and list(draft) == NAMES
    for name, o in draft.items():
        m, spec = o['measured'], o['spec']
        assert m['problems'] == [], name
        assert cm.EXTENT_MM[0] <= max(m['box_mm']) <= cm.EXTENT_MM[1], name
        assert m['box_min_mm'][2] == 0 and m['bed_contact_mm2'] >= 150, name
        assert m['genus'] == spec['datums']['genus'], name
        assert spec['read'] and spec['features'] and spec['grip'], name
        assert all(nominal > 0 for _, nominal in spec['inspect']), name
        json.dumps({k: v for k, v in spec.items() if not k.startswith('_')})
        if name == 'benchy':
            continue
        assert m['unsupported_starts'] == [] and m['waived'] == [] and 'rule_exceptions' not in spec, name
        assert m['overhang_beyond_45deg_mm2'] <= cm.FACET_OVERHANG_MM2 * DRAFT ** 2, name
    # Only the Benchy waives rules, each with its reason.
    b = draft['benchy']
    assert len(b['measured']['waived']) == 3 and len(b['spec']['rule_exceptions']) >= 3
    assert {o['measured']['genus'] for o in draft.values()} >= {3, 5, 12}       # mechanical, benchy, thin_parts
    assert pm.step() == pytest.approx(0.3)                                   # the height grid of the set


def test_filament_stays_within_the_budget(draft):
    grams = {name: o['measured']['filament']['grams_estimate'] for name, o in draft.items()}
    assert all(5 < g < 40 for g in grams.values()), grams
    assert sum(grams.values()) <= cm.GRAMS_BUDGET, grams
    f = cm.filament(10.0, 100.0)                                              # 9 cm3 shell, 1 cm3 core
    assert f['shell_cm3'] == 9.0 and f['grams_estimate'] == pytest.approx((9.0 + 0.05) * 1.24, abs=0.05)


def test_walls_are_at_least_the_minimum(draft):
    """Every piece of every layer survives an inward offset of just under half the least wall (cone tips excepted)."""
    for name in ('mechanical', 'thin_parts', 'near_symmetric'):          # the exact solids; the rock has no designed thin part
        o = draft[name]
        spec = o['spec']
        cones = [f for f in spec['features'] if f['type'] == 'cone']
        for z in np.arange(0.3, o['measured']['box_mm'][2] - 0.3, 0.6):
            for piece in o['solid'].slice(z).decompose():
                if piece.offset(-0.49 * cm.MIN_WALL_MM, pm.m3.JoinType.Round).area() > 0:
                    continue
                centre = np.concatenate(piece.to_polygons()).mean(axis=0)
                tip = any(np.linalg.norm(centre - f['axis_mm']) < 1.0 and z > f['z_mm'][0] + 10 for f in cones)
                assert tip, (name, round(z, 2), centre)


def test_no_rotation_maps_objects_one_to_four_onto_themselves(draft):
    """A registration to the CAD is unique: every turn of these objects about their centre leaves a clear difference."""
    from scipy.spatial.transform import Rotation

    turns = [Rotation.from_euler('z', a, degrees=True) for a in range(30, 360, 30)]
    turns += [Rotation.from_euler(ax, 180, degrees=True) for ax in 'xy']
    turns += [Rotation.from_euler('z', a, degrees=True) * Rotation.from_euler('x', 180, degrees=True) for a in (45, 90, 135)]
    for name in NAMES[:4]:
        solid = draft[name]['solid']
        c = _mesh(solid).center_mass
        for r in turns:
            m = np.c_[r.as_matrix(), c - r.as_matrix() @ c]
            turned = solid.transform(m)
            share = (solid ^ turned).volume() / solid.volume()
            assert share < 0.95, (name, r.as_rotvec(degrees=True).round(), round(share, 3))
    # The fluted vase is the opposite: every turn of 30 degrees fits, except at the key; other turns miss the flutes.
    solid, d = draft['near_symmetric']['solid'], draft['near_symmetric']['spec']['datums']
    key = d['key_width'] * d['key_depth'] * (d['height'] - d['key_from_z'])
    for a in (30, 90, 210):
        lost = (solid - solid.rotate((0, 0, a))).volume()
        assert 0.5 * key < lost < 1.3 * key + 30.0, a
    for a in (15, 45):
        assert (solid - solid.rotate((0, 0, a))).volume() > 5 * key, a


def test_grip_zone_is_marked_and_holds_no_scored_feature(draft):
    for name, o in draft.items():
        grips = [f for f in o['spec']['features'] if f.get('exclude_from_scoring')]
        assert len(grips) == 1 and grips[0]['type'] == 'region' and grips[0]['role'] == 'grip', name
        g = grips[0]
        for f in o['spec']['features']:
            if f is g:
                continue
            if f['type'] == 'region':
                assert not _box_overlap(f['lo_mm'], f['hi_mm'], g['lo_mm'], g['hi_mm']), (name, f['name'])
            for key in ('axis_mm', 'centre_mm', 'centre_xy_mm'):
                if key in f:
                    p = f[key]
                    inside = all(g['lo_mm'][i] <= p[i] <= g['hi_mm'][i] for i in range(len(p)))
                    assert not inside or (len(p) == 2 and f.get('z_mm', [99])[0] >= g['hi_mm'][2]), (name, f['name'])
        mesh = _mesh(o['solid'])
        held = np.all((mesh.triangles_center >= np.array(g['lo_mm']) - 1e-6) & (mesh.triangles_center <= np.array(g['hi_mm']) + 1e-6), axis=1)
        share = mesh.area_faces[held].sum() / mesh.area
        assert 0.02 < share < 0.5, (name, share)                             # a real part of the surface, not most of it


def test_control_crack_slot_cave_and_crater(draft):
    solid, spec = draft['control']['solid'], draft['control']['spec']
    scene = _scene(solid)
    crack = _feature(spec, 'crack')
    # Straight down the middle of the crack the first surface is its floor (or the wall just above it).
    mid = np.array(crack['centre_line_xy_mm'][1:-1])
    t = _cast(scene, np.c_[mid, np.full(len(mid), 100.0)], (0, 0, -1))
    assert np.all(np.abs((100.0 - t) - crack['floor_z_mm']) < 1.0), 100.0 - t
    for name in ('cave', 'crater'):
        f = _feature(spec, name)
        assert f['hull_depth_mm'] > 4.0, (name, f['hull_depth_mm'])        # a visual hull fills it
    assert spec['datums']['slot']['width_inside'] >= cm.MIN_WALL_MM and crack['width_at_floor_mm'] >= cm.MIN_WALL_MM


def test_mechanical_planes_holes_and_hidden_features(draft):
    solid, spec = draft['mechanical']['solid'], draft['mechanical']['spec']
    mesh = _mesh(solid)
    d = spec['datums']
    for h in d['tread_heights'] + d['riser_heights'] + [d['height'], d['chamfer_leg'], d['bevel_drop'], d['text']['depth']] \
            + [hole['depth'] for hole in d['holes']] + [d['countersink']['depth'], d['counterbore']['bore_depth'], d['height'] - d['cross']['floor_z']]:
        assert h / pm.step() == pytest.approx(round(h / pm.step()), abs=1e-6), h
    for f in spec['features']:
        if f['type'] == 'plane':
            n = np.array(f['normal'])
            on = (mesh.face_normals @ n > 0.9999) & (np.abs(mesh.triangles_center @ n - f['offset_mm']) < 1e-3)
            assert mesh.area_faces[on].sum() > 100.0, f['name']
        if f['type'] == 'hole':
            up = mesh.face_normals[:, 2] > 0.9999
            near = np.linalg.norm(mesh.triangles_center[:, :2] - np.array(f['axis_mm']), axis=1) < f['diameter_mm'] / 2
            floor = up & near & (np.abs(mesh.triangles_center[:, 2] - (f['top_z_mm'] - f['depth_mm'])) < 1e-3)
            assert mesh.area_faces[floor].sum() == pytest.approx(math.pi * f['diameter_mm'] ** 2 / 4, rel=0.03), f['name']
    ridge = d['ridge']
    flank = (np.abs(mesh.face_normals[:, 0]) < 1e-9) & (mesh.face_normals[:, 2] > 0.1) & (mesh.face_normals[:, 2] < 0.9) \
        & (mesh.triangles_center[:, 2] > ridge['shoulder_z']) & (mesh.triangles_center[:, 0] > 17.5)      # not the chamfer or the bevel
    normals = np.unique(mesh.face_normals[flank].round(6), axis=0)
    assert len(normals) == 2
    assert 180 - math.degrees(math.acos(normals[0] @ normals[1])) == pytest.approx(ridge['apex_angle_deg'], abs=1e-3)
    assert d['slot_width'] >= cm.MIN_WALL_MM and d['pocket']['slit_w'] >= cm.MIN_WALL_MM
    # Counterbore step, engraved text floor, ribs and grooves at their stated depth.
    cb = _feature(spec, 'counterbore')
    step = (mesh.face_normals[:, 2] > 0.9999) & (np.abs(mesh.triangles_center[:, 2] - (cb['top_z_mm'] - cb['bore_depth_mm'])) < 1e-3) \
        & (np.linalg.norm(mesh.triangles_center[:, :2] - cb['axis_mm'], axis=1) < cb['bore_diameter_mm'] / 2)
    assert mesh.area_faces[step].sum() == pytest.approx(math.pi * (cb['bore_diameter_mm'] ** 2 - cb['hole_diameter_mm'] ** 2) / 4, rel=0.03)
    text = _feature(spec, 'text')
    floor = (mesh.face_normals[:, 2] > 0.9999) & (np.abs(mesh.triangles_center[:, 2] - text['lo_mm'][2]) < 1e-3)
    assert mesh.area_faces[floor].sum() > 15.0
    for g in d['grooves']:
        on = (mesh.face_normals[:, 1] < -0.9999) & (np.abs(mesh.triangles_center[:, 1] - (-d['width'] / 2 + g['depth'])) < 1e-3)
        assert mesh.area_faces[on].sum() > 30.0, g
    for r in d['ribs']:
        on = (mesh.face_normals[:, 1] > 0.9999) & (np.abs(mesh.triangles_center[:, 1] - (d['width'] / 2 + r['height'])) < 1e-3)
        assert mesh.area_faces[on].sum() > 30.0, r
    scene = _scene(solid)
    # The cross hole runs from the back face into the deep blind hole: a ray along it stops at the far wall of that hole.
    x = d['cross']
    t = _cast(scene, [(x['x'], d['width'] / 2 + 5.0, x['cross_z'])], (0, -1, 0))[0]
    assert d['width'] / 2 + 5.0 - t == pytest.approx(x['y'] - x['d'] / 2, abs=0.05)
    # The pocket: straight down the slit the first surface is the chamber floor.
    pk = d['pocket']
    t = _cast(scene, [(sum(pk['x']) / 2, pk['y'], 50.0)], (0, 0, -1))[0]
    assert 50.0 - t == pytest.approx(pk['chamber_z'][0], abs=1e-3)
    # The through slot and the counterbore hole are open to the bed.
    for xy in ((sum(d['through_slot']['x']) / 2, sum(d['through_slot']['y']) / 2), (cb['axis_mm'][0], cb['axis_mm'][1])):
        assert np.isinf(_cast(scene, [(xy[0], xy[1], 50.0)], (0, 0, -1))[0]), xy


def test_benchy_is_the_official_mesh_with_its_published_features(draft):
    o = draft['benchy']
    solid, spec = o['solid'], o['spec']
    d = spec['datums']
    rep = d['repair']
    assert d['source']['sha256'] == hashlib.sha256(cm.BENCHY_DEFAULT.read_bytes()).hexdigest() == hashlib.sha256(spec['_stl_bytes']).hexdigest()
    assert rep['triangles_in_file'] == 225706 and rep['dropped_triangles_with_two_identical_corners'] == 552
    assert rep['edge_uses_after'] == [2] and rep['moved_vertices'] == 0 and rep['genus'] == 5
    m = o['measured']
    assert m['box_mm'] == pytest.approx([60.0, 31.0, 48.0], abs=0.01)
    assert m['volume_cm3'] == pytest.approx(d['published']['volume_cm3'], abs=0.01)
    # Every triangle kept is a triangle of the file, unmoved.
    import struct
    raw = spec['_stl_bytes']
    n = struct.unpack('<I', raw[80:84])[0]
    corners = np.frombuffer(raw, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=n, offset=84)['v'].reshape(-1, 3)
    V = pm.arrays(solid)[0]
    assert np.array_equal(np.unique(corners, axis=0), np.unique(V.astype(np.float32), axis=0))
    scene = _scene(solid)
    hole = _feature(spec, 'chimney_hole')
    t = _cast(scene, [(*hole['axis_mm'], 60.0)], (0, 0, -1))[0]
    assert 60.0 - t == pytest.approx(hole['top_z_mm'] - hole['depth_mm'], abs=0.01)           # 11 mm deep
    box = _feature(spec, 'cargo_box')
    t = _cast(scene, [(-12.5, 0.0, 30.0)], (0, 0, -1))[0]
    assert 30.0 - t == pytest.approx(box['top_z_mm'] - box['depth_mm'], abs=0.01)             # 9 mm deep
    rear, front = _feature(spec, 'rear_window'), _feature(spec, 'front_window')
    assert np.isinf(_cast(scene, [(0.0, 0.0, rear['centre_mm'][2])], (-1, 0, 0))[0])           # open through the rear window
    assert np.isinf(_cast(scene, [(0.0, 0.0, sum(front['opening_z_mm']) / 2)], (1, 0, 0))[0])  # and the front window
    top = _feature(spec, 'box_top')
    mesh = _mesh(solid)
    on = (mesh.face_normals[:, 2] > 0.9999) & (np.abs(mesh.triangles_center[:, 2] - top['offset_mm']) < 2e-3)
    assert mesh.area_faces[on].sum() > 20.0
    for name in ('bow_overhang', 'roof_ceiling'):
        r = _feature(spec, name)
        inside = np.all((mesh.triangles_center >= r['lo_mm']) & (mesh.triangles_center <= r['hi_mm']), axis=1)
        assert mesh.area_faces[inside & (mesh.face_normals[:, 2] < -0.5)].sum() > 50.0, name


def test_a_wrong_benchy_file_is_refused(tmp_path):
    fake = tmp_path / '3DBenchy.stl'
    fake.write_bytes(cm.BENCHY_DEFAULT.read_bytes()[:-50] + bytes(50))
    with pytest.raises(ValueError, match='not the official'):
        cm.read_benchy(fake)


def test_thin_parts_are_as_stated(draft):
    solid, spec = draft['thin_parts']['solid'], draft['thin_parts']['spec']
    d = spec['datums']
    assert min(d['fin_thicknesses']) >= cm.MIN_WALL_MM and min(d['pin_diameters']) >= cm.MIN_PIN_MM and d['wall']['thickness'] >= cm.MIN_WALL_MM
    assert d['fin_gap'] >= cm.MIN_WALL_MM and d['lattice']['bar_width'] >= cm.MIN_WALL_MM and d['shelf']['thickness'] >= cm.MIN_WALL_MM
    z = 3.0 + d['fin_height'] / 2
    pieces = [np.concatenate(p.to_polygons()) for p in solid.slice(z).decompose()]
    for f in spec['features']:
        if f['type'] == 'region' and f['name'].startswith('fin_'):
            mid = (np.array(f['lo_mm'][:2]) + np.array(f['hi_mm'][:2])) / 2
            fin = next(p for p in pieces if np.all(p.min(axis=0) <= mid) and np.all(p.max(axis=0) >= mid))
            assert np.ptp(fin[:, 0]) == pytest.approx(f['thickness_mm'], abs=1e-4), f['name']
        if f['type'] == 'cylinder':
            pin = next(p for p in pieces if np.linalg.norm(p.mean(axis=0) - f['axis_mm']) < 0.5)
            assert np.ptp(pin[:, 0]) == pytest.approx(f['diameter_mm'], rel=0.01), f['name']
    hole, ring = _feature(spec, 'loop_hole'), _feature(spec, 'loop_ring')
    assert min(ring['top_thickness_mm'], ring['leg_thickness_mm']) >= cm.MIN_WALL_MM
    legs = [p for p in solid.slice(hole['centre_xz_mm'][1]).decompose()
            if abs(np.concatenate(p.to_polygons())[:, 0].mean() - hole['centre_xz_mm'][0]) < 9 and np.concatenate(p.to_polygons())[:, 1].min() > hole['y_mm'][0] - 0.1]
    assert len(legs) == 2                                                     # the hole shows as a gap between the two legs
    scene = _scene(solid)
    lat = _feature(spec, 'lattice')
    centres = np.array(lat['hole_centres_xz_mm'])
    t = _cast(scene, np.c_[centres[:, 0], np.full(len(centres), lat['wall_y_mm'][0] - 0.5), centres[:, 1]], (0, 1, 0))
    assert np.all(t > lat['wall_y_mm'][1] - lat['wall_y_mm'][0] + 1.0), t       # every lattice hole is open
    arch = _feature(spec, 'pointed_arch')
    assert _cast(scene, [(arch['centre_x_mm'], arch['y_mm'][0] - 1.0, 6.0)], (0, 1, 0))[0] > arch['y_mm'][1] - arch['y_mm'][0] + 2.0
    assert arch['top_width_mm'] >= cm.MIN_WALL_MM
    tw = _feature(spec, 'tapering_wall')
    for zz, want in ((3.3, tw['thickness_at_base_mm']), (tw['z_mm'][1] - 0.3, tw['thickness_at_top_mm'])):
        piece = next(np.concatenate(p.to_polygons()) for p in solid.slice(zz).decompose()
                     if abs(np.concatenate(p.to_polygons())[:, 1].mean() - tw['mid_y_mm']) < 2.5 and np.concatenate(p.to_polygons())[:, 0].min() > tw['x_mm'][0] - 0.1)
        assert np.ptp(piece[:, 1]) == pytest.approx(want, abs=0.12), zz
    shelf = _feature(spec, 'shelf_45')
    piece = next(np.concatenate(p.to_polygons()) for p in solid.slice(10.0).decompose()
                 if np.concatenate(p.to_polygons())[:, 1].max() < shelf['y_mm'][1] + 0.1 and np.concatenate(p.to_polygons())[:, 1].min() > shelf['y_mm'][0] - 0.1
                 and np.concatenate(p.to_polygons())[:, 0].min() > 16.0)
    assert np.ptp(piece[:, 0]) == pytest.approx(shelf['thickness_mm'] * math.sqrt(2), abs=1e-3)
    hx = _feature(spec, 'helix_rib')
    reach = []
    for zz in np.arange(6.0, 18.0, 1.0):
        p = np.concatenate([np.concatenate(q.to_polygons()) for q in solid.slice(zz).decompose()])
        r = np.linalg.norm(p - hx['axis_mm'], axis=1)
        reach.append(r[r < hx['rib_outer_diameter_mm'] / 2 + 1.0].max())
    assert np.allclose(reach, hx['rib_outer_diameter_mm'] / 2, atol=0.05), reach   # the rib passes every height


def test_near_symmetric_flutes_cup_and_key(draft):
    solid, spec = draft['near_symmetric']['solid'], draft['near_symmetric']['spec']
    d = spec['datums']
    assert d['max_flare_slope_dr_dz'] <= 1.0                                   # 45 degrees at most
    zc = np.linspace(d['cavity_floor'], d['height'], 400)
    assert np.all(np.diff(cm.cavity_radius(zc)) / np.diff(zc) >= -d['inner_slope'] - 1e-9)       # nor does the inside overhang

    def contours(z):
        return [np.asarray(p) for p in solid.slice(z).to_polygons()]
    z = (d['key_from_z'] + d['height']) / 2
    outer, inner = sorted(contours(z), key=lambda p: -np.abs(p).max())[:2]
    r = np.linalg.norm(outer, axis=1)
    expect = float(cm.near_radius(z))
    assert np.abs(r[np.abs(outer[:, 1]) > d['key_width'] / 2 + 0.3] - expect).max() < 0.03
    in_key = (np.abs(outer[:, 1]) < d['key_width'] / 2 - 0.05) & (outer[:, 0] > 0)
    assert in_key.sum() > 3 and np.abs(r[in_key] - (expect - d['key_depth'])).max() < 0.05         # the floor: the profile, key_depth in
    assert np.all(r[outer[:, 0] < 0] > expect - 0.03)                                                 # nothing on the far side
    assert np.abs(np.linalg.norm(inner, axis=1) - float(cm.cavity_radius(np.array([d['cavity_floor'], z]))[-1])).max() < 0.1
    below = max(contours(d['key_from_z'] - 1.0), key=lambda p: np.abs(p).max())
    assert np.abs(np.linalg.norm(below, axis=1) - float(cm.near_radius(d['key_from_z'] - 1.0))).max() < 0.03      # no key below its start
    # Twelve flutes at full depth: the profile on the lands, depth less at azimuth 0, 30, 60, ...
    zf = (d['flute_band'][1] + d['flute_band'][2]) / 2
    ring = max(contours(zf), key=lambda p: np.abs(p).max())
    a = np.degrees(np.arctan2(ring[:, 1], ring[:, 0])) % 30
    r = np.linalg.norm(ring, axis=1)
    R = float(cm.near_radius(zf))
    assert np.abs(r[np.abs(a - 15) < 1] - R).max() < 0.1
    assert np.abs(r[(a < 0.5) | (a > 29.5)] - (R - d['flute_depth'])).max() < 0.1
    assert solid.slice(d['cavity_floor'] + 1.0).area() < solid.slice(d['cavity_floor'] - 1.0).area() - 500     # the cup is open above its floor


def test_speckle_fills_the_body_exactly_and_follows_its_rules(draft):
    from scipy.spatial import cKDTree

    s = cm.SPECKLE
    for name, o in draft.items():
        solid, dots, body, info = o['solid'], o['dots'], o['speckled_body'], o['speckle']
        assert info['dots'] > (25 if name == 'benchy' else 100) and len(dots.decompose()) == info['dots'], name
        assert dots.volume() + body.volume() == pytest.approx(solid.volume(), rel=1e-6), name
        assert (solid - (body + dots)).volume() < 0.01 and ((body + dots) - solid).volume() < 0.01, name      # mm3: float32 and the 5 um weld
        assert (body ^ dots).volume() < 0.01, name
        waive = o['spec'].get('_waive', ())
        assert [p for p in pm.analyse(body)['problems'] if not any(w in p for w in waive)] == [], name
        lo, mid, hi = info['equivalent_diameter_mm']
        assert 1.5 <= lo and hi <= 3.0 and info['largest_across_mm'] <= 3.4, name
        assert info['nearest_gap_mm'][0] >= s['gap_mm'] - 1e-6 and info['nearest_gap_mm'][1] <= 5.0, name
        # Every dot is a shallow inlay: none of it lies deeper than depth + flatness below the plain surface.
        scene = _scene(solid)
        import open3d as o3d

        Vd = pm.arrays(dots)[0]
        deep = scene.compute_distance(o3d.core.Tensor(Vd.astype(np.float32))).numpy()
        assert deep.max() <= s['depth_mm'] + s['flat_mm'] + 0.15 and np.median(deep[deep > 0.1]) == pytest.approx(s['depth_mm'], abs=0.2), name
        assert len(cKDTree(np.array(info['centres_mm'])).query_pairs(s['gap_mm'] + 2 * 0.8)) == 0, name
        # No dot on a fine detail: every dot centre stays clear of the keep-out boxes.
        C = np.array(info['centres_mm'])
        for lo_, hi_ in info['keep_out_boxes_mm']:
            assert not np.any(np.all((C > np.array(lo_) - s['keep_out_mm']) & (C < np.array(hi_) + s['keep_out_mm']), axis=1)), (name, lo_)
    assert len(draft['benchy']['speckle']['keep_out_boxes_mm']) >= 10


def test_coloured_reference_is_the_plain_surface(draft):
    import open3d as o3d
    import trimesh

    for name in NAMES:
        o = draft[name]
        Vc, Fc, is_dot = cm.coloured_surface(o['dots'], o['speckled_body'])
        coloured = trimesh.Trimesh(Vc, Fc, process=False)
        plain = _mesh(o['solid'])
        assert coloured.area == pytest.approx(plain.area, rel=2e-4), name
        scene = o3d.t.geometry.RaycastingScene()
        V, F = pm.arrays(o['solid'].refine_to_length(2.0))                     # short edges: open3d measures in float32
        scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        assert scene.compute_distance(o3d.core.Tensor(Vc.astype(np.float32))).numpy().max() < 0.01, name
        share = coloured.area_faces[is_dot].sum() / coloured.area
        assert {'benchy': 0.006, 'thin_parts': 0.02}.get(name, 0.03) < share < 0.35, (name, share)    # dots stay off thin and fine parts


def test_building_twice_gives_the_same_object_and_speckle():
    a = next(cm.build({'thin_parts'}, quality=3.0))
    b = next(cm.build({'thin_parts'}, quality=3.0))
    for key in ('solid', 'dots'):
        va, vb = pm.arrays(a[key]), pm.arrays(b[key])
        assert np.array_equal(va[0], vb[0]) and np.array_equal(va[1], vb[1]), key
    assert a['speckle']['centres_mm'] == b['speckle']['centres_mm']


def test_main_writes_the_set(tmp_path):
    import trimesh

    assert cm.main([str(tmp_path), '--quality', '3', '--no-previews']) == 0
    manifest = json.loads((tmp_path / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['set'] == cm.SET_VERSION and [o['name'] for o in manifest['objects']] == NAMES
    assert manifest['grams_estimate_total'] <= cm.GRAMS_BUDGET
    for o in manifest['objects']:
        stl, ref = trimesh.load(tmp_path / o['stl']), trimesh.load(tmp_path / o['reference'])
        assert ref.is_watertight and np.allclose(ref.extents * 1000, stl.extents, atol=1e-2), o['name']
        assert hashlib.sha256((tmp_path / o['stl']).read_bytes()).hexdigest() == o['stl_sha256'], o['name']
        if o['name'] == 'benchy':                                              # the official file, byte for byte
            assert o['stl_sha256'] == cm.BENCHY_SOURCE['sha256'] and o['rule_exceptions'] and o['datums']['source']['licence'].startswith('CC0')
        else:
            assert stl.is_watertight, o['name']
        assert not any(k.startswith('_') for k in o), o['name']
        dots = trimesh.load(tmp_path / o['speckle_dots_stl'])
        body = trimesh.load(tmp_path / o['speckle_body_stl'])
        assert body.is_watertight and dots.is_watertight, o['name']
        assert body.volume + dots.volume == pytest.approx(stl.volume, rel=1e-5), o['name']
        coloured = trimesh.load(tmp_path / o['speckle_reference'], process=False)
        colours = np.unique(coloured.visual.vertex_colors[:, :3], axis=0)
        assert {tuple(c) for c in colours} == {cm.BODY_RGB, cm.DOT_RGB}, o['name']
        assert coloured.area * 1e6 == pytest.approx(stl.area, rel=2e-4), o['name']           # metres, the same surface
        assert o['measured']['filament']['grams_estimate'] > 0 and o['speckle']['dots'] > 25
    rows = list(csv.DictReader((tmp_path / 'inspection_sheet.csv').open(encoding='utf-8')))
    assert {r['object'] for r in rows} == {Path(o['stl']).stem for o in manifest['objects']}
    assert cm.main([str(tmp_path), '--only', 'control', '--quality', '3', '--no-previews']) == 0
    again = json.loads((tmp_path / 'manifest.json').read_text(encoding='utf-8'))
    assert [o['stl_sha256'] for o in again['objects']] == [o['stl_sha256'] for o in manifest['objects']]
    with pytest.raises(SystemExit):
        cm.main([str(tmp_path), '--only', 'control', '--quality', '1'])


def test_the_single_feature_set_is_untouched():
    """This module imports make_print_models and changes none of its objects."""
    assert pm.SET_VERSION == 'print-benchmark-v3' and len(pm.MODELS) == 20
    assert not set(b.__name__ for b in pm.MODELS) & set(NAMES)
