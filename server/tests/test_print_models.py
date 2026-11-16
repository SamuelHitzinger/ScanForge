"""The printable benchmark set (benchmarks/make_print_models.py): 20 solids that can be printed,
whose stated dimensions are the ones the mesh has."""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('manifold3d')
pytest.importorskip('skimage')

_spec = importlib.util.spec_from_file_location(
    'make_print_models', Path(__file__).resolve().parents[1] / 'benchmarks' / 'make_print_models.py')
pm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pm)

DRAFT = 3.0
S = pm.SCALE                    # the tests measure the set at the size it is printed at
SPEC_KEYS = {'aspect', 'geometry', 'read', 'datums', 'features', 'print', 'inspect', 'symmetry'}


@pytest.fixture(scope='module')
def draft():
    return {name: (solid, spec, measured) for _, name, solid, spec, measured in pm.build(quality=DRAFT)}


@pytest.fixture(scope='module')
def fine():
    """The objects whose curved or tilted parts are checked at print quality."""
    names = {'ball_bar', 'open_cup', 's_shell', 'smooth_blob', 'undercut_cap', 'chirp_wall'}
    return {name: (solid, spec, measured) for _, name, solid, spec, measured in pm.build(names, quality=1.0)}


def _mesh(solid):
    import trimesh

    V, F = pm.arrays(solid)
    return trimesh.Trimesh(V, F, process=False)


def _area_on_plane(mesh, feature):
    """Area of the faces that lie in a datum plane (same normal, same offset)."""
    n = np.array(feature['normal'])
    on = (mesh.face_normals @ n > 0.9999) & (np.abs(mesh.triangles_center @ n - feature['offset_mm']) < 1e-3)
    return float(mesh.area_faces[on].sum())


def _ring(solid, z, keep):
    """Radii of the outline points of a horizontal cut that satisfy ``keep``."""
    points = np.concatenate(solid.slice(z).to_polygons())
    return np.linalg.norm(points[keep(points)], axis=1)


def test_every_length_follows_the_scale():
    """The design numbers are scale 1; the printed set is 1.5 times that in every length, datum and text."""
    assert S == 1.5 and pm.step() == pytest.approx(0.3) and pm.layer_heights() == [0.3, 0.15, 0.1]
    pm.set_quality(DRAFT)
    try:
        big = {b.__name__: (pm.analyse(b(DRAFT)[0]), b(DRAFT)[1]) for b in (pm.step_gauge, pm.fin_comb, pm.keyed_prism)}
        pm.set_scale(1.0)
        pm.set_quality(DRAFT)
        small = {b.__name__: (pm.analyse(b(DRAFT)[0]), b(DRAFT)[1]) for b in (pm.step_gauge, pm.fin_comb, pm.keyed_prism)}
    finally:
        pm.set_scale(S)
        pm.set_quality(DRAFT)
    for name in big:
        assert big[name][0]['box_mm'] == pytest.approx([1.5 * v for v in small[name][0]['box_mm']], abs=1e-6)
        assert big[name][0]['volume_cm3'] == pytest.approx(1.5 ** 3 * small[name][0]['volume_cm3'], rel=1e-4)
    assert small['fin_comb'][1]['datums']['thicknesses'] == [0.8, 1.2, 1.6, 2.0, 2.4, 3.2, 4.0]
    assert big['fin_comb'][1]['datums']['thicknesses'] == [1.2, 1.8, 2.4, 3.0, 3.6, 4.8, 6.0]
    assert big['step_gauge'][1]['datums']['riser_heights'] == [1.5, 3.0, 6.0, 9.0, 12.0, 15.0]
    assert '16.5 mm deep and 54 mm wide' in big['step_gauge'][1]['geometry'] and '0.15' in big['step_gauge'][1]['print']
    assert [label for label, _ in big['fin_comb'][1]['inspect']][:2] == ['fin thickness 1.2', 'fin thickness 1.8']


def test_the_set_is_twenty_different_objects(draft):
    assert len(pm.MODELS) == 20 and len(draft) == 20
    assert len({spec['aspect'] for _, spec, _ in draft.values()}) == 20
    assert len({tuple(measured['box_mm']) for _, _, measured in draft.values()}) == 20


def test_every_object_is_one_printable_solid(draft):
    for name, (solid, spec, measured) in draft.items():
        assert measured['problems'] == [], name
        assert measured['unsupported_starts'] == [], name
        assert max(measured['box_mm']) <= pm.max_size(), name
        assert measured['box_min_mm'][2] == 0, name
        assert set(spec) == SPEC_KEYS, name
        assert spec['read'] and spec['features'], name
        assert all(nominal > 0 for _, nominal in spec['inspect']), name
        json.dumps(spec)                                                # the manifest must take it as it is


def test_only_the_objects_said_to_bridge_have_overhangs(draft):
    """Everything prints without supports; two objects carry a small overhang their print notes state."""
    allowed = {'through_block': 600.0, 'branch_tree': 250.0, 'ball_bar': 10.0}       # ball: facets of the draft
    for name, (_, _, measured) in draft.items():
        assert measured['overhang_beyond_45deg_mm2'] <= allowed.get(name, 1.0) * S ** 2, name


def test_a_part_that_starts_in_mid_air_is_found():
    """A bridge is printable, a bump hanging under it is not, however small its overhang area."""
    posts = [pm.box(4, 10, 20.1, x=-13, z=3.9), pm.box(4, 10, 20.1, x=13, z=3.9)]
    bridge = pm.union([pm.box(30, 10, 4), *posts, pm.box(30, 10, 4, z=23.9)])
    assert pm.unsupported_starts(bridge) == []
    hanging = bridge + pm.box(2, 2, 5.1, z=18.9)
    starts = pm.unsupported_starts(hanging)
    assert len(starts) == 1 and starts[0][0] == pytest.approx(19.0, abs=0.11) and starts[0][2] == pytest.approx(10.0, abs=0.2)      # to the posts
    assert any('mid-air' in problem for problem in pm.analyse(hanging)['problems'])
    rock = _mesh(pm.rock(DRAFT)[0])                                      # the control: filled straight down
    assert pm.unsupported_starts(pm.rock(DRAFT)[0], 0.12) == []
    leaning = (rock.face_normals[:, 2] < -0.2) & (rock.triangles_center[:, 2] > 1e-6)
    assert rock.area_faces[leaning].sum() < 0.01                         # only the flat underside looks down


def test_weld_removes_tiny_edges_and_refuses_to_change_the_shape():
    pm.set_quality(DRAFT)
    raw = pm.smooth_blob(DRAFT)[0]
    welded = pm.weld(raw)
    assert pm.analyse(raw)['shortest_edge_mm'] < pm.MIN_EDGE_MM <= pm.analyse(welded)['shortest_edge_mm']
    assert welded.genus() == raw.genus() and abs(welded.volume() - raw.volume()) < 0.01
    plain = pm.box(20, 20, 10)
    assert pm.weld(plain) is plain                                       # nothing close: untouched
    with pytest.raises(ValueError, match='close a hole'):
        pm.weld(plain - pm.cyl(0.0009, 12, z=-1))                         # a hole thinner than the weld distance


def test_building_twice_gives_the_same_mesh():
    pm.set_quality(DRAFT)
    for builder in (pm.rock, pm.smooth_blob, pm.branch_tree):
        a, b = pm.arrays(builder(DRAFT)[0]), pm.arrays(builder(DRAFT)[0])
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), builder.__name__


def test_balls_are_the_stated_spheres(fine):
    solid, spec, _ = fine['ball_bar']
    centres = _mesh(solid).triangles_center
    for f in spec['features']:
        d = np.linalg.norm(centres - np.array(f['centre_mm']), axis=1) - f['radius_mm']
        cap = d[(np.abs(d) < 0.5) & (centres[:, 2] > f['usable_above_z_mm'])]
        assert len(cap) > 5000 and np.abs(cap).max() < 0.02          # tessellation error far below any print
    a, b = (np.array(spec['features'][i]['centre_mm']) for i in (0, 1))
    assert spec['datums']['centre_distance_ab'] == pytest.approx(np.linalg.norm(a - b), abs=1e-3)


def test_datum_planes_exist_on_the_mesh(draft):
    for name, least in (('step_gauge', 30.0), ('angle_block', 500.0), ('keyed_prism', 1000.0), ('through_block', 500.0)):
        solid, spec, _ = draft[name]
        mesh = _mesh(solid)
        for f in spec['features']:
            if f['type'] == 'plane':
                assert _area_on_plane(mesh, f) > least, (name, f['name'])
    cup = draft['open_cup']
    for f in cup[1]['features'][:2]:                                     # floor and ledge inside the cup
        assert _area_on_plane(_mesh(cup[0]), f) > 150.0, f['name']


def test_volumes_follow_from_the_stated_dimensions(draft):
    """Exact solids: the volume computed from the datums is the volume of the mesh."""
    d = draft['step_gauge'][1]['datums']
    assert draft['step_gauge'][2]['volume_cm3'] == pytest.approx(d['tread_depth'] * d['width'] * sum(d['tread_heights']) / 1000, abs=2e-3)
    d = draft['keyed_prism'][1]['datums']
    hexagon = 2 * math.sqrt(3) * (d['across_flats'] / 2) ** 2
    key = d['key_width'] * d['key_depth'] * (d['height'] - d['key_from_z'])
    assert draft['keyed_prism'][2]['volume_cm3'] == pytest.approx((hexagon * d['height'] - key) / 1000, abs=2e-3)
    d = draft['wedge_slots'][1]['datums']
    slots = sum((d['width_narrow'] + d['width_wide']) / 2 * d['slot_length'] * depth for depth in d['depths'].values())
    assert draft['wedge_slots'][2]['volume_cm3'] == pytest.approx((math.prod(d['block']) - slots) / 1000, abs=2e-3)
    d = draft['fin_comb'][1]['datums']
    fins = sum(d['thicknesses']) * d['fin_length'] * d['fin_height']
    assert draft['fin_comb'][2]['volume_cm3'] == pytest.approx((math.prod(d['plate']) + fins) / 1000, abs=2e-3)
    for name, kind, length in (('ridge_fan', 'ridge', 'ridge_length'), ('groove_fan', 'groove', 'groove_length')):
        d = draft[name][1]['datums']
        wedges = sum(v['width'] * v.get('height', v.get('depth')) / 2 * d[length] for k, v in d.items() if k.startswith(kind + '_') and isinstance(v, dict))
        block = math.prod(d.get('plate') or d['block'])
        expect = block + wedges if kind == 'ridge' else block - wedges
        assert draft[name][2]['volume_cm3'] == pytest.approx(expect / 1000, abs=2e-3)


def test_ridges_and_grooves_have_the_stated_angles(draft):
    """The flanks, measured on the mesh: apex angle, apex position, heights on the layer grid."""
    for name, kind in (('ridge_fan', 'height'), ('groove_fan', 'depth')):
        solid, spec, _ = draft[name]
        mesh = _mesh(solid)
        for f in spec['features']:
            d = spec['datums'][f['name']]
            x, z = f['from_mm'][0], f['from_mm'][2]
            assert (d[kind] / pm.step()) == pytest.approx(round(d[kind] / pm.step()), abs=1e-6), f['name']
            flank = (np.abs(mesh.face_normals[:, 1]) < 1e-9) & (np.abs(mesh.face_normals[:, 0]) > 1e-3) \
                & (np.abs(mesh.face_normals[:, 2]) > 1e-3) & (np.abs(mesh.triangles_center[:, 0] - x) < d['width'] / 2)
            normals = np.unique(mesh.face_normals[flank].round(7), axis=0)
            assert len(normals) == 2, f['name']
            assert 180 - math.degrees(math.acos(normals[0] @ normals[1])) == pytest.approx(f['apex_angle_deg'], abs=1e-4), f['name']
            apex = mesh.vertices[(np.abs(mesh.vertices[:, 0] - x) < 1e-4) & (np.abs(mesh.vertices[:, 2] - z) < 1e-4)]
            assert len(apex) >= 2, f['name']                                    # both ends of the apex line are vertices
            flat = z - d[kind] if kind == 'height' else z + d[kind]             # the plate top, or the block top
            foot = mesh.vertices[(np.abs(mesh.vertices[:, 0] - x) < d['width'] / 2 + 1e-3) & (np.abs(mesh.vertices[:, 2] - flat) < 1e-6)]
            assert np.ptp(foot[:, 0]) == pytest.approx(d['width'], abs=1e-3), f['name']          # width where it meets the flat


def test_holes_reach_their_stated_depth(draft):
    solid, spec, _ = draft['hole_ladder']
    mesh = _mesh(solid)
    top = spec['datums']['block'][2]
    up = mesh.face_normals[:, 2] > 0.9999
    for f in spec['features']:
        near = np.linalg.norm(mesh.triangles_center[:, :2] - np.array(f['axis_mm']), axis=1) < f['diameter_mm'] / 2
        floor = up & near & (np.abs(mesh.triangles_center[:, 2] - (top - f['depth_mm'])) < 1e-3)
        assert mesh.area_faces[floor].sum() == pytest.approx(math.pi * f['diameter_mm'] ** 2 / 4, rel=0.06), f['name']      # draft polygons
        assert not (up & near & ~floor).any(), f['name']


def test_cup_walls_rim_and_rib_are_as_stated(fine):
    solid, spec, measured = fine['open_cup']
    d = spec['datums']
    away_from_rib = lambda p: p[:, 1] < -5.0 * S
    cone = spec['features'][3]
    for z, wall in ((40.0 * S, d['wall_above_ledge']), (12.0 * S, d['wall_below_ledge'])):
        r = _ring(solid, z, away_from_rib)
        assert r.max() - r.min() == pytest.approx(wall, abs=0.01)
        top_radius, top_height = cone['radius_at_height_mm']
        assert r.max() == pytest.approx(cone['radius_at_foot_mm'] + (top_radius - cone['radius_at_foot_mm']) * z / top_height, abs=0.01)
    assert d['outer_diameter_at_rim_cut_height'] == pytest.approx(2 * _ring(solid, d['rim_cut_height_on_axis'] - 8 * S, away_from_rib).max()
                                                                  + 2 * 8 * S * (top_radius - cone['radius_at_foot_mm']) / top_height, abs=0.01)
    assert d['rim_height_low_high'][1] == pytest.approx(measured['box_mm'][2], abs=1e-3)
    V = pm.arrays(solid)[0]
    rim = spec['features'][2]
    on_rim = V[np.abs(V @ np.array(rim['normal']) - rim['offset_mm']) < 1e-4]
    assert [on_rim[:, 2].min(), on_rim[:, 2].max()] == pytest.approx(d['rim_height_low_high'], abs=1e-3)
    rib = V[(np.abs(V[:, 2] - d['rib_top']) < 1e-4)]
    assert np.ptp(rib[:, 0]) == pytest.approx(d['rib_thickness'], abs=1e-4) and rib[:, 1].min() == pytest.approx(d['rib_from_axis'], abs=1e-4)


def test_shell_is_one_thickness_and_as_high_as_stated(fine):
    from scipy.spatial import cKDTree

    solid, spec, measured = fine['s_shell']
    d = spec['datums']
    outline = np.concatenate(solid.slice(20.0 * S).to_polygons())
    middle = outline[np.abs(outline[:, 0]) < d['span'] / 2 - 2.0 * S]
    centre = d['swing'] * np.sin(2 * math.pi * middle[:, 0] / d['span'])
    sides = [middle[middle[:, 1] > centre], middle[middle[:, 1] < centre]]
    across = cKDTree(sides[1]).query(sides[0][np.abs(sides[0][:, 0]) < d['span'] / 2 - 6.0 * S])[0]      # away from the cut-off ends
    assert across.min() == pytest.approx(d['wall'], abs=2e-3) and across.max() < d['wall'] + 0.01
    assert d['height_low_high'][1] == pytest.approx(measured['box_mm'][2], abs=1e-3)
    V = pm.arrays(solid)[0]
    top = spec['features'][0]
    on_top = V[np.abs(V @ np.array(top['normal']) - top['offset_mm']) < 1e-4]
    assert [on_top[:, 2].min(), on_top[:, 2].max()] == pytest.approx(d['height_low_high'], abs=1e-3)


def test_dent_region_holds_the_dent_and_nothing_outside_is_dented(fine):
    solid, spec, _ = fine['smooth_blob']
    V = pm.arrays(solid)[0]
    V = V[V[:, 2] > 1e-6]
    below = -pm.blob_body(V[:, 0], V[:, 1], V[:, 2])                    # how far inside the undented body
    ball = next(f for f in spec['features'] if f['name'] == 'dent')
    inside = np.linalg.norm(V - np.array(ball['centre_mm']), axis=1) < ball['radius_mm']
    dented = below > pm.DENT_MIN_MM
    assert dented.sum() > 5000 and not (dented & ~inside).any()
    assert np.abs(below[~inside]).max() < 0.03                           # outside: the undented surface, to the mesh pitch
    assert dented[inside].mean() > 0.8                                   # the ball is mostly dent
    assert below.max() == pytest.approx(spec['datums']['dent_depth_about'], abs=0.01)


def test_cap_underside_is_the_stated_cone(fine):
    solid, spec, _ = fine['undercut_cap']
    d = spec['datums']
    mesh = _mesh(solid)
    c = mesh.triangles_center
    under = (mesh.face_normals[:, 2] < -0.1) & (c[:, 2] > d['underside_from_z'] + 0.5 * S) & (c[:, 2] < d['rim_from_z'] - 0.5 * S)
    slope = np.degrees(np.arccos(-mesh.face_normals[under, 2]))             # of the surface, from horizontal
    assert under.sum() > 200 and slope.min() == pytest.approx(d['underside_slope_deg'][0], abs=0.05)
    assert slope.max() == pytest.approx(d['underside_slope_deg'][1], abs=0.05)
    cone = d['underside_from_z'] + np.hypot(c[under, 0] - d['cap_offset_x'], c[under, 1] / d['cap_squash_y']) - d['underside_start_radius']
    assert np.abs(cone - c[under, 2]).max() < 0.03                       # the law in datums['underside']
    rim = mesh.vertices[np.abs(mesh.vertices[:, 2] - d['rim_from_z']) < 1e-4]
    assert np.ptp(rim[:, 0]) == pytest.approx(d['cap_size'][0], abs=0.01) and np.ptp(rim[:, 1]) == pytest.approx(d['cap_size'][1], abs=0.01)


def test_ripple_follows_the_stated_law(fine):
    solid, spec, _ = fine['chirp_wall']
    V, _ = pm.arrays(solid)
    for f in spec['features']:
        side = V[(V[:, 2] == 0) & (V[:, 1] * f['outward'][1] > 0) & (np.abs(V[:, 0]) < 41.9 * S)]
        phase = pm.chirp_phase(side[:, 0], f['x0_mm'], f['span_mm'], f['wavelength_start_mm'], f['wavelength_end_mm'])
        ramp = np.clip(np.minimum(side[:, 0] - f['x0_mm'], f['x0_mm'] + f['span_mm'] - side[:, 0]) / f['taper_mm'], 0, 1)
        expect = f['amplitude_mm'] * (0.5 - 0.5 * np.cos(math.pi * ramp)) * np.sin(phase)
        offset = (side[:, 1] - f['mean_plane_y_mm']) * f['outward'][1]
        assert len(side) > 1000 and np.abs(offset - expect).max() < 1e-4
        assert np.abs(offset).max() == pytest.approx(f['amplitude_mm'], abs=0.01)


def test_tunnels_and_branch_tips_are_where_stated(draft):
    solid, spec, measured = draft['through_block']
    assert measured['genus'] == 5 and measured['box_mm'] == spec['datums']['block']
    across = np.concatenate(solid.slice(38.0 * S).to_polygons())               # above the horizontal holes: only the vertical one
    hole = spec['features'][0]
    r = np.linalg.norm(across - np.array(hole['through_mm']), axis=1)
    assert r.min() == pytest.approx(hole['diameter_mm'] / 2, rel=0.02)
    solid, spec, _ = draft['branch_tree']
    V = pm.arrays(solid)[0]
    for f in spec['features']:
        far = np.linalg.norm(V - np.array(f['centre_mm']), axis=1)
        assert (np.abs(far - f['radius_mm']) < 0.05).sum() > 20, f['name']      # the ball is there, with that centre and radius


def test_main_writes_the_set(tmp_path):
    import trimesh

    assert pm.main([str(tmp_path), '--quality', str(DRAFT), '--no-previews']) == 0
    manifest = json.loads((tmp_path / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['set'] == pm.SET_VERSION and [o['id'] for o in manifest['objects']] == list(range(1, 21))
    for o in manifest['objects']:
        stl, ref = trimesh.load(tmp_path / o['stl']), trimesh.load(tmp_path / o['reference'])
        assert stl.is_watertight and ref.is_watertight, o['name']
        assert np.allclose(stl.extents, o['measured']['box_mm'], atol=1e-2), o['name']
        assert np.allclose(ref.extents * 1000, stl.extents, atol=1e-2), o['name']       # the reference is in metres
    rows = list(csv.DictReader((tmp_path / 'inspection_sheet.csv').open(encoding='utf-8')))
    assert {r['object'] for r in rows} == {Path(o['stl']).stem for o in manifest['objects']}
    assert all(float(r['nominal_mm']) > 0 and r['measured_mm'] == '' for r in rows)

    # Rebuilding one object keeps the manifest true: same quality updates its entry, another quality is refused.
    with pytest.raises(SystemExit):
        pm.main([str(tmp_path), '--only', 'ball_bar', '--quality', '1'])
    before = {o['name']: o['stl_sha256'] for o in manifest['objects']}
    (tmp_path / 'stl' / '02_ball_bar.stl').write_bytes(b'damaged')
    assert pm.main([str(tmp_path), '--only', 'ball_bar', '--quality', str(DRAFT), '--no-previews']) == 0
    manifest = json.loads((tmp_path / 'manifest.json').read_text(encoding='utf-8'))
    assert {o['name']: o['stl_sha256'] for o in manifest['objects']} == before
    for o in manifest['objects']:
        assert hashlib.sha256((tmp_path / o['stl']).read_bytes()).hexdigest() == o['stl_sha256'], o['name']


def test_a_subset_in_an_empty_folder_gets_its_own_manifest(tmp_path):
    assert pm.main([str(tmp_path), '--only', 'step_gauge,fin_comb', '--quality', str(DRAFT)]) == 0
    manifest = json.loads((tmp_path / 'manifest.json').read_text(encoding='utf-8'))
    assert [o['name'] for o in manifest['objects']] == ['step_gauge', 'fin_comb']
    assert (tmp_path / 'contact_sheet.png').is_file() and (tmp_path / 'previews' / '09_fin_comb.png').is_file()
    assert len((tmp_path / 'inspection_sheet.csv').read_text(encoding='utf-8').splitlines()) > 10


def test_unknown_object_name_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        pm.main([str(tmp_path), '--only', 'no_such_object'])
