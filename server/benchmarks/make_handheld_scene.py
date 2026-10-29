"""Blender 5.2 handheld benchmark; metres, world/object +Z up, OpenCV camera.

blender -b --python-exit-code 1 --python make_handheld_scene.py -- RAW regrip
    [--variant 0] [--frames 450] [--size 1920x1440] [--depth-size 256x192]
    [--engine CYCLES|EEVEE] [--seed 0]
Then, in the server venv: python -m scanforge_server.handheld.synthetic pack RAW OUT

Writes synthetic.py's raw v1 contract, without requiring server packages inside
Blender. Constants are read as literals from that contract and bundle.py. Variants
0..99 are development; 100+ are held-out evaluation (see handheld_scenarios.json).
RGB uses 32 Cycles samples, fixed area lights, object-space nonperiodic noise,
no motion blur/DOF, and no denoising that could erase features. Object-index and
Z passes are unfiltered. EEVEE RGB uses a separate one-sample Cycles data pass,
because EEVEE does not supply IndexOB. Both use exactly the same scene/camera.

Blender 5.2 Cycles' perspective Z pass is already axial camera z (verified against
the world z=0 table). Convert invalid/infinite returns to 0; do NOT divide by ray
length a second time. A separate one-sample data render at the depth resolution
gives exact pixel-centre rays, with no interpolation across depth discontinuities.
Full target PLY is the evaluated, watertight Boolean union, never hidden/internal
overlap faces. hand.ply tags each articulated rigid part as a separate grip;
hand_poses.json gives its exact T_OH each frame, including release articulation.

450 frames = 2 s settle + 1 s upright + 12 s scan at 30 Hz. Short smoke clips
compress the first two phases, explicitly recorded in meta.json. At least 12
frames are required for a meaningful pre-event calibration and evaluation split.
Output must be empty; interrupted renders cannot accidentally be packed as complete.
render_times.json records every render and the actual device/settings.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import time
import zlib

import numpy as np


def _literals(path, names):
    """Read shared literals without importing cv2/scipy into Blender's Python."""
    result = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    result[target.id] = ast.literal_eval(node.value)
    if set(result) != set(names):
        raise RuntimeError(f"Contract constants changed in {path}: expected {names}")
    return result


HH = Path(__file__).resolve().parents[1] / "scanforge_server" / "handheld"
globals().update(_literals(HH / "synthetic.py", ("SCENARIOS", "AMBIGUOUS", "EVENTS")))
R_CAM_FROM_DEVICE = _literals(HH / "bundle.py", ("R_CAM_FROM_DEVICE",))["R_CAM_FROM_DEVICE"]


def _standalone(path, name):
    """Load a stdlib-only server module by path (Blender has no server packages)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Protocol v3 calibration/evaluation split, shared with the benchmark's recompute path.
FRAME_SPLIT = _standalone(HH / "evaluation_frames.py", "scanforge_evaluation_frames")


def transform(t=(0, 0, 0), rx=0, ry=0, rz=0):
    x, y, z = np.radians([rx, ry, rz])
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    out = np.eye(4)
    out[:3, :3] = (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @
                  np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @
                  np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))
    out[:3, 3] = t
    return out


def ramp(u, a, b):
    x = np.clip((u-a)/(b-a), 0, 1)
    return float(x*x*(3-2*x))


def variant_factors(variant, seed):
    if variant < 0:
        raise ValueError("variant must be non-negative")
    heldout, k = variant >= 100, variant % 100
    return {
        "object": {"family": "chamfered_flask" if heldout else "keyed_block",
                   "half": [.043 + .002*(k % 3) + .006*heldout,
                            .030 + .002*(k % 4), .060 + .003*(k % 5) + .009*heldout]},
        "material": {"seed": seed + 7919*variant, "scale": 155 if heldout else 115,
                     "palette": "ochre" if heldout else "blue"},
        "distractor": {"scale": .89 if heldout else 1.08, "yaw": 39 if heldout else -23,
                       "texture_seed": seed + 37 + 7907*variant},
        "motion": {"amplitude": 1.13 + .02*k if heldout else 1.0 + .02*k,
                   "orbit_height": 24 if heldout else 15, "distance": .36 if heldout else .34},
        "lighting": {"azimuth": 43 + k if heldout else -12 + k,
                     "energy": [24, 13] if heldout else [30, 19],
                     "color": [.88, .94, 1] if heldout else [1, .94, .87]},
    }


def schedule(scenario, frames):
    """Freeze all alignment/evaluation ids before any render or backend runs."""
    if scenario not in SCENARIOS or frames < 12:
        raise ValueError("known scenario and at least 12 frames required")
    settle, upright = min(60, max(1, frames//5)), min(30, max(1, frames//10))
    start = settle + upright
    us = np.zeros(frames)
    us[start:] = np.linspace(0, 1, frames-start)
    events = []
    for name, a, b in EVENTS.get(scenario, []):
        first = start + int(math.ceil(a*(frames-start-1)))
        last = max(first, start + int(math.floor(b*(frames-start-1))))
        events.append({"name": name, "frames": [first, last],
                       "observability": "ambiguous" if scenario in AMBIGUOUS else "connectable"})
    # Whole scan without transitions, strictly pre-event with them (evaluation_frames.py).
    split = FRAME_SPLIT.split(range(start, frames), events, pre_scan_ids=range(start))
    calibration = split["calibration_frames"]
    for e in events:
        e["calibration_frames"] = calibration.copy()
    return {"u": us.tolist(), "scan_start": start, "settle": settle,
            "calibration_frames": calibration, "eval_frames": split["eval_frames"],
            "calibration_rule": FRAME_SPLIT.RULE, "events": events,
            "phases": [{"name": name, "t0": 1000+(a-.5)/30, "t1": 1000+(b-.5)/30}
                       for name, a, b in [("settle", 0, settle), ("upright", settle, start), ("scan", start, frames)]]}


def look_at(position, target, roll=0):
    z = np.asarray(target)-position
    z /= np.linalg.norm(z)
    z_dev = -z
    y_dev = np.array([0., 0., 1.])-z_dev[2]*z_dev
    y_dev /= np.linalg.norm(y_dev)
    x_dev = np.cross(y_dev, z_dev)
    WD = np.column_stack((x_dev, y_dev, z_dev)) @ transform(rz=roll)[:3, :3]
    out = np.eye(4)
    out[:3, :3] = WD @ np.asarray(R_CAM_FROM_DEVICE["back"]).T
    out[:3, 3] = position
    return out


def state(scenario, u, factors):
    """Deterministic independent object/camera trajectories; no renderer dependency."""
    hx, hy, hz = factors["object"]["half"]
    amp = factors["motion"]["amplitude"]
    az, el, dist = -90., factors["motion"]["orbit_height"], factors["motion"]["distance"]
    yaw, tilt, height = 0., 0., .19
    hands = {"below": 0.0}  # outward separation; zero = rigid contact
    if scenario in ("turntable_hand", "both", "clutter"):
        yaw = {"turntable_hand": 360, "both": 210, "clutter": 270}[scenario]*u
        tilt = 18*math.sin(2*math.pi*u)*amp
        if scenario == "both":
            az -= 65*u*amp
            el += 15*u
        elif scenario == "clutter":
            az += 15*math.sin(2*math.pi*u)*amp
    elif scenario == "camera_orbit":
        az += 360*u
        el += 20*math.sin(math.pi*u)*amp
        height, hands = hz, {}
    elif scenario == "regrip":
        yaw = 145*ramp(u, 0, .4)-125*ramp(u, .6, 1)
        tilt = -45*math.sin(math.pi*ramp(u, .6, 1))*amp
        hands = {}
        if u <= .6:
            hands["below"] = .24*ramp(u, .5, .6)
        if u >= .4:
            hands["side"] = .24*(1-ramp(u, .4, .5))
    elif scenario in ("setdown", "release_recontact", "support_contact"):
        support = scenario == "support_contact"
        height += (hz-.19)*(ramp(u, .25 if support else .2, .4 if support else .3)-ramp(u, .65 if support else .7, .85 if support else .8))
        yaw = 35*u if support else 100*ramp(u, 0, .2)+100*ramp(u, .8, 1)
        hands = {"back": 0} if support else {}
        if not support:
            if u <= .4:
                hands["back"] = .24*ramp(u, .3, .4)
            if u >= .6:
                hands["side"] = .24*(1-ramp(u, .6, .7))
            az += (80 if scenario == "setdown" else 25)*ramp(u, .35, .65)*amp
    elif scenario == "underside":
        yaw, tilt, el, hands = 40*u, -115*ramp(u, .35, .75), 5, {"side": 0}
    elif scenario in ("feature_covered", "locally_symmetric"):
        yaw = 25*u if scenario == "feature_covered" else 180*ramp(u, .3, .6)
        if scenario == "feature_covered" and .3 <= u <= .8:
            hands["feature"] = 0
    elif scenario in ("same_depth_distractor", "foreground_crossing", "exit_reentry"):
        yaw = 60*u*amp
    elif scenario != "co_motion":
        raise ValueError(scenario)
    WO = transform((0, 0, height), rx=tilt, rz=yaw)
    target = WO[:3, 3].copy()
    az, el = math.radians(az), math.radians(el)
    pos = target + dist*np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])
    WC = look_at(pos, target)
    # Native landscape pixels while CoreMotion's device y axis is portrait-ish.
    # R_WD = R_WC R_CD; rotating the image again would violate the bundle contract.
    lateral = np.cross(WC[:3, 2], [0, 0, 1])
    lateral /= np.linalg.norm(lateral)
    distractor = transform((.16, .05, hz), rz=factors["distractor"]["yaw"])
    if scenario == "same_depth_distractor":
        distractor[:3, 3] = target + lateral*(.115 + .025*math.cos(2*math.pi*u))
    occluder = None
    if scenario in ("clutter", "foreground_crossing") and .35 <= u <= .65:
        occluder = transform(pos+.5*(target-pos)+lateral*((u-.5)/.15)*.17)
    if scenario == "exit_reentry":
        WO[:3, 3] += lateral*.55*(ramp(u, .25, .4)-ramp(u, .6, .8))
    if scenario == "co_motion":
        shared = transform((.05*math.sin(math.pi*u), .025*u, .02*u), rz=110*u*amp)
        WO, WC = shared @ WO, shared @ WC
    return {"T_WO": WO, "T_WC": WC, "T_CO": np.linalg.inv(WC) @ WO,
            "hands": hands, "distractor": distractor, "occluder": occluder}


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def png_labels(path, array):
    """Lossless uint8 grayscale, without color management or a Pillow dependency."""
    h, w = array.shape
    def chunk(kind, data):
        return struct.pack(">I", len(data))+kind+data+struct.pack(">I", zlib.crc32(kind+data) & 0xffffffff)
    scanlines = b"".join(b"\0"+row.tobytes() for row in array.astype(np.uint8))
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))+
                     chunk(b"IDAT", zlib.compress(scanlines))+chunk(b"IEND", b""))


def mesh_data(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ev.to_mesh()
    mesh.calc_loop_triangles()
    v = np.array([tuple(p.co) for p in mesh.vertices])
    f = np.array([tuple(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
    ev.to_mesh_clear()
    return v, f


def ply_write(path, vertices, faces, grips=None):
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n"
              "property float x\nproperty float y\nproperty float z\n")
    if grips is not None:
        header += "property int grip\n"
    header += f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    with path.open("wb") as stream:
        stream.write(header.encode())
        if grips is None:
            stream.write(np.asarray(vertices, dtype="<f4").tobytes())
        else:
            rows = np.empty(len(vertices), dtype=[("xyz", "<f4", 3), ("grip", "<i4")])
            rows["xyz"], rows["grip"] = vertices, grips
            stream.write(rows.tobytes())
        fs = np.empty(len(faces), dtype=[("n", "u1"), ("v", "<i4", 3)])
        fs["n"], fs["v"] = 3, faces
        stream.write(fs.tobytes())


def material(name, color, seed=0, scale=100, textured=True):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, links = m.node_tree.nodes, m.node_tree.links
    bs = n["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (*color, 1)
    bs.inputs["Roughness"].default_value = .83
    if textured:
        coord = n.new("ShaderNodeTexCoord")
        noise = n.new("ShaderNodeTexNoise")
        noise.noise_dimensions = "4D"
        noise.inputs["W"].default_value = seed*.173+2.1
        noise.inputs["Scale"].default_value = scale
        noise.inputs["Detail"].default_value = 5
        rampnode = n.new("ShaderNodeValToRGB")
        rampnode.color_ramp.elements[0].position = .32
        rampnode.color_ramp.elements[0].color = (*(np.array(color)*.13), 1)
        rampnode.color_ramp.elements[1].position = .67
        rampnode.color_ramp.elements[1].color = (*(np.array(color)*.4+.6), 1)
        mid = rampnode.color_ramp.elements.new(.50)
        mid.color = (*color, 1)
        links.new(coord.outputs["Object"], noise.inputs["Vector"])
        links.new(noise.outputs["Fac"], rampnode.inputs["Fac"])
        links.new(rampnode.outputs["Color"], bs.inputs["Base Color"])
    return m


def primitive(name, shape, half, mat, label, location=(0, 0, 0), bevel=0):
    if shape == "box":
        bpy.ops.mesh.primitive_cube_add(size=2)
    elif shape == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=1, depth=2)
    else:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=1)
    obj = bpy.context.object
    obj.name, obj.scale = name, half
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.location = location
    if bevel:
        mod = obj.modifiers.new("rounded matte edges", "BEVEL")
        mod.width, mod.segments = bevel, 3
        bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.pass_index = label
    obj.data.materials.append(mat)
    return obj


def target_mesh(factors, scenario, mat):
    half = factors["object"]["half"]
    keyed = scenario in ("feature_covered", "locally_symmetric")
    shape = "cylinder" if keyed or factors["object"]["family"] == "chamfered_flask" else "box"
    dims = (half[0], half[0] if keyed else half[1], half[2])
    bodymat = material("ambiguous uniform body", (.15, .28, .5), textured=False) if keyed else mat
    obj = primitive("target", shape, dims, bodymat, 1, bevel=.002)
    # A protruding textured key, Boolean-unioned so PLY contains no internal faces.
    tab = primitive("distinctive key", "box", (.014, .013, .015), mat, 1,
                    (half[0]*.22, -dims[1]-.006, half[2]*.45), bevel=.0015)
    union = obj.modifiers.new("external surface union", "BOOLEAN")
    union.operation, union.solver, union.object = "UNION", "EXACT", tab
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=union.name)
    bpy.data.objects.remove(tab, do_unlink=True)
    return obj, dims


def hand_parts(half, mat):
    """Each phalanx is a rigid part; exact per-part poses also describe open hands."""
    hx, hy, hz = half
    contacts = {"below": transform((0, 0, -hz)), "side": transform((hx, 0, 0), ry=-90),
                "back": transform((0, hy, 0), rx=90),
                "feature": transform((hx*.22, -hy-.026, hz*.45), rx=-90)}
    parts = []
    for grip, contact in contacts.items():
        shape = [("palm", (.038, .028, .018), (0, 0, -.018))]
        if grip == "feature":
            shape = [("covering palm", (.037, .042, .016), (0, 0, -.002))]
        else:
            for j in range(4):
                x = (j-1.5)*.018
                shape.extend([(f"finger{j} proximal", (.007, .008, .020), (x, -hy-.007, .004)),
                              (f"finger{j} distal", (.007, .011, .013), (x, -hy+.001, .031))])
            shape.append(("thumb", (.012, .022, .012), (.040, .012, .005)))
        for name, dims, pos in shape:
            obj = primitive(f"{grip}/{name}", "sphere", dims, mat, 2)
            parts.append({"obj": obj, "grip_name": grip, "grip": len(parts), "name": name,
                          "contact": contact, "local": transform(pos), "base": contact @ transform(pos)})
    return parts


def configure_renderer(scene, out, width, height):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = .04
    scene.cycles.max_bounces = 4
    scene.render.use_persistent_data = True
    device = "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                device = kind+":"+",".join(d.name for d in prefs.devices if d.use)
                break
        except (TypeError, RuntimeError):
            continue
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.render.use_compositing = True
    scene.render.fps = 30
    scene.view_settings.view_transform = "Standard"
    layer = scene.view_layers[0]
    layer.use_pass_z = True
    layer.use_pass_object_index = True
    tree = bpy.data.node_groups.new("Raw data export", "CompositorNodeTree")
    scene.compositing_node_group = tree
    rl = tree.nodes.new("CompositorNodeRLayers")
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    tree.links.new(rl.outputs["Image"], tree.nodes.new("NodeGroupOutput").inputs["Image"])
    file_node = tree.nodes.new("CompositorNodeOutputFile")
    file_node.directory = str(out / "_passes")
    file_node.file_name = ""
    file_node.format.media_type = "IMAGE"
    file_node.format.file_format = "OPEN_EXR"
    file_node.format.color_depth = "32"
    file_node.format.color_mode = "BW"
    file_node.save_as_render = False
    for source, name in (("Depth", "range"), ("Object Index", "index")):
        file_node.file_output_items.new("FLOAT", name)
        tree.links.new(rl.outputs[source], file_node.inputs[name])
    return device, file_node


def exr_read(path):
    image = bpy.data.images.load(str(path), check_existing=False)
    w, h = image.size
    pixels = np.empty(w*h*image.channels, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    result = pixels.reshape(h, w, image.channels)[::-1, :, 0].copy()
    bpy.data.images.remove(image)
    return result


def render(args):
    global bpy, Matrix
    import bpy
    from mathutils import Matrix

    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output must be empty: {out}")
    timeline = schedule(args.scenario, args.frames)
    factors = variant_factors(args.variant, args.seed)
    for sub in ("rgb", "depth", "labels", "_passes"):
        (out/sub).mkdir(parents=True, exist_ok=True)
    # Commit the frozen schedule separately; meta.json exists only after every frame succeeds.
    json_write(out / "schedule.json", timeline)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    w, h = args.size
    dw, dh = args.depth_size
    f = w/(2*math.tan(math.radians(65)/2))
    K = np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1.]])
    palette = (.13, .35, .78) if factors["material"]["palette"] == "blue" else (.72, .34, .06)
    targetmat = material("target nonrepeating pigment", palette, factors["material"]["seed"], factors["material"]["scale"])
    target, half = target_mesh(factors, args.scenario, targetmat)
    bpy.context.view_layer.update()
    ply_write(out / "object.ply", *mesh_data(target))
    d = target.copy()
    d.data = target.data.copy()
    scene.collection.objects.link(d)
    d.name, d.pass_index = "similar distractor", 3
    d.data.materials.clear()
    dmat = material("similar but different pigment", tuple(np.array(palette)*.9+.03), factors["distractor"]["texture_seed"], 97)
    d.data.materials.append(dmat)
    for polygon in d.data.polygons:
        polygon.material_index = 0
    handmat = material("conspicuous magenta hand proxy", (.82, .008, .68), textured=False)
    parts = hand_parts(half, handmat)
    used_names = {name for u in timeline["u"] for name in state(args.scenario, u, factors)["hands"]}
    for part in parts:
        if part["grip_name"] not in used_names:
            bpy.data.objects.remove(part["obj"], do_unlink=True)
    parts = [part for part in parts if part["grip_name"] in used_names]
    tablemat = material("table wood mottling", (.34, .18, .075), 7, 25)
    # Top face exactly z=0, also an independent depth-conversion calibration plane.
    primitive("table", "box", (1.2, 1.2, .025), tablemat, 5, (0, 0, -.025))
    rng = np.random.default_rng(args.seed+args.variant*311)
    for i in range(9):
        angle = i*2*math.pi/9
        pos = (.42*math.cos(angle), .42*math.sin(angle), .025+.008*(i % 3))
        primitive(f"background clutter {i}", "cylinder" if i % 2 else "box", (.025, .035, pos[2]),
                  material(f"clutter {i}", tuple(rng.uniform(.1, .65, 3)), i+args.variant, 70), 0, pos, bevel=.002)
    occluder = primitive("passing bottle", "cylinder", (.024, .024, .13),
                         material("passing ochre bottle", (.7, .22, .03), 42, 80), 4)
    scene.world = bpy.data.worlds.new("fixed diffuse room")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = .3
    rot = transform(rz=factors["lighting"]["azimuth"])[:3, :3]
    for pos, energy in zip(((.65, -.65, 1.15), (-.65, .4, .95)), factors["lighting"]["energy"]):
        bpy.ops.object.light_add(type="AREA", location=rot @ pos)
        light = bpy.context.object
        light.data.energy, light.data.size = energy, .7
        light.data.color = factors["lighting"]["color"]
        from mathutils import Vector
        light.rotation_euler = (Vector((0, 0, .15))-light.location).to_track_quat("-Z", "Y").to_euler()
    cam_data = bpy.data.cameras.new("native landscape camera")
    cam_data.sensor_fit, cam_data.sensor_width = "HORIZONTAL", 36
    cam_data.lens = f/w*36
    cam_data.clip_start, cam_data.clip_end = .01, 10
    cam = bpy.data.objects.new("camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    device, output_node = configure_renderer(scene, out, w, h)
    poses, frames, hands_out, times = [], [], [], []
    grips_used, grips_attached = {}, {}
    vv, ff, gg, offset = [], [], [], 0
    for part in parts:
        v, faces = mesh_data(part["obj"])
        base = part["base"]
        vv.append(v @ base[:3, :3].T+base[:3, 3])
        ff.append(faces+offset)
        gg.extend([part["grip"]]*len(v))
        offset += len(v)
    if parts:
        ply_write(out / "hand.ply", np.concatenate(vv), np.concatenate(ff), np.array(gg))
    start_time = time.perf_counter()
    seed = None
    for i, u in enumerate(timeline["u"]):
        st = state(args.scenario, u, factors)
        WO, WC = st["T_WO"], st["T_WC"]
        target.matrix_world = Matrix(WO)
        cam.matrix_world = Matrix(WC @ np.diag([1, -1, -1, 1]))
        d.matrix_world = Matrix(st["distractor"] @ np.diag([factors["distractor"]["scale"]]*3+[1]))
        occluder.hide_render = st["occluder"] is None
        if st["occluder"] is not None:
            occluder.matrix_world = Matrix(st["occluder"])
        hand_records = []
        for part in parts:
            separation = st["hands"].get(part["grip_name"])
            part["obj"].hide_render = separation is None
            if separation is None:
                continue
            opening = min(1., separation/.08)
            articulate = transform(rx=35*opening if part["name"] != "palm" else 0)
            OH = part["contact"] @ transform((0, 0, -separation)) @ articulate @ part["local"]
            part["obj"].matrix_world = Matrix(WO @ OH)
            gid = part["grip"]
            grips_used.setdefault(gid, []).append(i)
            if separation == 0:
                grips_attached.setdefault(gid, []).append(i)
            hand_records.append({"hand": part["obj"].name, "grip": gid, "T_OH": OH.ravel().tolist()})
        bpy.context.view_layer.update()
        scene.frame_set(i)
        scene.cycles.seed = args.seed+i
        scene.render.filepath = str(out / "rgb" / f"f_{i:06d}.png")
        tick = time.perf_counter()
        scene.render.resolution_x, scene.render.resolution_y = w, h
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 32
        scene.cycles.use_adaptive_sampling = True
        output_node.mute = False
        if args.engine == "EEVEE":
            scene.render.engine = "CYCLES"  # real object-index pass
            scene.cycles.samples = 1
            scene.cycles.use_adaptive_sampling = False
            output_node.mute = False
            bpy.ops.render.render(write_still=False)
            output_node.mute = True
            scene.render.engine = "BLENDER_EEVEE"
            bpy.ops.render.render(write_still=True)
        else:
            bpy.ops.render.render(write_still=True)
        labels = np.rint(exr_read(out / "_passes" / "index.exr")).astype(np.uint8)
        if labels.shape != (h, w) or not np.isin(labels, range(6)).all():
            raise RuntimeError("Invalid object-index pass")
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.cycles.use_adaptive_sampling = False
        scene.render.resolution_x, scene.render.resolution_y = dw, dh
        aspect = (dw/w)/(dh/h)
        scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = max(1, 1/aspect), max(1, aspect)
        output_node.mute = False
        bpy.ops.render.render(write_still=False)
        depth_pass = exr_read(out / "_passes" / "range.exr")
        z = np.where(np.isfinite(depth_pass) & (depth_pass < 10) & (depth_pass > 0), depth_pass, 0)
        np.save(out / "depth" / f"f_{i:06d}.npy", z.astype(np.float32))
        elapsed = time.perf_counter()-tick
        times.append(elapsed)
        png_labels(out / "labels" / f"f_{i:06d}.png", labels)
        ys, xs = np.nonzero(labels == 1)
        roi = [float(xs.min()/w), float(ys.min()/h), float((xs.max()+1)/w), float((ys.max()+1)/h)] if len(xs) else None
        if i == timeline["settle"]//2:
            if len(xs) == 0:
                raise RuntimeError("Target is invisible in tap frame")
            # Pick the target pixel nearest its visible centroid, no labels guessed from geometry.
            j = np.argmin((xs-xs.mean())**2+(ys-ys.mean())**2)
            seed = {"frame_id": i, "x": float((xs[j]+.5)/w), "y": float((ys[j]+.5)/h)}
        WD = WC[:3, :3] @ np.array(R_CAM_FROM_DEVICE["back"])
        q = Matrix(WD).to_quaternion()
        frames.append({"id": i, "t": 1000+i/30, "gravity_dev": (WD.T @ [0, 0, -1]).tolist(),
                       "attitude": [q.x, q.y, q.z, q.w], "roi": roi})
        poses.append({"id": i, **{k: st[k].ravel().tolist() for k in ("T_CO", "T_WC", "T_WO")}})
        hands_out.append({"id": i, "hands": hand_records})
        json_write(out / "render_times.json", {"engine": args.engine, "data_engine": "CYCLES", "device": device,
                   "rgb_size": [w, h], "samples": 32 if args.engine == "CYCLES" else "EEVEE default",
                   "depth_samples": 1, "seconds_per_frame": times,
                   "mean_seconds_per_frame": float(np.mean(times)), "wall_seconds": time.perf_counter()-start_time})
        print(f"HANDHELD frame {i+1}/{args.frames}: {elapsed:.3f}s", flush=True)
    grips = []
    for part in parts:
        gid = part["grip"]
        if gid in grips_used:
            ids = grips_attached.get(gid, grips_used[gid])
            grips.append({"grip": gid, "hand": part["obj"].name, "name": part["grip_name"],
                          "frames": [min(ids), max(ids)], "T_OH": part["base"].ravel().tolist()})
    meta = {"format": "scanforge-synthetic-raw", "version": 1, "generator": "Blender "+bpy.app.version_string,
            "scenario": args.scenario, "object": factors["object"]["family"]+f"_{args.variant}",
            "prompt": "the textured asymmetric object", "fps": 30., "rgb_size": [w, h], "depth_size": [dw, dh],
            "K": K.ravel().tolist(), "camera_position": "back", "mirrored": False,
            "seed": seed, "phases": timeline["phases"], "calibration_frames": timeline["calibration_frames"],
            "eval_frames": timeline["eval_frames"], "events": timeline["events"], "up_O": [0., 0., 1.],
            "connectable": args.scenario not in AMBIGUOUS,
            "observability": "ambiguous" if args.scenario in AMBIGUOUS else "connectable",
            "split": "eval" if args.variant >= 100 else "dev", "variant": args.variant,
            "variant_factors": factors, "grips": grips, "frames": frames,
            "depth_sampling": {"method": "native depth-grid Cycles axial Z pass", "invalid": 0,
                               "intrinsics": "pixel-centre scaled RGB K"},
            "shortened_phases": args.frames < 300}
    json_write(out / "poses.json", {"frames": poses})
    json_write(out / "hand_poses.json", {"frames": hands_out})
    # Last: the packer cannot mistake a partially rendered directory for a complete raw scene.
    json_write(out / "meta.json", meta)
    for path in (out / "_passes").glob("*.exr"):
        path.unlink()
    (out / "_passes").rmdir()
    print(f"DONE {args.frames} frames, {np.mean(times):.3f} s/frame, {device}", flush=True)


def size(value):
    try:
        w, h = (int(x) for x in value.lower().split("x"))
        if min(w, h) < 2:
            raise ValueError
        return w, h
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected WxH, both >=2") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("--variant", type=int, default=0)
    parser.add_argument("--frames", type=int, default=450)
    parser.add_argument("--size", type=size, default=(1920, 1440))
    parser.add_argument("--depth-size", type=size, default=(256, 192))
    parser.add_argument("--engine", choices=("EEVEE", "CYCLES"), default="CYCLES")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if any(v % 2 for v in args.size):
        parser.error("RGB dimensions must be even for the packer's HEVC yuv420")
    if args.seed < 0 or args.variant < 0:
        parser.error("seed and variant must be non-negative")
    render(args)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
