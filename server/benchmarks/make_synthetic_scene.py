"""Blender script: photorealistic tabletop benchmark with exact ground truth.

    blender -b --python make_synthetic_scene.py -- <out_dir> <scale_sheet_png> [n_views] [width]

Scene (metres, Z up): textured table, a blue speckled mug with a handle (the target), an orange
ball and a green box (distractors), and the ScanForge ArUco scale sheet lying flat. Cameras orbit
the mug at three heights like a person walking around a table.

Outputs: images/*.jpg, cameras.json (camera-to-world 4x4, Blender/ARKit convention: camera looks
down -Z, +Y up), gt_mug.ply (watertight target surface in world metres), gt_info.json.
"""
import json
import math
import os
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = argv[0] if argv else "synth"
SHEET_PNG = argv[1] if len(argv) > 1 else "scanforge-scale-sheet.png"
N_VIEWS = int(argv[2]) if len(argv) > 2 else 60
WIDTH = int(argv[3]) if len(argv) > 3 else 2016
HEIGHT = WIDTH * 3 // 4
os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- reset
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"


def speckle_material(name, c1, c2, c3, scale=70.0, rough=0.65):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 12.0
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = scale * 0.6
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "FLOAT"
    mix.inputs["Factor"].default_value = 0.5
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.38, (*c1, 1)
    els[1].position, els[1].color = 0.62, (*c3, 1)
    mid = els.new(0.5)
    mid.color = (*c2, 1)
    nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(coord.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mix.inputs[2])
    nt.links.new(vor.outputs["Distance"], mix.inputs[3])
    nt.links.new(mix.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def add(obj, mat):
    obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------- table
bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, 0))
table = bpy.context.object
table.scale = (1.6, 1.2, 1)
add(table, speckle_material("table", (0.25, 0.14, 0.07), (0.55, 0.36, 0.2), (0.85, 0.7, 0.5), scale=25.0))

# ---------------------------------------------------------------- scale sheet (A4, 210x297 mm)
bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.0004))
sheet = bpy.context.object
sheet.scale = (0.210, 0.297, 1)
sheet.rotation_euler = (0, 0, math.radians(12))
sheet.location = (0.17, -0.07, 0.0004)
smat = bpy.data.materials.new("sheet")
smat.use_nodes = True
img = bpy.data.images.load(os.path.abspath(SHEET_PNG))
tex = smat.node_tree.nodes.new("ShaderNodeTexImage")
tex.image = img
tex.interpolation = "Cubic"
sb = smat.node_tree.nodes["Principled BSDF"]
sb.inputs["Roughness"].default_value = 0.8
smat.node_tree.links.new(tex.outputs["Color"], sb.inputs["Base Color"])
sheet.data.materials.append(smat)

# ---------------------------------------------------------------- mug (target)
R, H = 0.040, 0.095
bpy.ops.mesh.primitive_cylinder_add(vertices=128, radius=R, depth=H, location=(0, 0, H / 2))
mug = bpy.context.object
bpy.ops.mesh.primitive_torus_add(major_radius=0.026, minor_radius=0.0075, major_segments=96, minor_segments=32,
                                 location=(R + 0.012, 0, H * 0.52), rotation=(math.radians(90), 0, 0))
handle = bpy.context.object
boolean = mug.modifiers.new("union", "BOOLEAN")
boolean.operation = "UNION"
boolean.object = handle
boolean.solver = "EXACT"
bpy.context.view_layer.objects.active = mug
bpy.ops.object.modifier_apply(modifier="union")
bpy.data.objects.remove(handle, do_unlink=True)
mug.data.materials.clear()  # the boolean leaves an empty slot that would render white
add(mug, speckle_material("mug", (0.01, 0.04, 0.22), (0.1, 0.3, 0.75), (0.6, 0.75, 1.0), scale=140.0, rough=0.55))

# ---------------------------------------------------------------- distractors
bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=0.035, location=(-0.13, 0.09, 0.035))
add(bpy.context.object, speckle_material("ball", (0.6, 0.18, 0.02), (0.95, 0.5, 0.1), (1.0, 0.85, 0.5), scale=60.0))
bpy.ops.mesh.primitive_cube_add(size=0.06, location=(-0.06, -0.17, 0.03), rotation=(0, 0, math.radians(30)))
add(bpy.context.object, speckle_material("box", (0.05, 0.3, 0.08), (0.2, 0.6, 0.25), (0.8, 0.95, 0.7), scale=50.0))

# ---------------------------------------------------------------- lighting
world = bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.8, 0.82, 0.85, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35
for loc, energy in (((0.8, -0.6, 1.4), 30), ((-0.9, 0.5, 1.2), 20)):
    bpy.ops.object.light_add(type="AREA", location=loc)
    light = bpy.context.object
    light.data.size = 1.2
    light.data.energy = energy
    direction = Vector((0, 0, 0.05)) - light.location
    light.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

# ---------------------------------------------------------------- render settings
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for dev_type in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = dev_type
        prefs.get_devices()
        if any(d.type == dev_type for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == dev_type
            scene.cycles.device = "GPU"
            break
    except TypeError:
        continue
scene.cycles.samples = 96
scene.cycles.use_denoising = True
scene.render.resolution_x = WIDTH
scene.render.resolution_y = HEIGHT
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = 95
scene.view_settings.view_transform = "Standard"

cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 26.0
cam_data.sensor_fit = "HORIZONTAL"
cam_data.sensor_width = 36.0
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

target = Vector((0.0, 0.0, 0.05))
rings = [(18, 0.30), (38, 0.32), (62, 0.30)]
per_ring = [N_VIEWS * 2 // 5, N_VIEWS * 2 // 5, N_VIEWS - 2 * (N_VIEWS * 2 // 5)]
cameras = []
k = 0
for (elev, radius), n in zip(rings, per_ring):
    for j in range(n):
        az = 2 * math.pi * j / n + rng.normal(0, 0.03) + elev * 0.01
        e = math.radians(elev + rng.normal(0, 2))
        r = radius * (1 + rng.normal(0, 0.03))
        pos = target + Vector((r * math.cos(e) * math.cos(az), r * math.cos(e) * math.sin(az), r * math.sin(e)))
        cam.location = pos
        look = target + Vector(rng.normal(0, 0.01, 3))
        cam.rotation_euler = (look - pos).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        name = f"img_{k:03d}.jpg"
        scene.render.filepath = os.path.join(OUT, "images", name)
        bpy.ops.render.render(write_still=True)
        M = cam.matrix_world
        cameras.append({"name": name, "camera_to_world": [list(row) for row in M]})
        k += 1

fx = cam_data.lens / cam_data.sensor_width * WIDTH
with open(os.path.join(OUT, "cameras.json"), "w") as f:
    json.dump({"width": WIDTH, "height": HEIGHT, "fx": fx, "fy": fx, "cx": WIDTH / 2, "cy": HEIGHT / 2,
               "convention": "camera looks -Z, +Y up (Blender/ARKit), world Z up, metres",
               "cameras": cameras}, f, indent=1)

# ---------------------------------------------------------------- ground truth
deps = bpy.context.evaluated_depsgraph_get()
ev = mug.evaluated_get(deps)
mesh = ev.to_mesh()
mesh.calc_loop_triangles()
V = np.array([(mug.matrix_world @ v.co)[:] for v in mesh.vertices], dtype=np.float32)
F = np.array([t.vertices[:] for t in mesh.loop_triangles], dtype=np.int32)
with open(os.path.join(OUT, "gt_mug.ply"), "wb") as f:
    f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\n"
            f"property float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n".encode())
    f.write(V.astype("<f4").tobytes())
    for tri in F:
        f.write(np.uint8(3).tobytes() + tri.astype("<i4").tobytes())

# marker corners in world coordinates (sheet layout is in mm from the page's top-left corner)
layout_path = os.path.splitext(SHEET_PNG)[0] + ".json"
sheet_info = json.load(open(layout_path))
corners = {}
Ms = sheet.matrix_world
for mid, pts in sheet_info["markers"].items():
    world = []
    for (xm, ym) in pts:
        # plane local coords: x in [-0.5, 0.5] (left->right), y in [0.5, -0.5] (top->bottom)
        lx = xm / sheet_info["page_mm"][0] - 0.5
        ly = 0.5 - ym / sheet_info["page_mm"][1]
        world.append(list(Ms @ Vector((lx, ly, 0))))
    corners[mid] = world
json.dump({"mug": {"radius_m": R, "height_m": H, "handle": "torus 26 mm / 7.5 mm"},
           "marker_corners_world": corners, "views": len(cameras), "resolution": [WIDTH, HEIGHT]},
          open(os.path.join(OUT, "gt_info.json"), "w"), indent=1)
print("DONE", len(cameras), "views")
