"""Blender 5.2 duck-like fixture recording (hard ground truth); metres, world/object +Z up, OpenCV camera.

blender -b --python-exit-code 1 --python make_fixture_scene.py -- RAW [--preset a|smoke|b|b_smoke]
    [--size 1920x1440] [--depth-size 320x240] [--samples 32] [--no-motion-blur] [--seed 0]
    [--dry-run] [--only 0,100,200]
Then, in the server venv: python -m scanforge_server.handheld.synthetic pack RAW OUT --noise iphone_lidar_close
and benchmarks/verify_fixture_scene.py OUT (overlay, depth-on-surface, coverage, contact sheet).

Writes synthetic.py's raw v1 contract like make_handheld_scene.py (whose helpers it reuses), but
for a deliberately difficult object that predicts the real ~70 x 65 x 85 mm rubber duck:

* Object (procedural, exact): satin purple body with a flat underside, head, flattened beak, a
  glossy black top hat (cone crown, 2.5 mm brim protruding ~9.5 mm), a 2.5 mm black cape that
  hangs 4 mm off the back (curved gap = concavity a visual hull cannot recover), an 8 mm deep
  pocket in the underside (second such concavity), low-contrast embossed text/marks around it.
  Parts are primitives + EXACT Boolean differences, fused by an OpenVDB voxel remesh (0.3 mm)
  and triangulated: the rendered mesh IS raw/object.ply (watertight, one component).
  High-contrast decals (eyes, side badges, cape emblem, hat band, orange beak) are object-space
  shader masks; raw/object_regions.npy gives each PLY face's region.
* Presets b / b_smoke: identical scene and motion to a / smoke, but the object looks like a
  pad-printed toy: detailed asymmetric artwork on every side (~20-30 % of the area, painted
  procedurally into images and projected in object space), matte rubber micro-texture on the
  body, fine scratches on the glossy hat/cape (see printed_specs / printed_materials).
* Lighting fixed in the WORLD (large soft key above/right + weak fill + dim room world), so
  highlights and shading change with the object's pose. Cream paper sheet on a wooden desk,
  clutter at the image border.
* One skin-coloured kinematic hand (palm+forearm, 4 fingers x 3 phalanges, thumb x 3; every
  phalanx a rigid part). Each hold places the palm on one side of the object and closes the
  fingers until contact; regrips open the hand, lift it, carry it to the next hold while the
  object turns, and close again. The forearm keeps one world direction (the wrist twists),
  the object turns about its centre at 20-23 cm from the jittering, drifting phone.
* RGB: Cycles GPU, --samples (32, adaptive), no denoising, motion blur with a 1/120 s
  shutter centred on the frame (keyframed linear motion). Labels and depth come from separate
  one-sample renders without motion blur and with a 0.01 px pixel filter (exact pixel-centre
  rays at frame-centre time). Depth is Cycles' axial Z pass at the depth resolution.

--dry-run builds the scene and writes object.ply, hand.ply, poses.json, hand_poses.json and
plan.json without rendering (for verify_fixture_scene.py --geometry). --only renders a few
frames into RAW for look-dev (never complete: no meta.json). meta.json is written last.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
import struct
import sys
import time
import zlib

import numpy as np

# ---- helpers copied verbatim from make_handheld_scene.py (it no longer imports on v2:
# ---- scanforge_server/handheld/evaluation_frames.py was removed), so its outputs stay untouched.
HH = Path(__file__).resolve().parents[1] / "scanforge_server" / "handheld"
bpy = Matrix = None   # bound in run()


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


def transform(t=(0, 0, 0), rx=0, ry=0, rz=0):
    x, y, z = np.radians([rx, ry, rz])
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    out = np.eye(4)
    out[:3, :3] = (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @
                  np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @
                  np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))
    out[:3, 3] = t
    return out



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


def size(value):
    try:
        w, h = (int(x) for x in value.lower().split("x"))
        if min(w, h) < 2:
            raise ValueError
        return w, h
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected WxH, both >=2") from exc



R_CAM_FROM_DEVICE = _literals(HH / "bundle.py", ("R_CAM_FROM_DEVICE",))["R_CAM_FROM_DEVICE"]


def frame_split(scan_ids, events, pre_scan_ids, count=5):
    """Protocol v3 rule (formerly evaluation_frames.py): 5 uniformly spaced calibration frames,
    strictly before the first event; evaluation = every other scan frame."""
    scan = sorted(scan_ids)
    starts = [e["frames"][0] for e in events]
    window = ([i for i in scan if i < min(starts)] or sorted(pre_scan_ids)) if starts else scan
    k = min(count, len(window))
    cal = sorted({window[round(j * (len(window) - 1) / max(k - 1, 1))] for j in range(k)})
    return {"calibration_frames": cal, "eval_frames": [i for i in scan if i not in set(cal)]}


class base:  # noqa: N801  (namespace keeps the call sites readable)
    pass


for _n in ("look_at", "json_write", "png_labels", "ply_write", "material", "configure_renderer", "exr_read", "size"):
    setattr(base, _n, staticmethod(globals()[_n]))
base.R_CAM_FROM_DEVICE = R_CAM_FROM_DEVICE

MM = 0.001
FPS = 30.0
REGIONS = {0: "body", 1: "hat", 2: "cape", 3: "beak", 4: "marks"}

# ----------------------------------------------------------------------------- motion plan
# Holds: z_H = palm normal pointing into the object, y_H = finger direction (object frame).
# The camera sees around +z_H (palm behind the object); the forearm twist sweeps the view along
# the great circle perpendicular to y_H, so the four holds cover top, bottom, front and back
# arcs (flanks at their ends).
HOLDS = {
    0: {"name": "below", "z_H": (0, 0, 1), "y_H": (0, 1, 0)},    # palm under the base, fingers up the +Y flank
    1: {"name": "top", "z_H": (0, 0, -1), "y_H": (0, 1, 0)},     # palm on the hat, fingers down the +Y flank
    2: {"name": "back", "z_H": (1, 0, 0), "y_H": (0, 0, 1)},     # palm on the cape, fingers over the hat
    3: {"name": "front", "z_H": (-1, 0, 0), "y_H": (0, 0, 1)},   # palm on the face, fingers over the hat
}
# (scan time s, hold, twist deg about the forearm, tilt deg). A hold change = regrip in between.
# Twist 55 deg puts the palm straight behind the object; [-15, 120] keeps it behind (cos > 0.35).
KEYS = {
    "a": [(0.0, 0, 0, 0), (1.6, 0, 110, 15), (4.2, 0, -15, -20),
          (6.0, 1, 120, 0), (7.6, 1, 50, 28), (8.2, 1, -15, 15), (9.8, 1, -15, -28),
          (11.6, 2, 75, 0), (13.2, 2, 115, -18), (13.85, 2, 30, -10), (15.4, 2, -15, 20),
          (17.2, 3, 120, 0), (19.4, 3, 20, -20), (22.0, 3, 95, 20)],
    "smoke": [(0.0, 0, 0, 0), (0.9, 0, -15, 10), (2.7, 1, 120, 0), (3.33, 1, 85, 15)],
}
PHASES = {"a": (2.0, 1.0, 22.0), "smoke": (0.4, 0.267, 3.333)}   # settle, upright, scan (s)
# preset -> (motion, appearance). b / b_smoke: same geometry, hand, motion, lighting, camera, depth
# and labels as a / smoke; only the object's materials change (printed toy, see printed_specs).
PRESETS = {"a": ("a", "plain"), "smoke": ("smoke", "plain"), "b": ("a", "printed"), "b_smoke": ("smoke", "printed")}
REGRIP = (0.2, 0.8)         # fractions of a regrip: open+lift until, carry until, then close
ARM_W = np.array([0.8, 0.45, -0.25]) / np.linalg.norm([0.8, 0.45, -0.25])   # forearm direction (world)
P0 = np.array([0.0, 0.0, 0.13])          # nominal object centre above the sheet
CAM_EL, CAM_D = 38.0, 0.215


def rot(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    th = math.radians(deg)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(th) * k + (1 - math.cos(th)) * (k @ k)


def T(R=None, t=None):
    out = np.eye(4)
    if R is not None:
        out[:3, :3] = R
    if t is not None:
        out[:3, 3] = t
    return out


def quat(R):
    """[w, x, y, z] of a rotation matrix (robust branch)."""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(R0, R1, a):
    q0, q1 = quat(R0), quat(R1)
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = math.acos(d)
        q = (math.sin((1 - a) * th) * q0 + math.sin(a * th) * q1) / math.sin(th)
    return qmat(q / np.linalg.norm(q))


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)     # minimum-jerk-like quintic


def hold_frame(g):
    z = np.array(HOLDS[g]["z_H"], float)
    y = np.array(HOLDS[g]["y_H"], float)
    return np.cross(y, z), y, z


def grip_rotation(g, twist, tilt):
    """R_WO for hold g: -y_H -> forearm direction, z_H -> twisted 'palm normal' about it."""
    _, y, z = hold_frame(g)
    up = np.array([0, 0, 1.0])
    u = up - (up @ ARM_W) * ARM_W
    u /= np.linalg.norm(u)
    obj = np.column_stack([-y, z, np.cross(-y, z)])
    world = np.column_stack([ARM_W, u, np.cross(ARM_W, u)])
    A = world @ obj.T
    tilt_axis = np.cross(ARM_W, u)
    return rot(ARM_W, twist) @ rot(tilt_axis, tilt) @ A


def hermite_track(keys):
    """Per-hold segments with C1 cubic interpolation of (twist, tilt); zero velocity at hold ends."""
    segs, cur = [], [keys[0]]
    for k in keys[1:]:
        if k[1] == cur[-1][1]:
            cur.append(k)
        else:
            segs.append(cur)
            cur = [k]
    segs.append(cur)
    return segs


def rot_angle(Ra, Rb):
    return math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def eval_hold(seg, t):
    ts = np.array([k[0] for k in seg])
    vals = np.array([[k[2], k[3]] for k in seg], float)
    if len(seg) == 1 or t <= ts[0]:
        return vals[0]
    if t >= ts[-1]:
        return vals[-1]
    vel = np.zeros_like(vals)
    for i in range(1, len(seg) - 1):
        vel[i] = (vals[i + 1] - vals[i - 1]) / (ts[i + 1] - ts[i - 1])
    i = int(np.searchsorted(ts, t, side="right") - 1)
    h = ts[i + 1] - ts[i]
    s = (t - ts[i]) / h
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    return h00 * vals[i] + h10 * h * vel[i] + h01 * vals[i + 1] + h11 * h * vel[i + 1]


def plan(preset, n_override=None):
    """Frame schedule: per frame (hold state, object rotation, regrip fraction)."""
    settle, upright, scan = PHASES[preset]
    n = n_override or int(round((settle + upright + scan) * FPS))
    settle_n, upright_n = int(round(settle * FPS)), int(round(upright * FPS))
    start = settle_n + upright_n
    segs = hermite_track(KEYS[preset])
    frames = []
    for i in range(n):
        t = (i - start) / FPS
        st = {"id": i, "t_scan": t}
        if t <= 0:
            g, tw, ti = segs[0][0][1], segs[0][0][2], segs[0][0][3]
            st.update(hold=g, R=grip_rotation(g, tw, ti), regrip=None)
        else:
            for j, seg in enumerate(segs):
                if seg[0][0] <= t <= seg[-1][0] or (j == len(segs) - 1 and t > seg[-1][0]):
                    tw, ti = eval_hold(seg, t)
                    st.update(hold=seg[0][1], R=grip_rotation(seg[0][1], tw, ti), regrip=None)
                    break
                nxt = segs[j + 1] if j + 1 < len(segs) else None
                if nxt and seg[-1][0] < t < nxt[0][0]:
                    a = (t - seg[-1][0]) / (nxt[0][0] - seg[-1][0])
                    R0 = grip_rotation(seg[-1][1], seg[-1][2], seg[-1][3])
                    R1 = grip_rotation(nxt[0][1], nxt[0][2], nxt[0][3])
                    x = min(max((a - REGRIP[0]) / (REGRIP[1] - REGRIP[0]), 0.0), 1.0)
                    b = x * x * (3 - 2 * x)        # cubic: the carry is the fast part of a regrip
                    st.update(hold=seg[-1][1], hold_next=nxt[0][1], R=slerp(R0, R1, b), regrip=a,
                              R0=R0, R1=R1)
                    break
        frames.append(st)
    return {"n": n, "settle": settle_n, "upright": upright_n, "start": start, "frames": frames}


def camera_and_object(i, rng_phases):
    """World camera and object position: slow drift + hand-held jitter (deterministic)."""
    t = i / FPS
    ph = rng_phases

    def wave(k, amp, hz):
        return amp * math.sin(2 * math.pi * hz * t + ph[k])

    jitter = sum(wave(k, a, hz) for k, (a, hz) in enumerate([(1.0, 1.7), (0.6, 3.1), (0.35, 5.3)]))
    az = -90 + 7 * math.sin(2 * math.pi * t / 23 + ph[3]) + 0.25 * jitter
    el = CAM_EL + 4 * math.sin(2 * math.pi * t / 17 + ph[4]) + 0.2 * wave(5, 1, 2.3)
    d = CAM_D + 0.008 * math.sin(2 * math.pi * t / 13 + ph[6]) + 0.0012 * wave(7, 1, 2.9)
    P = P0 + np.array([0.006 * math.sin(2 * math.pi * t / 7 + ph[8]) + 0.0006 * wave(9, 1, 6.1),
                       0.005 * math.sin(2 * math.pi * t / 9 + ph[10]),
                       0.005 * math.sin(2 * math.pi * t / 5.5 + ph[11]) + 0.0006 * wave(12, 1, 7.3)])
    a, e = math.radians(az), math.radians(el)
    pos = P0 + d * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    aim = P0 + np.array([0.004 * math.sin(2 * math.pi * t / 11 + ph[13]), 0, 0.003 * wave(14, 1, 1.3)])
    WC = base.look_at(pos, aim, roll=2.5 * math.sin(2 * math.pi * t / 19 + ph[15]) + 0.3 * wave(16, 1, 3.7))
    return WC, P


# ----------------------------------------------------------------------------- hand model
FINGERS = [  # name, MCP (x, y, z) mm in hand frame, segment lengths, radii
    ("index", (27, 38, -9), (42, 26, 20), (8.5, 7.8, 7.2)),
    ("middle", (9, 41, -9), (46, 29, 22), (9.0, 8.2, 7.5)),
    ("ring", (-9, 39, -9), (43, 27, 21), (8.5, 7.8, 7.2)),
    ("little", (-27, 34, -9), (34, 21, 18), (7.5, 6.9, 6.3)),
    ("thumb", (31, -6, -10), (36, 30, 25), (10.5, 9.5, 8.5)),
]
THUMB_DIR = np.array([0.2, 0.9, 0.38]) / np.linalg.norm([0.2, 0.9, 0.38])
PALM_SEMI, PALM_C = (40, 46, 13), (0, 0, -13)
ARM_SEMI, ARM_C = (28, 230, 22), (0, -262, -15)
OPEN = (-8.0, 4.0, 4.0)
LIFT = 0.016


def finger_base(f):
    name, mcp, _, _ = FINGERS[f]
    d = THUMB_DIR if name == "thumb" else np.array([0, 1.0, 0])
    ax = np.cross(d, [0, 0, 1.0])
    ax /= np.linalg.norm(ax)
    return T(np.column_stack([ax, d, np.cross(ax, d)]), np.array(mcp) * MM)


def chain(f, thetas):
    """Hand-frame poses of the three segments of finger f (segment frame: +y along the bone)."""
    out, M = [], finger_base(f)
    for k, th in enumerate(thetas):
        M = M @ T(rot((1, 0, 0), th))
        out.append(M.copy())
        M = M @ T(t=(0, FINGERS[f][2][k] * MM, 0))
    return out


def hand_parts_local(thetas):
    """[(name, T_hand_part)] for every rigid part."""
    parts = [("palm", np.eye(4))]
    for f in range(len(FINGERS)):
        for k, M in enumerate(chain(f, thetas[f])):
            parts.append((f"{FINGERS[f][0]}{k}", M))
    return parts


# ----------------------------------------------------------------------------- Blender scene
def bl():
    import bpy
    from mathutils import Matrix, Vector
    from mathutils.bvhtree import BVHTree
    return bpy, Matrix, Vector, BVHTree


def add(kind, name, loc=(0, 0, 0), scale=(1, 1, 1), rot_deg=(0, 0, 0), **kw):
    bpy, *_ = bl()
    if kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=kw.get("segments", 96), ring_count=kw.get("rings", 64), radius=1)
    elif kind == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=kw.get("vertices", 128), radius=1, depth=2)
    elif kind == "cone":
        bpy.ops.mesh.primitive_cone_add(vertices=kw.get("vertices", 128), radius1=kw["r1"], radius2=kw["r2"], depth=2)
    elif kind == "cube":
        bpy.ops.mesh.primitive_cube_add(size=2)
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    obj.rotation_euler = [math.radians(a) for a in rot_deg]
    obj.location = loc
    bpy.context.view_layer.update()
    return obj


def mm(*v):
    return tuple(x * MM for x in v)


def boolean(obj, cutter, op):
    mod = obj.modifiers.new(f"{op} {cutter.name}", "BOOLEAN")
    mod.operation, mod.solver, mod.object = op, "EXACT", cutter
    cutter.hide_render = True
    cutter.hide_viewport = True


def world_mesh(obj, local=False):
    """Evaluated (modifiers applied) world-space (or object-local) vertices and triangles."""
    bpy, *_ = bl()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    f = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", f)
    M = np.eye(4) if local else np.array(obj.matrix_world)
    ev.to_mesh_clear()
    return v @ M[:3, :3].T + M[:3, 3], f.reshape(-1, 3)


def build_parts():
    """Source solids in build coordinates (flat underside at z = 0), grouped by region."""
    bpy, *_ = bl()
    body = add("sphere", "body", mm(-3, 0, 13), mm(27, 27, 20))
    boolean(body, add("cube", "cut below", mm(-3, 0, -20), mm(40, 40, 20)), "DIFFERENCE")
    boolean(body, add("cylinder", "underside pocket", mm(-3, 0, 3.9), mm(6, 6, 4.1), vertices=96), "DIFFERENCE")
    neck = add("sphere", "neck", mm(5, 0, 31.5), mm(13, 15.5, 9))
    head = add("sphere", "head", mm(9, 0, 45), mm(17, 17, 17))
    beak = add("sphere", "beak", mm(25.5, 0, 41.5), mm(8.5, 8.5, 3.2), rot_deg=(0, 12, 0))
    crown = add("cone", "hat crown", mm(9, 0, 67), (MM, MM, 11 * MM), rot_deg=(0, -6, 0), r1=14.5, r2=11.5)
    brim = add("cylinder", "hat brim", mm(9 - 0.2, 0, 55.75), mm(24, 24, 1.25), rot_deg=(0, -6, 0))
    cape = add("sphere", "cape", mm(-3, 0, 13), mm(33.5, 33.5, 26.5))
    boolean(cape, add("sphere", "cape inner", mm(-3, 0, 13), mm(31, 31, 24)), "DIFFERENCE")
    boolean(cape, add("cube", "cape region", mm(-24, 0, 26.5), mm(16, 30, 13.5)), "INTERSECT")
    collar = add("sphere", "collar", mm(-11, 0, 35.3), mm(5, 20, 3.6))
    # Embossed text and marks on the underside (read from below), 0.6 mm proud of the base.
    curve = bpy.data.curves.new("underside text", "FONT")
    curve.body = "SF-01"
    curve.size = 6 * MM
    curve.extrude = 0.6 * MM
    curve.align_x, curve.align_y = "CENTER", "CENTER"
    text = bpy.data.objects.new("underside text", curve)
    bpy.context.scene.collection.objects.link(text)
    text.location = mm(-3, -11.5, 0)
    text.rotation_euler = (math.pi, 0, 0)
    bpy.context.view_layer.update()
    ring = add("cylinder", "underside ring", mm(-3, 12, 0), mm(3.6, 3.6, 0.6), vertices=64)
    boolean(ring, add("cylinder", "ring hole", mm(-3, 12, 0), mm(2.2, 2.2, 1.0), vertices=64), "DIFFERENCE")
    bar = add("cube", "underside bar", mm(10, 0, 0), mm(4, 0.8, 0.6))
    return {0: [body, neck, head], 1: [crown, brim], 2: [cape, collar], 3: [beak], 4: [text, ring, bar]}


def build_object(voxel):
    bpy, Matrix, Vector, BVHTree = bl()
    groups = build_parts()
    verts, faces, part_meshes, off = [], [], {}, 0
    for region, objs in groups.items():
        rv, rf, ro = [], [], 0
        for obj in objs:
            v, f = world_mesh(obj)
            verts.append(v)
            faces.append(f + off)
            rv.append(v)
            rf.append(f + ro)
            off += len(v)
            ro += len(v)
        part_meshes[region] = (np.concatenate(rv), np.concatenate(rf))
    for objs in groups.values():
        for obj in objs:
            for m in obj.modifiers:
                if m.type == "BOOLEAN" and m.object:
                    bpy.data.objects.remove(m.object, do_unlink=True)
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
    V, F = np.concatenate(verts), np.concatenate(faces)
    me = bpy.data.meshes.new("fixture union source")
    me.from_pydata(V.tolist(), [], F.tolist())
    src = bpy.data.objects.new("fixture union source", me)
    bpy.context.scene.collection.objects.link(src)
    rem = src.modifiers.new("fuse", "REMESH")
    rem.mode, rem.voxel_size, rem.adaptivity = "VOXEL", voxel, 0.0
    v, f = world_mesh(src)
    bpy.data.objects.remove(src, do_unlink=True)
    # merge-free triangle mesh: exactly what is rendered and exported
    v, f = largest_component(v, f)
    centre = (v.min(0) + v.max(0)) / 2
    v = v - centre
    me = bpy.data.meshes.new("fixture")
    me.from_pydata(v.tolist(), [], f.tolist())
    me.validate()
    me.update()
    v2 = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v2)
    v2 = v2.reshape(-1, 3)
    me.calc_loop_triangles()
    f2 = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", f2)
    f2 = f2.reshape(-1, 3)
    if len(f2) != len(me.polygons):
        raise RuntimeError("fixture mesh is not purely triangular")
    # regions: nearest source part
    trees = {r: BVHTree.FromPolygons([tuple(p) for p in (pv - centre)], pf.tolist()) for r, (pv, pf) in part_meshes.items()}
    cents = v2[f2].mean(1)
    region = np.zeros(len(f2), np.uint8)
    for k, c in enumerate(cents):
        best, br = 1e9, 0
        cv = Vector(c)
        for r, tree in trees.items():
            hit = tree.find_nearest(cv, 0.02)
            if hit[0] is not None and hit[3] < best:
                best, br = hit[3], r
        region[k] = br
    me.polygons.foreach_set("material_index", region.astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(f2), bool))
    obj = bpy.data.objects.new("target", me)
    bpy.context.scene.collection.objects.link(obj)
    obj.pass_index = 1
    tree = BVHTree.FromPolygons([tuple(p) for p in v2], f2.tolist())
    return obj, v2, f2, region, tree, centre


def components(nv, f):
    parent = np.arange(nv)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in np.concatenate([f[:, [0, 1]], f[:, [1, 2]]]).tolist():
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(x) for x in range(nv)])


def largest_component(v, f):
    """Drop voxel-remesh specks (tiny closed internal bubbles): keep the largest component."""
    root = components(len(v), f)
    keep_root = np.bincount(root[f[:, 0]]).argmax()
    keep = root[f[:, 0]] == keep_root
    used = np.unique(f[keep])
    remap = -np.ones(len(v), np.int64)
    remap[used] = np.arange(len(used))
    print(f"COMPONENTS {len(np.unique(root[f[:, 0]]))}, dropped {int((~keep).sum())} faces", flush=True)
    return v[used], remap[f[keep]].astype(np.int32)


def mesh_checks(v, f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    root = components(len(v), f)
    roots = set(root[np.unique(f)].tolist())
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    vol = float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6)
    return {"vertices": len(v), "faces": len(f), "non_manifold_edges": int((counts != 2).sum()),
            "components": len(roots), "area_m2": float(a.sum()), "volume_m3": vol,
            "extent_mm": ((v.max(0) - v.min(0)) / MM).round(2).tolist()}


# ----------------------------------------------------------------------------- materials
def node_mat(name):
    bpy, *_ = bl()
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree.nodes, m.node_tree.links, m.node_tree.nodes["Principled BSDF"]


def vec_const(nodes, value):
    n = nodes.new("ShaderNodeCombineXYZ")
    for k, x in zip("XYZ", value):
        n.inputs[k].default_value = x
    return n.outputs[0]


def decal_chain(nodes, links, colour_socket, decals, coord):
    """colour = colour + mask * (decal - colour) for each (centre, radius, colour) sphere mask."""
    for centre, radius, colour in decals:
        dist = nodes.new("ShaderNodeVectorMath")
        dist.operation = "DISTANCE"
        links.new(coord, dist.inputs[0])
        links.new(vec_const(nodes, centre), dist.inputs[1])
        lt = nodes.new("ShaderNodeMath")
        lt.operation = "LESS_THAN"
        links.new(dist.outputs["Value"], lt.inputs[0])
        lt.inputs[1].default_value = radius
        sub = nodes.new("ShaderNodeVectorMath")
        sub.operation = "SUBTRACT"
        links.new(vec_const(nodes, colour), sub.inputs[0])
        links.new(colour_socket, sub.inputs[1])
        sc = nodes.new("ShaderNodeVectorMath")
        sc.operation = "SCALE"
        links.new(sub.outputs[0], sc.inputs[0])
        links.new(lt.outputs[0], sc.inputs["Scale"])
        ad = nodes.new("ShaderNodeVectorMath")
        ad.operation = "ADD"
        links.new(colour_socket, ad.inputs[0])
        links.new(sc.outputs[0], ad.inputs[1])
        colour_socket = ad.outputs[0]
    return colour_socket


def mottled(nodes, links, colour, amp, scale, coord, seed=1.0):
    noise = nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "4D"
    noise.inputs["W"].default_value = seed
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 3
    links.new(coord, noise.inputs["Vector"])
    gain = nodes.new("ShaderNodeMath")
    gain.operation = "MULTIPLY_ADD"
    links.new(noise.outputs["Fac"], gain.inputs[0])
    gain.inputs[1].default_value = 2 * amp
    gain.inputs[2].default_value = 1 - amp
    sc = nodes.new("ShaderNodeVectorMath")
    sc.operation = "SCALE"
    links.new(vec_const(nodes, colour), sc.inputs[0])
    links.new(gain.outputs[0], sc.inputs["Scale"])
    return sc.outputs[0]


def decal_specs(centre):
    """Object-space decal spheres (centre, radius, colour) per region, after centring."""
    hc = np.array([9, 0, 45.0])
    eyes = []
    for s in (1, -1):
        d = np.array([math.cos(math.radians(14)) * math.cos(math.radians(40)),
                      s * math.cos(math.radians(14)) * math.sin(math.radians(40)), math.sin(math.radians(14))])
        c = hc + 17 * d
        eyes += [(c, 6.0, (0.9, 0.9, 0.88)), (c + 1.5 * d, 2.8, (0.01, 0.01, 0.012))]
    badges = []
    for s in (1, -1):
        c = np.array([-1.0, s * 27.0, 14.0])
        badges += [(c, 11.0, (0.85, 0.62, 0.02)), (c, 4.5, (0.012, 0.012, 0.015))]
    chest = np.array([23.1, 0, 18.2])
    badges += [(chest, 9.0, (0.9, 0.9, 0.88)), (chest, 3.5, (0.02, 0.15, 0.6))]
    cape = [(np.array([-35.6, 0, 21.0]), 9.0, (0.85, 0.62, 0.02)), (np.array([-35.6, 0, 21.0]), 3.0, (0.9, 0.9, 0.88))]
    shift = lambda lst: [(tuple(((c * MM) - centre).tolist()), r * MM, col) for c, r, col in lst]
    return {"body": shift(eyes + badges), "cape": shift(cape), "band_z": (np.array([60.5, 64.0]) * MM - centre[2]).tolist()}


def object_materials(obj, centre):
    bpy, *_ = bl()
    specs = decal_specs(centre)
    mats = []
    # 0 body: satin purple, slight mottling, eyes + side badges
    m, n, l, bs = node_mat("satin purple body")
    coord = n.new("ShaderNodeTexCoord").outputs["Object"]
    col = mottled(n, l, (0.20, 0.055, 0.40), 0.04, 18, coord, 2.0)
    l.new(decal_chain(n, l, col, specs["body"], coord), bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = 0.30
    bs.inputs["Coat Weight"].default_value = 0.25
    bs.inputs["Coat Roughness"].default_value = 0.12
    mats.append(m)
    # 1 hat: glossy black with a red band on the crown
    m, n, l, bs = node_mat("glossy black hat")
    coord = n.new("ShaderNodeTexCoord").outputs["Object"]
    band_z = specs["band_z"]
    sep = n.new("ShaderNodeSeparateXYZ")
    l.new(coord, sep.inputs[0])
    lo, hi = n.new("ShaderNodeMath"), n.new("ShaderNodeMath")
    lo.operation, hi.operation = "GREATER_THAN", "LESS_THAN"
    l.new(sep.outputs["Z"], lo.inputs[0])
    l.new(sep.outputs["Z"], hi.inputs[0])
    lo.inputs[1].default_value, hi.inputs[1].default_value = band_z
    band = n.new("ShaderNodeMath")
    band.operation = "MULTIPLY"
    l.new(lo.outputs[0], band.inputs[0])
    l.new(hi.outputs[0], band.inputs[1])
    mix = n.new("ShaderNodeVectorMath")
    mix.operation = "SCALE"
    l.new(vec_const(n, (0.55, 0.02, 0.02)), mix.inputs[0])
    l.new(band.outputs[0], mix.inputs["Scale"])
    add_ = n.new("ShaderNodeVectorMath")
    add_.operation = "ADD"
    l.new(mix.outputs[0], add_.inputs[0])
    l.new(vec_const(n, (0.012, 0.012, 0.014)), add_.inputs[1])
    l.new(add_.outputs[0], bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = 0.12
    bs.inputs["Coat Weight"].default_value = 0.6
    bs.inputs["Coat Roughness"].default_value = 0.05
    mats.append(m)
    # 2 cape: glossy black, yellow emblem
    m, n, l, bs = node_mat("glossy black cape")
    coord = n.new("ShaderNodeTexCoord").outputs["Object"]
    l.new(decal_chain(n, l, vec_const(n, (0.012, 0.012, 0.014)), specs["cape"], coord), bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = 0.15
    bs.inputs["Coat Weight"].default_value = 0.5
    bs.inputs["Coat Roughness"].default_value = 0.06
    mats.append(m)
    # 3 beak: orange
    m, n, l, bs = node_mat("orange beak")
    bs.inputs["Base Color"].default_value = (0.85, 0.22, 0.01, 1)
    bs.inputs["Roughness"].default_value = 0.35
    mats.append(m)
    # 4 underside marks: low contrast (slightly lighter purple, matte)
    m, n, l, bs = node_mat("embossed marks")
    bs.inputs["Base Color"].default_value = (0.25, 0.08, 0.47, 1)
    bs.inputs["Roughness"].default_value = 0.5
    mats.append(m)
    for m in mats:
        obj.data.materials.append(m)
    return specs


def decal_fraction(v, f, region, specs):
    cents = v[f].mean(1)
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    mask = region == 3
    for key, reg in (("body", 0), ("cape", 2)):
        for c, r, _ in specs[key]:
            mask |= (region == reg) & (np.linalg.norm(cents - np.array(c), axis=1) < r)
    band = np.array(specs["band_z"])
    mask |= (region == 1) & (cents[:, 2] > band[0]) & (cents[:, 2] < band[1])
    return float(area[mask].sum() / area.sum()), float(area[region == 1].sum() / area.sum())


# ----------------------------------------------------------------------------- printed appearance (b)
# Preset b = preset a with the look of a pad-printed rubber toy: asymmetric artwork (logo, glyph
# text, eyes with pupils/lids/highlights, emblems, buttons, feet, zig-zag seam, buckle + stitches,
# underside text/recycling/CE/barcode) on every side, matte micro-texture and scuffs on the body,
# fine scratches on the glossy hat/cape. Artwork is painted with numpy into images (mm canvases,
# 3x supersampled) and projected in OBJECT space (planar decals; a cylindrical one for the band),
# so it is fixed to the surface. Geometry, hand, motion, lighting, camera, depth, labels = preset a.
INK = {"black": (0.012, 0.010, 0.014), "white": (0.80, 0.79, 0.74), "yellow": (0.85, 0.58, 0.03),
       "gold": (0.60, 0.38, 0.05), "red": (0.55, 0.025, 0.03), "teal": (0.02, 0.24, 0.27),
       "orange": (0.85, 0.26, 0.02), "pink": (0.62, 0.16, 0.24), "sky": (0.13, 0.42, 0.72),
       "green": (0.08, 0.40, 0.07), "plum": (0.06, 0.015, 0.11), "cream": (0.72, 0.60, 0.42)}


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


class Canvas:
    """Artwork in mm (origin = centre, +x right, +y up), 3x supersampled hard masks, straight alpha."""
    SS = 3

    def __init__(self, w_mm, h_mm, ppmm=14.0):
        self.w, self.h = float(w_mm), float(h_mm)
        self.W, self.H = int(math.ceil(w_mm * ppmm)), int(math.ceil(h_mm * ppmm))
        self.k = self.W * self.SS / self.w
        self.rgb = np.zeros((self.H * self.SS, self.W * self.SS, 3), np.float32)
        self.a = np.zeros((self.H * self.SS, self.W * self.SS), bool)

    def _win(self, x0, x1, y0, y1):
        k, (Hs, Ws) = self.k, self.a.shape
        c0, c1 = max(int((x0 + self.w / 2) * k), 0), min(int((x1 + self.w / 2) * k) + 2, Ws)
        r0, r1 = max(int((self.h / 2 - y1) * k), 0), min(int((self.h / 2 - y0) * k) + 2, Hs)
        if c0 >= c1 or r0 >= r1:
            return None
        X, Y = np.meshgrid((np.arange(c0, c1) + .5) / k - self.w / 2, self.h / 2 - (np.arange(r0, r1) + .5) / k)
        return (slice(r0, r1), slice(c0, c1)), X, Y

    def _put(self, win, m, col):
        rgb, a = self.rgb[win[0]], self.a[win[0]]
        if col is None:            # knockout
            a[m] = False
        else:
            rgb[m] = INK[col] if isinstance(col, str) else col
            a[m] = True

    def poly(self, pts, col):
        p = np.asarray(pts, float)
        win = self._win(p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max())
        if win is None:
            return
        _, X, Y = win
        inside = np.zeros(X.shape, bool)
        for (xa, ya), (xb, yb) in zip(p, np.roll(p, -1, 0)):
            if ya != yb:
                inside ^= ((ya > Y) != (yb > Y)) & (X < xa + (Y - ya) * (xb - xa) / (yb - ya))
        self._put(win, inside, col)

    def stroke(self, pts, width, col, closed=False):
        p = np.asarray(pts, float)
        if closed:
            p = np.vstack([p, p[:1]])
        r = width / 2
        win = self._win(p[:, 0].min() - r, p[:, 0].max() + r, p[:, 1].min() - r, p[:, 1].max() + r)
        if win is None:
            return
        _, X, Y = win
        m = np.zeros(X.shape, bool)
        for a, b in zip(p[:-1], p[1:]):
            d = b - a
            t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / max(d @ d, 1e-12), 0, 1)
            m |= (X - a[0] - t * d[0]) ** 2 + (Y - a[1] - t * d[1]) ** 2 <= r * r
        self._put(win, m, col)

    def ellipse(self, c, rx, ry, col, ang=0.0, width=None):
        R = max(rx, ry) + (width or 0)
        win = self._win(c[0] - R, c[0] + R, c[1] - R, c[1] + R)
        if win is None:
            return
        _, X, Y = win
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        xl, yl = (X - c[0]) * ca + (Y - c[1]) * sa, -(X - c[0]) * sa + (Y - c[1]) * ca
        rr = np.sqrt((xl / rx) ** 2 + (yl / ry) ** 2)
        self._put(win, rr <= 1 if width is None else np.abs(rr - 1) * min(rx, ry) <= width / 2, col)

    def disc(self, c, r, col):
        self.ellipse(c, r, r, col)

    def arc(self, c, r, a0, a1, width, col, n=None):
        n = n or max(int(abs(a1 - a0) / 4), 6)
        th = np.radians(np.linspace(a0, a1, n))
        self.stroke(np.column_stack([c[0] + r * np.cos(th), c[1] + r * np.sin(th)]), width, col)

    def star(self, c, r, col, rng, points=5, ang=0.0):
        th = math.radians(ang) + np.arange(2 * points) * math.pi / points
        rad = np.where(np.arange(2 * points) % 2 == 0, r * rng.uniform(0.75, 1.15, 2 * points), 0.42 * r)
        self.poly(np.column_stack([c[0] + rad * np.cos(th), c[1] + rad * np.sin(th)]), col)

    def finish(self):
        s, H, W = self.SS, self.H, self.W
        a = self.a.astype(np.float32)
        cnt = a.reshape(H, s, W, s).sum((1, 3))
        rgb = (self.rgb * a[..., None]).reshape(H, s, W, s, 3).sum((1, 3)) / np.maximum(cnt, 1e-6)[..., None]
        filled = cnt > 0
        for _ in range(3):         # bleed ink colour into empty texels (no dark fringe when filtered)
            acc, num = np.zeros_like(rgb), np.zeros(filled.shape, np.float32)
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                acc += np.roll(rgb * filled[..., None], (dy, dx), (0, 1))
                num += np.roll(filled, (dy, dx), (0, 1))
            new = ~filled & (num > 0)
            rgb[new] = acc[new] / num[new, None]
            filled |= new
        return rgb, cnt / (s * s)


def glyph_paths(rng):
    """A random letter-like glyph: 2-4 strokes through a 3 x 5 node grid (corners, no symmetry)."""
    strokes = []
    for _ in range(int(rng.integers(2, 5))):
        pts = [(int(rng.integers(0, 3)), int(rng.integers(0, 5)))]
        while len(pts) < int(rng.integers(2, 4)) or len(pts) < 2:
            p = (int(rng.integers(0, 3)), int(rng.integers(0, 5)))
            if p != pts[-1]:
                pts.append(p)
        strokes.append([(i / 2, j / 4) for i, j in pts])
    return strokes


def glyph(cv, x, y, h, rng, col, width=None, ang=0.0, aspect=0.62):
    ca, sa = math.cos(ang), math.sin(ang)
    for s in glyph_paths(rng):
        cv.stroke([(x + px * aspect * h * ca - py * h * sa, y + px * aspect * h * sa + py * h * ca) for px, py in s],
                  width or 0.15 * h, col)


def text_row(cv, x, y, h, n, rng, col, width=None, ang=0.0):
    pos = 0.0
    for k in range(n):
        if k and rng.random() < 0.17:
            pos += 0.6 * h
        glyph(cv, x + pos * math.cos(ang), y + pos * math.sin(ang), h, rng, col, width, ang)
        pos += 0.94 * h


def text_arc(cv, c, r, a0, n, h, rng, col, width=None):
    """Glyphs along a circle, clockwise from a0 (deg), upright = radial outward."""
    th = math.radians(a0)
    for _ in range(n):
        glyph(cv, c[0] + r * math.cos(th), c[1] + r * math.sin(th), h, rng, col, width, th - math.pi / 2)
        th -= 0.94 * h / r * (1.6 if rng.random() < 0.15 else 1.0)


def bolt(cv, c, s, col, ang=0.0):
    p = np.array([(0.3, 1.0), (-0.45, 0.05), (0.05, 0.08), (-0.35, -1.0), (0.55, 0.22), (0.02, 0.2), (0.45, 1.0)]) * s
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    cv.poly(np.column_stack([c[0] + p[:, 0] * ca - p[:, 1] * sa, c[1] + p[:, 0] * sa + p[:, 1] * ca]), col)


def art_eye(rng, variant):
    cv = Canvas(17, 18)
    cv.ellipse((0, -1.0), 5.3, 6.1, "white")
    ix, iy = (1.6, -1.6) if variant == 0 else (1.3, -0.9)
    cv.disc((ix, iy), 3.0, "teal" if variant == 0 else (0.03, 0.18, 0.30))
    cv.ellipse((ix, iy), 3.0, 3.0, "black", width=0.3)
    cv.disc((ix + 0.45, iy - 0.35), 1.55, "black")
    cv.disc((ix - 0.95, iy + 1.05), 0.78, "white")
    cv.disc((ix + 1.05, iy - 1.25), 0.32, "white")
    lid = 2.2 if variant == 0 else 3.6            # upper lid: printed dark-plum cover, sloped
    th = np.radians(np.linspace(-5, 185, 40))
    top = np.column_stack([5.3 * np.cos(th), -1.0 + 6.1 * np.sin(th)])
    cut = np.array([(-5.6, lid - 1.2 * (variant == 0) + 0.3), (5.6, lid + 0.9)])
    line_y = cut[0, 1] + (top[:, 0] - cut[0, 0]) * (cut[1, 1] - cut[0, 1]) / (cut[1, 0] - cut[0, 0])
    cv.poly(np.vstack([top[top[:, 1] > line_y], cut]), "plum")
    cv.ellipse((0, -1.0), 5.3, 6.1, "black", width=0.45)
    cv.stroke(cut, 0.55, "black")
    lash_x = 5.0 if variant == 0 else 4.6
    for k, (dx, dy) in enumerate([(1.4, 1.2), (1.6, 0.4), (1.3, -0.5)][: 3 - variant]):
        cv.stroke([(lash_x, cut[1, 1] - 0.3 * k), (lash_x + dx, cut[1, 1] - 0.3 * k + dy)], 0.4, "black")
    brow = [(-4.6, 6.3), (-1.2, 7.6), (3.9, 6.8)] if variant == 0 else [(-4.4, 6.9), (0.2, 7.3), (2.6, 7.0), (4.8, 5.7)]
    cv.stroke(brow, 0.75, "black")
    return cv


def wing(cv, x0, x1, y_top, y_bot, n, rng, fill=(0.40, 0.22, 0.60), line="plum", tilt=0.0):
    """Printed wing: domed top edge, scalloped feather tips below, feather lines (asymmetric)."""
    xs = np.linspace(x0, x1, 30)
    top = np.column_stack([xs, y_top + 2.5 * np.sin(np.pi * (xs - x0) / (x1 - x0)) ** 0.7 + tilt * (xs - x0)])
    cuts = np.sort(np.concatenate([[x0, x1], rng.uniform(x0 + 1, x1 - 1, n - 1)]))
    bot = []
    for k in range(n, 0, -1):                       # right -> left, one feather tip per interval
        a, b = cuts[k - 1], cuts[k]
        yb = y_bot - rng.uniform(0, 1.6) + tilt * (b - x0)
        for t in np.linspace(0, 1, 7):
            bot.append((b + (a - b) * t, yb - 1.6 * math.sin(math.pi * t) + tilt * (a - b) * t))
    poly = np.vstack([top, bot])
    cv.poly(poly, fill)
    cv.stroke(poly, 0.45, line, closed=True)
    for c in cuts[1:-1]:
        cv.stroke([(c, y_bot + tilt * (c - x0)), (c + rng.uniform(-1.5, 1.5), y_bot + rng.uniform(3, 6) + tilt * (c - x0))], 0.35, line)


def art_front(rng):
    cv = Canvas(36, 26)
    bib = [(-16.5, 11.5), (-3.0, 12.4), (13.0, 11.8), (15.6, 2.0), (13.6, -8.5), (5.5, -11.8), (-9.0, -11.6), (-16.0, -6.0)]
    cv.poly(bib, (0.55, 0.50, 0.66))
    cv.stroke(bib, 0.5, "plum", closed=True)
    shield = [(-5.5, 9.5), (10.5, 10.6), (11.5, -1.0), (3.6, -10.0), (-5.0, -3.0)]
    cv.poly(shield, "yellow")
    cv.stroke(shield, 0.6, "black", closed=True)
    cv.stroke([(-1.5, 7.2), (-1.5, -2.8), (2.4, -5.8), (6.4, -2.4), (6.8, 2.6), (3.6, 7.4), (-1.5, 7.2)], 1.3, "black")
    bolt(cv, (5.0, 1.6), 4.2, "red", ang=-12)
    text_row(cv, -4.5, -12.2, 1.5, 10, rng, "white", 0.24)
    for k, (bx, by, r) in enumerate([(-12.5, 6.0, 2.4), (-12.0, -0.6, 2.5), (-11.3, -7.0, 2.2)]):
        cv.disc((bx, by), r, "cream")
        cv.ellipse((bx, by), r, r, "black", width=0.35)
        holes = [(-.7, .65), (.75, .6), (-.6, -.75), (.8, -.6)]
        for hx, hy in holes:
            cv.disc((bx + hx * r / 2.4, by + hy * r / 2.4), 0.32, "black")
        if k == 1:
            cv.stroke([(bx - .7, by + .65), (bx + .8, by - .6)], 0.28, "red")
    cv.stroke([(-16.8, 9.5), (-15.5, 2.5), (-16.6, -4.0), (-15.2, -10.5)], 0.35, "plum")
    return cv


def art_bow(rng):
    cv = Canvas(18, 10)
    left, right = [(-0.8, 0.1), (-7.6, 3.7), (-6.9, -3.3)], [(0.8, 0.3), (6.3, 2.8), (7.2, -3.6)]
    for tri in (left, right):
        cv.poly(tri, "red")
        cv.stroke(tri, 0.35, "black", closed=True)
    for c, r in [((-5.4, 1.4), .6), ((-4.2, -1.3), .45), ((-6.2, -1.6), .35), ((4.3, 0.6), .55), ((5.6, -2.2), .4)]:
        cv.disc(c, r, "white")
    cv.ellipse((0, 0.1), 1.4, 1.8, (0.32, 0.01, 0.02), ang=10)
    cv.ellipse((0, 0.1), 1.4, 1.8, "black", ang=10, width=0.3)
    return cv


def art_feet(rng):
    cv = Canvas(32, 13)
    toe = np.array([(0, -3.2), (-3.9, 2.8), (-2.2, 2.4), (-1.6, 3.8), (-0.1, 2.6), (1.1, 4.4), (2.0, 2.5), (3.9, 3.2)])
    for (fx, fy, ang, s) in [(-7.0, -1.0, 18, 1.1), (6.8, -0.4, -27, 0.95)]:
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        p = np.column_stack([fx + s * (toe[:, 0] * ca - toe[:, 1] * sa), fy + s * (toe[:, 0] * sa + toe[:, 1] * ca)])
        cv.poly(p, "orange")
        cv.stroke(p, 0.4, "black", closed=True)
        for tip in (2, 5):
            cv.stroke([p[0] * .55 + p[tip] * .45, p[tip] * .8 + p[0] * .2], 0.3, "black")
    text_row(cv, 10.5, -5.0, 1.3, 3, rng, "white", 0.22)
    return cv


def art_flank_pos(rng):
    cv = Canvas(46, 25)
    wing(cv, -21.0, 9.0, -2.4, -10.2, 5, rng, tilt=0.06)
    banner = [(-21, -1.2), (-16.5, 9.5), (19.5, 8.5), (16.8, 3.6), (21.0, -0.8)]
    cv.poly(banner, "yellow")
    cv.stroke(banner, 0.6, "black", closed=True)
    x = -15.5
    for k in range(5):
        glyph(cv, x, 0.6, 6.8, rng, "black", 1.25)
        x += 6.0 + (1.6 if k == 1 else 0)
    bolt(cv, (16.6, 4.4), 3.0, "red", ang=8)
    text_row(cv, -20, -4.6, 1.6, 19, rng, "white", 0.27)
    text_row(cv, -20, -7.4, 1.6, 12, rng, "white", 0.27)
    cv.star((13.5, -6.5), 2.8, "yellow", rng, ang=17)
    cv.stroke([(4.0, -9.6), (19.5, -10.4)], 0.4, "white")
    return cv


def art_flank_neg(rng):
    cv = Canvas(46, 27)
    wing(cv, -19.0, 21.0, -1.2, -10.5, 6, rng, fill=(0.36, 0.20, 0.55), tilt=-0.05)
    xs = np.linspace(-21.5, 21.5, 34)
    zz = np.column_stack([xs, -6.5 + 0.24 * xs + np.where(np.arange(34) % 2 == 0, 1.2, -1.2) + rng.normal(0, .18, 34)])
    cv.stroke(zz, 0.45, "plum")
    x = -21.5
    while x < 21:                                       # irregular stitches above the seam
        L = rng.uniform(0.7, 1.5)
        cv.stroke([(x, -4.0 + 0.24 * x), (x + L, -4.0 + 0.24 * (x + L))], 0.32, (0.62, 0.52, 0.70))
        x += L + rng.uniform(0.5, 1.1)
    cv.disc((8.5, 5.0), 7.6, "sky")
    cv.ellipse((8.5, 5.0), 7.6, 7.6, "black", width=0.5)
    text_arc(cv, (8.5, 5.0), 5.4, 150, 11, 1.25, rng, "white", 0.22)
    glyph(cv, 6.6, 1.0, 5.0, rng, "black", 1.0)
    for k, y in enumerate((10.5, 8.2, 5.9)):
        text_row(cv, -20.5, y, 1.5, (13, 10, 12)[k], rng, "white", 0.25)
    tri = [(-13.5, -11.5), (-9.1, -11.4), (-11.2, -7.4)]
    cv.poly(tri, "yellow")
    cv.stroke(tri, 0.35, "black", closed=True)
    cv.stroke([(-11.25, -8.6), (-11.25, -10.2)], 0.4, "black")
    cv.disc((-11.25, -10.9), 0.25, "black")
    return cv


def art_back_low(rng):
    cv = Canvas(28, 12)
    tail = [(-11.5, 4.6), (-2.0, 5.8), (3.2, 3.0), (1.4, -3.9), (-6.5, -3.2), (-11.0, -1.2)]
    cv.poly(tail, (0.45, 0.28, 0.62))
    cv.stroke(tail, 0.4, "plum", closed=True)
    for k, (pts, col) in enumerate([([(-9, 3.5), (-5, 4.8), (-1, 4.2), (2, 2.4)], "plum"),
                                    ([(-8, 1.2), (-4, 2.0), (0.5, 1.1)], "plum"),
                                    ([(-7.5, -1.2), (-3.5, -0.6), (-0.5, -1.6), (1.2, -3.0)], "white")]):
        cv.stroke(pts, 0.6, col)
    cv.stroke([(4.5, -3.2), (12.5, -3.2), (12.5, 1.0), (4.5, 1.0)], 0.3, "white", closed=True)
    text_row(cv, 5.1, -2.4, 2.4, 3, rng, "white", 0.3)
    text_row(cv, -12, -4.8, 1.3, 8, rng, "white", 0.22)
    return cv


def art_head_back(rng):
    cv = Canvas(20, 15)
    th = np.linspace(0, 3.4 * math.pi, 50)
    rr = 0.4 + 0.75 * th
    cv.stroke(np.column_stack([-3 + rr * np.cos(th) * 0.8, 2.5 + rr * np.sin(th) * 0.6]), 0.45, "plum")
    cv.poly([(4.0, 1.0), (4.0, 6.5), (8.2, 4.8)], "yellow")
    cv.stroke([(4.0, 0.0), (4.0, 6.5)], 0.35, "white")
    text_row(cv, -8.5, -5.0, 1.4, 9, rng, "white", 0.23)
    return cv


def art_cheek(rng, variant):
    cv = Canvas(11, 9)
    if variant == 0:
        for c, r in [((-2.0, 0.8), .55), ((0.2, 1.6), .4), ((1.4, -0.4), .65), ((-0.6, -1.4), .3)]:
            cv.disc(c, r, "pink")
        cv.arc((0.5, 1.0), 3.0, 200, 280, 0.35, "plum")
    else:
        cv.ellipse((0, 0), 3.8, 1.3, "cream", ang=25)
        cv.ellipse((0, 0), 3.8, 1.3, "black", ang=25, width=0.25)
        for c in [(-.6, -.5), (.4, .3), (-.1, .45), (.7, -.2)]:
            cv.disc(c, .18, "black")
    return cv


def art_underside(rng):
    cv = Canvas(44, 44)        # canvas +x = object +Y, +y = object +X (seen from below)
    text_row(cv, -6.5, 15.4, 1.5, 9, rng, "white", 0.25)
    label = [(-10.4, 6.4), (10.6, 6.2), (10.8, 11.4), (-10.2, 11.6)]
    cv.poly(label, "cream")
    cv.stroke(label, 0.3, "black", closed=True)
    text_row(cv, -9.0, 9.4, 1.4, 13, rng, "black", 0.23)
    text_row(cv, -8.0, 7.2, 1.4, 11, rng, "black", 0.23)
    cv.poly([(-17.0, -3.5), (-15.0, -3.6), (-15.2, 3.4), (-17.2, 3.6)], "white")
    c, R = np.array([-9.5, -9.5]), 3.8         # recycling-style mark: three chasing arrows + number
    P = [c + R * np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]) for a in (90, 210, 330)]
    for k in range(3):
        a, b = P[k], P[(k + 1) % 3]
        e = b - a
        s0, s1 = a + 0.12 * e, a + 0.70 * e
        cv.stroke([s0, s1], 0.55, "white")
        nrm = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        cv.poly([s1 + 0.17 * e, s1 + 0.9 * nrm, s1 - 0.9 * nrm], "white")
    glyph(cv, c[0] - 0.6, c[1] - 1.1, 2.2, rng, "white", 0.33)
    for k, cx in enumerate((7.6, 12.0)):                     # CE-like mark
        cv.arc((cx, -9.0), 2.2, 50 if k == 0 else 90, 310 if k == 0 else 270, 0.55, "white")
    cv.stroke([(12.0, -9.0), (13.6, -9.0)], 0.5, "white")
    x = -6.5
    while x < 6.5:                                           # barcode: random bar widths and gaps
        wb = rng.uniform(0.18, 0.7)
        cv.poly([(x, -17.3), (x + wb, -17.3), (x + wb, -14.0), (x, -14.0)], "white")
        x += wb + rng.uniform(0.2, 0.75)
    text_row(cv, -5.0, -19.6, 1.1, 8, rng, "white", 0.2)
    return cv


def art_crown_top(rng):
    cv = Canvas(24, 24)
    cv.disc((-2.0, 1.0), 5.2, "gold")
    cv.disc((0.4, 2.4), 4.3, None)
    cv.star((5.0, -3.0), 2.3, "white", rng, ang=11)
    cv.star((3.6, 5.6), 1.3, "white", rng, ang=-7)
    cv.star((-5.5, -6.0), 1.0, "gold", rng, ang=30)
    text_row(cv, -5.0, -9.0, 1.25, 7, rng, "gold", 0.22)
    return cv


def art_brim_top(rng):
    cv = Canvas(52, 52)
    text_arc(cv, (0, 0), 18.6, 150, 15, 1.8, rng, "white", 0.3)
    cv.arc((0, 0), 22.2, 200, 330, 0.5, "gold")
    cv.arc((0, 0), 16.2, 215, 250, 0.35, "white")
    for k in range(5):
        a, r = math.radians(rng.uniform(190, 350)), rng.uniform(17.5, 21)
        cv.disc((r * math.cos(a), r * math.sin(a)), rng.uniform(0.3, 0.6), "white")
    a = math.radians(262)
    cv.poly([(18.6 * math.cos(a) + dx, 18.6 * math.sin(a) + dy) for dx, dy in [(0, 1.3), (0.8, 0), (0, -1.3), (-0.8, 0)]], "gold")
    return cv


def art_brim_bottom(rng):
    cv = Canvas(52, 52)
    text_arc(cv, (0, 0), 19.8, 40, 12, 1.5, rng, "gold", 0.26)
    th = 130.0
    while th < 300:
        L = rng.uniform(4, 11)
        cv.arc((0, 0), 22.0, th, th + L, 0.4, "white")
        th += L + rng.uniform(3, 8)
    return cv


BAND = {"r_mm": 13.9, "a_mm": (-8.0, -2.0)}       # crown frame: axis coordinate range of the band canvas


def art_band(rng):
    circ = 2 * math.pi * BAND["r_mm"]
    h = BAND["a_mm"][1] - BAND["a_mm"][0]
    cv = Canvas(circ, h, ppmm=20)
    cv.poly([(-circ / 2 - 1, -1.8), (circ / 2 + 1, -1.8), (circ / 2 + 1, 1.8), (-circ / 2 - 1, 1.8)], "red")
    for y in (1.35, -1.35):
        x = -circ / 2
        while x < circ / 2 - 0.5:
            L = rng.uniform(0.6, 1.4)
            cv.stroke([(x, y), (x + L, y)], 0.25, (0.70, 0.58, 0.48))
            x += L + rng.uniform(0.45, 1.0)
    bx = 14.0                                            # buckle (asymmetric: prong + strap tip one side)
    cv.poly([(bx - 2.6, -2.7), (bx + 2.6, -2.7), (bx + 2.6, 2.7), (bx - 2.6, 2.7)], "gold")
    cv.poly([(bx - 1.9, -2.0), (bx + 1.9, -2.0), (bx + 1.9, 2.0), (bx - 1.9, 2.0)], (0.30, 0.012, 0.015))
    cv.stroke([(bx - 2.2, 0.0), (bx + 2.9, 0.15)], 0.45, "gold")
    cv.poly([(bx + 2.6, -1.4), (bx + 7.8, -1.4), (bx + 9.0, 0), (bx + 7.8, 1.4), (bx + 2.6, 1.4)], (0.32, 0.015, 0.02))
    cv.stroke([(bx + 6.2, -0.9), (bx + 6.2, 0.9)], 0.3, "gold")
    text_row(cv, -31.0, -0.75, 1.5, 6, rng, "white", 0.24)
    cv.poly([(-4.5, 0), (-3.6, 1.2), (-2.7, 0), (-3.6, -1.2)], "white")
    text_row(cv, 26.0, -0.6, 1.2, 4, rng, "gold", 0.2)
    return cv


def art_crown_card(rng):
    cv = Canvas(18, 16)
    card = [(-5.6, -6.6), (5.0, -7.0), (5.8, 6.4), (-5.0, 6.9)]
    cv.poly(card, "white")
    cv.stroke(card, 0.35, "gold", closed=True)
    cv.star((0.6, 0.2), 3.6, "red", rng, ang=8)
    glyph(cv, -4.6, 3.4, 2.6, rng, "black", 0.45)
    glyph(cv, 2.6, -6.1, 2.6, rng, "black", 0.45)
    return cv


def art_cape_emblem(rng):
    cv = Canvas(32, 32)
    sh = [(-12.0, 11.0), (9.5, 13.4), (13.6, 1.0), (3.8, -13.0), (-11.0, -7.6)]
    cv.poly(sh, "gold")
    cv.stroke(sh, 0.6, "white", closed=True)
    bolt(cv, (-3.0, 2.0), 8.0, "black", ang=-18)
    glyph(cv, 3.2, -1.5, 9.0, rng, "black", 1.6)
    text_row(cv, -10.5, -15.2, 1.5, 11, rng, "white", 0.25)
    return cv


def art_cape_trim(rng):
    cv = Canvas(36, 10)
    xs = np.linspace(-17, 17, 120)
    wave = np.column_stack([xs, 0.9 * np.sin(xs * (0.9 + 0.012 * xs)) - 1.0])
    cv.stroke(wave, 2.4, "gold")
    cv.stroke(wave + [0, 0.25], 0.35, "black")
    for k in range(8):
        cv.disc((rng.uniform(-16, 16), rng.uniform(1.2, 3.6)), rng.uniform(0.3, 0.6), "white")
    text_row(cv, 6.0, -4.6, 1.3, 7, rng, "gold", 0.22)
    return cv


def art_cape_tag(rng):
    cv = Canvas(15, 9)
    box = [(-6.2, -3.4), (5.8, -3.6), (6.2, 3.4), (-6.0, 3.6)]
    cv.poly(box, "white")
    cv.stroke(box, 0.3, "gold", closed=True)
    text_row(cv, -5.2, 0.6, 1.6, 6, rng, "black", 0.26)
    text_row(cv, -5.2, -2.4, 1.2, 8, rng, "black", 0.2)
    return cv


def art_beak(rng):
    cv = Canvas(12, 9)
    cv.ellipse((-1.9, 0.5), 0.95, 0.45, (0.12, 0.02, 0.01), ang=22)
    cv.stroke([(1.0, 0.1), (1.8, 0.8), (2.6, 0.5)], 0.45, (0.12, 0.02, 0.01))
    cv.stroke([(-4.0, -1.8), (-1.2, -2.4)], 0.35, (0.95, 0.75, 0.45))
    return cv


def surface_frame(v, f, region):
    """Face centroids, area-weighted normals (|n| = area), areas: object (centred) coordinates."""
    cr = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) / 2
    return v[f].mean(1), cr, np.linalg.norm(cr, axis=1)


def printed_specs(v, f, region, centre):
    """Decal list: planar decals snapped to the surface (build mm anchors) + the hat band."""
    rng = np.random.default_rng(20261110)
    cents, cr, area = surface_frame(v, f, region)
    hat_A = np.array([math.sin(math.radians(-6)), 0, math.cos(math.radians(-6))])
    to_obj = lambda p: np.asarray(p, float) * MM - centre

    def snap(anchor, regions):
        a = to_obj(anchor)
        idx = np.flatnonzero(np.isin(region, regions))
        p = cents[idx[np.argmin(((cents[idx] - a) ** 2).sum(1))]]
        near = idx[((cents[idx] - p) ** 2).sum(1) < (3 * MM) ** 2]
        n = cr[near].sum(0)
        return p, n / np.linalg.norm(n)

    specs = []

    def plane(name, cv, regions, anchor=None, c=None, D=None, up=(0, 0, 1), slab=(-6, 3), facing=(0.15, 0.35)):
        if anchor is not None:
            c, n = snap(anchor, regions)
            D = n if D is None else D
        D = np.asarray(D, float) / np.linalg.norm(D)
        R = np.cross(up, D)
        R /= np.linalg.norm(R)
        specs.append({"kind": "plane", "name": name, "canvas": cv, "regions": regions, "c": np.asarray(c, float),
                      "R": R, "U": np.cross(D, R), "D": D, "slab": (slab[0] * MM, slab[1] * MM), "facing": facing})

    hc = np.array([9, 0, 45.0])
    for variant, s in ((0, 1), (1, -1)):
        d = np.array([math.cos(math.radians(14)) * math.cos(math.radians(40)),
                      s * math.cos(math.radians(14)) * math.sin(math.radians(40)), math.sin(math.radians(14))])
        plane(f"eye{variant}", art_eye(rng, variant), [0], anchor=hc + 19 * d, slab=(-4, 2))
    plane("front", art_front(rng), [0], anchor=(29, 1.5, 15.5), slab=(-9, 3))
    plane("bow", art_bow(rng), [0], anchor=(24, -1, 30), slab=(-3, 2), facing=(0.25, 0.45))
    plane("feet", art_feet(rng), [0], anchor=(22, 0, 1), slab=(-6, 3), facing=(0.25, 0.45))
    plane("flank+Y", art_flank_pos(rng), [0], anchor=(-3, 31, 15), slab=(-10, 3))
    plane("flank-Y", art_flank_neg(rng), [0], anchor=(-3, -31, 14), slab=(-10, 3))
    plane("back low", art_back_low(rng), [0], anchor=(-32, 3, 6), slab=(-6, 3), facing=(0.25, 0.45))
    plane("head back", art_head_back(rng), [0], anchor=(-12, -2, 47), slab=(-5, 2))
    plane("cheek+Y", art_cheek(rng, 0), [0], anchor=(6, 21, 38), slab=(-3, 2))
    plane("cheek-Y", art_cheek(rng, 1), [0], anchor=(6, -21, 37), slab=(-3, 2))
    plane("underside", art_underside(rng), [0, 4], c=to_obj((-3, 0, 0)), D=(0, 0, -1), up=(1, 0, 0),
          slab=(-1.2, 1.5), facing=(0.75, 0.9))
    crown_c = np.array([9, 0, 67.0])
    brim_c = np.array([8.8, 0, 55.75])
    plane("crown top", art_crown_top(rng), [1], c=to_obj(crown_c + 11 * hat_A), D=hat_A, up=(1, 0, 0),
          slab=(-1.2, 1.2), facing=(0.6, 0.8))
    plane("brim top", art_brim_top(rng), [1], c=to_obj(brim_c + 1.25 * hat_A), D=hat_A, up=(1, 0, 0),
          slab=(-1.0, 1.0), facing=(0.6, 0.8))
    plane("brim bottom", art_brim_bottom(rng), [1], c=to_obj(brim_c - 1.25 * hat_A), D=-hat_A, up=(1, 0, 0),
          slab=(-1.0, 1.0), facing=(0.6, 0.8))
    e1 = np.array([1.0, 0, 0]) - hat_A[0] * hat_A
    e1 /= np.linalg.norm(e1)
    specs.append({"kind": "cyl", "name": "band", "canvas": art_band(rng), "regions": [1], "c": to_obj(crown_c),
                  "A": hat_A, "e1": e1, "e2": np.cross(hat_A, e1), "a": tuple(x * MM for x in BAND["a_mm"]),
                  "r": (11 * MM, 17 * MM)})
    plane("crown front", art_crown_card(rng), [1], anchor=(9 + 16, -2, 70), slab=(-4, 2), facing=(0.35, 0.55))
    plane("cape emblem", art_cape_emblem(rng), [2], anchor=(-41, 4, 25), slab=(-6, 2))
    plane("cape trim", art_cape_trim(rng), [2], anchor=(-36, -17, 17), slab=(-5, 2))
    plane("cape tag", art_cape_tag(rng), [2], anchor=(-31, 21, 31), slab=(-3, 2))
    plane("beak", art_beak(rng), [3], anchor=(29, 0, 48), slab=(-3, 2))
    for s in specs:
        s["rgb"], s["alpha"] = s["canvas"].finish()
    return specs


def decal_uv(s, p, n=None):
    """(u, v, mask without alpha) of spec s at object points p (numpy mirror of the shader)."""
    q = p - s["c"]
    cv = s["canvas"]
    if s["kind"] == "plane":
        u = q @ s["R"] / (cv.w * MM) + 0.5
        w = q @ s["U"] / (cv.h * MM) + 0.5
        dep = q @ s["D"]
        m = (dep > s["slab"][0]) & (dep < s["slab"][1]) & (np.abs(u - .5) < .5) & (np.abs(w - .5) < .5)
        if n is not None:
            f0, f1 = s["facing"]
            m = m * np.clip((n @ s["D"] - f0) / (f1 - f0), 0, 1)
        return u, w, m
    ax = q @ s["A"]
    x1, x2 = q @ s["e1"], q @ s["e2"]
    u = np.arctan2(x2, x1) / (2 * math.pi) + 0.5
    w = (ax - s["a"][0]) / (s["a"][1] - s["a"][0])
    r = np.hypot(x1, x2)
    return u, w, ((w > 0) & (w < 1) & (r > s["r"][0]) & (r < s["r"][1])).astype(float)


def printed_fraction(v, f, region, specs):
    cents, cr, area = surface_frame(v, f, region)
    n = cr / np.maximum(area, 1e-20)[:, None]
    ink = np.zeros(len(f))
    per = {}
    for s in specs:
        sel = np.isin(region, s["regions"])
        u, w, m = decal_uv(s, cents[sel], n[sel])
        H, W = s["alpha"].shape
        a = s["alpha"][np.clip(((1 - w) * H).astype(int), 0, H - 1), np.clip((u * W).astype(int), 0, W - 1)] * m
        per[s["name"]] = float((area[sel] * a).sum() / area.sum())
        ink[sel] = np.maximum(ink[sel], a)
    return float((area * ink).sum() / area.sum()), per


class NB:
    """Tiny shader-node builder: numbers/tuples become default values, sockets get linked."""

    def __init__(self, mat):
        self.n, self.l = mat.node_tree.nodes, mat.node_tree.links

    def _in(self, sock, val):
        if isinstance(val, (int, float)):
            sock.default_value = float(val)
        elif isinstance(val, (tuple, list, np.ndarray)):
            sock.default_value = tuple(float(x) for x in val)
        else:
            self.l.new(val, sock)

    def math(self, op, a, b=0.0, c=0.0, clamp=False):
        node = self.n.new("ShaderNodeMath")
        node.operation, node.use_clamp = op, clamp
        for sock, x in zip(node.inputs, (a, b, c)):
            self._in(sock, x)
        return node.outputs[0]

    def vmath(self, op, a, b=(0.0, 0.0, 0.0), scale=None):
        node = self.n.new("ShaderNodeVectorMath")
        node.operation = op
        self._in(node.inputs[0], a)
        self._in(node.inputs[1], b)
        if scale is not None:
            self._in(node.inputs["Scale"], scale)
        return node.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else node.outputs["Vector"]

    def comb(self, x, y, z=0.0):
        node = self.n.new("ShaderNodeCombineXYZ")
        for sock, val in zip(node.inputs, (x, y, z)):
            self._in(sock, val)
        return node.outputs[0]

    def lerp(self, col, ink, fac):
        return self.vmath("ADD", col, self.vmath("SCALE", self.vmath("SUBTRACT", ink, col), scale=fac))

    def noise(self, vec, scale, detail=2.0, w=0.0):
        node = self.n.new("ShaderNodeTexNoise")
        node.noise_dimensions = "4D"
        self._in(node.inputs["Vector"], vec)
        node.inputs["Scale"].default_value = scale
        node.inputs["Detail"].default_value = detail
        node.inputs["W"].default_value = w
        return node.outputs["Fac"]

    def lines(self, coord, rot_deg, stretch, w, width_k, gate_scale, gate_thr):
        """Thin curvy lines (scratches/scuffs): iso-contours of a stretched noise, gated to patches."""
        mp = self.n.new("ShaderNodeMapping")
        mp.vector_type = "POINT"
        self._in(mp.inputs["Vector"], coord)
        mp.inputs["Rotation"].default_value = [math.radians(a) for a in rot_deg]
        st = self.vmath("MULTIPLY", mp.outputs[0], stretch)
        line = self.math("SUBTRACT", 1.0, self.math("MULTIPLY", self.math("ABSOLUTE", self.math("SUBTRACT", self.noise(st, 1.0, 1.0, w), 0.5)), width_k), clamp=True)
        gate = self.math("MULTIPLY", self.math("SUBTRACT", self.noise(coord, gate_scale, 1.0, w + 3.3), gate_thr), 9.0, clamp=True)
        return self.math("MULTIPLY", line, gate)


def bpy_image(name, rgb, alpha):
    H, W = alpha.shape
    img = bpy.data.images.new(name, W, H, alpha=True)
    img.alpha_mode = "STRAIGHT"
    px = np.concatenate([srgb(rgb), alpha[..., None]], -1)[::-1].astype(np.float32)
    img.pixels.foreach_set(px.ravel())
    img.update()
    img.pack()
    return img


def decal_nodes(nb, col, s, coord, normal):
    tex = nb.n.new("ShaderNodeTexImage")
    tex.image = bpy_image(f"print {s['name']}", s["rgb"], s["alpha"])
    tex.interpolation = "Linear"
    q = nb.vmath("SUBTRACT", coord, tuple(s["c"]))
    cv = s["canvas"]
    if s["kind"] == "plane":
        tex.extension = "CLIP"
        u = nb.math("ADD", nb.vmath("DOT_PRODUCT", q, tuple(s["R"] / (cv.w * MM))), 0.5)
        w = nb.math("ADD", nb.vmath("DOT_PRODUCT", q, tuple(s["U"] / (cv.h * MM))), 0.5)
        dep = nb.vmath("DOT_PRODUCT", q, tuple(s["D"]))
        lo, hi = s["slab"]
        mask = nb.math("MULTIPLY", nb.math("GREATER_THAN", dep, lo), nb.math("LESS_THAN", dep, hi))
        f0, f1 = s["facing"]
        face = nb.math("MULTIPLY_ADD", nb.vmath("DOT_PRODUCT", normal, tuple(s["D"])), 1 / (f1 - f0), -f0 / (f1 - f0), clamp=True)
        mask = nb.math("MULTIPLY", mask, face)
    else:
        tex.extension = "EXTEND"
        x1, x2 = nb.vmath("DOT_PRODUCT", q, tuple(s["e1"])), nb.vmath("DOT_PRODUCT", q, tuple(s["e2"]))
        u = nb.math("MULTIPLY_ADD", nb.math("ARCTAN2", x2, x1), 1 / (2 * math.pi), 0.5)
        a0, a1 = s["a"]
        w = nb.math("MULTIPLY_ADD", nb.vmath("DOT_PRODUCT", q, tuple(s["A"])), 1 / (a1 - a0), -a0 / (a1 - a0))
        r = nb.math("SQRT", nb.math("ADD", nb.math("MULTIPLY", x1, x1), nb.math("MULTIPLY", x2, x2)))
        mask = nb.math("MULTIPLY", nb.math("GREATER_THAN", w, 0.0), nb.math("LESS_THAN", w, 1.0))
        mask = nb.math("MULTIPLY", mask, nb.math("MULTIPLY", nb.math("GREATER_THAN", r, s["r"][0]), nb.math("LESS_THAN", r, s["r"][1])))
    nb.l.new(nb.comb(u, w), tex.inputs["Vector"])
    return nb.lerp(col, tex.outputs["Color"], nb.math("MULTIPLY", mask, tex.outputs["Alpha"]))


def printed_materials(obj, v, f, region, centre):
    specs = printed_specs(v, f, region, centre)
    frac, per = printed_fraction(v, f, region, specs)
    seam_y = float(-centre[1])

    def make(name, region_id, base, rough, kind):
        m, n, l, bs = node_mat(name)
        nb = NB(m)
        tc = n.new("ShaderNodeTexCoord")
        coord, normal = tc.outputs["Object"], tc.outputs["Normal"]
        col = mottled(n, l, base, 0.04, 18, coord, 2.0 + region_id) if kind == "matte" else vec_const(n, base)
        for s in specs:
            if region_id in s["regions"]:
                col = decal_nodes(nb, col, s, coord, normal)
        if kind == "matte":
            # fixed matte-rubber micro-texture: ~0.5 mm speckle (+-3.5 %), sparse scuffs, mould seam
            speck = nb.math("MULTIPLY_ADD", nb.noise(coord, 1800.0, 3.0, 5.1 + region_id), 0.07, 0.965)
            scuff = nb.lines(coord, (20, 35, 10), (2200.0, 260.0, 260.0), 7.7, 7.0, 260.0, 0.62)
            gain = nb.math("MULTIPLY_ADD", scuff, 0.07, speck)
            if region_id == 0:
                sep = n.new("ShaderNodeSeparateXYZ")
                l.new(coord, sep.inputs[0])
                seam = nb.math("LESS_THAN", nb.math("ABSOLUTE", nb.math("SUBTRACT", sep.outputs["Y"], seam_y)), 0.00018)
                gain = nb.math("MULTIPLY", gain, nb.math("MULTIPLY_ADD", seam, -0.07, 1.0))
            col = nb.vmath("SCALE", col, scale=gain)
            l.new(col, bs.inputs["Base Color"])
            l.new(nb.math("MULTIPLY_ADD", scuff, 0.12, nb.math("MULTIPLY_ADD", speck, 0.8, rough - 0.8)), bs.inputs["Roughness"])
            bs.inputs["Specular IOR Level"].default_value = 0.42
        else:
            # glossy black: two families of fine scratches (lighter, rougher), printed detail above
            s1 = nb.lines(coord, (10, 60, 25), (180.0, 1300.0, 180.0), 1.9, 12.0, 220.0, 0.6)
            s2 = nb.lines(coord, (70, 15, 80), (160.0, 1500.0, 160.0), 4.4, 12.0, 240.0, 0.62)
            sc = nb.math("MAXIMUM", s1, s2)
            col = nb.vmath("ADD", col, nb.vmath("SCALE", (0.03, 0.03, 0.032), scale=sc))
            l.new(col, bs.inputs["Base Color"])
            l.new(nb.math("MULTIPLY_ADD", sc, 0.25, rough), bs.inputs["Roughness"])
            l.new(nb.math("MULTIPLY_ADD", sc, 0.3, 0.05), bs.inputs["Coat Roughness"])
            bs.inputs["Coat Weight"].default_value = 0.6 if region_id == 1 else 0.5
        return m

    mats = [make("printed satin-matte purple body", 0, (0.20, 0.055, 0.40), 0.52, "matte"),
            make("printed glossy black hat", 1, (0.012, 0.012, 0.014), 0.12, "gloss"),
            make("printed glossy black cape", 2, (0.012, 0.012, 0.014), 0.15, "gloss"),
            make("printed orange beak", 3, (0.85, 0.22, 0.01), 0.45, "matte"),
            make("printed underside marks", 4, (0.25, 0.08, 0.47), 0.6, "matte")]
    for m in mats:
        obj.data.materials.append(m)
    cents, cr, area = surface_frame(v, f, region)
    print("PRINTED fraction %.3f " % frac + json.dumps({k: round(x, 4) for k, x in per.items()}), flush=True)
    return frac, float(area[region == 1].sum() / area.sum()), per


# ----------------------------------------------------------------------------- hand grasping
def signed_dist(tree, p):
    from mathutils import Vector
    loc, nrm, _, d = tree.find_nearest(Vector(p))
    if loc is None:
        return 1.0
    return d if (np.array(p) - np.array(loc)) @ np.array(nrm) >= 0 else -d


def segment_pen(tree, M_obj_seg, L, r):
    """Max penetration (m) of a segment capsule (axis samples vs radius) into the object."""
    worst = -1.0
    for s in np.linspace(0.05, 1.0, 8):
        p = M_obj_seg[:3, :3] @ np.array([0, s * L, 0]) + M_obj_seg[:3, 3]
        worst = max(worst, 0.85 * r - signed_dist(tree, p))
    return worst


def place_palm(g, v, tree):
    x, y, z = hold_frame(g)
    a, b, c = v @ x, v @ y, v @ z
    x0 = (a.max() + a.min()) / 2
    mcp_y = FINGERS[1][1][1] * MM
    b0 = b.max() - 0.011 - mcp_y
    foot = ((a - x0) / (PALM_SEMI[0] * MM)) ** 2 + ((b - b0) / (PALM_SEMI[1] * MM)) ** 2 < 1
    c0 = c[foot].min() + 0.0015
    o = x0 * x + b0 * y + c0 * z
    return T(np.column_stack([x, y, z]), o)


def close_hand(T_OH, tree):
    """Joint angles per finger: close proximal->distal until contact, never into the object."""
    thetas = []
    for f in range(len(FINGERS)):
        th = [0.0, 0.0, 0.0]
        limits = (80, 100, 75) if FINGERS[f][0] != "thumb" else (50, 60, 60)
        for k in range(3):    # proximal first (straight finger), then middle, then distal
            while th[k] < limits[k]:
                th[k] += 2.5
                segs = chain(f, th)
                if any(segment_pen(tree, T_OH @ segs[j], FINGERS[f][2][j] * MM, FINGERS[f][3][j] * MM) > 0
                       for j in range(k, 3)):
                    th[k] -= 2.5
                    break
        thetas.append(tuple(th))
    return thetas


def hand_penetration(T_OH, thetas, tree):
    worst = 0.0
    for f in range(len(FINGERS)):
        for j, M in enumerate(chain(f, thetas[f])):
            worst = max(worst, segment_pen(tree, T_OH @ M, FINGERS[f][2][j] * MM, FINGERS[f][3][j] * MM))
    return worst


def hand_objects(mat):
    """One Blender object per rigid part, mesh in the part frame."""
    bpy, *_ = bl()
    out = {}

    def ellipsoid(name, semi, centre):
        o = add("sphere", name, (0, 0, 0), (1, 1, 1), segments=48, rings=32)
        o.data.transform(np.diag([*[s * MM for s in semi], 1]).tolist())
        o.data.transform(T(t=np.array(centre) * MM).tolist())
        return o
    palm = ellipsoid("hand/palm", PALM_SEMI, PALM_C)
    arm = ellipsoid("hand/forearm", ARM_SEMI, ARM_C)
    me = palm.data
    # join forearm into the palm part (one rigid body)
    v1, f1 = world_mesh(palm)
    v2, f2 = world_mesh(arm)
    bpy.data.objects.remove(arm, do_unlink=True)
    me2 = bpy.data.meshes.new("palm+forearm")
    me2.from_pydata(np.concatenate([v1, v2]).tolist(), [], np.concatenate([f1, f2 + len(v1)]).tolist())
    palm.data = me2
    out["palm"] = palm
    for f, (name, _, lens, radii) in enumerate(FINGERS):
        for k in range(3):
            L, r = lens[k], radii[k]
            out[f"{name}{k}"] = ellipsoid(f"hand/{name}{k}", (r, L / 2 + 0.7 * r, r), (0, L / 2, 0))
    for o in out.values():
        o.pass_index = 2
        o.data.materials.append(mat)
        o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), bool))
        o.rotation_mode = "QUATERNION"
    return out


# ----------------------------------------------------------------------------- scene dressing
def plain_mat(name, colour, rough=0.6, noise=None):
    m, n, l, bs = node_mat(name)
    if noise:
        coord = n.new("ShaderNodeTexCoord").outputs["Object"]
        l.new(mottled(n, l, colour, noise[0], noise[1], coord, noise[2]), bs.inputs["Base Color"])
    else:
        bs.inputs["Base Color"].default_value = (*colour, 1)
    bs.inputs["Roughness"].default_value = rough
    return m


def dress_scene():
    bpy, Matrix, Vector, _ = bl()
    desk = add("cube", "desk", (0, 0.25, -0.02), (0.9, 0.7, 0.02))
    desk.data.materials.append(plain_mat("desk wood", (0.36, 0.20, 0.09), 0.5, (0.12, 35, 11.0)))
    desk.pass_index = 5
    sheet = add("cube", "paper sheet", (0.0, 0.12, 0.00025), (0.21, 0.1485, 0.00025), rot_deg=(0, 0, 4))
    sheet.data.materials.append(plain_mat("cream paper", (0.80, 0.78, 0.72), 0.85, (0.03, 900, 3.0)))
    sheet.pass_index = 5
    clutter = [("mug", "cylinder", (-0.25, 0.30, 0.045), (0.04, 0.04, 0.045), (0, 0, 0), (0.08, 0.25, 0.45)),
               ("notebook", "cube", (0.31, 0.42, 0.006), (0.075, 0.105, 0.006), (0, 0, 18), (0.55, 0.08, 0.07)),
               ("pen", "cylinder", (0.20, 0.0, 0.005), (0.0045, 0.0045, 0.07), (90, 0, 65), (0.05, 0.05, 0.06)),
               ("tape", "cylinder", (-0.22, 0.62, 0.012), (0.03, 0.03, 0.012), (0, 0, 0), (0.75, 0.7, 0.6)),
               ("keyboard", "cube", (0.02, 0.85, 0.012), (0.22, 0.07, 0.012), (0, 0, -3), (0.12, 0.12, 0.13)),
               ("phone box", "cube", (-0.33, 0.05, 0.015), (0.04, 0.075, 0.015), (0, 0, -25), (0.85, 0.85, 0.82))]
    for name, kind, loc, sc, rd, col in clutter:
        o = add(kind, f"clutter {name}", loc, sc, rd, vertices=48)
        o.data.materials.append(plain_mat(f"clutter {name}", col, 0.45, (0.06, 60, len(name))))
        o.pass_index = 0
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("dim room")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Strength"].default_value = 0.22
    bg.inputs["Color"].default_value = (0.95, 0.92, 0.86, 1)
    lights = [("key", (0.42, -0.30, 0.95), 0.9, 15.0, (1.0, 0.96, 0.9)),
              ("fill", (-0.65, -0.15, 0.45), 0.5, 3.0, (0.85, 0.9, 1.0))]
    for name, pos, size, energy, col in lights:
        ld = bpy.data.lights.new(name, "AREA")
        ld.size, ld.energy, ld.color = size, energy, col
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = Vector(pos) + Vector(P0)
        lo.rotation_euler = (Vector(P0) - lo.location).to_track_quat("-Z", "Y").to_euler()


# ----------------------------------------------------------------------------- main
def keyframe(obj, M, prev_q):
    from mathutils import Matrix
    loc, q, _ = Matrix(M.tolist()).decompose()
    if prev_q is not None and q.dot(prev_q) < 0:
        q.negate()
    obj.location = loc
    obj.rotation_quaternion = q
    return q


def run(args):
    bpy, Matrix, Vector, BVHTree = bl()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output must be empty: {out}")
    for sub in ("rgb", "depth", "labels", "_passes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    tick0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    globals().update(bpy=bpy, Matrix=Matrix)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    w, h = args.size
    dw, dh = args.depth_size
    fpx = w / (2 * math.tan(math.radians(65) / 2))
    K = np.array([[fpx, 0, (w - 1) / 2], [0, fpx, (h - 1) / 2], [0, 0, 1.0]])

    target, v, f, region, tree, centre = build_object(args.voxel)
    checks = mesh_checks(v, f)
    print("OBJECT", json.dumps(checks), flush=True)
    motion, appearance = PRESETS[args.preset]
    if appearance == "printed":
        decals, hat_frac, per_decal = printed_materials(target, v, f, region, centre)
    else:
        specs = object_materials(target, centre)
        decals, hat_frac = decal_fraction(v, f, region, specs)
    base.ply_write(out / "object.ply", v, f)
    np.save(out / "object_regions.npy", region)
    target.rotation_mode = "QUATERNION"

    # holds: palm placement + closed fingers
    holds = {}
    for g in HOLDS:
        T_OH = place_palm(g, v, tree)
        th = close_hand(T_OH, tree)
        holds[g] = {"T_OH": T_OH, "thetas": th, "penetration_mm": hand_penetration(T_OH, th, tree) / MM}
        print(f"HOLD {g} {HOLDS[g]['name']}: thetas {np.round(th, 1).tolist()} pen {holds[g]['penetration_mm']:.2f} mm", flush=True)
    skin = plain_mat("skin proxy", (0.62, 0.38, 0.28), 0.55, (0.05, 120, 7.0))
    parts = hand_objects(skin)
    names = list(parts)

    dress_scene()
    cam_data = bpy.data.cameras.new("native landscape camera")
    cam_data.sensor_fit, cam_data.sensor_width = "HORIZONTAL", 36
    cam_data.lens = fpx / w * 36
    cam_data.clip_start, cam_data.clip_end = 0.01, 10
    cam = bpy.data.objects.new("camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.rotation_mode = "QUATERNION"

    # ---------------- per-frame poses
    pl = plan(motion, args.frames)
    n = pl["n"]
    phases_rng = np.random.default_rng(args.seed + 9173).uniform(0, 2 * math.pi, 20)
    tremor_rng = np.random.default_rng(args.seed + 31)
    poses, hands_out, frames_meta, plan_out = [], [], [], []
    prev = {}
    regrip_events, cur = [], None
    for st in pl["frames"]:
        i = st["id"]
        WC, P = camera_and_object(i, phases_rng)
        WO = T(st["R"], P)
        if st["regrip"] is None:
            hold = holds[st["hold"]]
            T_OHand = hold["T_OH"]
            thetas = hold["thetas"]
            if cur is not None:
                regrip_events.append(cur)
                cur = None
        else:
            a = st["regrip"]
            h0, h1 = holds[st["hold"]], holds[st["hold_next"]]
            if cur is None:
                cur = {"name": "regrip", "frames": [i, i], "from": HOLDS[st["hold"]]["name"], "to": HOLDS[st["hold_next"]]["name"]}
            cur["frames"][1] = i
            lift = lambda Tm, s: Tm @ T(t=(0, 0, -LIFT * s))
            if a <= REGRIP[0]:
                s = smooth(a / REGRIP[0])
                T_OHand = lift(h0["T_OH"], s)
                thetas = [tuple((1 - s) * np.array(t0) + s * np.array(OPEN)) for t0 in h0["thetas"]]
            elif a >= REGRIP[1]:
                s = smooth((1 - a) / (1 - REGRIP[1]))
                T_OHand = lift(h1["T_OH"], s)
                thetas = [tuple((1 - s) * np.array(t1) + s * np.array(OPEN)) for t1 in h1["thetas"]]
            else:   # carry: world-space interpolation of the lifted hand between the two holds
                b = smooth((a - REGRIP[0]) / (REGRIP[1] - REGRIP[0]))
                H0 = T(st["R0"], P) @ lift(h0["T_OH"], 1)
                H1 = T(st["R1"], P) @ lift(h1["T_OH"], 1)
                HW = T(slerp(H0[:3, :3], H1[:3, :3], b), (1 - b) * H0[:3, 3] + b * H1[:3, 3])
                T_OHand = np.linalg.inv(WO) @ HW
                thetas = [OPEN] * len(FINGERS)
        records = []
        for (name, M_hp) in hand_parts_local(thetas):
            OH = T_OHand @ M_hp
            records.append({"hand": f"hand/{name}", "grip": names.index(name), "T_OH": OH.ravel().tolist()})
        CO = np.linalg.inv(WC) @ WO
        poses.append({"id": i, "T_CO": CO.ravel().tolist(), "T_WC": WC.ravel().tolist(), "T_WO": WO.ravel().tolist()})
        hands_out.append({"id": i, "hands": records})
        plan_out.append({"id": i, "hold": HOLDS[st["hold"]]["name"], "regrip": st["regrip"]})
        # keyframes (linear) for motion blur
        prev["target"] = keyframe(target, WO, prev.get("target"))
        prev["camera"] = keyframe(cam, WC @ np.diag([1, -1, -1, 1]), prev.get("camera"))
        target.keyframe_insert("location", frame=i)
        target.keyframe_insert("rotation_quaternion", frame=i)
        cam.keyframe_insert("location", frame=i)
        cam.keyframe_insert("rotation_quaternion", frame=i)
        for rec in records:
            name = rec["hand"].split("/", 1)[1]
            o = parts[name]
            prev[name] = keyframe(o, WO @ np.array(rec["T_OH"]).reshape(4, 4), prev.get(name))
            o.keyframe_insert("location", frame=i)
            o.keyframe_insert("rotation_quaternion", frame=i)
        WD = WC[:3, :3] @ np.array(base.R_CAM_FROM_DEVICE["back"])
        q = Matrix(WD.tolist()).to_quaternion()
        frames_meta.append({"id": i, "t": 1000 + i / FPS, "gravity_dev": (WD.T @ [0, 0, -1]).tolist(),
                            "attitude": [q.x, q.y, q.z, q.w], "roi": None})
    if cur is not None:
        regrip_events.append(cur)
    for o in bpy.data.objects:
        if o.animation_data and o.animation_data.action:
            for fc in base_fcurves(o.animation_data.action):
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"

    # hand.ply: every part at its pose in frame 0 (reference T_OH of its grip)
    vv, ff, gg, off = [], [], [], 0
    grips = []
    for k, name in enumerate(names):
        T_ref = np.array(hands_out[0]["hands"][k]["T_OH"]).reshape(4, 4)
        vl, fl = world_mesh(parts[name], local=True)  # part frame
        vv.append(vl @ T_ref[:3, :3].T + T_ref[:3, 3])
        ff.append(fl + off)
        gg += [k] * len(vl)
        off += len(vl)
        grips.append({"grip": k, "hand": f"hand/{name}", "name": name, "frames": [0, n - 1], "T_OH": T_ref.ravel().tolist()})
    base.ply_write(out / "hand.ply", np.concatenate(vv), np.concatenate(ff), np.array(gg))
    base.json_write(out / "poses.json", {"frames": poses})
    base.json_write(out / "hand_poses.json", {"frames": hands_out})
    start = pl["start"]
    events = [{"name": "regrip", "frames": e["frames"], "observability": "connectable", "from": e["from"], "to": e["to"]}
              for e in regrip_events]
    split = frame_split(range(start, n), events, range(start))
    for e in events:
        e["calibration_frames"] = list(split["calibration_frames"])
    phases = [{"name": nm, "t0": 1000 + (a - .5) / FPS, "t1": 1000 + (b - .5) / FPS}
              for nm, a, b in [("settle", 0, pl["settle"]), ("upright", pl["settle"], start), ("scan", start, n)]]
    info = {"preset": args.preset, "frames": n, "K": K.ravel().tolist(), "rgb_size": [w, h], "depth_size": [dw, dh],
            "object_checks": checks, "voxel_m": args.voxel, "decal_area_fraction": decals, "hat_area_fraction": hat_frac,
            "regions": REGIONS, "holds": {HOLDS[g]["name"]: {"thetas": np.round(hd["thetas"], 2).tolist(),
                                                             "penetration_mm": round(hd["penetration_mm"], 3),
                                                             "T_O_hand": hd["T_OH"].ravel().tolist()} for g, hd in holds.items()},
            "events": events, "phases": phases, "plan": plan_out, "setup_seconds": time.perf_counter() - tick0}
    if appearance == "printed":
        info.update(motion=motion, appearance="printed_v1", printed_area_by_decal=per_decal)
    base.json_write(out / "plan.json", info)
    print(f"PLAN {n} frames, {len(events)} regrips, decals {decals:.3f}, setup {info['setup_seconds']:.1f}s", flush=True)
    if args.dry_run:
        return

    # ---------------- render
    device, file_node = base.configure_renderer(scene, out, w, h)
    scene.cycles.max_bounces = 6
    scene.cycles.sample_clamp_indirect = 5.0
    scene.render.motion_blur_shutter = 0.25        # 1/120 s at 30 fps
    scene.render.motion_blur_position = "CENTER"
    scene.frame_start, scene.frame_end = 0, n - 1
    ids = range(n) if args.only is None else args.only
    times, seed_tap = [], None
    for i in ids:
        scene.frame_set(i)
        tick = time.perf_counter()
        # 1) RGB: motion blur, adaptive samples, full pixel filter
        scene.render.resolution_x, scene.render.resolution_y = w, h
        scene.render.use_motion_blur = not args.no_motion_blur
        scene.cycles.samples, scene.cycles.use_adaptive_sampling = args.samples, True
        scene.cycles.filter_width = 1.5
        scene.cycles.seed = args.seed + i
        scene.render.filepath = str(out / "rgb" / f"f_{i:06d}.png")
        bpy.ops.render.render(write_still=True)
        t_rgb = time.perf_counter() - tick
        # 2) labels at RGB size, 3) depth at depth size: frame-centre, pixel-centre rays
        scene.render.use_motion_blur = False
        scene.cycles.samples, scene.cycles.use_adaptive_sampling = 1, False
        scene.cycles.filter_width = 0.01
        bpy.ops.render.render(write_still=False)
        labels = np.rint(base.exr_read(out / "_passes" / "index.exr")).astype(np.uint8)
        if labels.shape != (h, w) or not np.isin(labels, [0, 1, 2, 5]).all():
            raise RuntimeError(f"invalid object-index pass in frame {i}: {np.unique(labels)}")
        scene.render.resolution_x, scene.render.resolution_y = dw, dh
        bpy.ops.render.render(write_still=False)
        zp = base.exr_read(out / "_passes" / "range.exr")
        z = np.where(np.isfinite(zp) & (zp > 0) & (zp < 10), zp, 0)
        np.save(out / "depth" / f"f_{i:06d}.npy", z.astype(np.float32))
        base.png_labels(out / "labels" / f"f_{i:06d}.png", labels)
        ys, xs = np.nonzero(labels == 1)
        if len(xs):
            frames_meta[i]["roi"] = [float(xs.min() / w), float(ys.min() / h), float((xs.max() + 1) / w), float((ys.max() + 1) / h)]
        if i == pl["settle"] // 2:
            if not len(xs):
                raise RuntimeError("target invisible in the tap frame")
            j = np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2)
            seed_tap = {"frame_id": i, "x": float((xs[j] + .5) / w), "y": float((ys[j] + .5) / h)}
        el = time.perf_counter() - tick
        times.append(el)
        base.json_write(out / "render_times.json", {"engine": "CYCLES", "device": device, "rgb_size": [w, h],
                        "samples": args.samples, "adaptive": True, "denoising": False,
                        "motion_blur_shutter_frames": 0 if args.no_motion_blur else 0.25,
                        "data_samples": 1, "seconds_per_frame": times, "mean_seconds_per_frame": float(np.mean(times)),
                        "wall_seconds": time.perf_counter() - tick0})
        print(f"FIXTURE frame {i + 1}/{n}: {el:.2f}s (rgb {t_rgb:.2f}s)", flush=True)
    if args.only is not None:
        print("DONE preview (no meta.json)", flush=True)
        return
    meta = {"format": "scanforge-synthetic-raw", "version": 1, "generator": "Blender " + bpy.app.version_string + " make_fixture_scene.py",
            "scenario": f"fixture_duck_{args.preset}", "object": "duck_fixture_v1",
            "prompt": "the purple duck figure with a black hat", "fps": FPS, "rgb_size": [w, h], "depth_size": [dw, dh],
            "K": K.ravel().tolist(), "camera_position": "back", "mirrored": False, "seed": seed_tap, "phases": phases,
            "calibration_frames": split["calibration_frames"], "eval_frames": split["eval_frames"], "events": events,
            "up_O": [0.0, 0.0, 1.0], "connectable": True, "observability": "connectable", "split": "dev", "variant": 0,
            "variant_factors": {"object": "duck_fixture_v1", "material": "satin purple / glossy black",
                                "distractor": "desk clutter", "motion": args.preset, "lighting": "world-fixed key+fill"},
            "grips": grips, "frames": frames_meta,
            "depth_sampling": {"method": "native depth-grid Cycles axial Z pass, 1 spp, 0.01 px filter", "invalid": 0,
                               "intrinsics": "pixel-centre scaled RGB K"},
            "render": {"engine": "CYCLES", "device": device, "samples": args.samples, "denoising": False,
                       "motion_blur_shutter_s": 0 if args.no_motion_blur else 1 / 120},
            "fixture": {"regions_file": "object_regions.npy", "regions": REGIONS, "checks": checks,
                        "decal_area_fraction": decals, "holds": info["holds"]},
            "shortened_phases": motion != "a"}
    if appearance == "printed":
        meta["variant_factors"]["material"] = "pad-printed satin-matte purple / glossy black (printed_v1)"
        meta["fixture"]["appearance"] = "printed_v1"
    base.json_write(out / "meta.json", meta)
    for p in (out / "_passes").glob("*.exr"):
        p.unlink()
    (out / "_passes").rmdir()
    print(f"DONE {n} frames, {np.mean(times):.2f} s/frame, {device}", flush=True)


def base_fcurves(action):
    """Blender 5 layered actions: fcurves live in channelbags; older API: action.fcurves."""
    if hasattr(action, "fcurves"):
        try:
            return list(action.fcurves)
        except (AttributeError, TypeError):
            pass
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in strip.channelbags:
                out.extend(bag.fcurves)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--preset", choices=sorted(PRESETS), default="a")
    p.add_argument("--frames", type=int, default=None, help="override the frame count (debug)")
    p.add_argument("--size", type=base.size, default=(1920, 1440))
    p.add_argument("--depth-size", type=base.size, default=(320, 240))
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--voxel", type=float, default=0.0003)
    p.add_argument("--no-motion-blur", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only", type=lambda s: [int(x) for x in s.split(",")], default=None)
    args = p.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
