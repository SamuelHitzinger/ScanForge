"""Edge-case options of the synthetic handheld generator (fast pipeline tier)."""
import dataclasses
import hashlib
import json
import shutil
import threading

import cv2
import numpy as np
import pytest
import trimesh

from scanforge_server.handheld import adapter as a
from scanforge_server.handheld import synthetic as syn
from scanforge_server.handheld.bundle import Bundle
from scanforge_server.handheld.ingest import st_ingest
from scanforge_server.pipeline.stages import Context

# fps 10: settle frames 0-1, upright 2-3, scan 4-24 (t = 0.4 .. 2.4 s from the first frame)
SMALL = dict(fps=10, settle_s=.2, upright_s=.2, scan_s=2.1, rgb_size=(96, 72), depth_size=(24, 18), noise="none")
NEW_FRAME_KEYS = syn.PRESENCE_KEYS
# Recorded with the generator before the edge-case options existed (same venv; re-record only
# if numpy / OpenCV change the rendering, never to cover a generator change).
BEFORE = {"turntable_hand": "0446317b3487dd8eacb49a0a5a408931e04a9663a29c35f485b4631a8c82ed15",
          "regrip": "3f3bd88481b34d90e3bac99530732dba8c74f720126e9a2463d481f5ecc21e9c"}


def spec(**kwargs):
    return syn.SceneSpec(**{**SMALL, **kwargs})


def meta(raw):
    return json.loads((raw / "meta.json").read_text())


def labels(raw, i):
    return cv2.imread(str(raw / "labels" / f"f_{i:06d}.png"), cv2.IMREAD_UNCHANGED)


def rgb(raw, i):
    return cv2.imread(str(raw / "rgb" / f"f_{i:06d}.png")).astype(float)


def depth(raw, i):
    return np.load(raw / "depth" / f"f_{i:06d}.npy")


def same_frame(x, y, i):
    return all((x / sub / f"f_{i:06d}.{ext}").read_bytes() == (y / sub / f"f_{i:06d}.{ext}").read_bytes()
               for sub, ext in (("rgb", "png"), ("labels", "png"), ("depth", "npy")))


def digest(raw):
    h = hashlib.sha256()
    m = meta(raw)
    m.pop("edge_options")
    for f in m["frames"]:
        for k in NEW_FRAME_KEYS:
            f.pop(k)
    h.update(json.dumps(m, indent=1).encode())
    h.update((raw / "poses.json").read_bytes())
    for i in (0, 5, 13, 24):
        h.update(cv2.imread(str(raw / f"rgb/f_{i:06d}.png"), cv2.IMREAD_UNCHANGED).tobytes())
        h.update(labels(raw, i).tobytes())
        h.update(depth(raw, i).tobytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return syn.render_raw(tmp_path_factory.mktemp("edge-base") / "raw", spec())


def render(tmp_path, **kwargs):
    return syn.render_raw(tmp_path / "raw", spec(**kwargs))


@pytest.mark.parametrize("scenario", sorted(BEFORE))
def test_default_spec_renders_as_before(tmp_path, scenario):
    raw = render(tmp_path, scenario=scenario)
    assert digest(raw) == BEFORE[scenario]
    m = meta(raw)
    assert m["edge_options"] == {"target_hidden": [], "hand_hidden": [], "border_cut": None, "exposure": []}
    assert all(f["exposure_gain"] == 1 and not f["target_hidden"] and not f["hand_hidden"] for f in m["frames"])


def test_target_hidden(base, tmp_path):
    raw = render(tmp_path, target_hidden=((1.0, 1.5),))
    hidden = range(10, 15)
    assert (raw / "poses.json").read_bytes() == (base / "poses.json").read_bytes()   # the GT pose continues
    for f in meta(raw)["frames"]:
        i = f["id"]
        if i in hidden:
            lab = labels(raw, i)
            assert f["target_hidden"] and not f["target_visible"] and f["target_px"] == 0 and f["roi"] is None
            assert not (lab == 1).any() and f["hand_visible"] and (lab == 2).sum() == f["hand_px"]
            assert np.abs(rgb(raw, i) - rgb(base, i)).max() > 50
            assert (depth(raw, i) >= depth(base, i)).all() and (depth(raw, i) > depth(base, i) + .01).any()
        else:
            assert not f["target_hidden"] and f["target_visible"] and same_frame(raw, base, i)


def test_hand_hidden_and_background_only(base, tmp_path):
    raw = render(tmp_path / "hand", hand_hidden=((.5, 1.0),))
    for f in meta(raw)["frames"]:
        lab = labels(raw, f["id"])
        if 5 <= f["id"] < 10:
            assert f["hand_hidden"] and f["hand_px"] == 0 and not (lab == 2).any()
            assert f["target_visible"] and (lab == 1).sum() >= (labels(base, f["id"]) == 1).sum()
            assert (depth(raw, f["id"]) >= depth(base, f["id"])).all()
        else:
            assert f["hand_visible"] and same_frame(raw, base, f["id"])
    raw = render(tmp_path / "empty", target_hidden=((1.0, 1.5),), hand_hidden=((1.0, 1.5),))
    for f in meta(raw)["frames"][10:15]:
        assert set(np.unique(labels(raw, f["id"]))) <= {0, 5}       # background only: room + table
        assert not f["target_visible"] and not f["hand_visible"]


def test_border_cut_shifts_target_and_keeps_labels_exact(base, tmp_path):
    raw = render(tmp_path, border_cut=(.8, 2.0, .4))
    m, poses = meta(raw), json.loads((raw / "poses.json").read_text())["frames"]
    mesh = trimesh.load(raw / "object.ply", process=False)
    K = np.asarray(m["K"]).reshape(3, 3)
    W = m["rgb_size"][0]
    for f, row in zip(m["frames"], poses):
        i = f["id"]
        if not 9 <= i < 20:                     # frame 8 (t = 0.8 s) is the ramp's zero
            assert same_frame(raw, base, i) and not f["border_cut"]
            continue
        lab, before = labels(raw, i), labels(base, i)
        T = np.asarray(row["T_CO"]).reshape(4, 4)
        p = np.asarray(mesh.vertices) @ T[:3, :3].T + T[:3, 3]
        if 10 <= i < 19:
            # fully applied from 0.95 to 1.85 s: ~40 % of the projected width outside the image
            u = p[:, 0] / p[:, 2] * K[0, 0] + K[0, 2]
            outside = max(u.max() - (W - .5), -.5 - u.min()) / (u.max() - u.min())   # nearer side
            assert outside == pytest.approx(.4, abs=.06)
            assert f["target_visible"] and f["border_cut"]
            assert (lab == 1).sum() < (before == 1).sum()
        # labels follow the shifted pose: projected interiors are target except where the hand is
        uv = p @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        silhouette = np.zeros_like(lab)
        for face in mesh.faces:
            cv2.fillConvexPoly(silhouette, np.rint(uv[face]).astype(np.int32), 1)
        interior = cv2.erode(silhouette, np.ones((3, 3), np.uint8)).astype(bool) & (lab != 2)
        assert interior.sum() > 100 and (lab[interior] == 1).mean() > .97
    seed = m["seed"]
    assert seed["frame_id"] == 1       # the settle tap is outside the cut: the usual rule


def test_exposure_ramps_rgb_only(base, tmp_path):
    raw = render(tmp_path, exposure=((0., .5, .05, 1.), (1.5, 1.8, .1, .1)))
    m = meta(raw)
    for f in m["frames"]:
        t = f["id"] / 10
        want = .05 + .95 * t / .5 if t < .5 else .1 if 1.5 <= t < 1.8 else 1.
        assert f["exposure_gain"] == pytest.approx(want, abs=1e-6)
        i = f["id"]
        assert (raw / f"labels/f_{i:06d}.png").read_bytes() == (base / f"labels/f_{i:06d}.png").read_bytes()
        assert np.array_equal(depth(raw, i), depth(base, i))
        if want == 1:
            assert same_frame(raw, base, i)
        else:
            assert rgb(raw, i).mean() == pytest.approx(want * rgb(base, i).mean(), abs=1.5)
    assert m["frames"][1]["exposure_gain"] < syn.SEED_MIN_GAIN <= m["frames"][4]["exposure_gain"]
    assert m["seed"]["frame_id"] == 4                      # settle is too dark: first scan frame


def test_exposure_survives_pack_and_presence_reaches_gt(tmp_path):
    raw = syn.render_raw(tmp_path / "raw", spec(rgb_size=(160, 120), exposure=((1.5, 1.8, .1, .1),),
                                               target_hidden=((.6, .9),)))
    out = syn.pack(raw, tmp_path, noise="none", gap=.5)
    m, gt = meta(raw), json.loads((tmp_path / "gt/meta.json").read_text())
    rows = {json.loads(line)["id"]: json.loads(line) for line in (out / "recording/frames.jsonl").read_text().splitlines()}
    assert gt["edge_options"] == m["edge_options"]
    assert [p["id"] for p in gt["frame_presence"]] == [f["id"] for f in m["frames"]]
    for p, f in zip(gt["frame_presence"], m["frames"]):
        assert {k: p[k] for k in NEW_FRAME_KEYS} == {k: f[k] for k in NEW_FRAME_KEYS}
        assert p["t"] == rows[p["id"]]["t_rgb"]                # packed clock, gap included
    decoded = dict(a.decode_rgb(Bundle.load(out / "recording")))
    dark, bright = decoded[16].mean(), decoded[13].mean()
    assert dark < .3 * bright


def test_seed_placement(tmp_path):
    def seed_frame(name, **kwargs):
        m = meta(render(tmp_path / name, **kwargs))
        f = m["frames"][m["seed"]["frame_id"]]
        assert f["target_visible"] and not f["border_cut"] and f["exposure_gain"] >= syn.SEED_MIN_GAIN
        lab = labels(tmp_path / name / "raw", f["id"])
        assert lab[round(m["seed"]["y"] * lab.shape[0] - .5), round(m["seed"]["x"] * lab.shape[1] - .5)] == 1
        return f["id"]

    assert seed_frame("plain") == 1                                   # middle of settle
    assert seed_frame("hidden", target_hidden=((0, .45),)) == 5       # first good scan frame
    assert seed_frame("cut", border_cut=(0., .8, .4)) >= 7            # the cut eases out over 0.7-0.8 s
    with pytest.raises(ValueError, match="seed"):
        render(tmp_path / "never", target_hidden=((0, 3.),))


@pytest.mark.parametrize("bad", [dict(target_hidden=((1., .5),)), dict(hand_hidden=((-1, 1),)),
                                 dict(border_cut=(0, 1, 1.2)), dict(border_cut=(1, 1, .3)),
                                 dict(exposure=((0, 1, -.1, 1),)), dict(exposure=((0, 1, 1),))])
def test_invalid_edge_options(tmp_path, bad):
    with pytest.raises(ValueError):
        render(tmp_path, **bad)


def tiny(preset, **kwargs):
    return dataclasses.replace(preset, fps=10, rgb_size=(96, 72), depth_size=(24, 18), noise="none", **kwargs)


def test_edge_case_presets_render_and_pack(tmp_path):
    assert set(syn.EDGE_CASES) == {"empty_start", "leave_return", "no_hand", "hand_only", "hand_object",
                                   "background_only", "border_cut", "dark"}
    for name, preset in syn.EDGE_CASES.items():
        assert preset.rgb_size == (320, 240) and preset.fps == 30
        assert 60 <= len(syn._timeline(preset)) <= 120               # 2-4 s at 30 fps
        out = syn.make_scene(tmp_path / name, tiny(preset), keep_raw=False)
        b = Bundle.load(out / "recording")
        r = b.verify()
        assert r["ok"], (name, r["errors"])
        gt = json.loads((out / "gt/meta.json").read_text())
        pres = gt["frame_presence"]
        tv, hv = [p["target_visible"] for p in pres], [p["hand_visible"] for p in pres]
        assert sum(tv) >= 10, name                                        # plenty for a seed
        assert pres[gt["seed"]["frame_id"]]["target_visible"]
        expect = {
            "empty_start": not any(tv[:10]) and not any(hv[:5]) and all(tv[10:]) and all(hv[5:]),
            "leave_return": not any(hv) and not any(tv[15:22]) and all(tv[:15] + tv[22:]),
            "no_hand": all(tv) and not any(hv),
            "hand_only": any(h and not t for t, h in zip(tv, hv)) and all(hv),
            "hand_object": all(tv) and all(hv),
            "background_only": any(not t and not h for t, h in zip(tv, hv)) and all(tv[:15]),
            "border_cut": any(p["border_cut"] for p in pres) and all(tv),
            "dark": min(p["exposure_gain"] for p in pres) < .1 and gt["seed"]["frame_id"] == 10,
        }[name]
        assert expect, (name, tv, hv)


def test_real_ingest_reads_an_edge_case(tmp_path):
    scene = syn.make_scene(tmp_path / "scene", dataclasses.replace(
        syn.EDGE_CASES["empty_start"], fps=10, rgb_size=(160, 120), depth_size=(40, 30), noise="none"))
    shutil.copytree(scene / "recording", tmp_path / "job" / "bundle" / "recording")
    ctx = Context(tmp_path / "job", {"input_type": "handheld", "recording": {"root": "bundle/recording"}},
                  threading.Event(), lambda *args: None, lambda patch: None)
    st_ingest(ctx)
    table = a.load_frame_table(tmp_path / "job")
    gt = json.loads((scene / "gt/meta.json").read_text())
    assert len(table["frames"]) == gt["frames"] == 30
    assert table["seed"]["frame_id"] == gt["seed"]["frame_id"] == 10
    rois = {f["id"]: f["roi"] for f in table["frames"]}
    assert all((rois[p["id"]] is not None) == (p["target_px"] >= 30) for p in gt["frame_presence"])


def test_make_cli_edge_case_with_override(tmp_path):
    assert syn.main(["make", str(tmp_path), "--edge-case", "dark", "--fps", "10", "--size", "96", "72",
                     "--depth-size", "24", "18", "--noise", "none", "--hand-hidden", "0:0.3,2.5:2.7",
                     "--border-cut", "1.2:1.8:0.3"]) == 0
    m = meta(tmp_path / "raw")
    assert m["fps"] == 10 and m["rgb_size"] == [96, 72] and m["scenario"] == "turntable_hand"
    assert m["edge_options"] == {"target_hidden": [], "hand_hidden": [[0, .3], [2.5, 2.7]],
                                 "border_cut": [1.2, 1.8, .3], "exposure": [list(x) for x in syn.EDGE_CASES["dark"].exposure]}
    assert Bundle.load(tmp_path / "recording").verify()["ok"]
    with pytest.raises(SystemExit):
        syn.main(["make", str(tmp_path), "--target-hidden", "0:1:2"])
