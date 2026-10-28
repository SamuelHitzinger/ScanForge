"""Real codec round trips and independent checks of procedural ground truth."""
import json
import subprocess

import cv2
import numpy as np
import pytest
import trimesh

from scanforge_server.handheld import synthetic as syn
from scanforge_server.handheld.bundle import Bundle


TRANSITIONS = ("release_recontact", "support_contact", "feature_covered", "underside", "same_depth_distractor",
               "foreground_crossing", "exit_reentry", "locally_symmetric", "co_motion")


def spec(**kwargs):
    return syn.SceneSpec(fps=10, settle_s=.2, upright_s=.2, scan_s=2.1,
                         rgb_size=(96, 72), depth_size=(24, 18), noise="none", **kwargs)


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    return syn.render_raw(tmp_path_factory.mktemp("hh-raw") / "raw", spec())


def test_transition_catalog():
    assert set(TRANSITIONS) <= set(syn.SCENARIOS)


def test_pack_mirror_drop_gap(raw, tmp_path):
    meta = json.loads((raw / "meta.json").read_text())
    meta.update(mirrored=True, camera_position="front")
    # Restore the shared fixture after the pack.
    original = (raw / "meta.json").read_bytes()
    try:
        (raw / "meta.json").write_text(json.dumps(meta))
        out = syn.pack_raw(raw, tmp_path, noise="none", drop_depth_every=4, gap=.5, segment_seconds=.8)
    finally:
        (raw / "meta.json").write_bytes(original)
    b = Bundle.load(out / "recording")
    r = b.verify()
    assert r["ok"], r["errors"]
    assert r["mirrored"] and r["camera_position"] == "front"
    assert r["flags"]["depth_missing"] == len(b.frames) // 4
    assert r["timing"]["rgb_gaps"] == r["timing"]["depth_gaps"] == 1
    assert r["depth_frames"] == len(b.frames) - len(b.frames) // 4
    for f in b.frames:
        if f.get("depth_missing"):
            assert not {"chunk", "chunk_frame", "t_depth"} & f.keys()
        else:
            clean = np.load(raw / "depth" / f"f_{f['id']:06d}.npy")
            np.testing.assert_array_equal(np.nan_to_num(b.depth(f)), np.fliplr(clean))
    for seg in b.manifest["video_segments"]:
        p = b.root / seg["file"]
        info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=codec_name,codec_tag_string,has_b_frames", "-of", "json", str(p)]))
        stream = info["streams"][0]
        assert (stream["codec_name"], stream["codec_tag_string"], stream["has_b_frames"]) == ("hevc", "hvc1", 0)
        assert syn.video_frame_count(p) == seg["frames"]
        cap = cv2.VideoCapture(str(p))
        got = []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            got.append(image)
        cap.release()
        assert len(got) == seg["frames"]
        rows = [f for f in b.frames if f.get("seg") == seg["index"]]
        assert [f["seg_frame"] for f in rows] == list(range(len(got)))
        for image, f in zip(got, rows):
            source = cv2.imread(str(raw / "rgb" / f"f_{f['id']:06d}.png"))
            err = np.abs(image.astype(float) - np.fliplr(source)).mean()
            assert err < 20  # lossy HEVC, also catches reordering and a missed mirror
    for name in ("frames.jsonl", "motion.jsonl"):
        entry = b.manifest["metadata"][name]
        data = (b.root / name).read_bytes()
        assert entry["bytes"] == len(data) and entry["lines"] == len(data.splitlines())


@pytest.mark.parametrize("scenario", ("turntable_hand", "camera_orbit", "both", "regrip", "setdown", "clutter") + TRANSITIONS)
def test_scene_ground_truth(tmp_path, scenario):
    raw = syn.render_raw(tmp_path / "raw", spec(scenario=scenario))
    meta = json.loads((raw / "meta.json").read_text())
    poses = json.loads((raw / "poses.json").read_text())["frames"]
    assert meta["observability"] in ("connectable", "ambiguous")
    assert meta["connectable"] == (meta["observability"] == "connectable")
    assert meta["split"] == "dev" and meta["variant"] == 0
    assert set(meta["calibration_frames"]).isdisjoint(meta["eval_frames"])
    for event in meta["events"]:
        assert event["calibration_frames"] and max(event["calibration_frames"]) < event["frames"][0]
        assert event["calibration_frames"] == meta["calibration_frames"]
        assert set(event["calibration_frames"]).isdisjoint(meta["eval_frames"])
    sd = meta["seed"]
    lab = cv2.imread(str(raw / "labels" / f"f_{sd['frame_id']:06d}.png"), 0)
    assert lab[round(sd["y"] * lab.shape[0] - .5), round(sd["x"] * lab.shape[1] - .5)] == 1
    mesh = trimesh.load(raw / "object.ply", process=False)
    K = np.asarray(meta["K"]).reshape(3, 3)
    scores = []
    visible_counts = []
    for row in poses:
        T = np.asarray(row["T_CO"]).reshape(4, 4)
        wc, wo = (np.asarray(row[k]).reshape(4, 4) for k in ("T_WC", "T_WO"))
        np.testing.assert_allclose(wc @ T, wo, atol=1e-10)
        np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-10)
        labels = cv2.imread(str(raw / "labels" / f"f_{row['id']:06d}.png"), 0)
        visible_counts.append(int((labels == 1).sum()))
        points = np.asarray(mesh.vertices) @ T[:3, :3].T + T[:3, 3]
        uv = points @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        silhouette = np.zeros_like(labels)
        for face in mesh.faces:
            cv2.fillConvexPoly(silhouette, np.rint(uv[face]).astype(np.int32), 1)
        # Full-surface GT includes invisible vertices. Check projected mesh interiors only
        # where the image is unoccluded, allowing one rasterisation pixel at silhouettes.
        interior = cv2.erode(silhouette, np.ones((3, 3), np.uint8)).astype(bool)
        interior &= ~np.isin(labels, [2, 4, 5])
        if interior.any():
            scores.append(float((labels[interior] == 1).mean()))
    assert scores and np.mean(scores) > .95
    if scenario == "exit_reentry":
        assert min(visible_counts) == 0 and visible_counts[-1] > 0
    if scenario == "co_motion":
        Ts = np.array([p["T_CO"] for p in poses])
        np.testing.assert_allclose(Ts, np.broadcast_to(Ts[0], Ts.shape), atol=1e-8)


def test_split_variants_change_all_factors(tmp_path):
    metas, rgb, meshes = [], [], []
    for split, variant in (("dev", 0), ("eval", 1)):
        raw = syn.render_raw(tmp_path / split, spec(scenario="clutter", split=split, variant=variant))
        metas.append(json.loads((raw / "meta.json").read_text()))
        rgb.append((raw / "rgb/f_000000.png").read_bytes())
        meshes.append((raw / "object.ply").read_bytes())
    assert meshes[0] != meshes[1] and rgb[0] != rgb[1]
    for key in ("object", "material", "distractor", "motion", "lighting"):
        assert metas[0]["variant_factors"][key] != metas[1]["variant_factors"][key]


def test_packed_gt_preserves_frozen_metadata(raw, tmp_path):
    out = syn.pack(raw, tmp_path, noise="none")
    original = json.loads((raw / "meta.json").read_text())
    gt = json.loads((out / "gt/meta.json").read_text())
    for key in ("calibration_frames", "eval_frames", "events", "observability", "split", "variant", "variant_factors"):
        assert gt[key] == original[key]
    assert not (out / "recording/gt").exists()


def test_pack_cli(raw, tmp_path):
    assert syn.main(["pack", str(raw), str(tmp_path), "--noise", "none", "--drop-depth", "3", "--gap", ".3"]) == 0
    b = Bundle.load(tmp_path / "recording")
    assert b.verify()["ok"] and b.verify()["flags"]["depth_missing"] == 8


def test_renderer_deterministic(raw, tmp_path):
    again = syn.render_raw(tmp_path / "raw", spec())
    for name in ("meta.json", "poses.json", "object.ply", "rgb/f_000013.png", "depth/f_000013.npy", "labels/f_000013.png"):
        assert (raw / name).read_bytes() == (again / name).read_bytes()


@pytest.mark.parametrize("scenario", ["turntable_hand", "locally_symmetric"])
def test_object_mesh_is_external_surface(tmp_path, scenario):
    s = spec(scenario=scenario)
    raw = syn.render_raw(tmp_path / "raw", s)
    mesh = trimesh.load(raw / "object.ply", process=False)
    assert mesh.is_watertight
    outward = mesh.triangles_center + mesh.face_normals * .0001
    inside = np.zeros(len(outward), bool)
    for pr in syn._target_prims(s):
        local = (outward - pr.T_BP[:3, 3]) @ pr.T_BP[:3, :3]
        inside |= np.array([pr.contains(p) for p in local])
    assert inside.mean() < .01  # no internal overlap faces in the reference surface


def test_feature_occluding_hand_has_ground_truth(tmp_path):
    raw = syn.render_raw(tmp_path / "raw", spec(scenario="feature_covered"))
    meta = json.loads((raw / "meta.json").read_text())
    assert any(g["name"] == "feature" for g in meta["grips"])
    hand_poses = json.loads((raw / "hand_poses.json").read_text())["frames"]
    assert len(hand_poses) == len(meta["frames"])
    hands = [h for f in hand_poses for h in f["hands"] if h["hand"] == "feature_hand"]
    assert hands and all(len(h["T_OH"]) == 16 for h in hands)


def test_noise_scales_with_squared_depth_and_is_independent():
    cfg = syn.DepthNoise(correlation_px=0, hole_fraction=0, edge_px=0)
    for z in (.3, .6):
        clean = np.full((200, 200), z, np.float32)
        a, _ = syn.noisy_depth(clean, 1, cfg)
        b, _ = syn.noisy_depth(clean, 2, cfg)
        assert np.std(a - clean) == pytest.approx(.001 * (z / .3) ** 2, rel=.03)
        assert abs(np.corrcoef((a - clean).ravel(), (b - clean).ravel())[0, 1]) < .03
    clean[:, 100:] = .8
    z, conf = syn.noisy_depth(clean, 0)
    assert np.any(z == 0) and np.any(conf == 1)
    assert np.any((z[:, 99:101] > .61) & (z[:, 99:101] < .79))
