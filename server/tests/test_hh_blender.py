"""Real Blender contract checks; opt in with SCANFORGE_SLOW=1.

The render test catches camera-axis/pixel-centre mistakes, radial depth saved as z,
flipped categorical passes, RGB/label misalignment and broken pack interoperability.
Artifacts and render timings remain in pytest's temporary directory.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from scanforge_server.handheld.bundle import Bundle, R_CAM_FROM_DEVICE
from scanforge_server.handheld.synthetic import AMBIGUOUS, SCENARIOS

slow = pytest.mark.skipif(os.environ.get("SCANFORGE_SLOW") != "1", reason="slow")
BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
SCRIPT = BENCH / "make_handheld_scene.py"
BLENDER = os.environ.get("BLENDER_EXE", r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")


@slow
def test_catalogue_and_motion_contract():
    assert SCRIPT.is_file(), "Blender generator is missing"
    spec = importlib.util.spec_from_file_location("hh_blender", SCRIPT)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    catalogue = json.loads((BENCH / "handheld_scenarios.json").read_text())
    assert set(gen.SCENARIOS) == set(SCENARIOS)
    assert set(gen.AMBIGUOUS) == set(AMBIGUOUS)
    dev, evaluation = catalogue["dev"], catalogue["eval"]
    assert {s["scenario"] for s in dev} == set(SCENARIOS)
    assert {s["scenario"] for s in evaluation} == set(SCENARIOS)
    assert {s["variant"] for s in dev}.isdisjoint(s["variant"] for s in evaluation)
    for split in (dev, evaluation):
        assert len({s["id"] for s in split}) == len(split)
        for scenario in SCENARIOS:
            cases = [s for s in split if s["scenario"] == scenario]
            assert len(cases) == 6  # two target variants, three independent repeats
    factors = [gen.variant_factors(v, 0) for v in (0, 100)]
    for key in ("object", "material", "distractor", "motion", "lighting"):
        assert factors[0][key] != factors[1][key]
    for scenario in SCENARIOS:
        schedule = gen.schedule(scenario, 60)
        assert schedule["calibration_frames"]
        assert set(schedule["calibration_frames"]).isdisjoint(schedule["eval_frames"])
        for event in schedule["events"]:
            assert event["calibration_frames"] == schedule["calibration_frames"]
            assert max(event["calibration_frames"]) < event["frames"][0]
        states = [gen.state(scenario, u, factors[0]) for u in (0, .5, 1)]
        for st in states:
            np.testing.assert_allclose(st["T_WC"] @ st["T_CO"], st["T_WO"], atol=1e-10)
        if scenario == "co_motion":
            np.testing.assert_allclose(states[0]["T_CO"], states[-1]["T_CO"], atol=1e-10)
            assert not np.allclose(states[0]["T_WC"], states[-1]["T_WC"])
        if scenario == "camera_orbit":
            np.testing.assert_allclose(states[0]["T_WO"], states[-1]["T_WO"])
        if scenario == "turntable_hand":
            np.testing.assert_allclose(states[0]["T_WC"], states[1]["T_WC"])
        if scenario in ("setdown", "release_recontact"):
            assert states[1]["T_WO"][2, 3] < states[0]["T_WO"][2, 3] - .05
            assert not states[1]["hands"]
        if scenario == "regrip":
            assert set(states[0]["hands"]) == {"below"}
            assert set(states[1]["hands"]) == {"below", "side"}
            assert set(states[2]["hands"]) == {"side"}
        if scenario == "support_contact":
            assert states[1]["hands"] == {"back": 0}
            assert states[1]["T_WO"][2, 3] == pytest.approx(factors[0]["object"]["half"][2])
        if scenario in ("clutter", "foreground_crossing"):
            assert states[0]["occluder"] is None and states[1]["occluder"] is not None
        if scenario == "feature_covered":
            assert "feature" not in states[0]["hands"] and "feature" in states[1]["hands"]
        if scenario == "same_depth_distractor":
            for st in states:
                cd = np.linalg.inv(st["T_WC"]) @ st["distractor"]
                assert cd[2, 3] == pytest.approx(st["T_CO"][2, 3])
        if scenario == "underside":
            assert states[-1]["T_WO"][2, 2] < 0


def _run(cmd, log, timeout=1800):
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout,
                                cwd=BENCH.parent)
    assert result.returncode == 0, log.read_text(encoding="utf-8", errors="replace")[-6000:]


@slow
def test_real_render_pack_and_reprojection(tmp_path):
    assert SCRIPT.is_file(), "Blender generator is missing"
    assert Path(BLENDER).is_file(), f"Set BLENDER_EXE: {BLENDER} does not exist"
    raw, packed = tmp_path / "raw", tmp_path / "packed"
    _run([BLENDER, "-b", "--python-exit-code", "1", "--python", str(SCRIPT), "--",
          str(raw), "regrip", "--frames", "60", "--size", "640x480",
          "--depth-size", "256x192", "--engine", "CYCLES", "--seed", "17"], tmp_path / "render.log")
    _run([sys.executable, "-m", "scanforge_server.handheld.synthetic", "pack", str(raw),
          str(packed), "--noise", "none"], tmp_path / "pack.log")
    bundle = Bundle.load(packed / "recording")
    report = bundle.verify()
    assert report["ok"], report
    assert bundle.validate_for_handheld() == []
    meta = json.loads((raw / "meta.json").read_text())
    assert len(meta["frames"]) == len(bundle.frames) == 60
    gt = json.loads((packed / "gt/meta.json").read_text())
    for key in ("calibration_frames", "eval_frames", "events", "variant_factors"):
        assert gt[key] == meta[key]
    assert max(meta["calibration_frames"]) < min(e["frames"][0] for e in meta["events"])
    mesh = trimesh.load(raw / "object.ply", process=False)
    assert mesh.is_watertight
    assert .05 < max(mesh.extents) < .30
    assert (raw / "hand.ply").is_file() and (raw / "hand_poses.json").is_file()
    K = np.array(meta["K"]).reshape(3, 3)
    poses = json.loads((raw / "poses.json").read_text())["frames"]
    scores, color_scores, plane_errors = [], [], []
    for row, frame in zip(poses, meta["frames"]):
        i = row["id"]
        labels = cv2.imread(str(raw / "labels" / f"f_{i:06d}.png"), 0)
        rgb = cv2.imread(str(raw / "rgb" / f"f_{i:06d}.png"))
        z = np.load(raw / "depth" / f"f_{i:06d}.npy")
        assert labels.shape == (480, 640) and z.shape == (192, 256)
        assert z.dtype == np.float32 and np.isfinite(z).all() and (z >= 0).all()
        assert set(np.unique(labels)).issubset(range(6))
        T = np.array(row["T_CO"]).reshape(4, 4)
        WC = np.array(row["T_WC"]).reshape(4, 4)
        WD = Rotation.from_quat(frame["attitude"]).as_matrix()
        np.testing.assert_allclose(WD, WC[:3, :3] @ R_CAM_FROM_DEVICE["back"], atol=1e-6)
        np.testing.assert_allclose(frame["gravity_dev"], WD.T @ [0, 0, -1], atol=1e-6)
        assert frame["gravity_dev"][1] < -.8  # device +y points up: held portrait
        p = np.asarray(mesh.vertices) @ T[:3, :3].T + T[:3, 3]
        uv = p @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        silhouette = np.zeros_like(labels)
        for face in mesh.faces:
            cv2.fillConvexPoly(silhouette, np.rint(uv[face]).astype(np.int32), 1)
        interior = cv2.erode(silhouette, np.ones((5, 5), np.uint8)).astype(bool)
        interior &= ~cv2.dilate(np.isin(labels, [2, 3, 4, 5]).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        assert interior.sum() > 100
        scores.append(float((labels[interior] == 1).mean()))
        hand = cv2.erode((labels == 2).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if hand.any():
            b, g, r = rgb[hand].astype(float).T
            color_scores.append(float(((r > g * 1.3) & (b > g * 1.3)).mean()))
        # Independent plane check: reconstructed table samples must lie on world z=0.
        kd = K.copy()
        kd[0] *= 256 / 640
        kd[1] *= 192 / 480
        kd[0, 2] = (K[0, 2]+.5)*256/640-.5
        kd[1, 2] = (K[1, 2]+.5)*192/480-.5
        y, x = np.indices(z.shape)
        rays = np.stack([(x-kd[0, 2])/kd[0, 0], (y-kd[1, 2])/kd[1, 1], np.ones_like(x)], -1)
        xyz = (rays * z[..., None]) @ WC[:3, :3].T + WC[:3, 3]
        table = cv2.erode((labels == 5).astype(np.uint8), np.ones((7, 7), np.uint8))
        table = table[np.minimum(np.rint((y+.5)*480/192-.5).astype(int), 479),
                      np.minimum(np.rint((x+.5)*640/256-.5).astype(int), 639)] > 0
        if table.any():
            plane_errors.extend(np.abs(xyz[..., 2][table & (z > 0)]).tolist())
    assert min(scores) > .95
    assert color_scores and min(color_scores) > .95
    assert plane_errors and np.percentile(plane_errors, 95) < .001
    seed = meta["seed"]
    lab = cv2.imread(str(raw / "labels" / f"f_{seed['frame_id']:06d}.png"), 0)
    assert lab[round(seed["y"]*480-.5), round(seed["x"]*640-.5)] == 1
    metrics = {"frames": 60, "minimum_reprojection_interior": min(scores),
               "mean_reprojection_interior": float(np.mean(scores)),
               "minimum_magenta_hand_agreement": min(color_scores),
               "table_z_error_p95_m": float(np.percentile(plane_errors, 95))}
    (tmp_path / "verification.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"artifacts": str(tmp_path), **metrics}))
