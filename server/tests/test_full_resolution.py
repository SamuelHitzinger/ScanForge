"""4032x3024 recordings (2026-11-18, EXISTING-PRODUCTS.md R2) are used at their own resolution, not silently reduced to
1920 px, while every 1920x1440 recording keeps exactly the processing (and cache identities) it had."""

from dataclasses import replace

import numpy as np
import pytest

from scanforge_server.config import Settings
from scanforge_server.handheld import adapter as a
from scanforge_server.handheld import ingest
from scanforge_server.handheld.bundle import Bundle
from scanforge_server.handheld.recon import mvs as M, pipeline, sfm as F
from scanforge_server.handheld.synthetic import SceneSpec, make_scene


def test_working_side_keeps_full_resolution_recordings_whole():
    cfg = Settings()
    assert a.working_side((1920, 1440), cfg) == 1920
    assert a.working_side((4032, 3024), cfg) == 4032
    assert a.working_side((3840, 2160), cfg) == 3840
    assert a.working_side((8064, 6048), cfg) == 1920           # above the full-resolution limit: reduced as before
    assert a.working_side((640, 480), cfg) == 1920              # fit_size never enlarges
    assert a.fit_size((4032, 3024), a.working_side((4032, 3024), cfg)) == (4032, 3024)
    assert a.working_side((4032, 3024), Settings(hh_full_res_max_side=0)) == 1920


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    """The same synthetic scene recorded at a 'standard' and a 'full' size (scaled down 12x to keep the test fast:
    160x120 stands for 1920x1440, 336x252 for 4032x3024)."""
    out = {}
    for name, size in (("standard", (160, 120)), ("full", (336, 252))):
        root = tmp_path_factory.mktemp(name)
        make_scene(root, SceneSpec(rgb_size=size, depth_size=(40, 30), fps=10, settle_s=.2, upright_s=.2, scan_s=.8,
                                   noise="none"))
        out[name] = root / "recording"
    return out


def test_intrinsics_follow_the_working_size(recordings):
    small = Settings(hh_max_side=160, hh_full_res_max_side=336, hh_track_side=80)
    cam, sp = a.build_camera(Bundle.load(recordings["full"]), small)
    assert sp["native"] == [336, 252] and sp["working"] == [336, 252] and (cam["width"], cam["height"]) == (336, 252)
    assert max(sp["tracking"]) == 80                             # segmentation still on reduced frames
    capped, sp_capped = a.build_camera(Bundle.load(recordings["full"]), replace(small, hh_full_res_max_side=0))
    assert sp_capped["working"] == [160, 120]
    K_full, K_capped = np.reshape(cam["K"], (3, 3)), np.reshape(capped["K"], (3, 3))
    s = 160 / 336
    # Pixel centres: f scales by s, c as (c + 0.5) * s - 0.5.
    np.testing.assert_allclose(K_capped[0, 0], K_full[0, 0] * s, rtol=1e-9)
    np.testing.assert_allclose(K_capped[:2, 2], (K_full[:2, 2] + 0.5) * s - 0.5, rtol=1e-9)
    standard, sp_std = a.build_camera(Bundle.load(recordings["standard"]), small)
    assert sp_std["working"] == [160, 120]


def test_decoded_limit_grows_with_working_pixels():
    cfg = Settings()
    assert ingest.decoded_limit({"working": [1920, 1440]}, cfg) == cfg.hh_max_decoded_bytes
    assert ingest.decoded_limit({"working": [4032, 3024]}, cfg) == int(cfg.hh_max_decoded_bytes * 4032 * 3024 / (1920 * 1440))


def test_ingest_fingerprint_unchanged_for_standard_recordings(tmp_path, monkeypatch):
    class Ctx:
        def __init__(self, width):
            self.job_dir = tmp_path / str(width)
            root = self.job_dir / "bundle" / "rec"
            root.mkdir(parents=True)
            (root / "manifest.json").write_text('{"format": "scanforge-rgbd", "rgb_format": {"width": %d, "height": %d}}'
                                                % (width, width * 3 // 4))
            self.job = {"recording": {"root": "bundle/rec"}}

    standard, full = ingest._config(Ctx(1920)), ingest._config(Ctx(4032))
    assert "hh_full_res_max_side" not in standard
    assert set(standard) == set(ingest.SETTINGS) | {"hh_route", "ingest_contract_version"}
    assert full["hh_full_res_max_side"] == 4032
    empty = type("C", (), {"job_dir": tmp_path / "none", "job": {}})()
    assert "hh_full_res_max_side" not in ingest._config(empty)      # nothing unpacked yet: read only, nothing made
    assert not (tmp_path / "none").exists()


def test_feature_size_is_explicit_and_old_stamps_still_match(tmp_path):
    K = np.array([[1400.0, 0, 959.5], [0, 1400.0, 719.5], [0, 0, 1]])
    default = F.SfmConfig()
    assert "max_image_side" not in F.config_identity(default)          # every earlier solve's stamp still matches
    commands = F._commands(tmp_path, K, default)
    assert "--FeatureExtraction.max_image_size" not in commands[0][2]
    full = replace(default, max_image_side=4032)
    assert F.config_identity(full)["max_image_side"] == 4032
    args = F._commands(tmp_path, K, full)[0][2]
    assert args[args.index("--FeatureExtraction.max_image_size") + 1] == "4032"


def test_resolution_policy():
    # Off by default: a 4032 recording keeps the 1920 budgets unless full_resolution is turned on.
    default = pipeline.ReconConfig()
    assert not default.full_resolution
    same, record = pipeline.resolution_policy(default, 4032)
    assert same is default and not record["full_resolution"]
    config = replace(default, full_resolution=True)
    same, record = pipeline.resolution_policy(config, 1920)
    assert same is config and not record["full_resolution"]
    full, record = pipeline.resolution_policy(config, 4032)
    assert full.sfm.max_image_side == 4032 and full.mvs.max_side == round(M.MvsConfig().max_side * 4032 / 1920)
    assert record["full_resolution"] and record["feature_max_side"] == 4032 and record["stereo_max_side"] == full.mvs.max_side
    # Off, or explicit settings: left alone.
    off, record = pipeline.resolution_policy(replace(config, full_resolution=False), 4032)
    assert off.sfm.max_image_side is None and off.mvs.max_side == M.MvsConfig().max_side and not record["full_resolution"]
    explicit = replace(config, sfm=replace(config.sfm, max_image_side=1600), mvs=replace(config.mvs, max_side=1500))
    kept, _ = pipeline.resolution_policy(explicit, 4032)
    assert kept.sfm.max_image_side == 1600 and kept.mvs.max_side == 1500


def test_new_setting_is_not_in_the_ingest_code_fingerprint():
    """Provenance fingerprints the values of every literal ``settings.<name>`` the stage's code reads; the new
    full-resolution setting must not tie 1920 jobs to its value (Sol's review, 2026-11-18)."""
    from scanforge_server.handheld import provenance

    files = provenance.code_closure(["scanforge_server.handheld.ingest"])
    assert files and "hh_full_res_max_side" not in provenance.settings_read(files)


def test_video_of_another_size_than_the_manifest_is_refused(recordings):
    from scanforge_server.tools import ToolError

    bundle = Bundle.load(recordings["standard"])
    for seg in bundle.manifest.get("video_segments", []):
        seg["width"], seg["height"] = 80, 60
    with pytest.raises(ToolError, match="Recorded video is 80x60"):
        a.build_camera(bundle, Settings(hh_max_side=160, hh_track_side=80))
