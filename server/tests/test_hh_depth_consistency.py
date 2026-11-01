"""Temporal depth consistency of the BundleSDF route's global refinement (scripts/bundlesdf/
scanforge_route.py, docs/BUNDLESDF-ROUTE.md "Depth consistency"). CPU only: a textured plane
seen by a sliding camera, with flying pixels and a contradicted spike in one frame."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from test_hh_route import script

H, W, F = 100, 120, 100.
K = np.array([[F, 0, (W - 1) / 2], [0, F, (H - 1) / 2], [0, 0, 1]])
Z, BACK = .3, .5   # the object plane and the sheet behind it


def view(tx):
    """Depth, object mask and object->camera pose of a 10 x 8 cm plane at Z, camera shifted by tx."""
    T = np.eye(4)
    T[:3, 3] = (tx, 0, Z)
    v, u = np.indices((H, W), dtype=float)
    x, y = (u - K[0, 2]) * Z / F - tx, (v - K[1, 2]) * Z / F
    mask = (np.abs(x) < .05) & (np.abs(y) < .04)
    return np.where(mask, Z, BACK), mask, T


def frames(n=9, step=.006):
    return [view(step * (k - n // 2)) for k in range(n)]


def test_flying_pixels_and_spikes_are_dropped_and_the_surface_is_kept():
    sr = script("scanforge_route")
    p = dict(sr.DEPTH_DEFAULTS)
    seq = frames()
    depth, mask, T = seq[4]
    depth = depth.copy()
    ys, xs = np.nonzero(mask)
    right = xs.max()
    depth[mask & (np.arange(W)[None, :] >= right - 1)] = .4        # flying pixels on the right silhouette
    depth[45:50, 50:55] = .27                                        # a spike 3 cm IN FRONT of the surface
    neighbours = [(d, m, np.zeros((H, W), bool), t) for k, (d, m, t) in enumerate(seq) if k != 4]
    ys, xs, sup, con, keep, used = sr.consistency_states(depth, mask, T, neighbours, K, p)
    assert used == 8
    kept = np.zeros((H, W), bool)
    kept[ys[keep], xs[keep]] = True
    flying = mask & (np.arange(W)[None, :] >= right - 1)
    assert not kept[flying].any()
    assert not kept[45:50, 50:55].any()
    assert con[np.isin(ys * W + xs, np.ravel_multi_index(np.nonzero(depth == .27), (H, W)))].all()
    interior = mask & ~flying
    interior[45:50, 50:55] = False
    assert kept[interior].mean() > .97


def test_an_unreliable_pair_does_not_vote():
    sr = script("scanforge_route")
    seq = frames()
    depth, mask, T = seq[4]
    d, m, t = seq[5]
    wrong = t.copy()
    wrong[2, 3] += .02   # the neighbour's pose is 2 cm off: its interior disagrees, the pair is skipped
    _, _, sup, con, keep, used = sr.consistency_states(depth, mask, T, [(d, m, np.zeros((H, W), bool), wrong)], K,
                                                       dict(sr.DEPTH_DEFAULTS))
    assert used == 0 and not con.any() and not sup.any()


def test_params_are_off_by_default_and_validated():
    sr = script("scanforge_route")
    assert sr.depth_params({}) is None and sr.depth_params({sr.DEPTH_ENV: "off"}) is None
    assert sr.depth_params({sr.DEPTH_ENV: "{}"}) == sr.DEPTH_DEFAULTS
    assert sr.depth_params({sr.DEPTH_ENV: '{"tau_mm": 4}'})["tau_mm"] == 4
    with pytest.raises(ValueError, match="unknown depth consistency"):
        sr.depth_params({sr.DEPTH_ENV: '{"tau": 4}'})


def _video(tmp_path, seq, flying_frame):
    """An upstream video dir + debug dir as the patched run_global_nerf sees them."""
    video, debug = tmp_path / "video", tmp_path / "debug"
    for folder in ("rgb", "masks", "depth", "occluders", "unavailable"):
        (video / folder).mkdir(parents=True)
    (debug / "ob_in_cam").mkdir(parents=True)
    names = []
    for k, (depth, mask, T) in enumerate(seq):
        name = f"f_{k:06d}"
        names.append(name)
        if k == flying_frame:
            depth = depth.copy()
            depth[mask & (np.arange(W)[None, :] >= np.nonzero(mask)[1].max() - 1)] = .4
        Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(video / "rgb" / f"{name}.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(video / "masks" / f"{name}.png")
        Image.fromarray(np.rint(depth * 1000).astype(np.uint16)).save(video / "depth" / f"{name}.png")
        for folder in ("occluders", "unavailable"):
            Image.fromarray(np.zeros((H, W), np.uint8)).save(video / folder / f"{name}.png")
        np.savetxt(debug / "ob_in_cam" / f"{name}.txt", T)
    (debug / "scanforge_track.json").write_text(json.dumps({"frames": names, "failed": []}))
    return video, debug, names


class Reader:
    """The subset of upstream's YcbineoatReader the filter uses."""

    def __init__(self, video):
        import cv2
        self.cv2, self.video_dir = cv2, str(video)
        self.color_files = sorted(str(p) for p in (video / "rgb").glob("*.png"))
        self.id_strs = [p.split("\\")[-1].split("/")[-1][:-4] for p in self.color_files]
        self.H, self.W, self.K = H, W, K.copy()

    def get_mask(self, i):
        return self.cv2.imread(self.color_files[i].replace("rgb", "masks"), -1)

    def get_depth(self, i):
        return self.cv2.imread(self.color_files[i].replace("rgb", "depth"), -1) / 1e3


@pytest.fixture
def occ(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "scanforge_occ", script("scanforge_occ"))


def test_refinement_inputs_are_filtered_and_texture_keeps_the_object(tmp_path, occ):
    sr = script("scanforge_route")
    video, debug, names = _video(tmp_path, frames(), flying_frame=4)
    reader = Reader(video)
    keys = [names[0], names[4], names[8]]
    depths = [reader.get_depth(names.index(s)) for s in keys]
    masks = [reader.get_mask(names.index(s)) for s in keys]
    excl = [np.zeros((H, W), np.uint8) for _ in keys]
    before = [m.copy() for m in masks]
    texture = sr.filter_refinement_depth(reader, keys, depths, masks, excl, str(debug), {sr.DEPTH_ENV: "{}"})
    report = json.loads((debug / sr.DEPTH_REPORT).read_text())
    assert report["status"] == "applied" and report["keyframes"] == 3 and report["tracked_frames"] == 9
    flying = (before[1] > 0) & (np.arange(W)[None, :] >= np.nonzero(before[1])[1].max() - 1)
    assert (depths[1][flying] == 0).all() and (masks[1][flying] == 0).all() and (excl[1][flying] == 255).all()
    assert (masks[1] > 0).sum() > .9 * (before[1] > 0).sum()
    assert all((t == b).all() for t, b in zip(texture, before))
    with np.load(debug / sr.DEPTH_REJECTED) as data:
        rejected = np.unpackbits(data[names[4]], count=H * W).reshape(H, W).astype(bool)
        assert tuple(data["__shape__"]) == (H, W)
    assert (rejected == ((before[1] > 0) & (masks[1] == 0))).all()
    nerf = SimpleNamespace(masks=np.stack(masks)[..., None])
    sr.restore_texture_masks(nerf, texture)
    assert (nerf.masks[1, ..., 0] == before[1]).all()


def test_off_or_too_little_evidence_changes_nothing(tmp_path, occ):
    sr = script("scanforge_route")
    video, debug, names = _video(tmp_path, frames(), flying_frame=4)
    reader = Reader(video)
    depths, masks = [reader.get_depth(4)], [reader.get_mask(4)]
    excl = [np.zeros((H, W), np.uint8)]
    ref = depths[0].copy()
    assert sr.filter_refinement_depth(reader, [names[4]], depths, masks, excl, str(debug), {}) is None
    assert not (debug / sr.DEPTH_REPORT).exists()
    out = sr.filter_refinement_depth(reader, [names[4]], depths, masks, excl, str(debug),
                                     {sr.DEPTH_ENV: '{"min_kept_fraction": 0.999}'})
    assert out is None and (depths[0] == ref).all()
    assert json.loads((debug / sr.DEPTH_REPORT).read_text())["status"] == "insufficient_evidence"
    assert not (debug / sr.DEPTH_REJECTED).exists()


def test_the_route_asks_for_the_filter_and_hands_its_rejections_to_surface_support(tmp_path, monkeypatch):
    from scanforge_server.handheld.poses import bundlesdf_route as route, surface_support
    from test_hh_route import native_route, route_job, runner
    r = runner(monkeypatch)
    env, deviations = r.route_environment({"depth_consistency": route.route_config()["depth_consistency"]})
    assert env["SCANFORGE_DEPTH_CONSISTENCY"] == "{}" and any("consistency" in d for d in deviations)
    # Off is explicit, so an inherited environment cannot switch the filter on.
    assert r.route_environment({"depth_consistency": None})[0]["SCANFORGE_DEPTH_CONSISTENCY"] == "off"
    assert sr_off_is_off()
    root = route_job(tmp_path)
    manifest = route.prepare_route_input(root, root / "hh/work/input")
    assert manifest["options"]["depth_consistency"] == {}
    out = root / "hh/work/output"
    native_route(manifest, out)
    seen = {}
    real = surface_support.clip_unsupported

    def spy(*args, rejected=None, **kwargs):
        seen["rejected"] = rejected
        return real(*args, rejected=rejected, **kwargs)
    monkeypatch.setattr(surface_support, "clip_unsupported", spy)
    result = route.convert_route_output(manifest, out, {})
    assert sorted(seen["rejected"]) == [0] and seen["rejected"][0].shape == (3, 4)
    d = result.component(0).diagnostics["depth_consistency"]
    assert d["status"] == "applied" and d["frames_filtered"] == 1 and "frames" not in d
    report_path = out / "0/scanforge_depth_filter.json"
    report = json.loads(report_path.read_text())
    # Not asked for, but filtered anyway (environment leak): refused.
    manifest_off = {**manifest, "options": {**manifest["options"], "depth_consistency": None}}
    with pytest.raises(ValueError, match="did not ask"):
        route._depth_consistency(out / "0", manifest_off)
    # The image ran another version of the filter (helper changed, image not rebuilt): refused.
    report_path.write_text(json.dumps({**report, "implementation_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="different depth consistency filter"):
        route.convert_route_output(manifest, out, {})
    # Asked for, but the image did not run it: never a silently unfiltered result.
    report_path.unlink()
    with pytest.raises(ValueError, match="rebuild the image"):
        route.convert_route_output(manifest, out, {})
    assert route._depth_consistency(out / "0", manifest_off) == ({"status": "off"}, {})


def sr_off_is_off():
    sr = script("scanforge_route")
    return sr.depth_params({sr.DEPTH_ENV: "off"}) is None


@pytest.mark.parametrize("n_neighbours", [0, 1])
def test_a_frame_without_enough_reliable_neighbours_keeps_its_depth(n_neighbours):
    """No support is possible from fewer than min_agree pairs: nothing but contradicted pixels may go
    (a clean thin part or boundary is not erased on one frame's say-so)."""
    sr = script("scanforge_route")
    seq = frames()
    depth, mask, T = seq[4]
    neighbours = [(d, m, np.zeros((H, W), bool), t) for d, m, t in seq[5:5 + n_neighbours]]
    ys, xs, sup, con, keep, used = sr.consistency_states(depth, mask, T, neighbours, K, dict(sr.DEPTH_DEFAULTS))
    assert used == n_neighbours and keep.all() and not con.any()
