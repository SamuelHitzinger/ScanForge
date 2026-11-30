"""Surface mode at the server boundary and in segmentation (docs/SCAN-MODES.md, milestone 3).

Admission runs only with the experiment switch (SCANFORGE_HH_MODES=surface); the rectangle is bound to the
recording's seed frame; the static-world segmentation carries the region into the published report."""

import copy

import numpy as np
import pytest

from scanforge_server.handheld import scan_request as R, static_world

RECT = {"corners": [[0.2, 0.25], [0.8, 0.22], [0.78, 0.75], [0.22, 0.78]],
        "plane": {"frame": "camera", "normal": [0.0, 0.0, -1.0], "offset_m": 0.4, "rms_m": 0.002,
                  "inlier_fraction": 0.9, "points": 3000}}
SEED = {"frame_id": 7, "x": 0.5, "y": 0.5, "t": 2.0, "prompt": None, "roi": None, "image_revision": "native-v1"}


def surface(**changes):
    selection = {"id": "r1", "kind": "rectangle", "frame_id": 7, "t": 2.0, "geometry": copy.deepcopy(RECT),
                 "roles": ["tracking", "output"]}
    selection.update(changes)
    return {"schema": R.SCHEMA, "mode": "surface", "target": {"id": "t1", "kind": "static_world"},
            "selections": [selection], "calibration_groups": [{"id": "g1", "frames": "all"}]}


@pytest.fixture
def modes(monkeypatch):
    from scanforge_server.config import settings

    def enable(value):
        monkeypatch.setattr(settings, "hh_modes", value)
    return enable


def test_surface_is_refused_without_the_switch(modes):
    modes("")
    with pytest.raises(R.RequestError) as refused:
        R.check_intent(R.parse(surface()))
    assert refused.value.code == "mode_unsupported"
    modes("scene,small_object")                                # other experiments do not enable it
    with pytest.raises(R.RequestError):
        R.check_intent(R.parse(surface()))


def test_surface_runs_with_the_switch_and_binds_to_the_seed_frame(modes):
    modes(" Surface ")
    request = R.parse(surface())
    R.check_intent(request)
    R.check_recording(request, seed=SEED, pass_id=None, frame_ids={7})
    for seed, field in (({**SEED, "frame_id": 8}, "frame_id"), ({**SEED, "x": 0.95}, "corners"),
                        ({**SEED, "image_revision": "other"}, "image_revision"), ({**SEED, "t": 9.0}, ".t")):
        with pytest.raises(R.RequestError) as refused:
            R.check_recording(request, seed=seed, pass_id=None, frame_ids={7, 8})
        assert refused.value.status == 409 and field in refused.value.path
    with pytest.raises(R.RequestError) as refused:
        R.check_recording(request, seed=None, pass_id=None, frame_ids={7})
    assert refused.value.code == "seed_disagrees"


@pytest.mark.parametrize("change, code", [
    ({"roles": ["output"]}, "selection_unsupported"),
    ({"operation": "exclude"}, None),                          # malformed: Surface needs one included rectangle
])
def test_unsupported_surface_requests(modes, change, code):
    modes("surface")
    raw = surface(**change)
    try:
        request = R.parse(raw)
    except R.RequestError as exc:
        assert code is None and exc.status == 400
        return
    with pytest.raises(R.RequestError) as refused:
        R.check_intent(request)
    assert refused.value.code == code


def test_two_groups_are_refused_for_surface(modes):
    modes("surface")
    raw = surface(group="g1")
    raw["calibration_groups"] = [{"id": "g1", "pass_id": "a", "frames": "all"}, {"id": "g2", "pass_id": "b", "frames": "all"}]
    with pytest.raises(R.RequestError) as refused:
        R.check_intent(R.parse(raw))
    assert refused.value.code == "calibration_groups_unsupported"


def test_accepted_static_world_request_reaches_the_segmentation_config(modes):
    modes("surface")
    request = R.parse(surface())
    job = {"scan_request": {"status": "accepted", "source": "manifest", "request": request}}
    assert static_world.accepted(job) == request == R.static_world(job)
    config = static_world.config(request)
    assert config["mode"] == "surface" and config["region"][0]["geometry"]["corners"] == RECT["corners"]
    assert static_world.accepted({"scan_request": {"status": "refused"}}) is None
    legacy = {"scan_request": {"status": "accepted", "request": {"mode": "normal_object"}}}
    assert static_world.accepted(legacy) is None


def test_inside_polygon_and_densify():
    square = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
    assert R.inside_polygon((0.5, 0.5), square) and not R.inside_polygon((0.95, 0.5), square)
    dense = static_world.densify(square, 8)
    assert dense.shape == (32, 2) and np.allclose(dense[0], [0.1, 0.1]) and np.allclose(dense[8], [0.9, 0.1])


# --------------------------------------------------------------------------- lassos (milestone 3, part_lasso)

LASSO = [[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]]


def lasso(**changes):
    selection = {"id": "s2", "kind": "lasso", "frame_id": 7, "geometry": {"polygon": LASSO}, "roles": ["output"],
                 "scope": "part"}
    selection.update(changes)
    return selection


def tap(**changes):
    selection = {"id": "s1", "kind": "tap", "frame_id": 7, "t": 2.0, "geometry": {"point": [0.5, 0.5]},
                 "roles": ["tracking"], "scope": "whole_object"}
    selection.update(changes)
    return selection


def object_request(selections, tracking=None):
    raw = {"schema": R.SCHEMA, "mode": "normal_object", "target": {"id": "t1", "kind": "rigid_object"},
           "selections": selections, "calibration_groups": [{"id": "g1", "frames": "all"}]}
    if tracking:
        raw["tracking"] = {"source": tracking}
    return raw


def test_lassos_are_refused_without_the_switch(modes):
    modes("surface")
    with pytest.raises(R.RequestError) as refused:
        R.check_intent(R.parse(object_request([tap(), lasso()])))
    assert refused.value.code == "selection_unsupported"


@pytest.mark.parametrize("selections, tracking", [
    ([tap(), lasso()], None),                                                   # a tap tracks, the lasso is output
    ([lasso(), tap()], None),                                                   # in either order
    ([lasso()], "automatic_whole_object"),                                      # the whole object under the seed
    ([lasso(roles=["output", "tracking"], scope="whole_object")], None),        # a lasso round a whole object = tap
    ([tap(), lasso(), lasso(id="s3", scope="region")], None),                   # several parts
])
def test_lasso_forms_that_run(modes, selections, tracking):
    modes("part_lasso")
    request = R.parse(object_request(selections, tracking))
    R.check_intent(request)
    R.check_recording(request, seed=SEED, pass_id=None, frame_ids={7})


@pytest.mark.parametrize("selections, tracking", [
    ([lasso()], None),                                                          # a part with no tracking source
    ([tap(), lasso(roles=["output", "tracking"])], None),                       # a part cannot track
    ([tap(), lasso(frame_id=8)], None),                                         # two images
    ([tap(), lasso(operation="exclude")], None),                                # exclusions
    ([lasso(roles=["output", "tracking"], scope="whole_object"), lasso(id="s3")], None),
])
def test_lasso_forms_that_are_refused(modes, selections, tracking):
    """Malformed (400, no selection with a needed role) or not supported (422); never run."""
    modes("part_lasso")
    with pytest.raises(R.RequestError) as refused:
        R.check_intent(R.parse(object_request(selections, tracking)))
    assert refused.value.status in (400, 422)


def test_a_lasso_without_a_tap_binds_the_seed_inside_it(modes):
    modes("part_lasso")
    request = R.parse(object_request([lasso()], "automatic_whole_object"))
    for seed in ({**SEED, "x": 0.9}, {**SEED, "frame_id": 8}):
        with pytest.raises(R.RequestError) as refused:
            R.check_recording(request, seed=seed, pass_id=None, frame_ids={7, 8})
        assert refused.value.code == "seed_disagrees"
    tapped = R.parse(object_request([lasso(), tap(geometry={"point": [0.4, 0.4]})]))
    with pytest.raises(R.RequestError) as refused:                              # the tap, wherever it is, is the seed
        R.check_recording(tapped, seed=SEED, pass_id=None, frame_ids={7})
    assert refused.value.code == "seed_disagrees" and refused.value.path.endswith("selections[1]")


def test_output_regions_reach_the_segmentation_config():
    from scanforge_server.handheld import output_region

    request = R.parse(object_request([tap(), lasso()]))
    job = {"scan_request": {"status": "accepted", "request": request}}
    lassos = output_region.requested(job)
    assert [s["id"] for s in lassos] == ["s2"]
    assert output_region.config(lassos)["regions"][0]["geometry"]["polygon"] == LASSO
    whole = R.parse(object_request([lasso(roles=["output", "tracking"], scope="whole_object")]))
    assert output_region.requested({"scan_request": {"status": "accepted", "request": whole}}) is None


# --------------------------------------------------------------------------- Small and Large (milestones 5, 6)

def test_small_and_large_take_taps_behind_their_switches_and_get_their_settings(modes):
    from dataclasses import asdict
    from scanforge_server.handheld.recon import pipeline, stage

    for mode in ("small_object", "large_object"):
        raw = object_request([tap(roles=["tracking", "output"])])
        raw["mode"] = mode
        modes("")
        with pytest.raises(R.RequestError) as refused:
            R.check_intent(R.parse(raw))
        assert refused.value.code == "mode_unsupported"
        modes(mode)
        R.check_intent(R.parse(raw))
        job = {"scan_request": {"status": "accepted", "request": R.parse(raw)}}
        assert stage.job_mode(job) == mode
        config = stage.recon_config(job, "focus")
        assert config != pipeline.ReconConfig() and asdict(config)["min_voxel"] == pipeline.PROFILES[mode]["min_voxel"]
    # Normal and legacy scans keep the default settings exactly (their stage revisions and caches stay).
    assert stage.recon_config({}, "focus") == pipeline.ReconConfig()
    normal = {"scan_request": {"status": "accepted", "request": R.parse(object_request([tap(roles=["tracking", "output"])]))}}
    assert stage.recon_config(normal, "focus") == pipeline.ReconConfig()
    assert pipeline.config_for("small_object", "background") == pipeline.ReconConfig(segment="background")


# --------------------------------------------------------------------------- Scene (milestone 7)

def scene_request():
    return {"schema": R.SCHEMA, "mode": "scene", "target": {"id": "t1", "kind": "static_world"},
            "selections": [], "calibration_groups": [{"id": "g1", "frames": "all"}]}


def test_scene_takes_no_selection_behind_its_switch(modes):
    modes("surface")
    with pytest.raises(R.RequestError) as refused:
        R.check_intent(R.parse(scene_request()))
    assert refused.value.code == "mode_unsupported"
    modes("scene")
    request = R.parse(scene_request())
    R.check_intent(request)
    R.check_recording(request, seed=SEED, pass_id=None, frame_ids={7})        # the seed is only the anchor frame
    two = scene_request()
    two["calibration_groups"] = [{"id": "g1", "pass_id": "a", "frames": "all"}, {"id": "g2", "pass_id": "b", "frames": "all"}]
    with pytest.raises(R.RequestError) as refused:
        R.check_intent(R.parse(two))
    assert refused.value.code == "calibration_groups_unsupported"


def test_scene_labels_people_as_occluders(tmp_path, modes):
    """static_world.segment with a stand-in detector: its pixels become OCCLUDER, everything else static world."""
    import json
    import threading

    from PIL import Image
    from scanforge_server.handheld import labels

    modes("scene")
    root = tmp_path / "job"
    (root / "hh/track").mkdir(parents=True)
    frames = [{"id": i, "use": {"track": True, "pose": True}} for i in range(3)]
    (root / "hh/frames.json").write_text(json.dumps({"frames": frames}))
    (root / "hh/spaces.json").write_text(json.dumps({"tracking": [64, 48], "working": [128, 96]}))
    for i in range(3):
        Image.fromarray(np.full((48, 64, 3), 120, np.uint8)).save(root / f"hh/track/f_{i:06d}.jpg")
    staging = root / "hh/stage"
    staging.mkdir()

    def fake_people(ctx, root_, request, staging_, ids):
        import cv2
        (staging_ / "people").mkdir()
        for fid in ids:
            mask = np.zeros((48, 64), np.uint8)
            if fid == 1:
                mask[10:30, 20:40] = 255
            cv2.imwrite(str(staging_ / f"people/f_{fid:06d}.png"), mask)
        return {"prompt": "person", "frames": [{"id": f, "detections": int(f == 1)} for f in ids], "frames_with_people": 1}

    class Ctx:
        cancel = threading.Event()

        @staticmethod
        def progress(*_):
            pass

    report = static_world.segment(Ctx(), root, {"seed": SEED}, R.parse(scene_request()), staging, people=fake_people)
    assert report["static_world"]["people_excluded"] and report["static_world"]["people"]["frames_with_people"] == 1
    lab = labels.load(staging / "labels_track/f_000001.png")
    assert (lab[10:30, 20:40] == labels.OCCLUDER).all() and (lab[:5] == labels.BACKGROUND).all()
    assert (labels.load(staging / "labels_track/f_000000.png") == labels.BACKGROUND).all()
    assert not (staging / "people").exists() and (staging / "people_frames.json").is_file()
