"""BundleSDF route hardening (docs/BUNDLESDF-ROUTE.md, "Fast test tier hardening"): fail-closed
anchor selection, the runner's stall watchdog and test-only fault injection, container cleanup,
unmeasured registration and the fast preset. Fakes only: no Docker, no GPU."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from test_hh_route import _ctx, native_route, route_job, runner

K = [[60, 0, 39.5], [0, 60, 29.5], [0, 0, 1]]
GOOD = (15, 40, 25, 50)  # y0, y1, x0, x1 of a whole object view on the 80x60 tracking grid


def anchor_job(tmp_path, specs, n=20):
    """Tracking grid = working grid 80x60 at 30 fps. ``specs[i]`` overrides frame i: box, luma,
    object_luma, depth ('ok' | 'none' | 'sparse'), identity."""
    from scanforge_server.handheld import labels
    root = tmp_path / "job"
    rev = "0123456789abcdef"
    masks = root / f"hh/masks/{rev}"
    for p in [root / "hh/track", root / "hh/depth", masks / "labels_track"]:
        p.mkdir(parents=True)
    (root / "hh/camera.json").write_text(json.dumps(dict(width=80, height=60, K=sum(K, []), model="PINHOLE")))
    (root / "hh/masks/current.json").write_text(json.dumps({"revision": rev}))
    frames, statuses = [], []
    for i in range(n):
        spec = {"box": GOOD, "luma": 140, "object_luma": None, "depth": "ok", "identity": "tracking", "z": .4,
                **specs.get(i, {})}
        frames.append(dict(id=i, t=i / 30, depth=None if spec["depth"] == "none" else {"t": i / 30},
                           use={"track": True, "pose": False}))
        statuses.append(dict(id=i, identity_status=spec["identity"], tracklet_id=1))
        y0, y1, x0, x1 = spec["box"]
        lab = np.zeros((60, 80), np.uint8)
        lab[y0:y1, x0:x1] = labels.OBJECT
        labels.save(masks / f"labels_track/f_{i:06d}.png", lab)
        img = np.full((60, 80, 3), spec["luma"], np.uint8)
        if spec["object_luma"] is not None:
            img[y0:y1, x0:x1] = spec["object_luma"]
        Image.fromarray(img).save(root / f"hh/track/f_{i:06d}.jpg", quality=95)
        z = np.full((60, 80), spec["z"], np.float32)
        if spec["depth"] == "sparse":
            z[y0 + (y1 - y0) // 5:y1, x0:x1] = 0  # only the top fifth of the object has depth
        if spec["depth"] != "none":
            np.savez(root / f"hh/depth/f_{i:06d}.npz", depth=z, valid=z > 0, K=np.array(K, float))
    (root / "hh/frames.json").write_text(json.dumps({"frames": frames, "tracking": {"width": 80, "height": 60}}))
    (masks / "report.json").write_text(json.dumps({"frames": statuses}))
    (masks / "events.jsonl").write_text("")
    return root


BAD_LEAD = {0: {"identity": "lost"},                          # not a candidate at all
            1: {"luma": 60},                                  # underexposed frame (auto-exposure ramp)
            2: {"box": (35, 60, 25, 50)},                     # cut by the bottom border
            3: {"box": (20, 26, 30, 36)},                     # whole but tiny
            4: {"depth": "none"},                             # no paired depth
            5: {"depth": "sparse"},                           # depth on a fifth of the object only
            6: {"object_luma": 50}}                           # frame bright, object dark


# ----------------------------------------------------------------------------- anchor

def test_the_anchor_is_the_first_frame_that_passes_every_check(tmp_path):
    from scanforge_server.handheld.poses import bundlesdf_route as route
    root = anchor_job(tmp_path, BAD_LEAD)
    manifest = route.prepare_route_input(root, root / "hh/work/input")
    assert manifest["components"][0]["frame_ids"] == list(range(7, 20))
    assert manifest["excluded"]["0"] == "identity_not_tracking"
    assert all(manifest["excluded"][str(i)] == "before_anchor_frame" for i in range(1, 7))
    anchor = manifest["anchor"]
    assert anchor["frame_id"] == manifest["stream"]["anchor_frame"] == 7
    assert anchor["skipped"] == {"1": ["underexposed"], "2": ["object_cut_by_image_border"], "3": ["object_too_small"],
                                 "4": ["no_paired_depth"], "5": ["too_little_object_depth"], "6": ["underexposed"]}
    assert anchor["skipped_counts"]["underexposed"] == 2
    assert anchor["measured"]["depth_fraction"] == 1 and anchor["measured"]["edge_px"] == 0
    assert manifest["stream"]["omitted"] == {"identity_not_tracking": 1, "before_anchor_frame": 6}
    # Frames after the anchor are never dropped for anchor reasons (only by the usual omissions).
    root2 = anchor_job(tmp_path / "late", {0: {}, 3: {"luma": 60}, 4: {"box": (40, 60, 30, 50)}})
    manifest = route.prepare_route_input(root2, root2 / "hh/work/input")
    assert manifest["anchor"]["frame_id"] == 0 and manifest["components"][0]["frame_ids"] == list(range(20))


def test_each_anchor_check_can_be_switched_off(tmp_path):
    from scanforge_server.handheld.poses import bundlesdf_route as route
    root = anchor_job(tmp_path, BAD_LEAD)
    work = iter(range(10))

    def anchor(**cfg):
        return route.prepare_route_input(root, root / f"hh/work{next(work)}/input", cfg)["anchor"]["frame_id"]
    assert anchor(anchor_min_luma_fraction=None) == 1        # the dark frame
    assert anchor(lead_min_area_fraction=None) == 3          # the tiny one
    assert anchor(anchor_min_depth_fraction=None) == 5       # some object depth is still required
    assert anchor(edge_cut_max_px=1000) == 2                 # the border-cut one


def test_the_anchor_compares_physical_size_and_the_usual_distance(tmp_path):
    """Area x depth^2, not apparent area: an object lying a little farther away is a whole view
    (the fast tier's pick-up slice started after the pick-up); much farther than usual is not."""
    from scanforge_server.handheld.poses import bundlesdf_route as route
    root = anchor_job(tmp_path, {0: {"box": (20, 32, 30, 42), "z": .8},     # 12x12 px at 2x the distance
                                 1: {"box": (20, 40, 30, 50), "z": .48}})   # 20x20 px (0.64 x area) at 1.2x
    anchor = route.prepare_route_input(root, root / "hh/work/input")["anchor"]
    assert anchor["frame_id"] == 1 and anchor["skipped"] == {"0": ["object_farther_than_usual"]}
    assert anchor["measured"]["depth_m"] == pytest.approx(.48) and anchor["checks"]["max_depth_m"] == pytest.approx(.5)
    root = anchor_job(tmp_path / "nocap", {0: {"box": (20, 32, 30, 42), "z": .8}})
    assert route.prepare_route_input(root, root / "hh/work/input", {"anchor_max_depth_ratio": None})["anchor"]["frame_id"] == 0


def test_no_qualifying_anchor_is_a_clear_error_not_a_silent_start(tmp_path, monkeypatch):
    from scanforge_server.handheld import bundlesdf_stage
    from scanforge_server.handheld.poses import bundlesdf_route as route
    from scanforge_server.pipeline.tools import ToolError
    root = anchor_job(tmp_path, {i: {"box": (40, 60, 30, 50)} for i in range(20)})
    with pytest.raises(route.AnchorError, match=r"none of the 20 usable frames.*20 frame\(s\): the object is cut by"):
        route.prepare_route_input(root, root / "hh/work/input")
    # Through the stage (probe faked; the error comes before any container starts).
    monkeypatch.setattr(route, "probe_environment", lambda cfg: {"ok": True, "status": "ok", "environment": {}})
    monkeypatch.setattr(route, "image_id", lambda cfg=None: "sha256:test")
    monkeypatch.setattr(route, "_command", lambda *a, **k: pytest.fail("no container may start"))
    ctx, _ = _ctx(root, {"input_type": "handheld", "hh_route": "bundlesdf"})
    with pytest.raises(ToolError, match="BundleSDF cannot start.*Record again"):
        bundlesdf_stage.st_bundlesdf(ctx)


# ----------------------------------------------------------------------------- host plumbing

def test_container_env_passes_test_faults_only_when_configured():
    from scanforge_server.handheld.poses import bundlesdf_route as route
    cfg = route.route_config()
    assert route.container_env(cfg) == {"SCANFORGE_STALL_TIMEOUT_S": "1200"}
    assert route.container_env(route.route_config({"stall_timeout_s": None})) == {}
    env = route.container_env(route.route_config({"stall_timeout_s": 60, "test_faults": {"kill_worker_after_s": 90}}))
    assert env == {"SCANFORGE_STALL_TIMEOUT_S": "60", "SCANFORGE_TEST_KILL_WORKER_AFTER_S": "90"}
    with pytest.raises(ValueError, match="unknown test_faults"):
        route.container_env(route.route_config({"test_faults": {"kill_after": 1}}))
    with pytest.raises(ValueError, match="positive"):
        route.container_env(route.route_config({"test_faults": {"stall_after_s": 0}}))
    docker = ["docker", "run", "--rm", "--name", "x", "img", "python", "/scanforge/runner.py", "--work", "/job"]
    assert route._with_env(docker, cfg, {"B": "2", "A": "1"}) == [
        "docker", "run", "--rm", "--name", "x", "-e", "A=1", "-e", "B=2", "img", "python", "/scanforge/runner.py",
        "--work", "/job"]
    wsl = ["wsl", "-d", "Ubuntu", "--", "timeout", "--kill-after=10s", "10", "py", "r.py"]
    assert route._with_env(wsl, {"runtime": "wsl"}, {"A": "1"}) == [
        "wsl", "-d", "Ubuntu", "--", "env", "A=1", "timeout", "--kill-after=10s", "10", "py", "r.py"]


@pytest.fixture
def fake_container(tmp_path, monkeypatch):
    """run_route up to the container with probe/prepare/docker faked; returns (root, calls)."""
    import subprocess
    from scanforge_server.handheld.poses import bundlesdf_route as route
    from scanforge_server.pipeline import tools
    root = route_job(tmp_path)
    calls = {"rm": [], "cmd": None}
    monkeypatch.setattr(route, "probe_environment", lambda cfg: {"ok": True, "status": "ok", "environment": {}})
    real_run = subprocess.run

    def fake_subprocess_run(cmd, *a, **k):
        if cmd[:3] == ["docker", "rm", "-f"]:
            calls["rm"].append(cmd[3])
            return SimpleNamespace(returncode=0)
        return real_run(cmd, *a, **k)
    monkeypatch.setattr(route.subprocess, "run", fake_subprocess_run)

    def install(behaviour):
        def fake_run_tool(cmd, log, cancel=None, on_line=None, timeout=None, **k):
            calls["cmd"] = cmd
            behaviour(on_line)
        monkeypatch.setattr(tools, "run", fake_run_tool)
    calls["install"] = install
    return root, calls


def _name(cmd):
    return cmd[cmd.index("--name") + 1]


def test_run_route_maps_watchdog_markers_and_always_removes_the_container(fake_container):
    from scanforge_server.handheld.poses import bundlesdf_route as route
    from scanforge_server.pipeline.tools import Cancelled, ToolError
    root, calls = fake_container

    def marker(text):
        def behaviour(on_line):
            on_line(text)
            raise ToolError("python failed")
        return behaviour
    calls["install"](marker("SCANFORGE_STALLED upstream printed nothing for 1200 s (limit 1200 s)"))
    with pytest.raises(route.RouteStalled, match="no progress for 1200 s"):
        route.run_route(root, {})
    cmd = calls["cmd"]
    assert cmd[cmd.index("-e") + 1] == "SCANFORGE_STALL_TIMEOUT_S=1200"
    assert not any("SCANFORGE_TEST_" in c for c in cmd)  # production never arms test faults
    assert calls["rm"] == [_name(cmd)]
    calls["install"](marker("SCANFORGE_WORKER_DIED worker pid(s) [12] exited without a traceback"))
    with pytest.raises(route.WorkerDied) as e:
        route.run_route(root, {"test_faults": {"kill_worker_after_s": 5}})
    assert not isinstance(e.value, route.RouteStalled)
    assert "SCANFORGE_TEST_KILL_WORKER_AFTER_S=5" in calls["cmd"]
    for error in (Cancelled(), KeyError("a progress callback broke")):
        def behaviour(on_line, _e=error):
            raise _e
        calls["install"](behaviour)
        with pytest.raises(type(error)):
            route.run_route(root, {})
        assert calls["rm"][-1] == _name(calls["cmd"])
    assert len(calls["rm"]) == 4


# ----------------------------------------------------------------------------- runner watchdog

class FakeChild:
    def __init__(self, pid=60, exit_at=None, clock=None):
        self.pid, self.killed, self.exit_at, self.clock = pid, False, exit_at, clock

    def poll(self):
        if self.killed or (self.exit_at is not None and self.clock() >= self.exit_at):
            return -9 if self.killed else 0
        return None


def _watch(r, monkeypatch, *, zombies=lambda t: set(), stall=None, last=0., exit_at=None, until=10_000, done=None):
    t = [0.]
    child = FakeChild(exit_at=exit_at, clock=lambda: t[0])
    monkeypatch.setattr(r, "zombie_children", lambda pid, proc=None: zombies(t[0]))
    monkeypatch.setattr(r, "_kill_group", lambda c: setattr(c, "killed", True))

    def sleep(s):
        t[0] += s
        if t[0] > until:
            raise AssertionError("watchdog never stopped")
    stop = []
    r._watch(child, stop, [last], stall, clock=lambda: t[0], sleep=sleep, done=done)
    return stop, child, t[0]


def test_runner_watchdog_decisions_are_pure(monkeypatch):
    r = runner(monkeypatch)
    assert r.stalled(0, 1199, 1200) is False and r.stalled(0, 1200, 1200) is True
    assert r.stalled(0, 10 ** 9, None) is False and r.stalled(0, 10 ** 9, 0) is False
    first, dead = r.dead_workers({}, {5}, 100.)
    assert first == {5: 100.} and dead == []
    first, dead = r.dead_workers(first, {5, 6}, 130.)
    assert first == {5: 100., 6: 130.} and dead == [5]
    assert r.dead_workers({5: 100.}, set(), 200.) == ({}, [])  # reaped: forgotten
    assert r.watch_interval(None) == r.WATCH_S and r.watch_interval(60) == 15 and r.watch_interval(2) == 1
    assert r.env_seconds("X", {"X": "90"}) == 90 and r.env_seconds("X", {}) is None
    assert r.env_seconds("X", {"X": "0"}) is None


def test_runner_watchdog_stops_a_silent_run_and_a_dead_worker(monkeypatch, capsys):
    r = runner(monkeypatch)
    stop, child, t = _watch(r, monkeypatch, stall=1200)
    assert stop == [r.STALLED] and child.killed and 1200 <= t <= 1200 + r.WATCH_S
    assert "SCANFORGE_STALLED upstream printed nothing" in capsys.readouterr().out
    # A zombie child that stays a zombie for WATCH_S is a dead worker (before any stall).
    stop, child, t = _watch(r, monkeypatch, zombies=lambda t: {130} if t >= 30 else set(), stall=1200)
    assert stop == [r.WORKER_DIED] and child.killed and t == 60
    assert "SCANFORGE_WORKER_DIED worker pid(s) [130]" in capsys.readouterr().out
    # A transient zombie (reaped by the next check) and no stall timeout: the run ends by itself.
    stop, child, t = _watch(r, monkeypatch, zombies=lambda t: {130} if t == 30 else set(), exit_at=300)
    assert stop == [] and not child.killed


class Done:
    """threading.Event stand-in: set once the fake clock passes ``at`` (None: never)."""

    def __init__(self, at, t):
        self.at, self.t = at, t

    def is_set(self):
        return self.at is not None and self.t() >= self.at


def test_runner_watchdog_stops_orphaned_workers_after_upstream_exits(monkeypatch, capsys):
    """Upstream's main process died at the start of global refinement on a real capture; its
    multiprocessing workers kept the output pipe open and the run waited for the stall watchdog."""
    r = runner(monkeypatch)
    stop, child, t = _watch(r, monkeypatch, exit_at=300, stall=1200,
                            done=Done(None, lambda: 0))
    assert stop == [r.WORKER_DIED] and child.killed and 300 + r.EXIT_GRACE_S <= t <= 300 + r.EXIT_GRACE_S + r.WATCH_S + 1
    assert "upstream exited" in capsys.readouterr().out
    # The pipe closed right after the exit (the normal end of a run): nothing to stop.
    stop, child, t = _watch(r, monkeypatch, exit_at=300, done=Done(0, lambda: 0))
    assert stop == [] and not child.killed


def test_run_checked_does_not_wait_for_orphans_holding_the_pipe(monkeypatch, capfd):
    """Real processes (Linux only, as in the container): the parent exits, a grandchild keeps
    stdout open; run_checked must stop it after the grace instead of waiting for it."""
    import subprocess
    import sys
    import os
    if os.name != "posix" or not Path("/proc").is_dir():
        pytest.skip("the watchdog needs /proc (the container is Linux)")
    r = runner(monkeypatch)
    monkeypatch.setattr(r, "EXIT_GRACE_S", 1)
    code = "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); print('bye')"
    with pytest.raises(RuntimeError, match=r.WORKER_DIED):
        r.run_checked([sys.executable, "-c", code], stall_timeout=None)


def test_runner_child_processes_reads_state_and_rss(monkeypatch, tmp_path):
    r = runner(monkeypatch)
    proc = tmp_path / "proc"

    def stat(pid, comm, state, ppid, rss):
        (proc / str(pid)).mkdir(parents=True)
        fields = [state, str(ppid)] + ["0"] * 19 + [str(rss)]  # rss is field 24
        (proc / str(pid) / "stat").write_text(f"{pid} ({comm}) {' '.join(fields)} 0 0")
    stat(60, "python", "S", 1, 100)
    stat(70, "python", "S", 60, 9000)      # online SDF worker
    stat(71, "python", "S", 60, 300)       # resource tracker
    stat(72, "sh", "Z", 60, 0)
    assert r.child_processes(60, proc) == {70: ("S", 9000), 71: ("S", 300), 72: ("Z", 0)}
    assert r.zombie_children(60, proc) == {72}
    killed = []
    monkeypatch.setattr(r, "signal", SimpleNamespace(SIGKILL=9, SIGSTOP=19))
    monkeypatch.setattr(r.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(r.os, "killpg", lambda pid, sig: killed.append(("group", pid, sig)), raising=False)
    child = FakeChild(pid=60, clock=lambda: 0)
    r._kill_worker_after(child, 5, proc, sleep=lambda s: None)
    r._stop_after(child, 5, sleep=lambda s: None)
    assert killed == [(70, 9), ("group", 60, 19)]


def test_runner_reads_the_stall_timeout_and_faults_and_keeps_them_from_upstream(monkeypatch, tmp_path):
    r = runner(monkeypatch)
    seen = {}

    def fake_run_checked(args, on_line=None, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop here")
    monkeypatch.setattr(r, "run_checked", fake_run_checked)
    monkeypatch.setattr(r.re, "fullmatch", lambda *a: True)   # tmp_path is not a Linux path on Windows
    monkeypatch.setattr(r, "SCRATCH", tmp_path / "scratch")
    monkeypatch.setattr(r, "export_scratch", lambda native, dest: None)
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    (work / "input/manifest.json").write_text(json.dumps({"route": "bundlesdf", "components": [{"id": 0, "frame_ids": [0, 1]}]}))
    monkeypatch.setenv("SCANFORGE_STALL_TIMEOUT_S", "60")
    monkeypatch.setenv("SCANFORGE_TEST_STALL_AFTER_S", "30")
    monkeypatch.delenv("SCANFORGE_TEST_KILL_WORKER_AFTER_S", raising=False)
    with pytest.raises(RuntimeError, match="stop here"):
        r.run(work, "/opt/BundleSDF")
    assert seen["stall_timeout"] == 60 and seen["faults"] == {"SCANFORGE_TEST_STALL_AFTER_S": 30}
    assert not any(k.startswith("SCANFORGE_TEST_") or k == "SCANFORGE_STALL_TIMEOUT_S" for k in seen["env"])


# ----------------------------------------------------------------------------- stage

def _stage_run(route, results):
    """fake run_route: each call pops the next outcome (an exception or a registration dict)."""
    def fake_run(job_dir, cfg, progress=None, cancel=None):
        outcome = results.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        n = len(list(Path(job_dir).glob("hh/work*")))
        manifest = route.prepare_route_input(job_dir, Path(job_dir) / f"hh/work{n}/input", cfg)
        out = Path(job_dir) / f"hh/work{n}/output"
        native_route(manifest, out)
        result = route.convert_route_output(manifest, out, cfg)
        result.component(0).diagnostics["registration"] = outcome
        result.revision = f"{n:016x}"
        return result
    return fake_run


@pytest.fixture
def stage(tmp_path, monkeypatch):
    from scanforge_server.handheld import bundlesdf_stage
    from scanforge_server.handheld.poses import bundlesdf_route as route, contract
    monkeypatch.setattr(route, "image_id", lambda cfg=None: "sha256:test")
    monkeypatch.setattr(contract, "write_selected", lambda *a, **k: None)
    monkeypatch.setattr(bundlesdf_stage, "declare", lambda *a, **k: None)
    root = route_job(tmp_path)

    def run(results, **job):
        monkeypatch.setattr(route, "run_route", _stage_run(route, list(results)))
        ctx, updates = _ctx(root, {"input_type": "handheld", "hh_route": "bundlesdf", **job})
        bundlesdf_stage.st_bundlesdf(ctx)
        return ctx, updates
    return run


def test_unmeasured_registration_warns_instead_of_passing_silently(stage):
    ctx, updates = stage([{"status": "unmeasured", "frames_checked": 0}])
    assert [t["status"] for t in updates["handheld"]["bundlesdf"]["attempts"]] == ["unmeasured"]  # no retry
    assert any("consistency could not be checked" in w for w in ctx.warnings)
    ctx, _ = stage([{"status": "consistent", "agreeing_fraction": .95}])
    assert not any("could not be checked" in w for w in ctx.warnings)


def test_a_stalled_attempt_is_retried_lighter_and_reported(stage):
    from scanforge_server.handheld.poses import bundlesdf_route as route
    from scanforge_server.pipeline.tools import ToolError
    ctx, updates = stage([route.RouteStalled("no output"), {"status": "consistent", "agreeing_fraction": .95}])
    attempts = updates["handheld"]["bundlesdf"]["attempts"]
    assert [t["status"] for t in attempts] == ["stalled", "consistent"]
    assert any("stopped making progress and was rerun with lighter settings" in w for w in ctx.warnings)
    with pytest.raises(ToolError, match="stopped making progress.*Attempts: stalled, stalled"):
        stage([route.RouteStalled("no output"), route.RouteStalled("no output")])


def test_fast_route_config_is_a_short_single_attempt_smoke_setting():
    from scanforge_server.handheld.poses import bundlesdf_route as route
    fast = route.fast_route_config()
    assert fast["attempts"] == 1 and fast["refine_steps"] <= 200 and fast["tex_res"] == 256
    assert fast["n_train_image"] < route.ROUTE_DEFAULTS["n_train_image"]
    for key in ("keyframe_min_rot", "online_down_scale", "lead_min_area_fraction", "stall_timeout_s"):
        assert fast[key] == route.ROUTE_DEFAULTS[key]
    assert route.fast_route_config({"refine_steps": 50, "test_faults": {"stall_after_s": 9}})["refine_steps"] == 50
