"""Linux-only headless subprocess entry point; stdout probe is machine-readable."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import sys
import time

from patch_occ import UPSTREAM_COMMIT


# A worker that dies WITHOUT a traceback (e.g. the online SDF process killed by a failed GPU
# allocation) leaves a zombie child and upstream's main process waiting for it forever. The
# watchdog checks every WATCH_S (more often with a short stall timeout); a child that has been a
# zombie for WATCH_S is a dead worker.
WATCH_S = 30
WORKER_DIED = "SCANFORGE_WORKER_DIED"
# No-progress watchdog: upstream prints many lines per tracked frame, every 50 training steps
# (online SDF and global refinement) and per texture batch; nothing for SCANFORGE_STALL_TIMEOUT_S
# seconds (set by the host from the route's stall_timeout_s) is a hung run.
STALLED = "SCANFORGE_STALLED"
STALL_ENV = "SCANFORGE_STALL_TIMEOUT_S"
# Upstream exited but its output pipe stays open this long: orphaned workers hold it (_watch).
EXIT_GRACE_S = 30
# TEST ONLY, off unless set (the host sets them only from the route's cfg["test_faults"]; used by
# scripts/bundlesdf/fault_check.py): SIGKILL upstream's largest direct child after N s (the zombie
# watchdog must fire), or SIGSTOP upstream's whole process group after N s (the stall watchdog
# must fire).
FAULT_KILL_WORKER = "SCANFORGE_TEST_KILL_WORKER_AFTER_S"
FAULT_STALL = "SCANFORGE_TEST_STALL_AFTER_S"
FAULT_MARKER = "SCANFORGE_TEST_FAULT"


def child_processes(parent, proc=Path("/proc")):
    """{pid: (state, rss_pages)} of the direct children of ``parent`` (Linux /proc)."""
    out = {}
    for stat in proc.glob("[0-9]*/stat"):
        try:
            text = stat.read_text()
        except OSError:
            continue
        rest = text[text.rfind(")") + 2:].split()
        if len(rest) >= 2 and int(rest[1]) == parent:
            out[int(text.split()[0])] = (rest[0], int(rest[21]) if len(rest) > 21 else 0)
    return out


def zombie_children(parent, proc=Path("/proc")):
    """Pids of zombie processes whose parent is ``parent`` (Linux /proc)."""
    return {pid for pid, (state, _) in child_processes(parent, proc).items() if state == "Z"}


def dead_workers(first_seen, zombies, now, grace=None):
    """(first-seen time of each current zombie, pids that have been zombies for >= grace s)."""
    grace = WATCH_S if grace is None else grace
    first = {pid: first_seen.get(pid, now) for pid in zombies}
    return first, sorted(pid for pid, t in first.items() if now - t >= grace)


def stalled(last_output, now, timeout):
    """True when upstream printed nothing for ``timeout`` s (None or <= 0: watchdog off)."""
    return bool(timeout) and timeout > 0 and now - last_output >= timeout


def watch_interval(timeout):
    return WATCH_S if not timeout else min(WATCH_S, max(1., timeout / 4))


def env_seconds(name, environ=None):
    """A positive number of seconds from the environment, else None."""
    value = (os.environ if environ is None else environ).get(name)
    if not value:
        return None
    seconds = float(value)
    return seconds if seconds > 0 else None


def _kill_group(child):
    try:
        if os.name == 'posix':
            os.killpg(child.pid, signal.SIGKILL)
        elif child.poll() is None:
            child.kill()
    except ProcessLookupError:
        pass


def _watch(child, stop, last, stall_timeout=None, clock=time.monotonic, sleep=time.sleep, done=None,
           exit_grace=None):
    """Stop upstream's process group on a dead worker (zombie child) or after no output for
    ``stall_timeout`` s; ``last[0]`` is the clock time of upstream's latest output line.

    Also when upstream's MAIN process has exited but its output pipe stays open for ``exit_grace``
    s (``done`` not set by the reader): its multiprocessing workers outlived it and hold the pipe.
    Seen on a real capture: the main process died silently at the start of global refinement
    (198 keyframes) and the run waited on the orphans until the stall watchdog."""
    first = {}
    while child.poll() is None:
        sleep(watch_interval(stall_timeout))
        if child.poll() is not None:
            break
        now = clock()
        first, dead = dead_workers(first, zombie_children(child.pid), now)
        if dead:
            stop.append(WORKER_DIED)
            print(f"{WORKER_DIED} worker pid(s) {dead} exited without a traceback; "
                  "stopping upstream instead of waiting for it", flush=True)
            _kill_group(child)
            return
        if stalled(last[0], now, stall_timeout):
            stop.append(STALLED)
            print(f"{STALLED} upstream printed nothing for {now - last[0]:.0f} s (limit {stall_timeout:g} s); "
                  "stopping it instead of waiting", flush=True)
            _kill_group(child)
            return
    if done is None:
        return
    exit_grace = EXIT_GRACE_S if exit_grace is None else exit_grace
    exited = clock()
    while not done.is_set():
        if clock() - exited >= exit_grace:
            stop.append(WORKER_DIED)
            print(f"{WORKER_DIED} upstream exited (code {child.poll()}) but its workers keep its output open; "
                  "stopping them instead of waiting", flush=True)
            _kill_group(child)
            return
        sleep(1)


def _kill_worker_after(child, seconds, proc=Path("/proc"), sleep=time.sleep):
    """TEST ONLY: SIGKILL upstream's largest direct child (the online SDF worker) after ``seconds``."""
    sleep(seconds)
    while child.poll() is None:
        live = {pid: rss for pid, (state, rss) in child_processes(child.pid, proc).items() if state != "Z"}
        if live:
            pid = max(live, key=lambda p: (live[p], p))
            print(f"{FAULT_MARKER} killing worker pid {pid} with SIGKILL (test fault)", flush=True)
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                continue
            return
        sleep(1)


def _stop_after(child, seconds, sleep=time.sleep):
    """TEST ONLY: SIGSTOP upstream's whole process group after ``seconds`` (a hang without exit)."""
    sleep(seconds)
    if child.poll() is None:
        print(f"{FAULT_MARKER} stopping upstream with SIGSTOP (test fault)", flush=True)
        try:
            os.killpg(child.pid, signal.SIGSTOP)
        except ProcessLookupError:
            pass


def run_checked(args, on_line=None, *, stall_timeout=None, faults=None, **kwargs):
    """Upstream can hang forever after an SDF worker dies, or stall; abort that process group.
    ``faults``: TEST ONLY, {FAULT_KILL_WORKER / FAULT_STALL: seconds}."""
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1, start_new_session=True, **kwargs) as child:
        stop, last, done = [], [time.monotonic()], threading.Event()
        if os.name == 'posix' and Path("/proc").is_dir():
            threading.Thread(target=_watch, args=(child, stop, last, stall_timeout), kwargs={"done": done},
                             daemon=True).start()
            faults = faults or {}
            if faults.get(FAULT_KILL_WORKER):
                threading.Thread(target=_kill_worker_after, args=(child, faults[FAULT_KILL_WORKER]),
                                 daemon=True).start()
            if faults.get(FAULT_STALL):
                threading.Thread(target=_stop_after, args=(child, faults[FAULT_STALL]), daemon=True).start()
        try:
            _read_lines(child, last, on_line)
        finally:
            done.set()
        code = child.wait()
        if WORKER_DIED in stop:
            raise RuntimeError(f"{WORKER_DIED}: a BundleSDF worker exited without a traceback (most likely out of GPU "
                               "memory); stopped the run instead of waiting for it")
        if STALLED in stop:
            raise RuntimeError(f"{STALLED}: upstream printed nothing for {stall_timeout:g} s; stopped the run "
                               "instead of waiting for it")
        if code:
            raise subprocess.CalledProcessError(code, args)


def _read_lines(child, last, on_line):
    """Echo upstream's output until its pipe closes; on a traceback stop the whole process group and raise."""
    for line in child.stdout:
        last[0] = time.monotonic()
        print(line, end='', flush=True)
        if on_line is not None:
            on_line(line)
        if line.startswith('Traceback (most recent call last):'):
            time.sleep(.1)  # Allow Python to flush the exception's final cause.
            if os.name == 'posix':
                os.killpg(child.pid, signal.SIGTERM)
            else:
                child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            finally:
                # Kill remaining workers too, even if the main process exited.
                try:
                    if os.name == 'posix':
                        os.killpg(child.pid, signal.SIGKILL)
                    elif child.poll() is None:
                        child.kill()
                except ProcessLookupError:
                    pass
                child.wait()
            # Read through the same buffered stream: communicate() can lose
            # lines already prefetched by TextIOWrapper.readline on Linux.
            remaining = child.stdout.read()
            print(remaining, end='', flush=True)
            raise RuntimeError('BundleSDF worker traceback; stopped the run instead of waiting for a dead worker')


def environment(upstream):
    """Kernel checks, not merely an nvidia-smi/import success."""
    upstream = Path(upstream).resolve()
    os.chdir(upstream)
    sys.path[:0] = [str(upstream), str(upstream / "BundleTrack/build"), str(upstream / "mycuda")]
    patch = json.loads((upstream / "scanforge_patch.json").read_text())
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != UPSTREAM_COMMIT or patch["upstream_commit"] != head:
        raise RuntimeError("BundleSDF commit/patch mismatch")
    if patch.get("patcher_sha256") != hashlib.sha256(Path(__file__).with_name("patch_occ.py").read_bytes()).hexdigest():
        raise RuntimeError("environment has an outdated ScanForge patch; rebuild the image")
    if patch.get("continual_patcher_sha256") != hashlib.sha256(Path(__file__).with_name("patch_continual.py").read_bytes()).hexdigest():
        raise RuntimeError("environment lacks the continual-update occlusion fix; rebuild the image")
    if patch.get("route_patcher_sha256") != hashlib.sha256(Path(__file__).with_name("patch_route.py").read_bytes()).hexdigest():
        raise RuntimeError("environment lacks the current BundleSDF route patch; rebuild the image")
    for name, digest in patch["files"].items():
        if hashlib.sha256((upstream / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"patched upstream file changed: {name}")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the isolated environment")
    if tuple(map(int, torch.version.cuda.split(".")[:2])) < (12, 8):
        raise RuntimeError("CUDA >=12.8 required for RTX 5080 sm_120")
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    assert float((x*x).sum()) == 1240
    packages = {}
    binaries = {}
    # Match upstream's package-qualified import. Loading this same torch extension
    # as both 'common' and 'mycuda.common' corrupts its shutdown registrations.
    for name in ("kaolin", "nvdiffrast", "pytorch3d", "my_cpp", "mycuda.common", "gridencoder"):
        module = importlib.import_module(name)
        packages[name] = getattr(module, "__version__", "built-from-pinned-source")
        location = Path(module.__file__)
        if location.suffix in (".so", ".pyd"):
            binaries[name] = hashlib.sha256(location.read_bytes()).hexdigest()
    import kaolin
    kaolin.ops.spc.points_to_morton(torch.zeros((1, 3), device="cuda", dtype=torch.int16))
    from pytorch3d.ops import knn_points
    knn_points(torch.zeros((1, 2, 3), device="cuda"), torch.ones((1, 2, 3), device="cuda"))
    import nvdiffrast.torch as dr
    context = dr.RasterizeCudaContext()
    pos = torch.tensor([[[-.5, -.5, 0, 1], [.5, -.5, 0, 1], [0, .5, 0, 1]]], device="cuda", dtype=torch.float32)
    dr.rasterize(context, pos, torch.tensor([[0, 1, 2]], device="cuda", dtype=torch.int32), resolution=[16, 16])
    torch.cuda.synchronize()
    weights = upstream / "BundleTrack/LoFTR/weights/outdoor_ds.ckpt"
    if not weights.is_file():
        raise RuntimeError(f"missing official LoFTR weights: {weights}")
    # Import the real entrypoint too: this catches optional-looking dependencies
    # that upstream actually imports unconditionally.
    importlib.import_module("run_custom")
    return dict(ok=True, upstream_commit=head, torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                packages=packages, extension_sha256=binaries, patch=patch, weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())


# The classic route's sparse pose contender keeps the values it was validated with
# (BRINGUP.md); patch_route.py defaults are upstream's, used by the BundleSDF route.
CLASSIC_ENV = {"SCANFORGE_FAIL_POLICY": "raise", "SCANFORGE_TEXTURE": "0", "SCANFORGE_FREE_SPACE": "object_only",
               "SCANFORGE_N_TRAIN_IMAGE": "64", "SCANFORGE_N_RAND": "512", "SCANFORGE_NETCHUNK": "65536",
               "SCANFORGE_CHUNK": "65536"}
UPSTREAM = {"n_train_image": 500, "n_rand": 2048, "chunk": 99999999999, "netchunk": 6553600, "refine_steps": 2000,
            "keyframe_min_rot": 5, "online_down_scale": 1}
FIXED_DEVIATIONS = [
    "masks: SAM 2.1 propagation from the user's tap with hand/occluder labels instead of XMem",
    "occlusion: occluder, uncertain and invalid-depth pixels are excluded from tracking, the online SDF "
    "and global refinement; free space still uses upstream's dilated mask",
    "input: frames without paired depth or usable object pixels are omitted; images resized to max_side",
    "hard failures: failed first frame, worker traceback, timeout, fewer than 2 refined keyframes",
    "removed upstream's stray pdb.set_trace() in the re-choose-reference branch (headless BdbQuit)",
    "Trimesh 5: remove_duplicate_faces/remove_degenerate_faces replaced by update_faces(...)",
]


def route_environment(options):
    """Environment for patch_route.py from the manifest's route options, plus what differs
    from upstream (recorded as deviations in the native result)."""
    env = {"SCANFORGE_FAIL_POLICY": "skip", "SCANFORGE_FREE_SPACE": "dilated",
           "SCANFORGE_TEXTURE": "1" if options.get("texture", True) else "0",
           "SCANFORGE_TEX_RES": str(int(options.get("tex_res", 512))),
           "SCANFORGE_REFINE_STEPS": str(int(options.get("refine_steps", UPSTREAM["refine_steps"]))),
           "SCANFORGE_N_TRAIN_IMAGE": str(int(options.get("n_train_image", UPSTREAM["n_train_image"])))}
    deviations = list(FIXED_DEVIATIONS)
    for key, name in (("n_rand", "SCANFORGE_N_RAND"), ("chunk", "SCANFORGE_CHUNK"), ("netchunk", "SCANFORGE_NETCHUNK"),
                      ("online_down_scale", "SCANFORGE_ONLINE_DOWN_SCALE")):
        if options.get(key) is not None:
            env[name] = str(int(options[key]))
    if options.get("keyframe_min_rot") is not None:
        env["SCANFORGE_KEYFRAME_MIN_ROT"] = f"{float(options['keyframe_min_rot']):g}"
    for key, upstream in UPSTREAM.items():
        value = options.get(key)
        if value is not None and float(value) != upstream:
            deviations.append(f"{key}={float(value):g} (upstream {upstream})")
    if not options.get("texture", True):
        deviations.append("texture disabled (upstream get_texture=True)")
    if options.get("depth_consistency") is not None:
        # dict of scanforge_route.DEPTH_DEFAULTS overrides ({} = the defaults); None = upstream.
        env["SCANFORGE_DEPTH_CONSISTENCY"] = json.dumps(options["depth_consistency"], sort_keys=True)
        deviations.append("global refinement depth: temporal consistency filter (ScanForge)")
    else:  # explicit: an inherited environment must not switch it on behind the manifest's back
        env["SCANFORGE_DEPTH_CONSISTENCY"] = "off"
    return env, deviations


_FRAME = re.compile(r"process frame (f_\d+)")


class FailReasons:
    """The last upstream/BundleTrack log line mentioning FAIL while each frame was processed."""

    def __init__(self):
        self.current, self.reasons = None, {}

    def __call__(self, line):
        m = _FRAME.search(line)
        if m:
            self.current = m.group(1)
        elif self.current and "FAIL" in line:
            self.reasons[self.current] = line.strip()[-300:]


def route_frames(dest, frame_ids, reasons):
    """Per input frame: refined pose (valid), FAIL with reason, or provisional tracking pose."""
    import numpy as np
    track = json.loads((dest / "scanforge_track.json").read_text())
    failed = set(track["failed"])
    native = json.loads((dest / "scanforge_refined.json").read_text())
    refined = {f["name"]: f["T_CO"] for f in native["frames"]}
    # Tracking poses are in the pre-refinement gauge; the mesh and refined poses were moved by the
    # anchor offset (patch_route.py). Older exports carry no offset and stay as they were.
    offset_inv = np.linalg.inv(np.asarray(native["offset"], float).reshape(4, 4)) if "offset" in native else None
    frames = []
    for fid in frame_ids:
        name = f"f_{fid:06d}"
        if name in failed:
            frames.append({"id": fid, "failed": True, "reason": reasons.get(name, "Frame.FAIL")})
        elif name in refined:
            frames.append({"id": fid, "valid": True, "T_CO": refined[name]})
        else:
            path = dest / "ob_in_cam" / f"{name}.txt"
            pose = None
            if path.is_file():
                T = np.loadtxt(path).reshape(4, 4)
                pose = (T @ offset_inv if offset_inv is not None else T).reshape(-1).tolist()
            frames.append({"id": fid, "valid": False, "tracking_T_CO": pose,
                           "reason": "not_a_globally_refined_keyframe"})
    first = track["frames"][0] if track["frames"] else None
    extra = {"refinement_offset": native["offset"]} if "offset" in native else {}
    return frames, {"processed": len(track["frames"]), "first_frame_failed": first in failed, **extra}


# Upstream's out_folder is also its debug tree. debug_level 2 must stay (global refinement reuses
# the online SDF's normalisation from <frame>/nerf/config.yml, written only at level >= 2), but
# at that level BundleTrack flushes one line per correspondence into per-pair files (~23k writes
# per frame), which costs ~4 s/frame on the /job bind mount. The route therefore runs upstream in
# a container-local scratch dir and copies the result back once.
SCRATCH = Path(os.environ.get("SCANFORGE_SCRATCH", "/tmp/scanforge-route"))
# What ScanForge and the run's diagnostics read: every top-level file (meshes, texture, configs,
# scanforge_*.json) and the online tracking poses. Everything, these included, is also kept in
# DEBUG_ARCHIVE as written by upstream.
EXPORT_DIRS = ("ob_in_cam",)
DEBUG_ARCHIVE = "bundlesdf_debug.tar"
# Upstream interpolates paths unquoted into shell commands (rm -rf {out_folder} && mkdir -p ...).
SHELL_SAFE_PATH = r"/[A-Za-z0-9_./-]+"


def archive_debug_tree(native, dest):
    """Diagnostics only: a failed archive is reported and never invalidates a complete result."""
    import tarfile
    part = dest / (DEBUG_ARCHIVE + ".part")
    try:
        # One sequential file instead of ~60 small files per frame on the bind mount.
        with open(part, "wb", buffering=1 << 24) as stream, tarfile.open(fileobj=stream, mode="w") as tar:
            tar.add(native, arcname=dest.name)
        part.replace(dest / DEBUG_ARCHIVE)
    except Exception as e:
        print(f"ScanForge: could not archive the BundleSDF debug tree: {type(e).__name__}: {e}", flush=True)
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass


def export_scratch(native, dest):
    """Copy upstream's result files from the scratch dir and archive its full debug tree."""
    import shutil
    native, dest = Path(native), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if not native.is_dir():
        return
    for path in sorted(native.iterdir()):
        if path.is_file():
            shutil.copyfile(path, dest / path.name)
        elif path.name in EXPORT_DIRS:
            shutil.copytree(path, dest / path.name, dirs_exist_ok=True)
    archive_debug_tree(native, dest)


def scratch_dir(work):
    """Container-local out_folder root for the route: shell-safe and outside the exported work dir."""
    scratch = SCRATCH
    if ".." in scratch.parts or not re.fullmatch(SHELL_SAFE_PATH, scratch.as_posix()):
        raise ValueError(f"scratch path {scratch} must be a Linux path without spaces/shell metacharacters")
    if scratch == work or work in scratch.parents or scratch in work.parents:
        raise ValueError(f"scratch path {scratch} must not overlap the work dir {work}")
    return scratch


def run(work, upstream):
    work = Path(work).resolve()
    # Upstream still uses unquoted shell commands internally; reject such paths.
    if not re.fullmatch(SHELL_SAFE_PATH, str(work)):
        raise ValueError("upstream requires a Linux work path without spaces/shell metacharacters; use Docker")
    manifest = json.loads((work / "input/manifest.json").read_text())
    output = work / "output"
    output.mkdir(exist_ok=False)
    route = manifest.get("route") == "bundlesdf"
    result = {"upstream_commit": UPSTREAM_COMMIT, "units": "m", "components": []}
    stall_timeout = env_seconds(STALL_ENV)
    faults = {name: env_seconds(name) for name in (FAULT_KILL_WORKER, FAULT_STALL) if env_seconds(name)}
    if faults:
        print(f"{FAULT_MARKER} test faults armed: {faults}", flush=True)
    env = dict({k: v for k, v in os.environ.items() if k not in (STALL_ENV, FAULT_KILL_WORKER, FAULT_STALL)},
               PYOPENGL_PLATFORM="egl", MPLBACKEND="Agg",
               PYTHONPATH=os.pathsep.join([str(upstream), str(Path(upstream)/"BundleTrack/build"), str(Path(upstream)/"mycuda")]))
    if route:
        if len(manifest["components"]) != 1:
            raise ValueError("the BundleSDF route runs exactly one video")
        options, deviations = route_environment(manifest.get("options", {}))
        result.update(route="bundlesdf", deviations=deviations)
        scratch = scratch_dir(work)
    else:
        options, scratch = dict(CLASSIC_ENV), None
    env.update(options)
    for component in manifest["components"]:
        cid = component["id"]
        dest = output / str(cid)
        native = scratch / str(cid) if route else dest
        args = [sys.executable, str(Path(upstream)/"run_custom.py"), "--mode", "run_video",
                "--video_dir", str(work/"input"/str(cid)), "--out_folder", native.as_posix(),
                "--use_segmenter", "0", "--use_gui", "0", "--debug_level", "2"]
        # run_video already invokes global refinement. Do not accidentally run it twice.
        reasons = FailReasons()
        try:
            run_checked(args, on_line=reasons, cwd=upstream, env=env, stall_timeout=stall_timeout, faults=faults)
        except BaseException:
            if route:  # the debug tree is the diagnosis, but never mask upstream's own error
                try:
                    export_scratch(native, dest)
                except Exception as e:
                    print(f"ScanForge: could not export the scratch dir after the failure: {type(e).__name__}: {e}",
                          flush=True)
            raise
        if route:
            export_scratch(native, dest)
            frames, track = route_frames(dest, component["frame_ids"], reasons.reasons)
            result["components"].append({"id": cid, "geometry": f"{cid}/textured_mesh.obj", "frames": frames,
                                         "settings": options, **track})
            continue
        refined = json.loads((dest / "scanforge_refined.json").read_text())
        poses = {int(f["name"].removeprefix("f_")): f["T_CO"] for f in refined["frames"]}
        result["components"].append({"id": cid, "geometry": f"{cid}/textured_mesh.obj", "frames": [
            {"id": fid, "valid": fid in poses, "T_CO": poses.get(fid),
             "reason": None if fid in poses else "not_a_globally_refined_keyframe"}
            for fid in component["frame_ids"]]})
    (output / "result.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", default="/opt/BundleSDF")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--work")
    args = parser.parse_args()
    if args.probe:
        try:
            report = environment(args.upstream)
        except Exception as e:
            report = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
        print("SCANFORGE_PROBE=" + json.dumps(report), flush=True)
    else:
        environment(args.upstream)
        run(args.work, args.upstream)
