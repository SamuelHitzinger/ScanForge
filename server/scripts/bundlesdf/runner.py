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
import sys
import time

from patch_occ import UPSTREAM_COMMIT


def run_checked(args, **kwargs):
    """Upstream can hang forever after an SDF worker dies; abort that process group."""
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1, start_new_session=True, **kwargs) as child:
        for line in child.stdout:
            print(line, end='', flush=True)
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
        code = child.wait()
        if code:
            raise subprocess.CalledProcessError(code, args)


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


def run(work, upstream):
    work = Path(work).resolve()
    # Upstream still uses unquoted shell commands internally; reject such paths.
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(work)):
        raise ValueError("upstream requires a Linux work path without spaces/shell metacharacters; use Docker")
    manifest = json.loads((work / "input/manifest.json").read_text())
    output = work / "output"
    output.mkdir(exist_ok=False)
    result = {"upstream_commit": UPSTREAM_COMMIT, "units": "m", "components": []}
    env = dict(os.environ, PYOPENGL_PLATFORM="egl", MPLBACKEND="Agg",
               PYTHONPATH=os.pathsep.join([str(upstream), str(Path(upstream)/"BundleTrack/build"), str(Path(upstream)/"mycuda")]))
    for component in manifest["components"]:
        cid = component["id"]
        dest = output / str(cid)
        args = [sys.executable, str(Path(upstream)/"run_custom.py"), "--mode", "run_video",
                "--video_dir", str(work/"input"/str(cid)), "--out_folder", str(dest),
                "--use_segmenter", "0", "--use_gui", "0", "--debug_level", "2"]
        # run_video already invokes global refinement. Do not accidentally run it twice.
        run_checked(args, cwd=upstream, env=env)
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
