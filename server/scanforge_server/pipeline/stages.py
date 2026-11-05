"""Pipeline stages. Each stage reads/writes files inside the job folder and is resumable: the
runner skips stages whose ``stages/<name>.done`` marker exists."""
from __future__ import annotations

import json
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from ..config import settings
from . import ingest, scale
from .colmap_model import read_model
from .tools import ToolError, colmap_cmd, openmvs_cmd, run


@dataclass
class Context:
    job_dir: Path
    job: dict
    cancel: threading.Event
    report_progress: Callable[[float, str], None]
    update_job: Callable[[dict], None]
    warnings: list[str] = field(default_factory=list)

    def log(self, stage: str) -> Path:
        return self.job_dir / "logs" / f"{stage}.log"

    def progress(self, fraction: float, text: str = "") -> None:
        self.report_progress(max(0.0, min(1.0, fraction)), text)

    def colmap(self, stage: str, *args: str, on_line=None) -> None:
        cmd, env = colmap_cmd(*args)
        run(cmd, self.log(stage), env=env, cancel=self.cancel, on_line=on_line)

    def openmvs(self, stage: str, tool: str, *args: str, on_line=None) -> None:
        cmd, env = openmvs_cmd(tool, *args)
        run(cmd, self.log(stage), env=env, cwd=self.job_dir / "mvs", cancel=self.cancel, on_line=on_line)

    def python_stage(self, stage: str, module: str, *args: str) -> None:
        cmd = [sys.executable, "-m", module, *args]
        run(cmd, self.log(stage), cwd=Path(__file__).resolve().parents[2], cancel=self.cancel,
            progress=self.progress)

    def meta(self) -> dict:
        return json.loads((self.job_dir / "image_meta.json").read_text(encoding="utf-8"))

    def write_json(self, rel: str, data) -> None:
        p = self.job_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def read_json(self, rel: str, default=None):
        p = self.job_dir / rel
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

    @property
    def quality(self) -> str:
        return self.job.get("quality", "high")


# ----------------------------------------------------------------------------- ingest

def st_ingest(ctx: Context) -> None:
    uploads = [p for p in (ctx.job_dir / "upload").rglob("*") if p.is_file() and not p.name.endswith(".part")]
    kind = ctx.job.get("input_type", "photos")
    if kind == "video":
        videos = [p for p in uploads if p.suffix.lower() in ingest.VIDEO_EXT]
        if not videos:
            raise ToolError("No video was uploaded.")
        result = ingest.ingest_video(ctx.job_dir, videos[0], ctx.progress, ctx.log("ingest"), ctx.cancel)
    elif kind == "native":
        zips = [p for p in uploads if p.suffix.lower() == ".zip"]
        if not zips:
            raise ToolError("No capture zip was uploaded.")
        result = ingest.ingest_native(ctx.job_dir, zips[0], ctx.progress, reference=ctx.job.get("reference"))
    else:
        photos = [p for p in uploads if p.suffix.lower() in ingest.PHOTO_EXT]
        if len(photos) < 10:
            raise ToolError(f"Only {len(photos)} photos uploaded. At least 20 (ideally 60-150) are needed.")
        result = ingest.ingest_photos(ctx.job_dir, photos, ctx.progress)
    ctx.write_json("image_meta.json", result["meta"])
    ctx.warnings.extend(result["warnings"])
    ctx.update_job({"image_count": len(result["meta"])})


# ----------------------------------------------------------------------------- SfM

def st_sfm(ctx: Context) -> None:
    meta = ctx.meta()
    colmap_dir = ctx.job_dir / "colmap"
    shutil.rmtree(colmap_dir, ignore_errors=True)
    (colmap_dir / "sparse").mkdir(parents=True)
    db = colmap_dir / "db.db"
    images = ctx.job_dir / "images"
    n = len(meta)
    long_side = max(max(v["width"], v["height"]) for v in meta.values())

    count = {"fe": 0}

    def fe_line(line: str):
        if "Processed file" in line or "Name:" in line:
            count["fe"] += 1
            ctx.progress(0.15 * min(1, count["fe"] / max(n, 1)), "Finding features")

    ctx.progress(0.0, "Finding features")
    ctx.colmap("sfm", "feature_extractor", "--database_path", str(db), "--image_path", str(images),
               "--ImageReader.single_camera_per_folder", "1", "--ImageReader.camera_model", "SIMPLE_RADIAL",
               "--FeatureExtraction.use_gpu", "1", "--FeatureExtraction.max_image_size", str(long_side),
               "--SiftExtraction.max_num_features", "16384", on_line=fe_line)

    blocks = re.compile(r"Matching block \[(\d+)/(\d+), (\d+)/(\d+)\]")

    def match_line(line: str):
        m = blocks.search(line)
        if m:
            i, ni, j, nj = map(int, m.groups())
            ctx.progress(0.15 + 0.35 * ((i - 1) * nj + j) / (ni * nj), "Matching photos")

    ctx.colmap("sfm", "exhaustive_matcher", "--database_path", str(db), "--FeatureMatching.use_gpu", "1",
               "--FeatureMatching.guided_matching", "1", on_line=match_line)

    registered = {"n": 0}

    def map_line(line: str):
        if "Registering image" in line:
            registered["n"] += 1
            ctx.progress(0.5 + 0.45 * min(1, registered["n"] / max(n, 1)), f"Building camera network {registered['n']}/{n}")

    ctx.colmap("sfm", "mapper", "--database_path", str(db), "--image_path", str(images),
               "--output_path", str(colmap_dir / "sparse"), on_line=map_line)
    models = [p for p in (colmap_dir / "sparse").iterdir() if (p / "images.bin").exists()]
    if not models:
        raise ToolError("Couldn't connect the photos into one scene. Take photos with more overlap, "
                        "or put something textured (like the scale sheet) on the table.")
    best, best_count = None, -1
    for m in models:
        txt = colmap_dir / f"txt_{m.name}"
        txt.mkdir(exist_ok=True)
        ctx.colmap("sfm", "model_converter", "--input_path", str(m), "--output_path", str(txt), "--output_type", "TXT")
        count_images = sum(1 for line in open(txt / "images.txt", encoding="utf-8") if not line.startswith("#")) // 2
        if count_images > best_count:
            best, best_count = m, count_images
    shutil.copytree(best, colmap_dir / "model", dirs_exist_ok=True)
    shutil.copytree(colmap_dir / f"txt_{best.name}", colmap_dir / "txt", dirs_exist_ok=True)
    model = read_model(colmap_dir / "txt")
    errors = [p.error for p in model.points.values()]
    stats = {"images_total": n, "images_registered": len(model.images), "points": len(model.points),
             "mean_reprojection_px": float(np.mean(errors)) if errors else None, "models": len(models)}
    ctx.write_json("colmap/stats.json", stats)
    if len(model.images) < max(8, 0.3 * n):
        raise ToolError(f"Only {len(model.images)} of {n} photos could be placed. Take photos with more overlap.")
    if len(model.images) < 0.8 * n:
        ctx.warnings.append(f"{n - len(model.images)} of {n} photos couldn't be placed and were ignored.")
    ctx.update_job({"sfm": stats})


# ----------------------------------------------------------------------------- scale + orientation

def st_scale(ctx: Context) -> None:
    model = read_model(ctx.job_dir / "colmap" / "txt")
    result = None
    candidates = []
    arkit_file = ctx.job_dir / "arkit_centres.json"
    if arkit_file.exists():
        ark = scale.arkit_scale(model, json.loads(arkit_file.read_text(encoding="utf-8")))
        if ark:
            candidates.append(ark)
    sheet_factor = float(ctx.job.get("sheet_factor") or 1.0)
    aru = scale.aruco_scale(model, ctx.job_dir / "images", sheet_factor, progress=lambda f, t: ctx.progress(0.9 * f, t))
    if aru:
        candidates.append(aru)
    if candidates:
        result = min(candidates, key=lambda c: c["rel_uncertainty"])
        result["alternatives"] = [c for c in candidates if c is not result]
    up, table_offset = scale.estimate_table(model)
    ctx.write_json("scale.json", result or {"method": None})
    ctx.write_json("orient.json", {"up": up.tolist(), "table_offset": table_offset})
    ctx.update_job({"scale": _public_scale(result)})
    if result is None:
        ctx.warnings.append("No scale reference found. Sizes are unknown until you set one length in the viewer "
                            "(or print the ScanForge scale sheet next time).")


def _public_scale(s: dict | None) -> dict | None:
    if not s:
        return None
    return {k: s[k] for k in ("method", "meters_per_unit", "rel_uncertainty") if k in s}


# ----------------------------------------------------------------------------- segmentation

def st_keyframes(ctx: Context) -> None:
    ctx.write_json("job_settings_for_segment.json", {})  # placeholder (kept for compatibility)
    ctx.python_stage("keyframes", "scanforge_server.pipeline.segment", "keyframes", str(ctx.job_dir))


def st_allmasks(ctx: Context) -> None:
    ctx.python_stage("allmasks", "scanforge_server.pipeline.segment", "allmasks", str(ctx.job_dir))
    rep = ctx.read_json("seg/masks_report.json", {})
    counts = rep.get("counts", {})
    dropped = sum(v for k, v in counts.items() if k not in ("ok", "ok_detection", "keyframe"))
    total = sum(counts.values()) or 1
    if dropped > 0.35 * total:
        ctx.warnings.append(f"The object outline was uncertain in {dropped} of {total} photos; those were left out.")
    if total - dropped < 8:
        raise ToolError("The object could only be isolated in very few photos. Try tapping it in more keyframes.")


# ----------------------------------------------------------------------------- dense

def _dense_size(ctx: Context) -> int:
    return -1 if ctx.quality == "max" else 3200


def st_dense(ctx: Context) -> None:
    dense = ctx.job_dir / "dense"
    shutil.rmtree(dense, ignore_errors=True)
    size = str(_dense_size(ctx))
    model = ctx.job_dir / "colmap" / "model"
    ctx.progress(0.0, "Undistorting photos")
    ctx.colmap("dense", "image_undistorter", "--image_path", str(ctx.job_dir / "images"), "--input_path", str(model),
               "--output_path", str(dense), "--max_image_size", size, "--jpeg_quality", "100")

    # Masks go through exactly the same undistortion/resizing as the photos.
    mask_imgs = ctx.job_dir / "seg" / "mask_imgs"
    shutil.rmtree(mask_imgs, ignore_errors=True)
    meta = ctx.meta()
    for name in meta:
        src = ctx.job_dir / "masks" / (name + ".png")
        dst = mask_imgs / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            Image.open(src).convert("RGB").save(dst, quality=100)
    dense_masks_ws = ctx.job_dir / "seg" / "dense_masks_ws"
    shutil.rmtree(dense_masks_ws, ignore_errors=True)
    ctx.colmap("dense", "image_undistorter", "--image_path", str(mask_imgs), "--input_path", str(model),
               "--output_path", str(dense_masks_ws), "--max_image_size", size)
    for f in (dense_masks_ws / "images").rglob("*.jpg"):
        rel = f.relative_to(dense_masks_ws / "images")
        out = dense / "masks" / (str(rel).replace("\\", "/") + ".png")
        out.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(Image.open(f).convert("L")) > 127
        Image.fromarray(arr.astype(np.uint8) * 255).save(out)
    shutil.rmtree(dense_masks_ws, ignore_errors=True)

    if not ctx.job.get("no_crop"):
        ctx.progress(0.04, "Cropping photos to the object")
        from .dense_crop import crop_workspace

        def convert(src, dst, kind):
            Path(dst).mkdir(parents=True, exist_ok=True)
            ctx.colmap("dense", "model_converter", "--input_path", str(src), "--output_path", str(dst),
                       "--output_type", kind)

        stats = crop_workspace(dense, convert)
        ctx.update_job({"dense_crop": stats})

    n_images = len(list((dense / "images").rglob("*.jpg")))
    state = {"done": 0}
    view_re = re.compile(r"Processing view (\d+) / (\d+)")

    def pms_line(line: str):
        if view_re.search(line):
            state["done"] += 1
            frac = state["done"] / (2 * max(n_images, 1))
            ctx.progress(0.05 + 0.85 * min(1, frac), f"Computing depth {min(state['done'], 2 * n_images)}/{2 * n_images}")

    ctx.colmap("dense", "patch_match_stereo", "--workspace_path", str(dense),
               "--PatchMatchStereo.geom_consistency", "1", "--PatchMatchStereo.max_image_size", size,
               on_line=pms_line)
    ctx.progress(0.92, "Fusing depth maps")
    ctx.colmap("dense", "stereo_fusion", "--workspace_path", str(dense), "--output_path", str(dense / "fused_full.ply"),
               "--StereoFusion.max_image_size", size)
    ctx.colmap("dense", "stereo_fusion", "--workspace_path", str(dense), "--output_path", str(dense / "fused.ply"),
               "--StereoFusion.mask_path", str(dense / "masks"), "--StereoFusion.max_image_size", size)
    count = ply_vertex_count(dense / "fused.ply")
    ctx.update_job({"dense_points": count, "dense_points_unmasked": ply_vertex_count(dense / "fused_full.ply")})
    if count < 2000:
        raise ToolError("Too few 3D points on the object. Check the object outline (masks) and photo overlap.")


def ply_vertex_count(path: Path) -> int:
    with open(path, "rb") as f:
        for _ in range(30):
            line = f.readline()
            if line.startswith(b"element vertex"):
                return int(line.split()[-1])
            if line.startswith(b"end_header"):
                break
    return 0


# ----------------------------------------------------------------------------- mesh

def st_mesh(ctx: Context) -> None:
    mvs = ctx.job_dir / "mvs"
    shutil.rmtree(mvs, ignore_errors=True)
    mvs.mkdir()
    dense = ctx.job_dir / "dense"
    expected = ply_vertex_count(dense / "fused.ply")
    try:
        imported = {"points": None}

        def import_line(line: str):
            m = re.search(r"(\d+) points", line)
            if m and "dense" in line.lower():
                imported["points"] = int(m.group(1))

        ctx.progress(0.02, "Importing into OpenMVS")
        ctx.openmvs("mesh", "InterfaceCOLMAP", "-i", str(dense), "-o", str(mvs / "scene.mvs"),
                    "--image-folder", str(dense / "images"), "-w", str(mvs), on_line=import_line)
        _check_openmvs_import(ctx, mvs, expected)
        ctx.progress(0.1, "Building the surface")
        ctx.openmvs("mesh", "ReconstructMesh", "-i", "scene.mvs", "-o", "scene_mesh.ply", "-w", str(mvs))
        ctx.progress(0.35, "Refining the surface against the photos")
        try:
            ctx.openmvs("mesh", "RefineMesh", "-i", "scene.mvs", "-m", "scene_mesh.ply", "-o", "scene_refined.ply",
                        "--resolution-level", "0" if ctx.quality == "max" else "1", "-w", str(mvs))
            surface = "scene_refined.ply"
        except ToolError:
            if ctx.job.get("reference"):
                raise  # references must not silently accept an unrefined lower-detail substitute
            ctx.warnings.append("Surface refinement failed; using the unrefined surface.")
            surface = "scene_mesh.ply"
        ctx.progress(0.7, "Painting the texture")
        ctx.openmvs("mesh", "TextureMesh", "-i", "scene.mvs", "-m", surface, "-o", "scene_textured.obj",
                    "--export-type", "obj", "--resolution-level", "0",
                    "-w", str(mvs))
        result = {"engine": "openmvs", "surface": surface, "textured": "mvs/scene_textured.obj"}
    except ToolError as err:
        if ctx.job.get("reference"):
            raise ToolError(f"Reference max-quality mesh/texture failed (source retained): {err}") from err
        ctx.warnings.append(f"OpenMVS meshing failed ({err}); fell back to COLMAP Poisson meshing (vertex colours).")
        ctx.colmap("mesh", "poisson_mesher", "--input_path", str(dense / "fused.ply"),
                   "--output_path", str(mvs / "poisson.ply"), "--PoissonMeshing.trim", "7")
        result = {"engine": "colmap-poisson", "surface": "poisson.ply", "textured": "mvs/poisson.ply",
                  "note": "Poisson closes unseen areas (e.g. the underside); those parts are guessed."}
    ctx.write_json("mesh.json", result)


def _check_openmvs_import(ctx: Context, mvs: Path, expected: int) -> None:
    """OpenMVS only imports the dense cloud when fused.ply.vis matches; otherwise it silently
    falls back to sparse points. Verify via its log."""
    logs = sorted(mvs.glob("InterfaceCOLMAP*.log"))
    text = logs[-1].read_text(encoding="utf-8", errors="replace") if logs else ""
    numbers = [int(m) for m in re.findall(r"(\d+) points", text)]
    if expected and numbers and max(numbers) < 0.5 * expected:
        raise ToolError(f"OpenMVS imported {max(numbers)} of {expected} dense points (visibility mismatch)")


# ----------------------------------------------------------------------------- export

def st_export(ctx: Context) -> None:
    from . import export
    export.export_job(ctx)
