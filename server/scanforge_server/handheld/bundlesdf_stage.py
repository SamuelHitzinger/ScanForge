"""BundleSDF route stage (docs/BUNDLESDF-ROUTE.md R6): probe -> prepare -> run -> convert ->
publish -> select. The selected revision's textured mesh is what orient and export consume.

Job options: ``bundlesdf_config`` (merged over poses.bundlesdf_route.ROUTE_DEFAULTS). The
resume fingerprint includes the route, that config, the upstream commit, the full adapter +
container-script implementation digest and the Docker image ID.
"""
from __future__ import annotations

from ..pipeline.tools import ToolError
from .poses import bundlesdf_route as route
from .poses import contract
from .poses.bundlesdf import UPSTREAM_COMMIT, _code_hash
from .provenance import StageProvenance, declare, mask_directory, tracked


def configuration(job) -> dict:
    return route.route_config(job.get("bundlesdf_config"))


def _inputs(ctx):
    paths = ["hh/frames.json", "hh/camera.json", "hh/depth", "hh/track", "hh/masks/current.json"]
    directory = mask_directory(ctx.job_dir)
    if directory is not None:
        paths += [(directory / name).relative_to(ctx.job_dir).as_posix()
                  for name in ("labels_track", "report.json", "events.jsonl")]
    return paths


def _config(ctx):
    return {"route": "bundlesdf", "bundlesdf": configuration(ctx.job)}


def _models(ctx):
    return {"bundlesdf": UPSTREAM_COMMIT, "bundlesdf_implementation": _code_hash(),
            "bundlesdf_image": route.image_id(configuration(ctx.job))}


def summary(result) -> dict:
    comp = result.component(0)
    d = comp.diagnostics
    return {"revision": result.revision, "coverage": d["coverage"], "stream": d["stream"],
            "failed_frames": d["failed_frames"][:50], "settings": d["settings"], "vertices": comp.points,
            "surface_support": {k: (d.get("surface_support") or {}).get(k)
                                for k in ("status", "removed_area_fraction", "removed_face_fraction")},
            "registration": {k: v for k, v in (d.get("registration") or {}).items() if k != "per_frame_mm"}}


def warnings_for(result) -> list[str]:
    d = result.component(0).diagnostics
    cov, stream, out = d["coverage"], d["stream"], []
    if cov["failed_frames"]:
        out.append(f"BundleSDF lost track of {cov['failed_frames']} of {cov['input_frames']} frames "
                   f"(longest run {cov['longest_fail_run']}); those frames were skipped.")
    omitted = stream.get("omitted") or {}
    if omitted:
        text = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in sorted(omitted.items()))
        out.append(f"Frames left out of the BundleSDF video: {text}.")
    support = d.get("surface_support") or {}
    if support.get("status") == "insufficient_support":
        out.append(f"Only {1 - support['removed_area_fraction']:.0%} of the BundleSDF surface is supported by "
                   "observed object depth; the unclipped mesh is used. Check the result for guessed surface.")
    registration = d.get("registration") or {}
    if registration.get("status") == "inconsistent":
        out.append(f"BundleSDF's poses disagree with its own surface: only {registration['agreeing_fraction']:.0%} "
                   f"of checked keyframes lie within {registration['agree_mm']:g} mm of it (longest disagreeing "
                   f"span: frames {registration['longest_disagreeing_span']}). Parts of the recording were registered "
                   "inconsistently, so the model is likely distorted.")
    if (stream.get("longest_gap_s") or 0) > .5:
        out.append(f"The RGB-D video has a {stream['longest_gap_s']:.1f} s gap; tracking may not bridge it.")
    return out


@tracked(inputs=_inputs, config=_config, model_revisions=_models)
def st_bundlesdf(ctx):
    own = not hasattr(ctx, "provenance") or ctx.provenance.name != "bundlesdf"
    if own:
        StageProvenance(ctx, "bundlesdf", st_bundlesdf)
    if mask_directory(ctx.job_dir) is None:
        raise ToolError("Confirm an object mask revision before running BundleSDF.")
    try:
        result = route.run_route(ctx.job_dir, configuration(ctx.job), progress=ctx.progress, cancel=ctx.cancel)
    except route.EnvironmentBlocked as e:
        raise ToolError(f"BundleSDF is not available on this server ({e}). Start Docker Desktop or build "
                        "the image (server/scripts/bundlesdf/README.md).") from e
    except (ValueError, RuntimeError) as e:
        raise ToolError(f"BundleSDF reconstruction failed: {e}") from e
    poses = ctx.job_dir / "poses"
    contract.write_selected(poses, "bundlesdf", result.revision, 0, pass_number=1)
    declare(ctx, outputs=[contract.revision_path(poses, "bundlesdf", result.revision)
                          .parent.relative_to(ctx.job_dir).as_posix()])
    for warning in warnings_for(result):
        if warning not in ctx.warnings:
            ctx.warnings.append(warning)
    ctx.update_job({"handheld": {**ctx.job.get("handheld", {}), "bundlesdf": summary(result)}})
    if own:
        ctx.provenance.publish()
    ctx.progress(1., "Textured surface ready")
    return result
