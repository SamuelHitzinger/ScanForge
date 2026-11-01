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
from .poses.bundlesdf import CODE_ROOTS, UPSTREAM_COMMIT, _code_hash, implementation_files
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
            "registration": {k: v for k, v in (d.get("registration") or {}).items() if k != "per_frame_mm"},
            "depth_consistency": {k: (d.get("depth_consistency") or {}).get(k)
                                  for k in ("status", "kept_fraction", "supported_fraction", "contradicted_fraction")},
            "silhouette_carve": {k: (d.get("silhouette_carve") or {}).get(k)
                                 for k in ("status", "carved_fraction_of_product", "views_used", "views_rejected")},
            "anchor": {k: (d.get("anchor") or {}).get(k) for k in ("frame_id", "measured", "skipped_counts")}}


def _attempt_text(tried) -> str:
    return ", ".join(f"{t['agreeing_fraction']:.0%}" if t["agreeing_fraction"] is not None else str(t["status"])
                     for t in tried)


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
    depth = d.get("depth_consistency") or {}
    if depth.get("status") == "insufficient_evidence":
        out.append(f"Only {depth['kept_fraction']:.0%} of the object depth was confirmed by neighbouring frames, too "
                   "little to filter it; the model was built from unfiltered depth and may show spiky surface.")
    carving = d.get("silhouette_carve") or {}
    if carving.get("status") in ("too_much", "below_support_guard"):
        out.append(f"The camera views saw through {carving['carved_fraction_of_product']:.0%} of the BundleSDF surface, "
                   "too much to remove safely; it was kept. Check the poses and masks.")
    registration = d.get("registration") or {}
    if registration.get("status") == "inconsistent":
        out.append(f"BundleSDF's poses disagree with its own surface: only {registration['agreeing_fraction']:.0%} "
                   f"of checked keyframes lie within {registration['agree_mm']:g} mm of it (longest disagreeing "
                   f"span: frames {registration['longest_disagreeing_span']}). Parts of the recording were registered "
                   "inconsistently, so the model is likely distorted.")
    elif registration.get("status") != "consistent":
        # 'unmeasured' (no keyframe had enough object depth to compare) or missing: not a success.
        out.append("BundleSDF's registration consistency could not be checked (no refined keyframe had enough "
                   "object depth to compare with the surface); the model may be distorted without a warning.")
    if (stream.get("longest_gap_s") or 0) > .5:
        out.append(f"The RGB-D video has a {stream['longest_gap_s']:.1f} s gap; tracking may not bridge it.")
    return out


# The container scripts (runner.py, patch, Dockerfile) are code of this stage too.
@tracked(inputs=_inputs, config=_config, model_revisions=_models,
         code={'modules': list(CODE_ROOTS), 'files': implementation_files})
def st_bundlesdf(ctx):
    own = not hasattr(ctx, "provenance") or ctx.provenance.name != "bundlesdf"
    if own:
        StageProvenance(ctx, "bundlesdf", st_bundlesdf)
    if mask_directory(ctx.job_dir) is None:
        raise ToolError("Confirm an object mask revision before running BundleSDF.")
    # The long part starts here: say so when this code has not passed the fast test tier.
    from .validation import missing  # provenance: not stage code
    untested = missing()
    if untested:
        note = ("This code version has not passed the fast pipeline test tier ({}); long runs can then fail late. "
                "Run server/scripts/fast_tier/fast_tier.py masks and route first.").format(", ".join(untested))
        if note not in ctx.warnings:
            ctx.warnings.append(note)
    cfg = configuration(ctx.job)
    attempts = max(1, int(cfg.get("attempts") or 1))
    tried, result = [], None
    try:
        # BundleTrack is not deterministic: on the first real capture identical inputs gave 12 %
        # and 93 % of keyframes consistent with the surface. An inconsistent run is retried and
        # the most consistent attempt is kept (each attempt is its own pose revision).
        for attempt in range(attempts):
            label = f" (attempt {attempt + 1}/{attempts})" if attempt else ""
            try:
                run = route.run_route(ctx.job_dir, cfg, cancel=ctx.cancel,
                                      progress=lambda f, text="", _l=label: ctx.progress(f, (text or "") + _l))
            except route.WorkerDied as e:
                # Out of GPU memory (a long or heavily turned recording makes many keyframes):
                # the next attempt uses lighter online settings; the last one gives up. A stall (no
                # output for stall_timeout_s) is retried the same way: the hangs seen so far were a
                # worker blocked or thrashing on GPU memory, and lighter settings cost no extra run
                # beyond the attempts budget.
                tried.append({"revision": None, "status": "stalled" if isinstance(e, route.RouteStalled)
                              else "worker_died", "agreeing_fraction": None,
                              "keyframe_min_rot": cfg.get("keyframe_min_rot"),
                              "online_down_scale": cfg.get("online_down_scale")})
                if attempt + 1 >= attempts:
                    if result is None:
                        raise
                    break  # keep the earlier, completed attempt
                cfg = route.lighter(cfg)
                continue
            registration = run.component(0).diagnostics.get("registration") or {}
            tried.append({"revision": run.revision, "status": registration.get("status"),
                          "agreeing_fraction": registration.get("agreeing_fraction")})
            if result is None or (registration.get("agreeing_fraction") or 0) > (
                    (result.component(0).diagnostics.get("registration") or {}).get("agreeing_fraction") or 0):
                result = run
            if registration.get("status") != "inconsistent":
                break
    except route.EnvironmentBlocked as e:
        raise ToolError(f"BundleSDF is not available on this server ({e}). Start Docker Desktop or build "
                        "the image (server/scripts/bundlesdf/README.md).") from e
    except route.AnchorError as e:
        raise ToolError(str(e)) from e
    except route.RouteStalled as e:
        raise ToolError(f"BundleSDF stopped making progress and was stopped ({e}). "
                        f"Attempts: {_attempt_text(tried)}.") from e
    except route.WorkerDied as e:
        raise ToolError("BundleSDF ran out of GPU memory on every attempt (a worker died without a traceback). "
                        "A shorter recording or slower turning makes fewer keyframes.") from e
    except (ValueError, RuntimeError) as e:
        raise ToolError(f"BundleSDF reconstruction failed: {e}") from e
    poses = ctx.job_dir / "poses"
    contract.write_selected(poses, "bundlesdf", result.revision, 0, pass_number=1)
    declare(ctx, outputs=[contract.revision_path(poses, "bundlesdf", result.revision)
                          .parent.relative_to(ctx.job_dir).as_posix()])
    warnings = warnings_for(result)
    if any(t["status"] in ("worker_died", "stalled") for t in tried):
        why = ("ran out of GPU memory" if any(t["status"] == "worker_died" for t in tried)
               else "stopped making progress")
        warnings.insert(0, f"BundleSDF {why} and was rerun with lighter settings (a keyframe every "
                        f"{cfg.get('keyframe_min_rot'):g} deg, online training at 1/{cfg.get('online_down_scale')} "
                        "resolution).")
    if len(tried) > 1 and any(t["status"] == "inconsistent" for t in tried):
        warnings.insert(0, "BundleSDF ran {} times because the registration was inconsistent ({}); the most "
                        "consistent attempt is used.".format(len(tried), _attempt_text(tried)))
    for warning in warnings:
        if warning not in ctx.warnings:
            ctx.warnings.append(warning)
    ctx.update_job({"handheld": {**ctx.job.get("handheld", {}), "bundlesdf": {**summary(result), "attempts": tried}}})
    if own:
        ctx.provenance.publish()
    ctx.progress(1., "Textured surface ready")
    return result
