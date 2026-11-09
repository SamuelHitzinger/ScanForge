> Historical v1 engine guide. This engine is removed from v2. Use main to inspect the previous implementation; evidence files remain preserved.

# BundleSDF route — implementation progress (contract: docs/BUNDLESDF-ROUTE.md)

Resume from the last "Next" entry. Keep entries short: findings, decisions, done/next.

## 2026-10-30 step 0 — reading / decisions

Findings
- Classic stage list/func/reset tables in handheld/stages.py are pinned by tests
  (test_hh_runner EXPECTED_*); keep them unchanged, add route-specific tables.
- No server-side USDZ writer exists (USDZ only in the iOS app, MeshExporter.swift).
  → route export = GLB (texture embedded) + OBJ zip (OBJ/MTL/PNG) + STL, no USDZ.
- patch_occ.py is COPY'd early in the Dockerfile (before all compiled layers): editing it
  would rebuild everything. → new `patch_route.py`, applied in a final Dockerfile layer,
  re-patches the already-patched text (exact snippets, fail-closed). patch_occ.py and
  patch_continual.py stay byte-identical (runner probe checks their hashes).
- Upstream `process_new_frame` has a stray `pdb.set_trace()` in the re-choose-ref branch
  (bundlesdf.py ~605). Headless (no stdin) it raises BdbQuit → worker traceback → abort.
  Upstream FAIL-continue cannot work through that branch; patch removes the breakpoint.
- FAIL frames still get `ob_in_cam/<id>.txt` from saveNewframeResult (copied ref pose),
  so tracking poses of FAIL ids must be marked invalid.
- trimesh 5.2.0 in the image: both remove_duplicate_faces and remove_degenerate_faces
  are gone (Utils.trimesh_clean uses both).
- Global refinement trains on a random subset of n_train_image keyframes; only those get
  refined poses (BRINGUP's 64 cap → ≤65 valid poses).
- New settings must not use the `hh_` prefix: ingest's provenance config hashes every
  `settings.hh_*`, so a new hh_ setting would invalidate every stored job's ingest.

Decisions
- `hh_route` set by JobStore.create for new handheld jobs from settings.handheld_route
  (env SCANFORGE_HH_ROUTE, default "bundlesdf"); no app.py edit needed.
- Classic contender behaviour (pose_backend=bundlesdf in the classic route) is kept by
  env switches the runner sets per manifest: SCANFORGE_FAIL_POLICY, SCANFORGE_TEXTURE,
  SCANFORGE_FREE_SPACE, SCANFORGE_N_RAND/_CHUNK/_NETCHUNK/_N_TRAIN_IMAGE.

Next: step 1 route plumbing (stages/jobs/config).

## step 1-5 — implementation (CPU side done)

Done
- config: settings.handheld_route (SCANFORGE_HH_ROUTE, default bundlesdf), bundlesdf_min_fps=10.
- jobs.JobStore.create(hh_route=...) stamps new handheld jobs; stages_for/stage_func route-aware
  (classic jobs still call hh_stages.resolve(name) with one arg: tests monkeypatch it so).
  Worker declares the selected pose revision as output for "bundlesdf" too.
- stages.py: BUNDLESDF_STAGES/FUNCS/RESET_FROM + route()/stage_list()/stage_funcs()/
  reset_table()/pose_stage(); invalidate + clear_frame_overrides use the job's route.
- tests/conftest.py: autouse fixture → existing tests create classic jobs (env + settings).
- benchmarks/run_handheld_bench.py: E1-E3 jobs pinned to hh_route="classic".
- adapter.select_route_frames (one RGB per depth sample, uniform thinning to
  hh_track_hard_cap, seed kept, <10 fps refused); ingest uses it for route jobs and adds route
  keys to its config only for route jobs (classic fingerprints unchanged).
- poses/bundlesdf_route.py (new; bundlesdf.py untouched): prepare_route_input (hh/track +
  labels_track, K scaled working→track→max_side 640, one component, omission counts, cadence,
  longest gap), convert_route_output (refined=valid, tracking poses provisional/invalid, FAIL
  ids+reasons, coverage, longest FAIL run, hard failures), publish (OBJ/MTL/PNG original names),
  run_route (tools.run with progress/cancel/timeout; docker rm -f on abort).
- handheld/bundlesdf_stage.py st_bundlesdf: fingerprint = route + bundlesdf_config + upstream
  commit + _code_hash + docker image ID; selects component 0; job warnings + summary.
- export.st_export_textured: GLB (embedded texture), model_web.glb, OBJ zip (obj/mtl/png),
  STL (mm Z-up, as classic), thumbnail, report (scale metric_depth / depth_metric; manual scale
  honoured; usdz None + note; evidence None).
- Container: patch_route.py + scanforge_route.py (final Docker layer; .dockerignore whitelist
  updated), runner.py route branch (env per manifest, FAIL reasons from log, scanforge_track.json,
  provisional tracking poses from ob_in_cam/, deviations list), probe checks route_patcher_sha256.
- Verified patch_route.apply on a copy of the patched upstream tree: applies, idempotent.
- Image rebuilt (only the 2 new layers ran); probe ok, image sha256:39d8f2d8a226….
- tests/test_hh_route.py: 32 tests (plumbing, selection, input, conversion, publish→export
  round trip, runner, patch fragments). test_hh_route + test_hh_bundlesdf: 54 passed, 1 skipped.
- synthetic_smoke.py --route; verify_route.py written.

Next: GPU debug run (verify_route.py --cases debug --refine-steps 50), fix texture path.

## step 6 — GPU debug runs (short, refine_steps=50)

- Commit db7c094: server-side route (plumbing, stage, adapter, export, tests).
- Full suite after step 5: 1023 passed, 26 skipped.
- debug case (%TEMP%\scanforge-route-debug, 45 frames @30 fps, refine 50): DONE in 290 s.
  Texture path worked unchanged after the Trimesh patch (xatlas unwrap + nvdiffrast/pyrender
  projection): textured_mesh.obj + material.mtl + material_0.png (512²) → model.glb textured,
  OBJ zip with mtl/png. 0 FAIL, 45/45 tracked, 10 refined keyframes (22%).
  Held-out vs GT: refined median 0.38°/0.90 mm (6/41 registered: keyframes only);
  tracking poses 41/41, median 0.62°. Sampled board peak 6.6 GB (baseline 2.3 GB) in tracking.
- Observation: mesh median distance to GT box <1 mm, but 24% of vertices >5 mm outside
  (OBB 96×101×150 mm vs box 60×90×120): blobs where the hand occludes (y faces, base). Only
  50 refine steps; check scene3 at 2000 steps. Hand/uncertain pixels are never free space
  (by design), so occluded regions are unconstrained.
- orient: refined keyframes miss the static upright phase → needs_manual. Changed st_orient:
  for route revisions it also uses provisional tracking poses for gravity
  (upright_pose_source). On the debug job: up matches GT (z-up column of R_CO, 0.06° spread).
- verify_route.py: GT box extents + OBB check, orientation in summary, failskip case.
- failskip case (same scene, masks of frames 24-26 shrunk to 6×6 px, refine 50): DONE 252 s.
  3 frames FAIL ("Frame f_000024 cloud is empty, marked FAIL, roi=16"), skipped, tracking
  continued (42/45 tracked, 9 refined, longest FAIL run 3), job warning emitted, textured
  export ok, orient ok. Tracking-pose held-out error here 1.8°/9.5 mm median (debug: 0.6°);
  not investigated (alignment is fitted on only 3 refined calibration frames).
- Commits: db7c094 (server route), beae3e5 (container + verify), 58ad8e0 (orient).
- Added server/scripts/bundlesdf/.gitattributes (eol=lf): the image stores patcher sha256s and
  the probe compares them with the mounted files; a CRLF checkout would block the probe.

## How to run the GPU verification (lead; detached, resumable)

PowerShell, from anywhere:

    Start-Process -FilePath C:\Users\samue\ScanForgeServer\venv\Scripts\python.exe `
      -ArgumentList 'scripts/bundlesdf/verify_route.py','--root',"$env:TEMP\scanforge-route-verify" `
      -WorkingDirectory C:\Users\samue\ScanForge\server -WindowStyle Hidden `
      -RedirectStandardOutput "$env:TEMP\scanforge-route-verify.log" -RedirectStandardError "$env:TEMP\scanforge-route-verify.err"

- Default cases scene3, fastturn, mem300, mem900 (full 2000 refine steps, upstream
  n_train_image 500 and config.yml ray sizes). Docker Desktop must be running.
- Result: %TEMP%\scanforge-route-verify\summary.json (rewritten after every case);
  per-case memory.csv and job folder under the case directory. Relaunching skips done cases;
  a failed case is retried on relaunch (its generated scene is reused).
- If mem900 OOMs: relaunch with e.g. `--cases mem900 --n-train-image 200 --n-rand 1024`
  (values are recorded in the native result's deviations), then set the passing values as
  ROUTE_DEFAULTS in poses/bundlesdf_route.py and/or lower hh_track_hard_cap (R7) and document.

## Open / follow-ups
- R7 memory gate and Verification 3a-3c not run (lead launches verify_route.py).
- Real iPhone capture (Verification 4) not run.
- Hand-occluded regions grow surface blobs (short runs); judge on scene3 at 2000 steps.
- app.py: no change required. Optional follow-up for the other thread: the web result page
  shows evidence-legend "unknown" counts and "Missing surfaces..." text for route results
  (report.evidence is null); route reports carry `route`, `coverage`, `texture`.
- The resume fingerprint includes `docker image inspect` output: if Docker is not running when
  a finished route job is re-exported/re-oriented, the bundlesdf stage looks stale and reruns
  (failing with "BundleSDF is not available"). Fail-closed by design; start Docker first.

## step 7 — verification follow-up: systematic pose error / excess surface (2026-10-30)

Analysis scripts (CPU, existing outputs): %TEMP%\sf-analysis\{posecheck,metriccheck,scalecheck,
fusecheck,inflate,edgecheck,excess,excess_est,where,mixcheck}.py.
Findings so far
- Inputs are consistent: input depth back-projected with cam_K and GT T_CO lies 0.39 mm (median)
  from object.ply; synthetic depth_K/_depth_mm/_pixel_centre_scale all use the same pixel-centre
  convention; BundleTrack depth_filtered == input on the mask (median diff 0).
- scene3 (short 65° arc): the 4.3 mm is the METRIC. pose_errors fits the alignment by Umeyama on
  camera centres; on a short arc the rotation is ill-conditioned and pivots near the cameras,
  so centres match (1 mm) while the object origin swings (0.97° x 300 mm = 4.3 mm). Same data
  with method="rotations": refined 0.28°/0.61 mm, tracking 0.35°/1.15 mm.
- Turntable cases (fastturn, mem300, mem900): a real bias, not the metric. Even a fit on all
  refined frames leaves 4.4 mm; residual is +4.4 mm along each camera's optical axis in every
  frame (est object farther). Free-scale fit gives s = 1.015. The observed object depth fused
  with the estimated poses is INFLATED: ICP to object.ply gives +2.9/+3.1/+1.0 mm on the x/y/z
  faces (refined), +2.3/+2.9/+1.3 (tracking); with GT poses 0.0. The mesh agrees with that
  fused cloud (signed median +0.19 mm), i.e. poses+mesh form a self-consistent inflated
  solution (offset surface of a box ≈ gauge when every face is seen near-frontally).
- Excess surface: object.ply is the keyed box (90x60x120 body + tab to y=-48); a bounding-box
  distance (meshcheck.py) counts the real body faces beside the tab as up to 18 mm "off".
  Against the observed object depth under the estimated poses (removes the inflation):
  fastturn 39 % of vertices >5 mm (17 % >20 mm); 73 % of them are never seen as free space in
  any view and all of those lie behind an exclusion (hand) in some view; with the alignment
  consistent with the estimated poses, 97-100 % of the excess vertices are within 10 mm of the
  hand surface (median 1-2 mm). = the static hand's visual hull: hand pixels are excluded (never
  free space, by design), so the hand region is never carved and the SDF closes over it.
  scene3: excess is mostly the unobserved far side (short arc).
- Mixed edge depth (160x120 nearest-upsampled): 1.0-1.4 % of mask pixels >3 mm off the object
  before erosion, 0.2 % after upstream's 3x3 erosion (0.04 % hand depth) — minor.
Running (detached, short): verify_route.py --root %TEMP%\scanforge-route-diag --cases
  orbit,fastturn_hd --refine-steps 50 (new diagnostic cases: no-hand camera orbit; fast turn
  with depth at RGB resolution) to locate the inflation source.

## step 8 — Task C (memory phases) + Task B (honest surface), CPU side

Done
- C2: scanforge_route.phase() prints flushed `SCANFORGE_PHASE tracking|global_refinement|texturing`;
  patch_route hunks call it BEFORE `tracker = BundleSdf(... use_gui=use_gui)` (tracking setup),
  before `run_one_video_global_nerf(...)` (global setup) and before
  `nerf.mesh_texture_from_train_images(` (texture setup). Verified on pristine upstream
  (git show HEAD:<file>) -> patch_occ -> patch_continual -> patch_route, applied twice
  (idempotent). verify_route classifies samples only by these markers (never backwards);
  bundlesdf_route progress also accepts the global marker. Needs an image rebuild.
- C3: MemorySampler snapshots existing route-* dirs at construction and reads only a work dir
  created afterwards (binary offsets, partial last line re-read).
- verify_route pose metric: alignment rotation from calibration rotations (method="rotations"),
  centre-Umeyama kept as *_umeyama; per pose set a free-scale fit `scale_free` (size bias).
- B: poses/surface_support.py (new) + convert_route_output: faces kept when >=2/3 of their
  vertices lie within tau = 3 mm + 10 mm/m * z of OBJECT depth (input/0, 5x5-eroded masks,
  0.1-1 m) back-projected with the refined poses; OBJ filtered line-wise (texture/MTL/UVs
  untouched); product geometry = geometry/textured_mesh_supported.obj, unclipped
  geometry/textured_mesh.obj stays published; diagnostics/export report `surface_support`
  (removed area/face fraction, params); <25 % area kept -> not applied + job warning.
- Production clip on the existing verify outputs (GT distance, rotation-aligned; before -> after):
  scene3 removed 60 % area: >5 mm 48.3 % -> 2.3 %, >20 mm 13.1 % -> 0 %, GT covered 70 -> 58 %
  fastturn 35 %: >5 mm 38.4 -> 6.0 %, >20 mm 13.8 -> 0 %, median 3.19 -> 2.94 mm (inflation), cov 88 -> 85 %
  mem300 37 %: 38.1 -> 5.7 %, 12.3 -> 0 %; mem900 37 %: 38.3 -> 5.4 %, 11.7 -> 0 %.
- Tests: tests/test_surface_support.py (4), test_hh_route.py +4 (phases, sampler, support wiring).
Next: diag GPU results (orbit, fastturn_hd) -> inflation root cause; image rebuild; full suite; commit.
- Image rebuilt (only the patch_route layers ran; build-route-3.log): sha256:dffbb36543e2…,
  markers present at run_custom.py:70/128 and bundlesdf.py:925, route_patcher_sha256 matches.
- Refined-pose bias is constant over the whole mem300 run (camera-z +4.2 ± 0.5 mm from frame 0
  to 293); tracking poses additionally drift ±6 mm → the inflated state is the global
  refinement's equilibrium, not accumulated drift.

## step 9 — GPU diagnostics (short) and conclusions

- orbit (camera_orbit, no hand, object on the table, refine 50, old image, 995 s): refined
  0.23°/4.68 mm, all-refined residual 4.7 mm, free scale 1.0151, fused cloud +3.3/+3.4/+0.4 mm
  on x/y/z faces. fastturn_hd (depth 640x480 = RGB grid, refine 50, new image, 1012 s): scale
  1.0155, +3.0/+3.4/+0.8 mm. => the size bias is not the hand, not the 160x120 depth / mixed
  edges, not K/depth registration (inputs: 0.39 mm vs GT). Correction after the Sol review: a
  50-step refinement does not establish onset before global refinement, and all runs use the
  patched route, so upstream origin is a hypothesis until a matched pristine-upstream control
  runs. Left alone (no hyper-parameter tuning).
- Honest-surface clip on the diagnostics: orbit removed 27.5 % area, >20 mm 16.2 % -> 0 %,
  >5 mm 28.5 -> 1.1 %; fastturn_hd 37.4 %, 20.1 -> 0 %, 45.4 -> 3.3 %.
- New image: markers in run.log in order (tracking line 32, global_refinement 10261,
  texturing 10330 before "project train_images 0/44"). The old sampler's null global phase:
  upstream's "Start training" is an unflushed print (child pipe buffer) AND tools.run wrote
  run.log through an 8 KB file buffer. Fix: tools.run opens the log line-buffered (regression
  test test_tool_log_shows_each_line_while_the_tool_runs fails without it).
- Full suite (before the tools.py change): 1033 passed, 26 skipped.
Next: full re-verification (lead, detached): see README / final report command.

## step 10 — tracking speed (2026-10-30, task: speed up tracking without changing results)

Findings (CPU, mem300 run.log, %TEMP%\sf-speed\analysis\framelog.py)
- Tracking 2214 s / 299 frames: ransac->"OptimizerGPU begin" gap 1060 s (median 3.82 s, EVERY
  frame), online-SDF sync wait on the 65 keyframes 725 s (median 11.5 s), the rest 411 s
  (LoFTR, RANSAC, misc), saveNewframeResult 18 s.
- The gap is debug output: Bundler::optimizeGPU calls SiftManager::vizCorresBetween(...,"BA") for
  all 45 pairs of the 10 BA frames; at SPDLOG>=2 each writes `<frame>/*_match_*_BA_uvs.txt`
  with one `std::endl` (= flush = write syscall) per correspondence: ~23k tiny writes per frame
  onto /job, a Windows bind mount (Docker Desktop). Solver itself ~50 ms. Same for the
  before/after_ransac dumps (in "rest").
- Debug level is NOT output-only: global refinement reuses sc_factor/translation from the last
  `f_*/nerf/config.yml` (bundlesdf.py "Reuse normalization"), which run_nerf writes only at
  SPDLOG>=2. Level 1 would change the global normalisation -> results. Also level 2 gates
  occ_mask/ (not read by ScanForge: global refinement gets a reader -> load_exclusion).
- ScanForge reads from output/<cid>: scanforge_track.json, scanforge_refined.json, ob_in_cam/,
  textured_mesh.obj + material.mtl + material_0.png (runner, convert_route_output).
- Sync wait: sync_max_delay 0 (strict) -> on each keyframe tracking waits for the whole online
  update: data prep, add_new_frames (octree debug PLYs to save_dir on /job), 500 train steps,
  extract_mesh (only consumed by the GUI and a SPDLOG>=2 debug export), p_dict['mesh'] pickle.
Decision: keep debug level 2 (identical computation); write upstream's out_folder to a
container-local scratch dir and copy results back once. Profiling runs (timestamped harness
%TEMP%\sf-speed\analysis\exp.py, 60-frame fastturn prefix inputs\ft60, refine 50): base1/base2.
- base1/base2 (unchanged runner, 60 frames, refine 50): total 492/484 s, tracking 434/431 s,
  frame median 3.79 s, ransac->opt gap median 2.40 s; 23 keyframes; sync frames 15.9 s median.
  Upstream is NOT bit-reproducible run to run (ob_in_cam differ from frame 1: CUDA RANSAC /
  atomics), so equivalence is judged against the run-to-run spread (analysis\compare.py):
  base1 vs base2 tracking delta 0.06°/0.05 mm median, refined 0.07°/0.09 mm, mesh chamfer 1.0 mm.
- Online-SDF sync wait (timestamped): "Start training"->"Training done" 11.8 s median of the
  ~12.5 s; extract_mesh/hand-over/add_new_frames < 0.25 s together. py-spy (privileged
  docker exec) on the SDF worker: CPU-bound Python/torch launch overhead spread over
  render_rays/raw2outputs/sdf2weights/se3_exp_map/kaolin raytrace; GPU ~20 % utilised. Nothing
  output-only to remove; faster training (torch.compile, CUDA graphs, fewer steps, async sync)
  would change numerics or the method -> not adopted, reported.
- Change: runner.py runs upstream with out_folder in container scratch (/tmp/scanforge-route/<cid>),
  then copies top-level files + ob_in_cam/ to output/<cid>/ and tars the full tree
  (bundlesdf_debug.tar), also after a failure. Debug level stays 2 -> identical computation.
  No image rebuild (runner.py is bind-mounted; patcher hashes unchanged).
- scr1/scr2 (scratch, same input): total 334/345 s, tracking 280/288 s, non-sync frame median
  0.37 s, gap 0.021 s; export ~1.3 s (74 MB tar). Same 23 keyframes; tracking error vs GT
  0.89°/2.70 mm median (base 0.91°/2.72); scr2 vs base within the base spread; scr1 refined
  0.25°/0.24 mm off the others and mesh chamfer 1.4 mm (scr1 was py-spy-sampled; refine 50 only)
  -> decide on the 2000-step verification.
Running (detached): verify_route.py --root %TEMP%\scanforge-route-verify3 (default 4 cases),
compare with %TEMP%\scanforge-route-verify2. Next: compare, full suite, docs, Sol review, commit.
- verify3 scene3 (identical input, sha256 of route input dir equal to verify2): BundleSDF stage
  711 -> 335 s, tracking 553 -> 175 s (frame median 4.63 -> 0.37 s, gap 2.65 -> 0.03 s; sync
  frames 16.8 -> 12.3 s = training), refined 0.263°/0.63 mm -> 0.268°/0.60 mm, tracking
  0.360°/1.03 -> 0.329°/1.18 mm, scale 0.9897 both, product mesh median 0.37 -> 0.36 mm,
  >5 mm 1.9 -> 1.8 %, GT coverage 57.7 % both, 13 refined keyframes both, tracking memory
  over baseline 5711 -> 5646 MiB.
- Sol review (read-only): root cause and result-neutrality confirmed (sorted globs, worker
  joined before global refinement, no new race; downstream files all present). Fixed: export
  after an upstream failure is best effort and never masks upstream's error; the debug archive
  is written as .part then renamed and a failed archive no longer invalidates a complete result;
  SCANFORGE_SCRATCH validated (shell-safe, no overlap with /job). Tests: success path, both-fail,
  archive failure, path validation. Not done (needs a BundleTrack C++ rebuild, gap now ~25 ms):
  move vizCorresBetween's crop/vector prep behind the level-3 check, buffered newlines.
- runner.py was edited while verify3 ran: fastturn used the first version, mem300/mem900 the
  final one (same success-path behaviour).
- verify3 done (all 4 cases, identical inputs; before = verify2; analysis\vcompare.py):
  | case | stage s | tracking s | frame median s | refined rot/trans med | product mesh med, >5 mm, cov |
  | scene3 | 711 -> 335 | 553 -> 175 | 4.63 -> 0.37 | 0.263/0.63 -> 0.268/0.60 | 0.37->0.36 mm, 1.9->1.8 %, 57.7 % |
  | fastturn | 1032 -> 734 | 852 -> 552 | 4.39 -> 0.40 | 0.409/4.40 -> 0.403/4.38 | 2.97->2.92, 5.6->5.9 %, 85.5->85.6 % |
  | mem300 | 2420 -> 1106 | 2214 -> 895 | 5.45 -> 0.44 | 0.396/4.42 -> 0.383/4.49 | 2.97->3.05, 5.4->5.7 %, 86.3->86.1 % |
  | mem900 | 6226 -> 1622 | 5969 -> 1347 | 5.87 -> 0.48 | 0.353/4.48 -> 0.365/4.50 | 2.98->2.92, 4.9->5.4 %, 86.5->85.9 % |
  Keyframes (13/44/65/72), tracked frames, 0 FAIL, free scale (1.015) identical; memory over
  baseline per phase within ±0.8 GB (mem900 tracking 12776 -> 12679 MiB). Absolute board peak
  mem900 15.0 GB (baseline desktop use was 0.5 GB higher than in verify2). Remaining tracking time
  is the online-SDF training on keyframes (mem300 797 of 895 s, mem900 963 of 1347 s).
- Full suite: 1037 passed, 26 skipped.
Next: commit (local, explicit paths). Open: SDF training cost (method-level, not touched).
