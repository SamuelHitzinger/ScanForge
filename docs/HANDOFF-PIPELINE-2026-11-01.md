# Handoff: make the handheld pipeline fast to test, robust, and right the first time (2026-11-01)

Written by the thread that built the tracker segmenter and the BundleSDF fixes (2026-10-31 to
2026-11-01), for a fresh thread. Read this first; every claim below has its evidence in the
docs/commits named.

## What the user wants (their words, condensed)

- Runs take far too long, and every time some issue is found only at the end, so everything runs
  again. Find a **much faster and lighter way to test the full pipeline** so these issues are
  caught before real long runs.
- Handle edge cases properly, **no duct-tape fixes**: no object in the frame at first; frames with
  no hand (**only detect a hand if there is one; if there is none, don't go looking**); no object
  (don't go looking); frames that are just background.
- **Give the segmentation the object's colour**, and **help it know the object's location**:
  often a frame is segmented correctly and the next frame, with the object in almost the same
  position and orientation, suddenly fails. That should be obvious from the previous frame.
- Make segmentation **much faster and more accurate**, and make it **understand when there is a
  hand / no hand / an object / no object / only background**.

## Rules (unchanged from the user)

- Another thread's UNCOMMITTED files are in this checkout: `web/*`, `server/scanforge_server/app.py`,
  `server/README.md`, `docs/HANDHELD-RESEARCH.md`, `docs/PIPELINE-INSPECTOR.md`,
  `server/scanforge_server/inspection.py`, `server/scripts/open-pipeline-inspector.ps1`,
  `server/tests/test_inspection.py`. Never edit, stage, commit or revert them (check `git status`).
- Commit locally on main with explicit paths. **Do not push** (~23 local commits await the user).
- Full test suite green: from `server/`, `C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe -m pytest`.
- The ScanForge server (port 8765, `server/scripts/start-server.ps1 -Background`, no autostart)
  serves the user's iPhone over Tailscale. It loads code at start, so code changes need a restart;
  say so before stopping it. Docker Desktop must run for BundleSDF. One 16 GB GPU: never run two
  GPU jobs at once (OOM). Run long GPU work detached; don't poll it from sub-agents.
- Ungated models only (the user declined SAM 3 / 3.1, which are gated on Hugging Face).
- Anything that changes results must be measured and reported. Global instructions: Opus/Sol as
  workhorses, independent cross-provider (Sol) critique of plans and review of implementations.

## The pipeline (handheld, route `bundlesdf`)

`ingest` (decode the phone bundle, pair RGB with depth by timestamp, thin to the BundleSDF budget
of 1200 frames) → `masks` (segmentation) → `review` gate → `bundlesdf` (Docker; tracking + online
neural SDF + global refinement + texture) → `orient` → `export` (GLB/OBJ/STL).

Key code (server/scanforge_server/handheld/ unless noted):
- `track_video.py`: the new default segmenter (`segmenter="tracker"`). One SAM 2.1-L video session per
  direction from the seed tap; hand = object 2; online Lab colour model (seed object vs adaptive
  background) completes dropped parts and re-injects them as SAM conditioning frames; guards
  (presence logit, colour agreement ≥ 0.3, area jump, fragmentation, depth) set `identity_status`;
  `review_needs` decides `needs_review`. Hand proposals: GroundingDINO "hand" + SAM box, gated
  (not overlapping/looking like the target, ≥ 5 cm in front of surroundings by LiDAR).
- `segment_video.py`: the old identity driver (`segmenter="identity"`, stored jobs) + `stage_masks` dispatch.
- `masks.py`: stage entry, report contract (`validate_report`), review corrections.
- `poses/bundlesdf_route.py`, `bundlesdf_stage.py`, `poses/registration_check.py`;
  `server/scripts/bundlesdf/{runner.py, patch_route.py, Dockerfile}` (runner.py is bind-mounted; patch
  changes need `docker build` of the final layer, see scripts/bundlesdf/README.md).
- `jobs.py` (`review_passes`, `auto_review_revision`), `bundle.py` (recording checks), `adapter.py`/`ingest.py`.
- **Provenance** (`provenance.py`): `code_version()` hashes **every .py file in scanforge_server**, so any
  code change marks every stage of every job stale; a restart + retry re-runs ingest (~8 min) and
  masks (~5 min) even when only BundleSDF code changed. This is a major source of the wasted time.

Docs: `docs/SEGMENTATION-TRACKER.md` (segmenter design + all measurements), `docs/BUNDLESDF-ROUTE.md`
(route design, real-capture diagnosis, every fix and its measurement).

## Data and tools

- Real recordings (iPhone 16 Pro Max, rear LiDAR, ~70 s, ~2000 RGB-D frames at 30 fps):
  - `C:\Users\samue\ScanForgeServer\data\jobs\20261031-012757-6ba849` (duck job): purple rubber duck,
    black witch hat; lens-covered start, lies on a white sheet, then turned in the hand.
    Model exported but distorted.
  - `...\jobs\20261101-012908-c52ec0` (second recording, same duck): lens-dark start, lies on the
    sheet, picked up, turned in the hand. Cancelled in `masks` on 2026-11-01; `hh/review_clicks.json`
    holds 37 user taps from two review rounds.
- Study workspace `%TEMP%\sf-seg` (outside the repo):
  - `gt/`: 39 hand-checked object masks + 1 empty frame for the duck job (`gt_prompts.json`).
  - `evaluate.py <run|labels=dir>`: mean IoU, IoU ≥ 0.8, wrong accepts, tap hits.
  - `bench.py`: candidate trackers.
  - `run_route_exp.py <job copy> '<cfg json>'`: run the BundleSDF route on a hardlinked job copy
    without the server.
  - Diagnostics: `posediag.py`, `fusediag*.py`, `selfcons.py`, `icpdiag.py`.
  - `zrender.py <glb|obj> <png>`: depth-ordered render.
  - Notes: `NOTES.md`, `NOTES-recon.md`.
- Synthetic scenes with ground truth: `handheld/synthetic.py`; `server/scripts/bundlesdf/verify_route.py`
  (4 cases, ~50 min); results `%TEMP%\scanforge-route-verify3/4`, compare with
  `%TEMP%\sf-speed\analysis\vcompare.py`.

## What is known (measured)

Segmentation (duck job, 40 GT frames, OBJECT labels):
- Old identity driver: 0.234 mean IoU. Tracker: 0.924, 39/40 frames ≥ 0.8, 0 wrong accepts,
  0.21-0.29 s/frame. On blank (empty-sheet) stretches: 0 accepted, 0 false hand pixels.
- Remaining issues the user sees:
  - frame-to-frame failures where the object barely moved;
  - hand detection queried on a fixed cadence (every 15 frames) whether or not a hand exists,
    with GroundingDINO 'hand' firing on the black hat and sheet folds (gated afterwards);
  - SAM hallucinating small masks on empty frames (caught by guards);
  - a lens-dark, border-cut first frame that a review tap made a trusted anchor.
- Specific GDINO prompts don't help (generic "toy"/"object" separate presence best; "hand"
  beats every hand phrase).

BundleSDF on real data:
- Upstream's 5° keyframes ran out of 16 GB; route defaults are now 10° / online scale 2
  (synthetic quality unchanged, memory 12.7 → 6.8 GB).
- Runs are non-deterministic: same input gave 12 %, 93 %, 9 % and 4 % of keyframes consistent with
  the mesh. Breaks happen at fragile moments: object cut by the image border, put-down/pick-up,
  and a bad first frame. The video now starts at the first whole view.
- The second recording after that fix was 67.5 % consistent: frames 820-2080 (in hand) agree at
  ~1.7 mm; frames 4-807 (sheet + first pick-up) are 95 mm off.
- The online SDF worker dies silently at ~180-250 keyframes (GPU memory). The new watchdog stops
  the run and retries with 15° / scale 4.
- Every result now carries a registration-consistency check; an inconsistent run is retried once.
- A run of 1200 frames takes ~45 min; with retries, 1.5-2 h. Ingest ~8 min, masks ~5 min.

Review flow:
- Clean scans now pass the review gate by themselves (`settings.handheld_auto_review`).
- A false colour flag no longer sends the user tapping (guard 0.6 → 0.3).
- Taps still trigger a full re-segmentation of all frames.

## Suggested direction (not binding; get Sol's independent critique first)

1. A **fast end-to-end test tier** (minutes, not hours):
   - short real slices (e.g. 100-200 frames from both recordings, including the start, a
     pick-up, empty frames) and small synthetic scenes covering every edge case (no object at
     start, object leaves and returns, no hand / hand only / hand + object, background only,
     object cut by the border, dark frames);
   - BundleSDF at low settings, a stub mode where honest;
   - assertions on stage outputs: labels, statuses, registration, memory, hang detection.
   Run it before every long run.
2. **Per-stage code fingerprints** (only the modules each stage uses), so a fix late in the
   pipeline doesn't rerun ingest and masks.
3. Segmentation:
   - explicit presence states for object and hand, with detection only when there is evidence
     (e.g. skin-colour/depth-foreground evidence before querying a hand detector);
   - a colour prior and a motion/location prior from the previous frames (previous mask/box as
     a prompt or prior, optical flow, depth continuity) so a near-identical next frame can't fail;
   - speed (smaller SAM 2.1 variants, embedding reuse, fewer image-head calls).
4. Only after the fast tier is green: one long run per recording.
