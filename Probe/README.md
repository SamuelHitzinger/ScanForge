# SF Probe

A small test app, separate from ScanForge, that measures two numbers the on-device plan needs
(docs/IPHONE-PIPELINE-PLAN.md, sections 5.5, 5.10, row X of section 7):

1. **How much memory one app really gets.**
2. **How fast the GPU runs the inner loop of dense (PatchMatch) stereo**, in bursts and sustained.

Two apps are built from the same sources; both install next to ScanForge, never over it:

| Scheme | App name | Bundle id | Difference |
|---|---|---|---|
| ScanForgeProbe | SF Probe | com.scanforge.probe | none |
| ScanForgeProbeBig | SF Probe Big | com.scanforge.probe.big | `com.apple.developer.kernel.increased-memory-limit` entitlement |

## Install (on the Mac)

```
cd ScanForge && git checkout main-iphone && scripts/install-probe.sh
```

Same needs as `scripts/install-phone.sh` (Xcode signed in, phone paired, unlocked, Developer
Mode). If "SF Probe Big" cannot be signed (the entitlement may first have to be enabled for the
App ID `com.scanforge.probe.big` at developer.apple.com > Certificates, Identifiers & Profiles >
Identifiers > Increased Memory Limit), the script still installs "SF Probe" and says so.

## Run

Keep the app in the foreground, the phone unplugged from the charger if you want battery-like
thermals, and the case as it is normally used. The screen stays on during runs.

| Button | Takes | What it does |
|---|---|---|
| Test memory | 10-60 s | Allocates 128 MB blocks and writes every word, up to (available at start - 400 MB). After each block it re-reads `os_proc_available_memory()` and `phys_footprint` and writes a line to `Documents/memtest-last.log` (synced to disk) before the next allocation. If the system kills the app, the next launch shows "the system stopped the app at X MB". Frees everything at the end. |
| GPU burst | ~45 s | 2 s warm-up, then 10 s each: H = 1 with 36 taps, H = 8 with 36 taps, H = 8 with 121 taps, then 10 s of pure bilinear sampling (reference point). |
| Sustained | ~20 min | H = 8, 36 taps back to back for 6 min, logging the rate and `ProcessInfo.thermalState` every 5 s; 60 s pause; three rounds. |
| Stop GPU run | - | Ends a burst or sustained run after the current command buffer. |
| Share log | - | Shares the JSON log of this launch. |

Run "Test memory" in both apps (SF Probe and SF Probe Big) to compare the limits. Run the GPU
tests in one of them; take a screenshot of the summary at the end.

## What one "evaluation" is

One (pixel, plane hypothesis, source image) triple, as in COLMAP's PatchMatch:

- synthetic data generated on the phone: a grey 1600 x 1200 reference image and 5 source images
  (smooth value noise with detail at 96 to 3 px; the sources are the same scene seen through
  plausible small-baseline cameras, 5 to 9.5 cm at 0.5 m, plus a little noise), `r8Unorm`;
- an object mask: a centred ellipse covering 40 % of the pixels; only those pixels work;
- per pixel and hypothesis a random plane (depth 0.35-0.65 m, tilted normal) from a hash of
  pixel, iteration and hypothesis index; its homography into each source is
  `K (R + t n^T / d) K^-1`;
- an 11 x 11 window sampled at step 2 (36 taps) or 1 (121 taps): reference value, bilateral
  weight from colour and distance (sigma_colour 0.2, sigma_spatial 5 px), bilinear sample of the
  source through the homography, then weighted NCC; cost = 1 - NCC, averaged over the 5 sources;
- per pixel the best cost and its hypothesis are kept in output textures.

Evaluations per dispatch = masked pixels x H x 5. Rates are given per second of GPU time
(sum of `gpuEndTime - gpuStartTime` of the command buffers) and per second of wall clock; both
are logged. The pure-sampling reference point reports bilinear taps per second (1600 x 1200
pixels x 5 sources x 36 taps per dispatch, no weights, no correlation).

## Where the results are

- On screen: a summary that fits one screenshot.
- `Documents/probe-<yyyyMMdd-HHmmss>.json` (or `probe-big-...`): every event of one launch
  (device, memory blocks, memory warnings, thermal changes, every 1 s / 5 s rate sample).
  Files app > On My iPhone > SF Probe, or the Share log button.
- `Documents/memtest-last.log`: the last memory test, line by line.

## Reading the numbers

- Limit estimate = `phys_footprint + os_proc_available_memory()` at launch.
- The memory test stops 400 MB short of the reported limit on purpose; a kill before that means
  `os_proc_available_memory()` over-reports.
- The plan needs dense stereo for 48 to 60 reference views in 120 s (2.0-2.5 s per view). Per
  view, evaluations = object pixels x hypotheses per pixel per iteration x sources x iterations;
  divide by the sustained rate to get seconds per view. The summary does this for the plan's
  estimate (object pixels x 8 hypotheses x 5 sources x 4 iterations, 36 taps; 8 candidates per
  pixel per iteration is an assumption) with the burst rate and the worst 5 s sustained window.
- Known weaknesses: synthetic texture and random hypotheses (no propagation, so memory access
  is less coherent than real PatchMatch neighbour propagation and more coherent than nothing);
  the reference window and weights are recomputed per source instead of being cached in
  threadgroup memory as COLMAP does, so the kernel may be slower than a tuned one; the GPU rate
  excludes gaps between command buffers, the wall rate includes them.
