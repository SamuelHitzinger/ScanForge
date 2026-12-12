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
| Test memory | 10-60 s | Allocates 128 MB blocks and writes every word, up to (available at start - 400 MB). Before each block it re-reads `os_proc_available_memory()` and stops early if one more block would leave less than 400 MB. It writes an "attempt" line before and a "block" line after each block to `Documents/memtest-last.log` (synced to disk). If the test never finishes, the next launch says so with the last completed block; the log cannot tell whether the system stopped the app or it was closed. Frees everything at the end. |
| GPU burst | ~45 s | 2 s warm-up, then 10 s each: H = 1 with 36 taps, H = 8 with 36 taps, H = 8 with 121 taps, then 10 s of pure bilinear sampling (reference point). |
| Sustained | ~20 min | H = 8, 36 taps back to back for 6 min, logging the rate and `ProcessInfo.thermalState` every 5 s; 60 s pause; three rounds. |
| Stop GPU run | - | Ends a burst or sustained run. A stopped run is marked NOT VALID. |
| Share log | - | Shares the JSON log of this launch. |

Run "Test memory" in both apps (SF Probe and SF Probe Big) to compare the limits. Run the GPU
tests in one of them; take a screenshot of the summary at the end.

### Starting a run from the Mac

The tests can be started without touching the phone:

```
scripts/run-probe.sh memory              # "SF Probe": memory test, under a minute
scripts/run-probe.sh burst,sustained     # GPU tests, about 22 minutes
scripts/run-probe.sh --big memory        # the same in "SF Probe Big"
```

The script launches the app with the steps, keeps the Mac awake, waits until the log says the
steps are done (or the app left the foreground, or stopped), copies the new logs to
`Probe/results/<date>-<model>/` and prints them with `Probe/summarize.py`. The phone has to be
unlocked when it starts and must then be left alone.

What it uses: the app runs the steps it is launched with, either the two arguments
`-autorun <steps>` or the environment variable `PROBE_AUTORUN=<steps>`; steps are `memory`,
`burst`, `sustained` and `idle`, separated by commas, one after the other. With any step the
screen stays on while the app is open, so the phone does not lock between steps. The log gets
`autorun_step`, `autorun_step_end` and, after the last step, `autorun_done`. By hand:

```
xcrun devicectl device process launch --device <udid> --terminate-existing com.scanforge.probe -- -autorun memory
xcrun devicectl device copy from --device <udid> --domain-type appDataContainer \
  --domain-identifier com.scanforge.probe --source Documents --destination <folder>
xcrun devicectl device info processes --device <udid> | grep ScanForgeProbe.app/
```

These three commands were used for the first results (`Probe/results/20261212-iphone17,2/`);
`scripts/run-probe.sh` wraps them and has not itself been run on a Mac yet.

A GPU run that is stopped, that leaves the foreground (lock screen, another app) or in which a
GPU command buffer fails ends at once and is marked NOT VALID on screen and in the log
(`"valid": false`, `stop_reason`). Run it again. Every rate sample is written to the log as it
is measured, so an interrupted run still leaves its samples.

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

The image is worked through in bands of rows, one band per command buffer, sized by a short
calibration so that a buffer takes about 0.15 s of GPU time (a buffer that runs for seconds can
be aborted by the system). Evaluations per buffer = masked pixels in the band x H x 5, counted
exactly. Rates are given per second of GPU time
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
- The memory test stops 400 MB short of the reported limit on purpose. A finished test shows
  that this much memory can really be used: a tested lower bound, not the point at which the
  system stops the app. An unfinished test does not prove a memory kill by itself.
- The plan needs dense stereo for 48 to 60 reference views in 120 s (2.0-2.5 s per view). Per
  view, evaluations = object pixels x hypotheses per pixel per iteration x sources x iterations;
  divide by the sustained rate to get seconds per view. The summary does this for the plan's
  estimate (object pixels x 8 hypotheses x 5 sources x 4 iterations, 36 taps; 8 candidates per
  pixel per iteration is an assumption) with the latest valid burst rate and the worst sampling
  window (about 5 s) of the valid sustained rounds. It is the matching arithmetic only, not a
  whole stereo stage.
- Known weaknesses: synthetic texture and random hypotheses (no propagation, so memory access
  is less coherent than real PatchMatch neighbour propagation and more coherent than nothing);
  the reference window and weights are recomputed per source instead of being cached in
  threadgroup memory as COLMAP does, so the kernel may be slower than a tuned one; the GPU rate
  excludes gaps between command buffers, the wall rate includes them.

## Core ML models and EdgeTAM (added 2026-12-12; first run on the phone 2026-12-13, plan 7.3)

Steps take arguments: `name:key=value:key=value`, lists joined with `+`, `limit=<s>` on any step.
Models are found by name in `Documents/models/` as `<name>.mlmodelc`, `<name>.mlpackage`, or
`<name>.mlpackage.zip` (stored or deflated ZIP; compiled on the phone once, kept in Application
Support), else in the app bundle. On the Mac (phone plugged in, unlocked, left alone):

```
scripts/fetch-edgetam.sh                     # pinned EdgeTAM packages, SHA-256 checked -> probe-models/
scripts/run-probe.sh --models probe-models/EdgeTAMVideoImageEncoder.mlpackage.zip \
  --models probe-models/EdgeTAMVideoInitializer.mlpackage.zip --models probe-models/EdgeTAMVideoMemoryEncoder.mlpackage.zip \
  --models probe-models/EdgeTAMVideoPropagator.mlpackage.zip "edgetam"          # ~15 min
scripts/run-probe.sh --models LightGlueF16_B1N512.mlpackage.zip "models:names=LightGlueF16_B1N512:units=gpu+all+ane:iters=30"
```

`edgetam` (defaults `units=gpu+all+ane:floor=1:iters=50:warmup=3:seconds=60:memenc=0`) times each
of the four models per setting (prediction, and caller = input packing + prediction + reading
outputs), then 60 s of tracked frames on the fastest setting and on cpuAndGPU. It times the models
on a synthetic image, not mask quality. `models:names=A+B` loads any model, logs compile, loads,
compute plan (operations and cost share per CPU/GPU/Neural Engine) and times it on zero inputs of
its declared shapes. A setting that refuses a model is logged as `refused`, not a failed step.
Every step's end has a memory window (sampled peak = lower bound; `peak_exact_mb` when the
process's lifetime peak rose in it). Results: the log `Documents/probe-<run id>.json` and
`Documents/out/<run id>/`, both copied to `Probe/results/` by the script.

`replay:data=<folder>:units=gpu+ane` runs saved inputs (`Documents/data/<folder>/manifest.json` +
`tensors.bin`, format `probe-tensors/1`, float32) through the named models on each setting and
writes every output as float32 to `out/<run id>/replay-<step>-<units>.bin` + `.json` (per sample:
id, model, predict_ms, output shapes and offsets). LightGlue: `server/scripts/phone_models/`
`replay_pack.py --out lgF16` makes the pack (and `lgF16.pairs.json`), then
`scripts/run-probe.sh --models <each LightGlue*_B1N*.zip> --data lgF16 "replay:data=lgF16:units=gpu+ane"`,
then `replay_score.py --pairs lgF16.pairs.json --data <test sets> Probe/results/<run id>` scores it.

Run on the phone on 2026-12-13: copying models into the container, compiling them there, the
compute plan, all three settings, both steps. `--models` takes one path, so repeat it per file.
Still untested on a device: `--data`, the 20 Hz sampler's cost, and the time-limit/abandon path
with a hung Core ML call. CI (`probe-build.yml`, job dryrun) runs the
shared code on a Mac's CPU with the real EdgeTAM packages; its timings mean nothing.
