# Causal EdgeTAM replay

`replay_edgetam.py` runs the pinned [official PyTorch EdgeTAM checkpoint](../../edgetam/README.md)
on native RGB decoded from a recording. It uses the exact stored RGB frame and point selected
by the user. `--seed-prompt tap-roi` adds the recording's seed ROI as corner labels 2 and 3
ahead of the original positive tap. `--seed-multimask` uses the three decoder candidates
selected by the community Core ML initializer for this three-label prompt. Propagation is
forward and only the current image and accepted past memory enter inference. The CPU smoke
test and two full CUDA runs used the same checkpoint and native coordinate convention.

The decoded RGB is unmirrored when required, left in the original lens geometry, stretched
to 1024×1024, and normalized for the official checkpoint. Tap coordinates use the phone's
native pixel-edge convention `clamp(1024 * p - 0.5, 0, 1023)`. FFmpeg display decode and OpenCV
resizing approximate the captured pixel buffer and Core Image resize. The official PyTorch
memory path and the community Core ML runtime require separate validation.

The replay uses the phone's provisional quality, presence, and area thresholds. Rejected
proposals produce no accepted mask and never update memory. The experimental replay can
try later frames against the previous accepted memory. To model the phone's strict loss
behavior, use only rows with `strict_gate_active` true. If the initial seed is rejected,
the replay has no memory to continue. Both full Build16 runs accepted all sampled frames.

## Output contract

- `manifest.json` records provenance, the sample schedule, the actual prompt choice and
  available metadata about the recording's seed.
- Each `frames.jsonl` row gives the stored frame `id`, RGB `time_s`, phase, predicted IoU,
  object-score logit, status, and a relative `mask` PNG path for accepted rows. The 256×256
  binary PNG uses 255 foreground and 0 background. For an unmirrored original normalized
  point in `[0, 1)` on both axes, sample column `floor(256 * x)`, row `floor(256 * y)`.
  Convert rectified or working coordinates through the matching frame's calibration before
  sampling. Use the timestamp to avoid a future mask entering a streaming tracker.
- `seed-annotated.png` displays the decoded native seed with the tap in red, recorded ROI in
  yellow and mask proposal in green. `seed-proposal.png` preserves even a rejected seed for
  diagnosis. Use the `mask` column as the tracker input.
- `replay.done` is written after decoding, the mask journal and the summary complete. A
  failed or interrupted run leaves its journal for diagnosis, and a new replay takes a fresh
  output directory.

`compare_prepared.py` is a separate post-run comparison. It verifies recording hashes and
matches exact stored RGB frame IDs and timestamps. It pulls predictions from the original lens
geometry into a 512×384 sampling of the prepared tracking grid using the per-frame coordinate
spaces. Prepared focus is positive, background and occluders are negative, and uncertainty or
unavailable pixels are excluded. Missing references are counted. Rejected replay masks score
as empty when a prepared reference exists. These values measure agreement with the desktop
segmenter's machine-confident labels and omit areas it did not classify confidently.

`mask_stream.CausalMaskStream` reads an accepted PNG only for the requested frame ID and
RGB timestamp. `common_grid` pulls it onto any centre-scaled common RGB grid. A registered
depth grid can use the same mapping after verifying that its intrinsics agree with the
scaled common K. A missing or rejected mask returns `None`.

`export_tracker_inputs.py` builds the tracker inputs on the mask journal's full scan
schedule. It decodes and rectifies unmasked RGB from the recording and registers unmasked
depth using the original depth observations and the saved ingest camera model. Each depth
exposure must be at or before RGB within 16.7 ms, with a 1 μs timestamp tolerance. An RGB
frame can wait for its depth callback. `available_s` records when both samples were
delivered. The mask journal supplies frame IDs and timestamps. The recording and ingest
calibration supply all RGB and depth values. The common camera is an offline geometry choice.

## Build16 runs on Windows

The existing Windows server environment supplies CUDA PyTorch, OpenCV, and FFmpeg on the
path. Install small EdgeTAM Python dependencies into a separate target and point the replay to
the existing WSL EdgeTAM work directory. No checkpoint or backbone download is needed.

```powershell
$root = 'C:/Users/samue/ScanForgeServer/data/experiments/recon-20261110'
$python = 'C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe'
$job = "$root/jobs/20261110-150300-da36b2"
$dependencies = "$root/work/build16_edgetam_dependencies_20261118"
$modelWork = '//wsl.localhost/Ubuntu/home/samue/scanforge-edgetam'
& $python -m pip install --no-deps --target $dependencies timm==1.0.15 hydra-core==1.3.2 omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 huggingface_hub==0.28.1
$env:PYTHONPATH = $dependencies
$env:HF_HUB_OFFLINE = '1'

$output = "$root/work/build16_edgetam_cuda_tap_roi_multimask_stride3_20261118"
& $python server/scripts/coverage/segmentation/replay_edgetam.py "$job/bundle" $output --model-work $modelWork --device cuda --seed-prompt tap-roi --seed-multimask
& $python server/scripts/coverage/segmentation/compare_prepared.py $output $job "$job/prepared/adda720d48dac20d/manifest.json" "$output/comparison.json"
$trackerInputs = "$root/work/build16_edgetam_unmasked_tracker_inputs_20261118"
& $python server/scripts/coverage/segmentation/export_tracker_inputs.py "$job/bundle" "$job/hh" $output $trackerInputs
```

Use `--device cpu --limit 1 --seed-prompt tap` for the tap-only seed probe and a different
output directory. Omit `--seed-multimask` for the default upstream box and tap decoding.
The cadence is every third stored RGB sample starting at the seed, about 10 Hz for Build16.

## Build16 observations

Frame 62 at `578394.946331625 s` contains the exact recorded tap on the object. The tap-only
proposal selected a single part, predicted IoU 0.419 and failed the 0.5 gate. Its overlap
with the prepared focus was 0.167. The annotated seed and its causal alternatives are under
the listed local work directories.

| Prompt and decoder | Accepted | Prepared overlap count | Median IoU | Scan median IoU | Scan 10th-percentile IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tap and recorded ROI, upstream box decoding | 753 / 753 | 392 | 0.974 | 0.970 | 0.853 |
| Tap and recorded ROI, Core ML initializer candidate choice in PyTorch | 753 / 753 | 392 | 0.974 | 0.972 | 0.944 |

The full scan phase contributes 600 predictions and 312 exact-reference matches. The
Core ML candidate variant scored a median 0.985 precision and 0.991 recall on those matches.
Its weakest observed IoU was 0.816 at frame 422. The native masks still need geometry and
pose validation before making any coverage claim. The desktop model scores, timings, and
mask comparisons do not measure iPhone behavior.

The unmasked tracker input export contains all 600 sampled 640×480 common-grid RGB frames
and 562 corresponding 320×240 depth samples, with 38 unavailable. All 562 matched inputs
were available in capture order. The latest matching callback arrived 43 ms after RGB delivery.
The tracker successfully ingested sampled raw inputs from across the full scan using exact
causal masks on both grids.

The pinned Core ML initializer protobuf accepts one to four points, embeds label 2 and 3
separately, and selects the best IoU from mask candidates with indexes 1 to 3. The Swift
initializer now passes the box of the selected Vision instance from the immutable tap frame
when available, and uses the one-point path when Vision provides no instance. Future bundle
seed records carry the ROI source and selected prompt. The four `CaptureSeedPromptTests`
passed on Swift 6.0.3 in WSL. Core ML execution with the expanded prompt is pending on an
Apple device.

### Run directories under `$root/work`

- `build16_edgetam_cpu_tap_probe_20261118`
- `build16_edgetam_cpu_tap_roi_smoke_20261118`
- `build16_edgetam_cuda_tap_roi_stride3_20261118`
- `build16_edgetam_cuda_tap_roi_multimask_stride3_20261118`
- `build16_edgetam_unmasked_tracker_inputs_20261118`
