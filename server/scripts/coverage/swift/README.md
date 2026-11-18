# Swift coverage geometry replay

The harness compiles the app's depth sampler, map, tracking and calibration code. It checks a
rotated and translated synthetic corner, clean and noisy flat-wall rejection, map freeze and
recovery after a gap, and three actual camera centres on a fixed surface. Object tests verify
mask timestamps, inversion of the object pose, suppression of depth beyond 0.6 m, reuse of a
measured surface across an 11 mm tangent displacement, angular margins, and abstention between
two nearby parallel surfaces. This harness exercises geometry outside AVFoundation, CoreMotion,
SwiftUI and the recording worker. Linux and WSL use a small scalar substitute for Apple SIMD.
macOS uses the system SIMD implementation.

Run the synthetic checks on macOS or Linux with Swift 5.9 or later:

```sh
python3 server/scripts/coverage/swift_replay.py run
```

Use the server Python environment to export a recording, then pass the export directory to
the Swift runner. The two commands may use different environments. For example, on Windows
the first command can run in the server venv, and the second in WSL with the corresponding
`/mnt/c` path. Use `run --swiftc <path>` to select a compiler.

```sh
python server/scripts/coverage/swift_replay.py export /path/to/bundle /tmp/cap8-swift
python3 server/scripts/coverage/swift_replay.py run --data /tmp/cap8-swift --output /tmp/cap8-poses.jsonl
python server/scripts/coverage/swift_replay.py compare /tmp/cap8-poses.jsonl /path/to/registration.npz
```

Export uses the recorded scan phase, samples every third depth callback, and pairs each with the
nearest admitted RGB timestamp from current or earlier callbacks. It retains the depth sample's
own inline calibration. The recording replay evaluates pose and loss only, so observation quality
is deliberately unset. It uses deterministic subsampling rather than the phone's real scheduling
and blur admission, and leaves its frame and summary JSON separate from the original bundle.
The comparison matches trusted PC frames by ID and reports an alignment at fixed scale. The
matched time span and endpoint displacement error expose partial tracks and accumulated drift.

For the in-hand frontend and its offline scoring commands, see the
[Swift in-hand replay](../evidence/swift-object-visual-20261118.md).

## Capture worker integration

The Linux worker replay compiles the actual `CaptureCoverage` source with its admission
policy and exact-timestamp join. Stubs supply the RGB buffer, calibrated-input boundary,
and geometry results. The assertions cover both frame and mask arrival orders, writer
rejection, drop protection before the first mask, busy and stopped work, stale join expiry,
segmentation loss, and the RGB-only bridge. A real delayed depth sample keeps its own
calibration. An RGB-only pose carries the current RGB intrinsics and earlier lens
calibration with no depth measurement.

```sh
python3 server/scripts/coverage/swift/run_capture_coverage.py --output /tmp/coverage-worker.json
```

[Capture worker evidence](../evidence/swift-capture-worker-20261118.json)
