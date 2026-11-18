# Capture and coverage validation

These tools replay recorded data. Host timings are not iPhone timings, and reference
poses or prepared masks used for scoring must not enter the causal tracker.

Current entry points:

- `research/stationary_inputs.py` exports calibrated, timestamp-paired raw RGB/depth
  observations. `research/stationary_swift_replay.py` compiles and runs the actual
  portable Swift visual tracker, then compares its output with held-out poses.
- `segmentation/replay_edgetam.py` starts official EdgeTAM from the recorded tap and
  same-frame instance box. `segmentation/export_tracker_inputs.py` exports unmasked
  sensor inputs, including RGB-only observations. See [segmentation/README.md](segmentation/README.md).
- `research/windowed_object_tracker.py` evaluates the in-hand joint RGB/depth window
  and corrections. Its reports distinguish estimates available online from later
  corrected trajectories. Some historical arms use prepared masks; inspect the input
  provenance in each report before comparing results.
- `research/object_swift_replay.py` runs the actual portable Swift object tracker,
  including RGB-only continuity. Its `--paired-only` ablation demonstrates why missing
  depth must not discard a usable image. See [native object evidence](evidence/swift-object-visual-20261118.md).
- `visual_replay.py` checks the portable Swift image frontend on real frames.
  `window_parity.py` checks a Swift optimization step against the NumPy implementation.
- `replay.py` evaluates recorded coverage telemetry and synthetic coverage rules.
  These view-diversity rules do not estimate the area of unseen surfaces.
- `swift_replay.py` preserves the older depth-only tracker's rejection tests and
  geometry harness. Its depth-only replay is not the new visual tracker.

Run `--help` on the relevant script for arguments. Use the existing server Python
environment for export/scoring; the portable Swift harness runs in WSL. Keep large
binary inputs and transient replay outputs outside the repository. Small measured
reports belong in `evidence/` or the named research evidence folder, with input and
estimator provenance. Existing completed reports should be reused when their inputs
and implementation have not changed.

For uploaded recordings, use `server/scripts/check_capture.py` for camera choices,
recording drops/gaps and coverage telemetry. Phone qualification instructions are in
[`docs/CAPTURE-PHONE-PROTOCOL.md`](../../../docs/CAPTURE-PHONE-PROTOCOL.md).
