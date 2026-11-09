> Historical v1 engine guide. This engine is removed from v2. Use main to inspect the previous implementation; evidence files remain preserved.

# Bring-up and measurements — 2026-10-28

## Environment outcome

**Evaluated on RTX 5080 (sm_120), not environment blocked.**

The isolated environment reached a passing probe in 2 minutes 58 seconds
(22:07:16–22:10:14 local, including debugging between commands); the successful
native model-registration smoke completed in 62.56 seconds end to end.
Actual registration inside the container took 37.30 seconds and reported
2,745,368,064 peak CUDA allocated bytes. These are one-run development numbers,
not sustained performance or an E1 gate pass.

Build attempts are retained, including failures:

1. `build-attempt-1.log`: base image had no curl. Switched archive retrieval to
   Python's standard-library urllib; no host dependency was added.
2. `build-attempt-2.log`: image built, mycpp compiled, both official weight sets
   downloaded. Probe failed importing h5py, which the model loader requires.
3. `build-attempt-3.log`: added h5py in the image. GPU probe passed with native
   imports, matrix multiplication, CUDA rasterization and both predictors loaded.

The final image is `scanforge-foundationpose:sm120`, inspected ID
`sha256:07908790896411196ec36ca1b004cfef190de45b42bb8ed44df4e5a31843a18f`.
The inherited base was `scanforge-bundlesdf:sm120`, inspected ID
`sha256:9a9a06f1626b48a899cfe4ddccb4f5807876daa4b1700e2196c6492909083bcb`.
PyTorch reports 2.7.1+cu128 / CUDA 12.8. Inherited Warp 1.18.0 separately reports
its own CUDA toolkit 13.4 and successfully ran its kernels on this GPU.

`evidence/probe.json` includes the upstream revision, image ID, device, and exact SHA-256
of both weight files and their configs. `evidence/smoke.json` records the real
three-frame registration results and per-frame consistency; the original local,
untracked run log is `smoke.log` outside `evidence/`. No outputs are
substituted for failed estimates.

## Installed things and removal

All installs are inside Docker image layers. No Windows venv, registry, WSL
directory, or existing image contents were changed. Docker Desktop and Ubuntu
were already running; this task did not start or stop them.

The child layer adds the pinned FoundationPose source, compiled mycpp extension,
official scorer/refiner weights, and Python dependencies. The complete installed
package inventory is `evidence/pip-freeze.txt`; the inherited inventory is
`evidence/base-pip-freeze.txt`; `evidence/installed-delta.json` lists every added/changed and replaced
Python distribution. `evidence/dpkg-packages.txt` records inherited system packages; the
child adds no apt packages. Download/build caches remain within Docker storage.

Remove the final image with:

```powershell
docker image rm scanforge-foundationpose:sm120
```

The superseded attempt-2 image, if still retained by Docker, is
`sha256:01e37fef6ef7e186f3fd3dd701a22a1751472cfdabc3c0aa5748cb6bde8890de`.
It can be removed explicitly by that ID. Preserve the shared BundleSDF base.
For build cache, use `docker buildx du --verbose` to identify this task's records
and prune only those IDs; do not globally prune shared builder state.

Automatically cleaned temporary directories use
`scanforge-foundationpose-*` / `scanforge-foundationpose-smoke-*` /
`scanforge-foundationpose-tsdf-*`. Slow COLMAP artifacts were intentionally kept
at `C:/Users/samue/AppData/Local/Temp/scanforge-join-bench`; remove only that exact
resolved directory using PowerShell Remove-Item -LiteralPath after inspecting
it. Standard pytest temporary fixtures are also left to pytest's cleanup.

For stable whole-suite verification, an unchanged source snapshot of server/,
web/ and docs/ was copied to
`C:/Users/samue/AppData/Local/Temp/scanforge-join-verify-nyr5dhzy`. This avoids
concurrent builders changing the global source digest during provenance tests.
It is a plain temporary copy, not a git worktree, and installs no packages.
`evidence/verification-snapshot.json` records all server Python source hashes. Remove
only that exact inspected directory with Remove-Item -LiteralPath when no
longer needed; the original workspace was not moved or changed by the copy.

## Measured behavior

* Noisy partial-overlap geometric test: 900 target points, 740 source points,
  source noise sigma 0.00015, true scale 1.7. FPFH/RANSAC + similarity ICP recovered
  0.013395 degrees rotation error, 0.012415% relative scale error, and
  0.000022065 target-unit RMS mapping error. The fixture's target units are
  metres, so the RMS mapping error is 0.0221 mm. Inlier ratio was 95.78%.
* Symmetric point set: three distinct competing solutions found; rejected.
  Real free-space conflict, contradictory masks, missing evidence and mutual
  inconsistency are rejection tests, not mocked success signals.
* Accepted synthetic component join: exact known similarity, immutable new v1.1
  revision, original revision bytes and selected.json unchanged. Separate-job
  CLI path also accepted the matching fixture without frame-ID aliasing.
* FoundationPose standalone asymmetric rendered mesh: candidate rotation error
  0.47056 degrees and translation error 0.90635 mm; three independent estimates
  passed consistency (max rotation disagreement 1.26863 degrees, max translation
  disagreement 1.36028 mm). This does not demonstrate real-recording robustness.
* Real COLMAP regrip: two components, no qualifying geometric candidate, kept
  separate. Underlying eval registration share was 2.86%; calibration scale was
  unobservable. Accepted joins=0, GT wrong-join count unavailable/null.
* Real COLMAP setdown: two components, rejected on independent reverse fitting,
  symmetry ambiguity, free-space support and cross-image agreement. Underlying
  eval registration share was 0%. Accepted joins=0, wrong-join count unavailable/
  null. This is safe abstention, **not successful recovery or passing E1**.

Exact geometric measurements are in `evidence/geometric-measurements.json`; slow COLMAP
reports and tool failures are in `slow-colmap.log` and the retained scene jobs.

## Scope and remaining limitations

Only the assigned new files were edited; no docs/ edits, commits, pushes, or
state-changing git commands were used. Runner wiring remains for its owner as
requested. Cross-recording associations carry geometry/provenance, not imported
foreign images. Optional merged dense-ready components were not implemented.

The two real split-recording cases did not reconnect. The separate FoundationPose
smoke verifies the model-registration implementation; it does not establish
successful joins on those COLMAP cases. Finite symmetry search and development
thresholds need broader evaluation and frozen gates. The CPU registrar does not
currently accept a cancellation callback.

Validation snapshots:

* `pytest -q tests/test_hh_join.py`: **17 passed, 3 skipped**, 90.35 seconds
  (`fast-tests-final.log`). Skips are the explicitly slow tests.
* `SCANFORGE_SLOW=1 pytest -q -s tests/test_hh_join.py -k real_colmap_splits`:
  **2 passed, 14 deselected**, 169.79 seconds (`slow-colmap.log`; collected before
  the final four fast tests were added).
* `SCANFORGE_SLOW=1 pytest -q -s tests/test_hh_join.py -k foundationpose_actual_registration`:
  **1 passed, 18 deselected**, 93.70 seconds (`slow-foundationpose.log`; collected
  before the final TSDF-only fast test was added). This repeats the same measured
  errors; native registration took 35.02 seconds in that run.
* First shared full-suite snapshot: **681 passed, 20 skipped, 7 failed** while
  other builders and this builder were still editing. Second: **712 passed,
  26 skipped, 1 failed**, the remaining failure being a source-provenance check.
  That exact test passed in isolation (**1 passed**, 18.06 seconds) once edits
  stopped. A third shared run (`full-suite-stable.log`) recorded **721 passed,
  26 skipped, 1 failed**: the existing worker resume test unexpectedly reran all
  stages, consistent with another source change during the test. The fixed
  snapshot run is separately recorded in `full-suite-snapshot.log`.
* Final fixed-snapshot full suite: **734 passed, 26 skipped**, 228.01 seconds,
  exit code 0 (`full-suite-snapshot.log`). Command: server venv Python
  `-m pytest -q tests`, cwd `scanforge-join-verify-nyr5dhzy/server`,
  `OMP_NUM_THREADS=2`, slow flag unset. All five implementation/test Python files
  in this task were byte-compared afterward and exactly match the live checkout.
  The growing total reflects other builders adding tests during this session.

Do not read a successful unit test run as evidence that unrelated builders'
in-progress modules are complete. The final handoff records the stable suite's
actual result. The full suite is green on the captured source snapshot; the
continuously edited live checkout runs above are retained without hiding their
provenance failures.
