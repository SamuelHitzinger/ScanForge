# Capture research evidence — 2026-11-18

These are feasibility experiments recovered from the interrupted research session, plus the
continuation experiments. They are **not** the production tracker or a byte-for-byte Python
twin of the new Swift implementation. No saved number is a phone benchmark.

`proto.py` is the original world/depth feasibility tracker. `w_cap8b.json`, `w_baseb.json`,
and `w_scan1b.json` preserve its reported pose comparisons. It uses approximate raw rays,
a different map and different gates from the new calibrated Swift tracker. The comparison
uses trusted offline SfM views and alignment; it does not prove centimetre-scale surface
revisit consistency or coverage accuracy. Do not cite its tracked-frame count as acceptance
of the new tracker.

`proto_obj.py` through `proto_obj5.py` preserve the unsuccessful in-hand experiments.
The first PnP variant had too few landmarks and could remain lost permanently. The third
variant has a further oracle-mask pairing defect: prepared masks exist on selected frames,
and absent files were treated as empty objects. Versions 4 and 5 filter to existing masks
before subsampling and constrain tracks to current mask membership. Those runs also indexed
rectified prepared masks into native depth. Their historical results are in
`object-results-20261118.json`. The [common-grid replays](object-common-grid-20261118.md)
correct this mismatch and report separate results for pairwise metric fitting and persistent
landmarks. Offline object masks are oracle inputs unavailable to the phone. The replays
measure feasibility against a saved pose solve under those conditions.

The [sliding-window evidence](sliding-window-evidence/README.md) covers joint metric
RGB-D optimization, pose graph correction, and a full replay with timestamped causal
masks. It separates immutable online estimates from later keyframe corrections.

Example (PowerShell, from the repo; use the existing server Python environment):

```powershell
$captureData = 'C:/Users/samue/ScanForgeServer/data/experiments/recon-20261110'
$env:ORACLE = "$captureData/jobs/20261110-150300-da36b2/prepared/adda720d48dac20d"
& 'C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe' server/scripts/coverage/research/proto_obj5.py "$captureData/jobs/20261110-150300-da36b2/bundle" "$captureData/work/build16_stereounifyfinal_20261117/registration.npz"
Remove-Item Env:ORACLE
```

Do not repeat completed runs merely to reproduce their elapsed time. `camstats/` preserves
camera analysis and `research_*.md` the original source notes; their unverified statements
remain unverified. The current design document supersedes earlier recommendations.

The supported, explicit coverage-measure CLI is `../replay.py`. Its oracle runs measure the
coverage rule separately from causal tracking. Keep these two claims separate.
