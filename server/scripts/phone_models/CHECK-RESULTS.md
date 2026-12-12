# LightGlue packages on Core ML vs the PC's PyTorch float32 matches (2026-12-13)

`check_lightglue.py`, run once, on a MacBook Air M2 (8 GB) with macOS 26.6.2, Python 3.9.6, coremltools 9.0 and
numpy 1.26.4. The packages were the fixed-size `LightGlue{F32,F16}_B1N{256,512,1024}` (their zip SHA-256 values match
`MANIFEST.json`). The check used 300 pairs per case (`default_rng(0)`), each padded to the smallest of 256/512/1024
that holds its larger side. Each pair went through `prepare` → `predict` → `postprocess`, and the result was compared
with `ref_fp32_*`. A means F32 on `CPU_ONLY`, B means F16 on `CPU_AND_GPU`, C means F16 on `CPU_AND_NE` (this Mac's
Neural Engine). Score differences are absolute and measured on common matches. The ms column gives the median
time of one `predict` call, with the number of calls in brackets.

| Cfg | Case | Pairs | Ref matches | Reproduced | Produced, not in ref | Keep/drop agrees | Score diff max / median | ms per call by size |
|---|---|---:|---:|---:|---:|---:|---|---|
| A | duck | 300 | 19,392 | 100.00 % | 0.00 % | 100.0 % | 0.00012 / 2.6e-06 | 256: 117 (9) / 512: 261 (269) / 1024: 549 (22) |
| A | fixture_b | 300 | 58,561 | 100.00 % | 0.00 % | 100.0 % | 0.00027 / 2.3e-06 | 256: 258 (1) / 512: 272 (36) / 1024: 544 (263) |
| A | syn_turn_a | 300 | 19,178 | 99.99 % | 0.01 % | 100.0 % | 0.00021 / 2.4e-06 | 256: 101 (238) / 512: 266 (62) |
| B | duck | 300 | 19,392 | 99.06 % | 0.89 % | 100.0 % | 0.15 / 0.0023 | 256: 14 (9) / 512: 26 (269) / 1024: 60 (22) |
| B | fixture_b | 300 | 58,561 | 99.25 % | 0.79 % | 100.0 % | 0.23 / 0.0021 | 256: 18 (1) / 512: 27 (36) / 1024: 60 (263) |
| B | syn_turn_a | 300 | 19,178 | 99.32 % | 0.67 % | 100.0 % | 0.15 / 0.0023 | 256: 16 (238) / 512: 27 (62) |
| C | duck | 300 | 19,392 | 97.50 % | 2.57 % | 99.7 % | 0.24 / 0.0052 | 256: 7 (9) / 512: 24 (269) / 1024: 76 (22) |
| C | fixture_b | 300 | 58,561 | 98.35 % | 1.76 % | 99.0 % | 0.35 / 0.0046 | 256: 8 (1) / 512: 24 (36) / 1024: 76 (263) |
| C | syn_turn_a | 300 | 19,178 | 98.53 % | 1.59 % | 99.0 % | 0.35 / 0.0054 | 256: 7 (238) / 512: 24 (62) |

Lines, fixed before the run:
- **A passes** (needs ≥ 99.5 % reproduced on every case; it got 99.99 to 100 %). The conversion and the host steps
  are right. On `syn_turn_a`, 1 of 19,178 matches differs.
- **B passes** (needs ≥ 98.5 % reproduced and ≥ 99.5 % keep/drop agreement; it got 99.06 to 99.32 % and 100 %). This is in line
  with the 99.2 to 99.4 % that half precision on CUDA reached on the PC.
- **C fails** (needs ≥ 98.5 % and ≥ 99.5 %). Reproduced matches are 97.50 % on duck and 98.35 % on fixture_b, both
  below 98.5 %. Keep/drop agreement is 99.0 % on fixture_b and syn_turn_a, below 99.5 % (3 pairs each). For every
  size, loading on `CPU_AND_NE` logs `MILCompilerForANE error: failed to compile ANE model using ANEF.
  Error=_ANECompiler : ANECCompile() FAILED.`, yet `MLComputePlan` assigns all 700 costed operations of the 512
  package to the Neural Engine, and the model runs and is faster than the GPU. Which parts really ran on this Mac's
  Neural Engine (M2, not the phone's) is not settled. The phone's Neural Engine needs its own check.

Edge cases (A):
- Padding to a larger size than needed: duck pair 605 (205/207 keypoints) gives 138 matches in the 256 package and
  the same 138 in the 512 package. Max score difference 3.5e-05; all 138 are in the reference.
- Very unequal counts: fixture_b pair 1180 (862/215 keypoints, 1024 package) gives 6 of 6 reference matches and
  no others.
- Fewest reference matches: syn_turn_a pair 22 (80/137 keypoints) has 0 reference matches and produced 0.
