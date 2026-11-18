Reconstruction suite, 2026-11-18: FAILED

| Case | Outcome | Pose ADD median / p90 | Scale error | Surface accuracy median / p90 | F-score @1 mm / @2 mm |
|---|---|---|---|---|---|
| `turn_a`, true masks | model, 150 / 150 views trusted | 1.4 / 3.0 mm | +0.1 % | 0.45 / 1.2 mm | 0.77 / 0.88 |
| `turn_a`, machine masks | model, 150 / 150 views trusted | 1.4 / 3.0 mm | +0.0 % | 0.54 / 1.3 mm | 0.63 / 0.76 |
| `fixture_smoke` (feature-poor, partial turn) | refused: The object could not be posed reliably: the depth sensor is a median 11 mm away from the reconstructed shape; the views show the object from only 13% of the directions around it and cannot vouch for each other | — | — | — | — |
| `fixture_a` (feature-poor, full turn) | refused: Only 140 of 300 views agree on the object's outline; the camera poses are not trustworthy; expected a refusal that says 'could not be posed reliably' | — | — | — | — |
| `fixture_b` (printed detail, full turn) | model, 297 / 300 views trusted | 0.5 / 2.6 mm | +0.1 % | 0.35 / 1.9 mm | 0.75 / 0.88 |
| `fixture_b_smoke` (printed detail, partial turn) | model, 105 / 120 views trusted | 0.4 / 0.9 mm | +0.6 % | 0.86 / 4.8 mm | 0.46 / 0.68 |
| real duck vs 2026-11-09 reference | model, 268 / 299 views trusted | — | size +1.3 % vs reference | 0.92 / 4.7 mm to the reference | F@2 mm 0.78 |
| real standing duck (`cap8`), posed from the scene | model, 297 / 297 views trusted | — | size -1.1 % vs reference | 1.65 / 4.1 mm to the reference | F@2 mm 0.65 |
| real standing duck, second recording (held out) | model, 283 / 287 views trusted | — | size +0.3 % vs reference | 1.54 / 3.8 mm to the reference | F@2 mm 0.67 |

| Case | Gate | Metric | Value | Baseline | Bound | Result |
|---|---|---|---|---|---|---|
| `turn_a`, true masks | PASS | outcome: model, 150 / 150 views trusted | | | expected: model | PASS |
| | | views trusted | 150 | 120 | >= 114 | PASS |
| | | pose ADD median | 1.40 mm | 1.61 mm | <= 2.10 mm | PASS |
| | | pose ADD p90 | 2.96 mm | 2.50 mm | <= 3.26 mm | PASS |
| | | pose rotation median | 0.71 deg | 0.64 deg | <= 0.83 deg | PASS |
| | | scale error | +0.12 % | -0.12 % | |x| <= 0.62 % | PASS |
| | | surface accuracy median | 0.45 mm | 0.47 mm | <= 0.61 mm | PASS |
| | | surface accuracy p90 | 1.24 mm | 1.25 mm | <= 1.62 mm | PASS |
| | | surface completeness median | 0.56 mm | 0.62 mm | <= 0.80 mm | PASS |
| | | F-score 1 mm | 0.771 | 0.743 | >= 0.713 | PASS |
| | | F-score 2 mm | 0.877 | 0.884 | >= 0.854 | PASS |
| | | best-fit accuracy median | 0.29 mm | 0.23 mm | <= 0.33 mm | PASS |
| `turn_a`, machine masks | FAIL | outcome: model, 150 / 150 views trusted | | | expected: model | FAIL |
| | | views trusted | 150 | 119 | >= 113 | PASS |
| | | pose ADD median | 1.43 mm | 1.51 mm | <= 1.96 mm | PASS |
| | | pose ADD p90 | 2.97 mm | 2.95 mm | <= 3.84 mm | PASS |
| | | pose rotation median | 0.50 deg | 0.53 deg | <= 0.69 deg | PASS |
| | | scale error | +0.02 % | +0.00 % | |x| <= 0.50 % | PASS |
| | | surface accuracy median | 0.54 mm | 0.39 mm | <= 0.51 mm | FAIL |
| | | surface accuracy p90 | 1.32 mm | 1.12 mm | <= 1.45 mm | PASS |
| | | surface completeness median | 0.92 mm | 0.86 mm | <= 1.12 mm | PASS |
| | | F-score 1 mm | 0.634 | 0.656 | >= 0.626 | PASS |
| | | F-score 2 mm | 0.761 | 0.749 | >= 0.719 | PASS |
| | | best-fit accuracy median | 0.31 mm | 0.26 mm | <= 0.36 mm | PASS |
| `fixture_smoke` (feature-poor, partial turn) | PASS | outcome: refused: The object could not be posed reliably: the depth sensor is a median 11 mm away from the reconstructed shape; the views show the object from only 13% of the directions around it and cannot vouch for each other | | | expected: refused | PASS |
| `fixture_a` (feature-poor, full turn) | FAIL | outcome: refused: Only 140 of 300 views agree on the object's outline; the camera poses are not trustworthy; expected a refusal that says 'could not be posed reliably' | | | expected: refused | FAIL |
| `fixture_b` (printed detail, full turn) | FAIL | outcome: model, 297 / 300 views trusted | | | expected: model | FAIL |
| | | views trusted | 297 | 264 | >= 250 | PASS |
| | | pose ADD median | 0.55 mm | 0.66 mm | <= 0.86 mm | PASS |
| | | pose ADD p90 | 2.61 mm | 2.70 mm | <= 3.50 mm | PASS |
| | | pose rotation median | 0.43 deg | 0.58 deg | <= 0.75 deg | PASS |
| | | scale error | +0.13 % | +0.14 % | |x| <= 0.64 % | PASS |
| | | surface accuracy median | 0.35 mm | 0.38 mm | <= 0.49 mm | PASS |
| | | surface accuracy p90 | 1.88 mm | 1.55 mm | <= 2.02 mm | PASS |
| | | surface completeness median | 0.40 mm | 0.44 mm | <= 0.57 mm | PASS |
| | | F-score 1 mm | 0.748 | 0.769 | >= 0.739 | PASS |
| | | F-score 2 mm | 0.884 | 0.920 | >= 0.890 | FAIL |
| | | best-fit accuracy median | 0.32 mm | 0.35 mm | <= 0.46 mm | PASS |
| `fixture_b_smoke` (printed detail, partial turn) | PASS | outcome: model, 105 / 120 views trusted | | | expected: model | PASS |
| | | views trusted | 105 | 87 | >= 82 | PASS |
| | | pose ADD median | 0.41 mm | 0.44 mm | <= 0.57 mm | PASS |
| | | pose ADD p90 | 0.94 mm | 0.87 mm | <= 1.14 mm | PASS |
| | | pose rotation median | 0.27 deg | 0.20 deg | <= 0.30 deg | PASS |
| | | scale error | +0.64 % | +0.71 % | |x| <= 1.21 % | PASS |
| | | surface accuracy median | 0.86 mm | 0.89 mm | <= 1.15 mm | PASS |
| | | surface accuracy p90 | 4.80 mm | 4.95 mm | <= 6.43 mm | PASS |
| | | surface completeness median | 1.42 mm | 1.28 mm | <= 1.67 mm | PASS |
| | | F-score 1 mm | 0.460 | 0.470 | >= 0.440 | PASS |
| | | F-score 2 mm | 0.683 | 0.699 | >= 0.669 | PASS |
| | | best-fit accuracy median | 0.74 mm | 0.69 mm | <= 0.90 mm | PASS |
| real duck vs 2026-11-09 reference | FAIL | outcome: model, 268 / 299 views trusted | | | expected: model | FAIL |
| | | views registered | 299 | 233 | >= 221 | PASS |
| | | views trusted | 268 | 215 | >= 204 | PASS |
| | | trusted outline IoU median | 0.968 | 0.953 | >= 0.923 | PASS |
| | | model outline IoU median | 0.967 | 0.930 | >= 0.900 | PASS |
| | | stereo-measured vertices | 0.162 | 0.153 | >= 0.123 | PASS |
| | | size vs reference | +1.30 % | -1.41 % | |x| <= 1.91 % | PASS |
| | | model to reference median | 0.92 mm | 0.82 mm | <= 1.06 mm | PASS |
| | | model to reference p90 | 4.67 mm | 3.68 mm | <= 4.78 mm | PASS |
| | | reference to model median | 0.70 mm | 0.69 mm | <= 0.90 mm | PASS |
| | | reference to model p90 | 2.79 mm | 2.23 mm | <= 2.90 mm | PASS |
| | | F-score 2 mm vs reference | 0.779 | 0.834 | >= 0.804 | FAIL |
| real standing duck (`cap8`), posed from the scene | FAIL | outcome: model, 297 / 297 views trusted | | | expected: model | FAIL |
| | | views registered | 297 | 243 | >= 230 | PASS |
| | | views trusted | 297 | 241 | >= 228 | PASS |
| | | trusted outline IoU median | 0.992 | 0.956 | >= 0.926 | PASS |
| | | model outline IoU median | 0.990 | 0.997 | >= 0.967 | PASS |
| | | stereo-measured vertices | 0.380 | 0.000 | >= 0.000 | PASS |
| | | size vs reference | -1.12 % | -0.38 % | |x| <= 0.88 % | FAIL |
| | | model to reference median | 1.65 mm | 0.47 mm | <= 0.60 mm | FAIL |
| | | model to reference p90 | 4.07 mm | 1.70 mm | <= 2.21 mm | FAIL |
| | | reference to model median | 1.17 mm | 0.53 mm | <= 0.68 mm | FAIL |
| | | reference to model p90 | 3.41 mm | 2.76 mm | <= 3.58 mm | PASS |
| | | F-score 2 mm vs reference | 0.646 | 0.893 | >= 0.863 | FAIL |
| real standing duck, second recording (held out) | FAIL | outcome: model, 283 / 287 views trusted | | | expected: model | FAIL |
| | | views registered | 287 | 238 | >= 226 | PASS |
| | | views trusted | 283 | 230 | >= 218 | PASS |
| | | trusted outline IoU median | 0.986 | 0.954 | >= 0.924 | PASS |
| | | model outline IoU median | 0.987 | 0.999 | >= 0.969 | PASS |
| | | stereo-measured vertices | 0.337 | 0.000 | >= 0.000 | PASS |
| | | size vs reference | +0.28 % | -0.51 % | |x| <= 1.01 % | PASS |
| | | model to reference median | 1.54 mm | 0.50 mm | <= 0.65 mm | FAIL |
| | | model to reference p90 | 3.84 mm | 1.60 mm | <= 2.08 mm | FAIL |
| | | reference to model median | 1.17 mm | 0.55 mm | <= 0.72 mm | FAIL |
| | | reference to model p90 | 3.29 mm | 2.59 mm | <= 3.37 mm | PASS |
| | | F-score 2 mm vs reference | 0.673 | 0.899 | >= 0.869 | FAIL |

- fixture_smoke: model.glb of 2026-11-10 17:59 was not written by the checked run (left by an earlier run in this folder) and does not count
