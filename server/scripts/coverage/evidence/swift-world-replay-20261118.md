# Swift world-tracker replay, 2026-11-18

The experimental stationarity tracker **failed** the real-recording loss gate. The first attempt
at replay exposed a separate synchronization defect. On cap8 the depth timestamp consistently
identified the preceding RGB frame, about 33 ms older than the RGB timestamp on the callback.
After pairing by timestamp with admitted RGB history, all sampled pairs in the three runs below
have zero recorded RGB/depth timestamp delta. All have their actual inline depth calibration.
No calibration was filled from another frame.

Reproduced with [the Swift replay harness](../swift/README.md), Swift 6.0.3 on WSL with scalar SIMD
equivalents. It exercises the app's geometry and calibration with recorded sensor inputs. These
are neither iPhone performance measurements nor an end-to-end recording/device test.

| Recording | Job | Scan depth callbacks | Paired samples | Tracked | Longest sampled loss |
|---|---|---:|---:|---:|---:|
| cap8 | `20261110-192619-9ed4c1` | 1,721 | 573 | 3 | 37.37 s |
| baseline | `20261111-100744-8e6670` | 1,633 | 544 | 1 | 53.24 s |
| scan1 | `20261112-220806-1f903a` | 1,771 | 590 | 1 | 55.18 s |

The synthetic regression passes a rotated, translating three-plane corner and rejects a clean
wall, a noisy wall at 35 cm, and a noisy tilted wall at 2.6 m. It also checks freeze through a
gap, two confirmed same-map registrations to resume, and independent physical centres for each
new grade. The recovered translation error in this ideal scene was about 0.031 mm for combined
8/6/4 mm translation and 1.43° yaw. This checks the conventions and solver on known geometry.

The early cap8 fits after bootstrap had 86–95% inliers and 1.6–3.2 mm residuals. Their global
translation eigenvalue ratios were above 0.02. Regional ratios of 0.0041–0.0057 fell below the
0.006 gate. After this initial loss, recovery often required returning closer to the last trusted
view. A low residual alone provides little information about translation along a surface.

An exploratory local change replaced most of the regional gate with a 7 mm minimum standard
deviation perpendicular to the best-fit plane of matched source points. It kept the 0.02 global
normal eigenvalue ratio and a 0.0001 regional floor. Pose comparisons use the trusted PC
registration and fit rotation and translation at fixed scale. These observations describe the
diagnostic only. The production gates were kept because the alternative still failed on two cases.

| Recording | Diagnostic tracked | Trusted comparisons and time span | Position p90 | Rotation median | Endpoint displacement error |
|---|---:|---:|---:|---:|---:|
| cap8 | 573 / 573 | 72, 58.4 s | 4.16 cm | 3.78° | 0.82 cm |
| baseline | 225 / 544 | 28, 22.6 s | 3.88 cm | 4.35° | 1.01 cm |
| scan1 | 586 / 590 | 84, 57.0 s | 9.36 cm | 3.25° | 3.44 cm |

Baseline's aligned figures cover only the first part of the scan. Scan1's path had many valid
registrations but exceeded the 5 cm p90 gate. Neither trajectory agreement nor pose support
certifies centimetre-scale surface revisits or reconstruction completeness.
