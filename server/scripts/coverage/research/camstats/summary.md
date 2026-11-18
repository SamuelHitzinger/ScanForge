# Camera behaviour in real scan recordings (7 rear-LiDAR jobs on disk, iPhone17,2, iOS 26.6.2)

Stats over the scan phase after the exposure lock (t_rgb >= locks.t_locked, inside the "scan" phase). ISO = observed_iso (device readback, float) if recorded, else per-frame `iso`; exposure = sample EXIF.

| job | date | build | workflow | exposure policy | res | scan frames | exposure s med (p10-p90) | ISO med (p10-p90) | ISO at lock | fps / drops | thermal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20261031-012757-6ba849 | 2026-10-31 | 12 | n/a | fixed30ms(b12) | 1920x1440 | 1799 | 0.03001 (0.03001-0.03001) | 188 (188-188) | 194 | 29.97 / 3 | 0 |
| 20261101-012908-c52ec0 | 2026-11-01 | 12 | n/a | fixed30ms(b12) | 1920x1440 | 1800 | 0.03001 (0.03001-0.03001) | 178 (178-178) | 181 | 30.01 / 0 | 0 |
| 20261102-001924-a12e1a | 2026-11-01 | 12 | n/a | fixed30ms(b12) | 1920x1440 | 1800 | 0.03001 (0.03001-0.03001) | 120 (120-120) | 120 | 30.01 / 0 | 0 |
| 20261108-022514-56473b | 2026-11-08 | 16 | in_hand | cap8 | 1920x1440 | 1800 | 0.00800 (0.00800-0.00800) | 719 (719-719) | 719 | 30.01 / 0 | 0 |
| 20261111-232015-9632bf | 2026-11-11 | 24 | in_hand | legacy | 1920x1440 | 1800 | 0.03030 (0.03030-0.03030) | 179 (179-179) | 179 | 30.01 / 0 | 0 |
| 20261112-220806-1f903a | 2026-11-12 | 24 | static | cap8 | 1920x1440 | 1800 | 0.00800 (0.00800-0.00800) | 935 (935-935) | 935 | 30.01 / 0 | 0 |
| 20261112-221207-2a4ad0 | 2026-11-12 | 24 | in_hand | cap8 | 1920x1440 | 1800 | 0.00800 (0.00800-0.00800) | 701 (701-701) | 701 | 30.01 / 0 | 0 |

| job | exposure const? | ISO const? | lens_position | lens const? | fx median px | fx range px | fx const? | corr(fx, lens) in scan | WB gains at lock | WB range (R,B) after lock |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261031-012757-6ba849 | const (range 0) | const (range 0) | 0.003922 | const (range 0) | 1420.61 | 1419.61-1421.04 | VARIES (range 1.432) | - | None | not recorded |
| 20261101-012908-c52ec0 | const (range 0) | const (range 0) | 0.2784 | const (range 0) | 1405.36 | 1403.94-1406.25 | VARIES (range 2.314) | - | None | not recorded |
| 20261102-001924-a12e1a | const (range 0) | const (range 0) | 0.4627 | const (range 0) | 1378.59 | 1377.32-1379.57 | VARIES (range 2.251) | - | None | not recorded |
| 20261108-022514-56473b | const (range 0) | const (range 0) | 0.3098 | const (range 0) | 1400.87 | 1399.41-1401.81 | VARIES (range 2.403) | - | [1.3818359375, 1, 3.328857421875] | 0 |
| 20261111-232015-9632bf | const (range 0) | const (range 0) | 0.2078 | const (range 0) | 1415.40 | 1414.06-1416.22 | VARIES (range 2.165) | - | [1.414794921875, 1, 3.302734375] | 0 |
| 20261112-220806-1f903a | const (range 0) | const (range 0) | 0.3294 | const (range 0) | 1397.72 | 1396.50-1398.73 | VARIES (range 2.234) | - | [1.411376953125, 1, 3.298583984375] | 0 |
| 20261112-221207-2a4ad0 | const (range 0) | const (range 0) | 0.1216 | const (range 0) | 1420.84 | 1420.16-1421.32 | VARIES (range 1.152) | - | [1.39697265625, 1, 3.30126953125] | 0 |

| job | colour space | primaries / transfer / matrix / range | ROI luma code med (p5-p95) | dark frac mean (max) | bright frac mean (max) | target offset med | ROI depth m med (p5-p95) | min focus mm | ROI flow px/s med | exposure_warning frames | format max ISO | format min exp s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20261031-012757-6ba849 | - | - / - / - / - | - | - | - | - | - | - | - | 0 | - | - |
| 20261101-012908-c52ec0 | - | - / - / - / - | - | - | - | - | - | - | - | 0 | - | - |
| 20261102-001924-a12e1a | - | - / - / - / - | - | - | - | - | - | - | - | 0 | - | - |
| 20261108-022514-56473b | 0 | ITU_R_709_2 / ITU_R_709_2 / ITU_R_601_4 / full | 122 (96-151) | 0.0091 (0.061) | 0.0000 (0.001) | 0 | 0.25 (0.21-0.26) | 200 | 82.25 | 0 | 5184 | 1.4e-05 |
| 20261111-232015-9632bf | 0 | ITU_R_709_2 / ITU_R_709_2 / ITU_R_601_4 / full | 123 (90-144) | 0.0050 (0.028) | 0.0000 (0.000) | 0 | 0.27 (0.21-0.29) | 200 | 98.52 | 0 | 5184 | 1.4e-05 |
| 20261112-220806-1f903a | 0 | ITU_R_709_2 / ITU_R_709_2 / ITU_R_601_4 / full | 73 (54-93) | 0.0110 (0.087) | 0.0002 (0.003) | 0 | 0.24 (0.19-0.35) | 200 | 168.9 | 0 | 5184 | 1.4e-05 |
| 20261112-221207-2a4ad0 | 0 | ITU_R_709_2 / ITU_R_709_2 / ITU_R_601_4 / full | 117 (91-129) | 0.0127 (0.093) | 0.0001 (0.003) | 0 | 0.18 (0.14-0.24) | 200 | 118.7 | 0 | 5184 | 1.4e-05 |

## Headroom: ISO if the shutter is shortened (ISO x exposure held constant; ignores the ISO cap)

| job | ISO x exposure | ISO at 8 ms | ISO at 4 ms | ISO at 2 ms | 4 ms ISO as share of max ISO 5184 |
|---|---|---|---|---|---|
| 20261031-012757-6ba849 | 5.63 | 704 | 1408 | 2816 | 27% |
| 20261101-012908-c52ec0 | 5.35 | 669 | 1339 | 2677 | 26% |
| 20261102-001924-a12e1a | 3.59 | 449 | 898 | 1795 | 17% |
| 20261108-022514-56473b | 5.76 | 719 | 1439 | 2878 | 28% |
| 20261111-232015-9632bf | 5.43 | 679 | 1357 | 2714 | 26% |
| 20261112-220806-1f903a | 7.48 | 935 | 1871 | 3742 | 36% |
| 20261112-221207-2a4ad0 | 5.61 | 701 | 1402 | 2805 | 27% |

## fx vs lens (fx_extra.py output)
```
20261031-012757-6ba849 lock lens 0.0039 scan lens 0.0039 pre-lock lens range 0.0000-0.7294 pre fx range 1338.85-1421.03 pre corr(fx,lens) -0.98 | scan fx slope 0.65 px/min, corr(fx,gravity_z) 0.13, corr(fx,roi_z) nan, max frame step 0.798, n distinct fx 345
20261101-012908-c52ec0 lock lens 0.2784 scan lens 0.2784 pre-lock lens range 0.0000-0.9216 pre fx range 1310.09-1419.78 pre corr(fx,lens) -0.96 | scan fx slope 2.28 px/min, corr(fx,gravity_z) -0.29, corr(fx,roi_z) nan, max frame step 0.060, n distinct fx 485
20261102-001924-a12e1a lock lens 0.4627 scan lens 0.4627 pre-lock lens range 0.4431-0.4902 pre fx range 1373.21-1380.01 pre corr(fx,lens) -0.95 | scan fx slope 2.12 px/min, corr(fx,gravity_z) -0.43, corr(fx,roi_z) nan, max frame step 0.182, n distinct fx 534
20261108-022514-56473b lock lens 0.3137 scan lens 0.3098 pre-lock lens range 0.0000-0.4235 pre fx range 1289.78-1420.04 pre corr(fx,lens) -0.62 | scan fx slope 2.27 px/min, corr(fx,gravity_z) -0.88, corr(fx,roi_z) 0.16, max frame step 0.072, n distinct fx 493
20261111-232015-9632bf lock lens 0.2078 scan lens 0.2078 pre-lock lens range 0.0000-0.7922 pre fx range 1329.85-1421.73 pre corr(fx,lens) -0.97 | scan fx slope 2.03 px/min, corr(fx,gravity_z) -0.54, corr(fx,roi_z) 0.36, max frame step 0.101, n distinct fx 521
20261112-220806-1f903a lock lens 0.3294 scan lens 0.3294 pre-lock lens range 0.1569-0.3451 pre fx range 1290.25-1421.10 pre corr(fx,lens) -0.65 | scan fx slope 2.14 px/min, corr(fx,gravity_z) 0.65, corr(fx,roi_z) 0.62, max frame step 0.280, n distinct fx 657
20261112-221207-2a4ad0 lock lens 0.1216 scan lens 0.1216 pre-lock lens range 0.1098-0.6314 pre fx range 1352.85-1420.99 pre corr(fx,lens) -1.00 | scan fx slope 0.34 px/min, corr(fx,gravity_z) 0.13, corr(fx,roi_z) 0.13, max frame step 0.899, n distinct fx 231
```
Across recordings (locked lens -> median fx): 0.004->1420.6, 0.122->1420.8, 0.208->1415.4, 0.278->1405.4, 0.310->1400.9, 0.329->1397.7, 0.463->1378.6.
