| Setting | Case | Pairs | Ref matches | Reproduced | Produced, not in ref | Keep/drop agrees | Score diff max / median | ms per call by size (calls) |
|---|---|---:|---:|---:|---:|---:|---|---|
| cpuAndGPU | duck | 300 | 19,392 | 99.02 % | 0.88 % | 100.0 % | 0.11 / 0.0022 | 256: 13 (9) / 384: 20 (140) / 512: 29 (129) / 768: 45 (22) |
| cpuAndGPU | fixture_b | 300 | 58,561 | 99.26 % | 0.75 % | 100.0 % | 0.29 / 0.0021 | 256: 18 (1) / 384: 24 (11) / 512: 31 (25) / 768: 48 (232) / 1024: 71 (31) |
| cpuAndGPU | syn_turn_a | 300 | 19,178 | 99.30 % | 0.79 % | 99.7 % | 0.17 / 0.0023 | 256: 16 (238) / 384: 22 (62) |
| cpuAndNeuralEngine | duck | 300 | 19,392 | 97.59 % | 2.26 % | 99.3 % | 0.22 / 0.0053 | 256: 5 (9) / 384: 9 (140) / 512: 17 (129) / 768: 32 (22) |
| cpuAndNeuralEngine | fixture_b | 300 | 58,561 | 98.28 % | 1.87 % | 99.0 % | 0.38 / 0.0046 | 256: 9 (1) / 384: 12 (11) / 512: 20 (25) / 768: 36 (232) / 1024: 68 (31) |
| cpuAndNeuralEngine | syn_turn_a | 300 | 19,178 | 98.49 % | 1.54 % | 99.0 % | 0.4 / 0.0054 | 256: 6 (238) / 384: 10 (62) |

Pairs on the other side of the 15-match rule (setting, case, pair index, reference matches, matches here):
- cpuAndGPU, syn_turn_a, pair 253: reference 14, here 15
- cpuAndNeuralEngine, duck, pair 1258: reference 14, here 15
- cpuAndNeuralEngine, duck, pair 1635: reference 14, here 15
- cpuAndNeuralEngine, fixture_b, pair 40: reference 13, here 16
- cpuAndNeuralEngine, fixture_b, pair 1446: reference 15, here 14
- cpuAndNeuralEngine, fixture_b, pair 1562: reference 15, here 14
- cpuAndNeuralEngine, syn_turn_a, pair 83: reference 16, here 14
- cpuAndNeuralEngine, syn_turn_a, pair 298: reference 15, here 14
- cpuAndNeuralEngine, syn_turn_a, pair 592: reference 15, here 13
