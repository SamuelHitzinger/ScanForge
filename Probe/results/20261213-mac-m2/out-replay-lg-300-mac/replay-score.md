| Setting | Case | Pairs | Ref matches | Reproduced | Produced, not in ref | Keep/drop agrees | Score diff max / median | ms per call by size (calls) |
|---|---|---:|---:|---:|---:|---:|---|---|
| cpuAndGPU | duck | 300 | 19,392 | 99.02 % | 0.97 % | 100.0 % | 0.15 / 0.0023 | 256: 10 (9) / 384: 15 (140) / 512: 23 (129) / 768: 37 (22) |
| cpuAndGPU | fixture_b | 300 | 58,561 | 99.24 % | 0.79 % | 100.0 % | 0.23 / 0.0021 | 256: 26 (1) / 384: 16 (11) / 512: 23 (25) / 768: 37 (232) / 1024: 55 (31) |
| cpuAndGPU | syn_turn_a | 300 | 19,178 | 99.26 % | 0.67 % | 100.0 % | 0.18 / 0.0023 | 256: 12 (238) / 384: 16 (62) |
| cpuAndNeuralEngine | duck | 300 | 19,392 | 97.56 % | 2.54 % | 99.7 % | 0.24 / 0.0052 | 256: 5 (9) / 384: 10 (140) / 512: 18 (129) / 768: 35 (22) |
| cpuAndNeuralEngine | fixture_b | 300 | 58,561 | 98.31 % | 1.74 % | 99.0 % | 0.35 / 0.0046 | 256: 9 (1) / 384: 10 (11) / 512: 18 (25) / 768: 35 (232) / 1024: 61 (31) |
| cpuAndNeuralEngine | syn_turn_a | 300 | 19,178 | 98.52 % | 1.64 % | 99.0 % | 0.33 / 0.0054 | 256: 5 (238) / 384: 10 (62) |

Pairs on the other side of the 15-match rule (setting, case, pair index, reference matches, matches here):
- cpuAndNeuralEngine, duck, pair 1847: reference 13, here 15
- cpuAndNeuralEngine, fixture_b, pair 40: reference 13, here 16
- cpuAndNeuralEngine, fixture_b, pair 1446: reference 15, here 14
- cpuAndNeuralEngine, fixture_b, pair 1562: reference 15, here 14
- cpuAndNeuralEngine, syn_turn_a, pair 83: reference 16, here 14
- cpuAndNeuralEngine, syn_turn_a, pair 298: reference 15, here 14
- cpuAndNeuralEngine, syn_turn_a, pair 592: reference 15, here 13
