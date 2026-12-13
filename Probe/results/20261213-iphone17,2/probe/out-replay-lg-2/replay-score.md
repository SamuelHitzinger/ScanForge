| Setting | Case | Pairs | Ref matches | Reproduced | Produced, not in ref | Keep/drop agrees | Score diff max / median | ms per call by size (calls) |
|---|---|---:|---:|---:|---:|---:|---|---|
| cpuAndGPU | duck | 40 | 2,336 | 99.06 % | 1.15 % | 100.0 % | 0.078 / 0.0022 | 256: 13 (2) / 512: 27 (33) / 1024: 61 (5) |
| cpuAndGPU | fixture_b | 40 | 8,680 | 99.08 % | 0.96 % | 100.0 % | 0.14 / 0.0024 | 512: 30 (5) / 1024: 64 (35) |
| cpuAndGPU | syn_turn_a | 40 | 2,666 | 99.06 % | 0.86 % | 97.5 % | 0.1 / 0.0024 | 256: 14 (27) / 512: 27 (13) |
| cpuAndNeuralEngine | duck | 40 | 2,336 | 97.69 % | 3.26 % | 100.0 % | 0.16 / 0.005 | 256: 5 (2) / 512: 16 (33) / 1024: 59 (5) |
| cpuAndNeuralEngine | fixture_b | 40 | 8,680 | 98.26 % | 1.56 % | 100.0 % | 0.3 / 0.005 | 512: 16 (5) / 1024: 59 (35) |
| cpuAndNeuralEngine | syn_turn_a | 40 | 2,666 | 98.46 % | 1.61 % | 97.5 % | 0.38 / 0.0057 | 256: 4 (27) / 512: 16 (13) |
