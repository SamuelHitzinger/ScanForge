# Benchmark scope in v2

Runtime benchmark directories and outputs are retained. The four retired v1 pipeline
entry points are archived byte-for-byte under docs/archive/v1-benchmarks/. This folder
retains other saved-data and synthetic diagnostic sources; the active v2 stage/API
checks are server/tests/test_v2_pipeline.py and test_v2_provenance.py.

`make_print_models.py` builds the 20 printable benchmark objects (STL to print, reference
mesh to score a scan against, manifest of true dimensions); see docs/PRINT-BENCHMARK.md.
