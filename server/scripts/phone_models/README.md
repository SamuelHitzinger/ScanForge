# Phone models: LightGlue for Core ML, test data

Scripts for the on-device pipeline plan (`docs/IPHONE-PIPELINE-PLAN.md`). Outputs go to a folder outside
the repo.

| Script | What it does | Runs on |
|---|---|---|
| `export_testset.py` | Features, pair list, reference matches and COLMAP's stored matches of one solve, as one binary file with a JSON manifest (per array: name, dtype, shape, byte offset; little-endian, 16-byte aligned) | PC (CUDA) |
| `screen_matches.py` | Matches a pair list in single or half precision into a copy of a COLMAP database, for a solve comparison | PC (CUDA) |
| `lightglue_export.py` | The network as converted: cut before the final assignment, masks added, rotary cos/sin as inputs; `prepare` and `postprocess` for the host | anywhere |
| `convert_lightglue.py` | Core ML packages (iOS 18, single and half precision; fixed shapes and enumerated shapes per batch size) | Linux, macOS |
| `package_models.py` | One stored ZIP per package and `MANIFEST.json` | anywhere |

Interface of the packages: `LIGHTGLUE_CONTRACT.md`.

Conversion environment (coremltools has no Windows wheel; WSL works): Python 3.12, torch 2.7.0,
coremltools 9.0, numpy 1.26.4.

```
python convert_lightglue.py --onnx <...-aliked-lightglue.onnx> --out <dir>    # about 1 minute
python package_models.py <dir>
```

Not done: the packages have not been compared with PyTorch on a Core ML runtime (no fixture, no check
script, no CI job yet). Until that is done their matches are unverified; timing them does not need it.
