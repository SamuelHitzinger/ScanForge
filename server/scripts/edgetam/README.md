# EdgeTAM conversion and delivery

This directory deliberately separates the **source conversion actually reproduced**
from the **four-model video port used by the phone**. Neither has been executed on an
Apple runtime in this task. No iPhone FPS or thermal result is claimed.

## Reproduce in WSL Ubuntu (no system packages)

```bash
python3 -m venv ~/scanforge-edgetam/venv
~/scanforge-edgetam/venv/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
~/scanforge-edgetam/venv/bin/pip install coremltools==9.0 numpy==1.26.4 hydra-core==1.3.2 timm==1.0.15 iopath==0.1.10 huggingface_hub==0.28.1
~/scanforge-edgetam/venv/bin/python /mnt/c/Users/samue/ScanForge/server/scripts/edgetam/convert.py --work ~/scanforge-edgetam
```

`convert.py` pins the official source revision and checkpoint, verifies its SHA-256,
and invokes the official Core ML exporter. Results and the actual log are under the
work directory. An initial attempt failed loading the backbone with:

```
Failed to load EdgeTAM model: Error in call to target 'sam2.modeling.backbones.timm.TimmBackbone':
RuntimeError('Hugging Face hub model specified but package not installed. Run `pip install huggingface_hub`.')
full_key: model.image_encoder.trunk
```

Pinning huggingface_hub to 0.28.1 resolved the timm integration. Conversion subsequently
completed, and completed again through `convert.py`. The first failed log was overwritten
by the successful retry; the error above is transcribed from the command output.

Actual source-converted packages (`evidence/conversion_result.json`, archived in tag `archive/pre-cleanup-2026-11-30`):

| Package | Bytes |
|---|---:|
| edgetam_image_encoder.mlpackage | 10,025,550 |
| edgetam_prompt_encoder.mlpackage | 2,131,796 |
| edgetam_mask_decoder.mlpackage | 10,319,512 |

The upstream three-model exporter does **not** export video memory. These three packages
are retained in `~/scanforge-edgetam/converted/`, not installed into the phone's four-model
cache. Missing `libcoremlpython` warnings are expected on Linux: conversion/serialization
worked; Core ML inference, numerical parity and device compilation were not tested.

## Install the licensed community video port

[AhmadYarAI/EdgeTAM-CoreML-Video](https://huggingface.co/AhmadYarAI/EdgeTAM-CoreML-Video)
is Apache-2.0, including its converted object-form models. Its README reports a 10 FPS
demo and recommends `.cpuAndGPU`; these are the author's results, not ours. Original
[EdgeTAM](https://github.com/facebookresearch/EdgeTAM) is also Apache-2.0. The public
community repository contains binaries and an interface description, not conversion
source for its video-memory split. We reuse that pinned split instead of pretending the
upstream three-image-model export tracks video.

```bash
~/scanforge-edgetam/venv/bin/python /mnt/c/Users/samue/ScanForge/server/scripts/edgetam/fetch_community.py --output /mnt/c/Users/samue/ScanForgeServer/data/models
~/scanforge-edgetam/venv/bin/python /mnt/c/Users/samue/ScanForge/server/scripts/edgetam/verify_downloads.py /mnt/c/Users/samue/ScanForgeServer/data/models
~/scanforge-edgetam/venv/bin/python /mnt/c/Users/samue/ScanForge/server/scripts/edgetam/inspect_contract.py /mnt/c/Users/samue/ScanForgeServer/data/models /mnt/c/Users/samue/ScanForge/server/scripts/edgetam/edgetam_contract.json
```

The fetcher pins revision `6bfdd4765e42508c7707566fff52e65add8b8e3a`, checks remote
lengths and LFS SHA-256 values, records local hashes, and copies LICENSE/NOTICE into
each package so downloads preserve attribution. Integrity verification checks every
download against that inventory and verifies package manifest references. Installed at
`C:\Users\samue\ScanForgeServer\data\models\` (default SCANFORGE_HOME):

| Runtime package | Bytes including LICENSE/NOTICE |
|---|---:|
| EdgeTAMVideoImageEncoder.mlpackage | 10,038,441 |
| EdgeTAMVideoInitializer.mlpackage | 13,113,794 |
| EdgeTAMVideoMemoryEncoder.mlpackage | 4,002,703 |
| EdgeTAMVideoPropagator.mlpackage | 27,622,664 |

`GET /api/models` lists safe complete packages, byte sizes and a deterministic tree
revision (SHA-256 over sorted relative path + NUL + file contents). `GET /api/models/{name}`
returns a ZIP_STORED archive with local-header sizes and CRCs, no data descriptors/Zip64.
Both use the app's existing bearer/cookie authentication middleware. Temporary server
archives are removed after response completion. Paths, symlinks and Windows reparse
points are rejected. The Swift reader accepts only this bounded subset of ZIP, verifies
CRC and the advertised tree revision, compiles off the main actor, and publishes the
installed marker only when all four models are cached.

## Contract

`edgetam_contract.json` is extracted from actual model protobufs, including all names,
shapes, dtypes and prompt shape ranges. The image is native, unmirrored RGB8, stretched
to 1024 squared; normalization is embedded in the graph. The prompt converts pixel-edge
native_norm into pixel-center indices: clamp(1024*p - 0.5, 0, 1023). Mask logits are
256 squared, thresholded at zero and sampled nearest in native_norm. Masks never enter
the recording bundle.

All non-image tensors are FLOAT16 except INT32 point labels. The main feature shapes
are 1x256x64x64 (raw and initial), 1x32x256x256 and 1x64x128x128 (high resolution).
The initializer produces mask logits, high-resolution logits, IoU, object score and a
1x256 pointer. Memory has one immutable conditioning frame plus six accepted recent
frames, 512x64 tokens per frame; temporal positions are 7x64. The pointer bank holds
the conditioning pointer plus fifteen recent pointers. Propagator inputs include:

- spatial_bank and spatial_positions: 1x7x512x64
- pointer_bank: 1x16x256
- attention_bias: 1x1x1x3648 (zero occupied; -10000 padding)
- rotary_weight: 1x1792 (256 spatial rotary tokens per slot)

Conditioning memory adds temporal_positions[6]; recent frames are right-aligned in
slots 1...6, oldest first, and add temporal_positions[6-slot]. Pointers are seed first,
then newest first. Rejected masks do not update memory. Swift orchestration is based
on the actual model interface and upstream SAM2 memory rules but still needs sequential
PyTorch/Core ML/device parity validation. It is not claimed validated by the author's
separate demonstration.

## Installed environment and removal

No apt, system Python, Docker images, Swift compiler, or Windows server-venv packages
were installed. The existing Ubuntu distro was started. Main packages installed into
`/home/samue/scanforge-edgetam/venv`: torch 2.6.0+cpu, torchvision 0.21.0+cpu,
coremltools (initially 8.3, upgraded to 9.0), numpy 1.26.4, hydra-core 1.3.2,
timm 1.0.15, iopath 0.1.10, huggingface-hub 0.28.1, and their dependencies.
Tree-sitter 0.25.2 and tree-sitter-swift 0.7.4 were added for syntax-only checking.
The complete exact inventory is `evidence/installed.txt` (archived); local, untracked install
logs were written under `logs/`, not the historical `evidence/` folder.

The isolated directory is approximately 1.5 GB, including source archive/extraction,
checkpoint, packages, venv, logs and the rerun's HF cache. The initial run also populated
`/home/samue/.cache/huggingface/hub/models--timm--repvit_m1.dist_in1k` (~22 MB) and pip
wrote into the pre-existing shared `~/.cache/pip` cache. Do not delete that entire shared
cache as task cleanup; its pre-existing contents were not inventoried.

To remove the isolated environment after checking the literal path:

```bash
realpath /home/samue/scanforge-edgetam
rm -rf -- /home/samue/scanforge-edgetam
```

The initial RepViT HF cache can separately be removed by its exact directory if no
other workload needs it. Downloaded runtime packages live outside the checkout; remove
only the four `EdgeTAMVideo*.mlpackage` directories and this fetcher's
`community_provenance.json`, LICENSE, NOTICE and README.md from the model directory if
uninstalling these assets. Preserve any other models. On-phone cache is under app
Application Support/EdgeTAM-v1; deleting the app removes it.

See the archived `IMPLEMENTATION-REPORT.md` (tag `archive/pre-cleanup-2026-11-30`) for integration boundaries, compile risks and device gates.
