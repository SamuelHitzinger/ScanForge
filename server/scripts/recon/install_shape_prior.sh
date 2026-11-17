#!/bin/bash
# Install the reconstruction's shape prior (Hunyuan3D-Omni, recon/prior.py) into its own environment.
#
#   bash server/scripts/recon/install_shape_prior.sh [ROOT]
#
# ROOT defaults to $SCANFORGE_SHAPE_PRIOR_ROOT, else ~/ScanForgeServer/models/shape-prior. Layout:
#   ROOT/venv              Python 3.12, torch 2.14.1+cu130 and the model's dependencies (versions of the 2026-11-17 study)
#   ROOT/Hunyuan3D-Omni    the authors' code at the commit the study ran
#   ROOT/weights/tencent/Hunyuan3D-Omni   model (non-EMA, 12 GB), VAE, configs: loaded as a local path
#   ROOT/hf                HF_HOME with facebook/dinov2-large (the image encoder)
# Needs uv, git and about 17 GB of disk; the server's own environment is not touched. Re-running skips what exists.
set -euo pipefail
ROOT="${1:-${SCANFORGE_SHAPE_PRIOR_ROOT:-$HOME/ScanForgeServer/models/shape-prior}}"
COMMIT=4d47c0cc2bd0c4281963a7314ab330a5af36bfa8
mkdir -p "$ROOT"
cd "$ROOT"
export UV_LINK_MODE=hardlink
if [ ! -d venv ]; then uv venv -q --python 3.12 venv; fi
PY=venv/Scripts/python.exe; [ -f "$PY" ] || PY=venv/bin/python
uv pip install -q --python "$PY" torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
uv pip install -q --python "$PY" transformers==4.46.3 diffusers==0.30.0 accelerate==1.16.0 timm==1.0.31 torchdiffeq==0.2.5 \
  einops==0.8.2 omegaconf==2.4.0 pyyaml==6.0.3 numpy==1.26.4 scipy==1.17.1 opencv-python==4.11.0.86 scikit-image==0.26.0 \
  trimesh==5.2.1 pymeshlab==2025.7.post1 pygltflib==1.16.5 tqdm==4.70.1 huggingface-hub==0.36.2 safetensors==0.8.0 \
  pillow==13.0.0 pytorch-lightning==2.5.6 peft==0.21.3
if [ ! -d Hunyuan3D-Omni ]; then
  git clone -q https://github.com/Tencent-Hunyuan/Hunyuan3D-Omni.git
  git -C Hunyuan3D-Omni checkout -q "$COMMIT"
fi
HF_HOME="$ROOT/hf" "$PY" - "$ROOT" <<'EOF'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
root = Path(sys.argv[1])
snapshot_download("tencent/Hunyuan3D-Omni", local_dir=str(root / "weights" / "tencent" / "Hunyuan3D-Omni"),
                  allow_patterns=["*.json", "*.txt", "model/pytorch_model.bin", "vae/*", "cond_encoder/*",
                                  "image_processor/*", "scheduler/*"])
snapshot_download("facebook/dinov2-large", allow_patterns=["*.json", "*.safetensors"])
print("weights ready")
EOF
"$PY" -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('shape prior installed in', '$ROOT')"
