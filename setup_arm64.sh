#!/bin/bash
# One-shot environment setup for NVIDIA DGX Spark / ASUS Ascent GX10 (aarch64, CUDA 13).
# Usage: bash setup_arm64.sh   (creates ./venv-qanet)
set -e
cd "$(dirname "$0")"
python3 -m venv venv-qanet
source venv-qanet/bin/activate
pip install --upgrade pip wheel setuptools
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-arm64.txt
python - <<PY
import torch, torchaudio, timm, soundfile
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| GPU available:", torch.cuda.is_available())
if torch.cuda.is_available(): print("device:", torch.cuda.get_device_name(0))
print("torchaudio", torchaudio.__version__, "| timm", timm.__version__)
PY
echo "Done. Activate with: source venv-qanet/bin/activate"
