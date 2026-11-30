#!/bin/bash
# Make onnxruntime-gpu find CUDA 11 / cuDNN 8 so benchmark_laptop.py runs on the GPU.
# Usage (must be SOURCED so the LD_LIBRARY_PATH change stays in this terminal):
#     source fix_ort_gpu.sh
#     python benchmark_laptop.py

_TEST_MODEL=${1:-models_onnx/qanet_v2_B_kd_tce_cos.onnx}

_ort_gpu_ok() {
python - "$_TEST_MODEL" <<'PY' 2>/dev/null
import sys, onnxruntime as ort
s = ort.InferenceSession(sys.argv[1], providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
sys.exit(0 if s.get_providers()[0] == 'CUDAExecutionProvider' else 1)
PY
}

echo "== python: $(python --version 2>&1) | onnxruntime: $(python -c 'import onnxruntime as o; print(o.__version__, o.get_device())' 2>&1)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/== GPU: /'
if [ ! -f "$_TEST_MODEL" ]; then echo "!! test model $_TEST_MODEL not found (run from egs/speechcommands)"; return 1 2>/dev/null || exit 1; fi

if _ort_gpu_ok; then echo "OK: onnxruntime already runs on the GPU."; return 0 2>/dev/null || exit 0; fi

# --- Step 1: reuse the CUDA/cuDNN libraries shipped inside PyTorch ---
_TORCH_LIB=$(python -c "import torch,os; print(os.path.join(os.path.dirname(torch.__file__),'lib'))" 2>/dev/null)
if [ -n "$_TORCH_LIB" ] && ls "$_TORCH_LIB"/libcudnn.so.8* >/dev/null 2>&1; then
  echo "-> step 1: using cuDNN 8 from PyTorch ($_TORCH_LIB)"
  export LD_LIBRARY_PATH="$_TORCH_LIB:$LD_LIBRARY_PATH"
  if _ort_gpu_ok; then echo "OK: GPU active (step 1)."; echo "   (new terminal? run again: source fix_ort_gpu.sh)"; return 0 2>/dev/null || exit 0; fi
fi

# --- Step 2: install CUDA 11 + cuDNN 8 runtime wheels into this env ---
echo "-> step 2: installing CUDA 11 / cuDNN 8 runtime wheels (pip)..."
pip install -q "nvidia-cudnn-cu11==8.*" nvidia-cublas-cu11 nvidia-cuda-runtime-cu11 nvidia-cufft-cu11 nvidia-curand-cu11 nvidia-cuda-nvrtc-cu11
_NV_LIBS=$(python -c "import nvidia,glob,os; print(':'.join(d for p in nvidia.__path__ for d in glob.glob(os.path.join(p,'*','lib'))))" 2>/dev/null)
export LD_LIBRARY_PATH="$_NV_LIBS:$LD_LIBRARY_PATH"
if _ort_gpu_ok; then echo "OK: GPU active (step 2)."; echo "   (new terminal? run again: source fix_ort_gpu.sh)"; return 0 2>/dev/null || exit 0; fi

echo "!! Still not on the GPU. Details:"
python - "$_TEST_MODEL" <<'PY'
import sys, onnxruntime as ort
s = ort.InferenceSession(sys.argv[1], providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
print("active providers:", s.get_providers())
PY
return 1 2>/dev/null || exit 1
