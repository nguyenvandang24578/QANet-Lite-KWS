# QANet-Lite — Quad-Axial Lightweight Attention Network for Keyword Spotting

[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-EE4C2C.svg)]()

An ultra-lightweight CNN with attention mechanisms for Keyword Spotting (KWS) on edge devices. QANet-Lite combines multi-axial feature extraction with Knowledge Distillation from an AST (Audio Spectrogram Transformer) teacher to achieve **95.69% accuracy** on Google Speech Commands V2 with only **0.16M parameters (0.64 MB)**, a footprint suitable for real-time deployment on NVIDIA Jetson Nano.

## Architecture

![QANet-Lite v2 Architecture](img/architecture_v2_redesign.svg)

### Core Modules

**QuadAxialBlock** — 4 parallel branches with dynamic weighted fusion:

| Branch | Operation | Purpose |
|--------|-----------|---------|
| Local | Depthwise Separable Conv 3×3 | Capture local spectrogram patterns |
| Time | Conv 1×3 | Temporal feature extraction |
| Frequency | Conv 3×1 | Frequency-band feature extraction |
| Channel | CAM (Channel Attention Module) + 1×1 Conv | Channel-wise recalibration |

A learned **softmax router** dynamically weights and fuses the 4 branches per sample.

**CrossAxisDownsample** — Spatial reduction with cross-axis interaction:
- Depthwise Separable Conv with stride=2 for downsampling
- Cross-modulation between Time ↔ Frequency axes via gating

### Network Stages

```
Input (B, 1, 128, 128) — Mel-Spectrogram
    ├── Stage 1: QuadAxialBlock(1→32)   + CrossAxisDownsample(32→32)    → (B, 32, 64, 64)
    ├── Stage 2: QuadAxialBlock(32→64)  + CrossAxisDownsample(64→64)    → (B, 64, 32, 32)
    ├── Stage 3: QuadAxialBlock(64→96)  + CrossAxisDownsample(96→96)    → (B, 96, 16, 16)
    └── Head: AdaptiveAvgPool → Dropout(0.3) → Linear(96→35)
```

### Knowledge Distillation

| Component | Config |
|-----------|--------|
| Teacher | AST (base384, ~87M params) |
| Alpha | 0.5 |
| Temperature | 3.0 |
| Loss | `(1-α) × CE(student, labels) + α × KL(student/T, teacher/T) × T²` |

## QANet-Lite v2

`src/models/qanet_v2.py` — a revised version that keeps the same design
(AST → student KD) built from two blocks:

- **Dynamic Axial Fusion Block (DAFB)** — Local / Time / Freq / CAM branches
  fused by an input-dependent softmax router (`QuadAxialBlock` in v1).
- **Axis-Interactive Downsample (AID)** — stride-2 reduction with cross-axis
  time ↔ frequency gating (`CrossAxisDownsample` in v1).

| | v1 (`my_cnn`) | v2 (`qanet_v2`) |
|---|---|---|
| Axis convention | Time/Freq kernels attached to the wrong names | Input `(B, 1, T, F)`; Time = `kt×1`, Freq = `1×kf` |
| Time / Freq branches | Full conv `1×3` / `3×1` | Depthwise-separable, `5×1` / `1×3` |
| Stage-1 input | Raw 1-channel spectrogram, 128×128 | Conv stem 1→16, **stride 2** (64×64; router/CAM see 16 channels) |
| Ablations | Separate hand-written classes | One block, `branches=` argument |
| Params / FLOPs | 0.160 M / 0.40 G | 0.131 M / 0.09 G |
| Jetson Nano latency / power (ONNX Runtime, CUDA EP) | 24.2 ms / 6.08 W | 9.8 ms / 6.03 W |

Train everything (scratch, KD, 4 KD ablations × 3 seeds) and summarise:

```bash
cd egs/speechcommands
bash run_v2_all.sh          # or: bash run_v2.sh qanet_v2 True 0
python3 summarize_v2.py
```

## Repository Structure

```text
├── src/                            # Core source code
│   ├── models/
│   │   ├── my_cnn.py               # QANet-Lite + ablation variant (no CAM)
│   │   ├── ast_models.py           # AST teacher model
│   │   └── benchmark_models.py     # ResNet18 & MobileNetV2 baselines
│   ├── dataloader.py               # Audio → Mel-Fbank, SpecAugment, Mixup
│   ├── run.py                      # Main entry point (arg parsing, model init)
│   ├── traintest.py                # Standard training loop
│   └── traintest_kd.py             # Knowledge Distillation training loop
├── egs/speechcommands/             # Experiment workspace
│   ├── run_sc.sh                   # Train AST teacher
│   ├── run_cnn.sh                  # Train QANet-Lite from scratch
│   ├── run_kd.sh                   # Train QANet-Lite via KD
│   ├── run_nocam.sh                # Ablation (KD): without CAM branch
│   ├── run_nolocal.sh              # Ablation (KD): without Local branch
│   ├── run_notime.sh               # Ablation (KD): without Time branch
│   ├── run_nofreq.sh               # Ablation (KD): without Freq branch
│   ├── run_rerun_all.sh            # Scratch + KD + 4 ablations in one go
│   ├── run_benchmark.sh            # Train ResNet18 / MobileNetV2
│   ├── prep_sc.py                  # Download & prepare Speech Commands V2
│   ├── export_onnx.py              # Convert .pth → .onnx
│   └── benchmark_laptop.py         # Host PC benchmarking
├── deploy_package/                 # Edge deployment (Jetson Nano)
│   ├── export_test_set.py          # Export test set to .npy
│   └── benchmark_nano.py           # Latency, FPS, power evaluation
├── measure_all.py                  # FLOPs & Params profiling
└── pretrained_models/              # Pretrained weight storage
```

## Quick Start

### 1. Environment Setup

```bash
conda create -n qanet python=3.9
conda activate qanet
pip install torch==1.8.1+cu111 torchvision==0.9.1+cu111 torchaudio==0.8.1 \
    -f https://download.pytorch.org/whl/torch_stable.html
pip install -r requirements.txt
```

### 2. Data Preparation

```bash
cd egs/speechcommands
python prep_sc.py
```

### 3. Training

```bash
cd egs/speechcommands

# Train AST teacher
./run_sc.sh

# Train QANet-Lite from scratch (baseline)
./run_cnn.sh

# Train QANet-Lite via Knowledge Distillation (AST → QANet-Lite)
./run_kd.sh

# Ablation study (same KD recipe as the full model)
./run_nocam.sh
./run_nolocal.sh
./run_notime.sh
./run_nofreq.sh

# Or run scratch + KD + all ablations sequentially
./run_rerun_all.sh

# Benchmark baselines (ResNet18 / MobileNetV2)
./run_benchmark.sh
```

### 4. Deployment

**Export & package:**

```bash
# Export PyTorch → ONNX
cd egs/speechcommands
python export_onnx.py

# Export test set to numpy
cd ../../deploy_package
python export_test_set.py

# Copy ONNX models to deploy package
cp -r ../egs/speechcommands/models_onnx ./
```

**Benchmark on host PC:**

```bash
cd egs/speechcommands
python benchmark_laptop.py
```

**Benchmark on Jetson Nano:**

```bash
# Maximize performance
sudo nvpmodel -m 0
sudo jetson_clocks

# Run evaluation
cd deploy_package
sudo python3 benchmark_nano.py
```

### 5. Measure FLOPs & Params

```bash
python measure_all.py
```

## Acknowledgements

This project uses data-processing components from the [Audio Spectrogram Transformer (AST)](https://github.com/YuanGongND/ast) repository by Yuan Gong (MIT).

## License

[BSD 3-Clause License](LICENSE)
