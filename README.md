# LocMark: An Ownership Verification and Tampering Localization Watermarking Framework for Vision Transformer Models

Official reference implementation of **LocMark**, a white-box localized watermarking framework for Vision Transformer (ViT-B/16) models that jointly enables **model-level ownership verification** and **block/component-level tampering localization** without altering the host forward inference architecture.

## Overview

LocMark embeds key-driven $64 \times 64$ local weight carriers across all 12 Transformer blocks of ViT-B/16 ($S = 48$ protected slots spanning `attn.qkv`, `attn.proj`, `mlp.fc1`, and `mlp.fc2`; 64 bits per slot, 3,072 bits total, touching $\approx 0.23\%$ of model parameters) through a three-stage construction pipeline and a four-step verification pipeline:

1. **Module 0 — Key-Driven Watermark Layout & Payload Construction** (`watermark/layout.py`, `watermark/payload.py`): Uses HMAC-SHA256 with dual-domain isolation to determine slot coordinates $(r_s, c_s)$ and independent 64-bit payloads $m_s$.
2. **Stage 1 & Stage 2 — SWEM-Weighted Codec Pre-Training & Host Joint Fine-Tuning** (`watermark/saliency.py`, `models/codec_net.py`, `trainers/stage1_pretrain.py`, `trainers/stage2_embed.py`): Synthesizes watermarked patches via a gradient-free Saliency-Weighted Embedding Mask (SWEM) and jointly fine-tunes the host model without adding any auxiliary forward modules.
3. **Stage 3 — Co-Located Negative-Sample Decoder Calibration** (`scripts/refine_authentication_verifier.py`): Freezes the released host and calibrates the convolutional dual-head decoder with co-located public pre-trained negative patches under complement supervision and a two-sided probability margin loss to suppress false positives on unwatermarked models.
4. **Verification — Five-Level Symmetry Reference Alignment & Dual Outputs** (`watermark/invariance.py`, `evaluators/v2_audit.py`, `evaluators/audit.py`): Aligns suspect weights against the owner's reference copy across five ViT parameter symmetries (residual channel, MLP hidden unit, cross-head, intra-head Q/K, and intra-head V/Proj permutations with signed inverse scaling), guards alignment with an FP32 output consistency check, and outputs both the model-level ownership decision ($\ge 44/48$ verified slots at $\tau_s = 0.75$) and the tampered block/component localization report.

## Repository Structure

```text
LocMark/
├── config.py                                  # Hyperparameters, dataset settings, and carrier config
├── main.py                                    # End-to-end Stage 1/2 training and audit entry point
├── requirements.txt                           # Python dependencies
├── models/
│   ├── vit_host.py                            # ViT-B/16 host wrapper (no extra forward modules)
│   └── codec_net.py                           # Lightweight encoder and convolutional dual-head decoder
├── watermark/
│   ├── layout.py                              # HMAC-SHA256 slot coordinate construction
│   ├── payload.py                             # Independent 64-bit per-slot payload construction
│   ├── saliency.py                            # Gradient-free SWEM magnitude mask
│   ├── invariance.py                          # Five-level ViT symmetry alignment & FP32 consistency check
│   └── comparators.py                         # Unified 48-slot protocol comparators (QIM, Uchida, HMAC)
├── trainers/
│   ├── stage1_pretrain.py                     # Stage 1 codec pre-training with perturbation augmentation
│   └── stage2_embed.py                        # Stage 2 host joint task + watermark fine-tuning
├── evaluators/
│   ├── audit.py                               # Ownership verification, tampering localization, and attack audits
│   ├── v2_audit.py                            # Calibrated decoder evaluation and negative-control suite
│   └── pipeline.py                            # End-to-end verification pipeline helpers
├── utils/
│   ├── attacks.py                             # Perturbation, pruning, quantization, SVD, and erasure attacks
│   ├── data_factory.py                        # MNIST, CIFAR-10, CIFAR-100, and CUB-200-2011 data loaders
│   ├── metrics.py                             # Precision, Recall, F1, FPR, and accuracy statistics
│   ├── experiment.py                          # Reproducibility and training helpers
│   ├── extension_results.py                   # Result serialization utilities
│   └── run_paths.py                           # Checkpoint and artifact path helpers
├── scripts/
│   └── refine_authentication_verifier.py      # Stage 3 co-located negative-sample decoder calibration
└── tests/
    └── test_core.py                           # CPU unit tests for core carrier and codec logic
```

## Installation

Python 3.10+ and PyTorch 2.1+ with CUDA are recommended:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Run Core Unit Tests (CPU, no checkpoints required)

```bash
python -m unittest tests/test_core.py
```

### 2. End-to-End Smoke Test

```bash
python main.py --dataset cifar10 --stage all --smoke --no-pretrained
```

### 3. Train and Audit a Watermarked ViT-B/16 Host (Stage 1 & Stage 2)

```bash
python main.py --dataset cifar10 --stage all --batch-size 4 --eval-batch-size 64 \
  --grad-accum-steps 4 --num-workers 4 --eval-num-workers 0 --fast
```

### 4. Stage 3 Co-Located Negative-Sample Calibration

After Stage 2 produces a released host checkpoint, run `scripts/refine_authentication_verifier.py` to calibrate the decoder on co-located pre-trained negative patches while keeping the host weights frozen:

```bash
python scripts/refine_authentication_verifier.py --help
```

## Datasets

Experiments use four public image classification benchmarks:
- **MNIST**, **CIFAR-10**, and **CIFAR-100** (automatically downloaded via `torchvision`)
- **CUB-200-2011** (download from the [official Caltech-UCSD page](https://www.vision.caltech.edu/datasets/cub_200_2011/) and extract under `data/CUB_200_2011/`)

## Security Note on Key Management

A 256-bit master key is generated locally under `secrets/` during training (`secrets/` is excluded via `.gitignore`). Never commit private keys, calibrated owner decoders, or private reference copies to public repositories.

## License

This code is released under the [MIT License](LICENSE) for academic and research purposes.
