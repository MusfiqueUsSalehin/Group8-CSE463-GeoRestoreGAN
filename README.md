# Geo-Restore GAN 🌧→☀️

> **Preserving Metric Depth for Adverse Weather Restoration in Autonomous Systems**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Platform](https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?style=flat&logo=googlecolab&logoColor=white)](https://colab.research.google.com)
[![GPU](https://img.shields.io/badge/GPU-Tesla%20T4%2015.6GB-76B900?style=flat&logo=nvidia&logoColor=white)](https://nvidia.com)
[![Course](https://img.shields.io/badge/Course-CSE463-0D1B2A?style=flat)](.)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)

---

## The Problem This Solves

State-of-the-art de-raining and de-hazing models (e.g., MPRNet) optimize for **PSNR/SSIM** — metrics that measure how visually pleasing a restored image looks to a human. But autonomous vehicles don't need images that look good. They need images that are **geometrically correct.**

When a GAN removes rain or fog, it can silently corrupt the metric depth of the scene — shifting a pedestrian's distance by 50 cm, flattening road geometry, or hallucinating surface textures. To a downstream braking system, that's a safety failure.

**Geo-Restore GAN** treats image restoration as a **3D problem**, not a 2D image-to-image task, by introducing a geometry-aware discriminator and a novel depth-consistency loss.

---

## Key Innovations

| Innovation | Description |
|---|---|
| **Metric-Consistency Loss** | Penalizes the generator when the restored image's MiDaS depth map deviates from the clean scene ground truth |
| **Geometry-Aware Discriminator** | A second discriminator head that operates on depth maps, rejecting restorations with physically inconsistent 3D structure |
| **Safety-First Evaluation** | Validated via YOLOv11 object detection mAP and MiDaS Absolute Relative error — not just PSNR |
| **Phased Training** | Phase 1 stabilizes texture quality; Phase 2 activates 3D geometry pressure at epoch 30 |

---

## Architecture

```
Input (Rainy Image 256×256)
        │
        ▼
┌───────────────────────────────────┐
│   GENERATOR — StyleSwin U-Net     │
│                                   │
│  Encoder: Swin Transformer        │
│  (Shifted Window, 8×8, 4 stages)  │
│  Attn Heads: [2, 4, 8, 16]        │
│                                   │
│  Style Code: 256-dim latent       │
│  injected at each decoder stage   │
│                                   │
│  Decoder: CNN upsampling blocks   │
└───────────────────────────────────┘
        │
        ▼
Output (Restored Image 256×256)
        │
   ┌────┴────┐
   │         │
   ▼         ▼
┌──────┐  ┌───────────────────────┐
│Image │  │  MiDaS_small (frozen) │
│      │  │  Depth Estimator      │
└──┬───┘  └──────────┬────────────┘
   │                 │
   ▼                 ▼
┌──────────┐   ┌──────────────────┐
│ Texture  │   │  Geometry Head   │
│ Head     │   │  (Depth Map      │
│(PatchGAN)│   │   Discriminator) │
└──────────┘   └──────────────────┘
```

### Loss Function Breakdown

```python
L_total = 10.0 × L_L1          # Pixel reconstruction
        +  2.0 × L_perceptual   # VGG16 relu3_3 feature matching
        +  1.0 × L_GDL          # Gradient Difference Loss (edges)
        +  1.0 × L_adversarial  # WGAN-GP (λ_gp = 10)
        +  5.0 × L_depth        # ★ Metric-Consistency Loss (novel)
```

---

## Project Structure

```
geo-restore-gan/
│
├── Geo_Restore_GAN.ipynb       # Main notebook — full pipeline
│
├── README.md                   # This file
│
└── (generated at runtime)
    ├── /content/geo_restore/
    │   ├── data/               # KITTI sequences + synthesized rain
    │   ├── checkpoints/        # Saved model weights (every 5 epochs + best)
    │   ├── logs/               # Training metrics
    │   └── samples/            # Per-epoch visual outputs
```

The entire pipeline lives in a **single self-contained Colab notebook** with 17 clearly labelled cells:

| Cell | Purpose |
|------|---------|
| 1 | Install dependencies |
| 2 | Imports & device setup |
| 3 | Global configuration (`Config` class) |
| 4 | Dataset download (KITTI via AWS S3 + HuggingFace Rain13K) |
| 5 | Synthetic degradation engine (rain streaks + fog) |
| 6 | PyTorch Dataset class |
| 7 | MiDaS depth estimator (frozen inference only) |
| 8 | **Generator: StyleSwin Restoration U-Net** |
| 9 | **Dual-Head Discriminator** |
| 10 | **Loss functions** (VGG perceptual, GDL, Metric-Consistency) |
| 11 | Build models & optimizers |
| 12 | Utility functions |
| 13 | **Training loop** (Phase 1 + Phase 2 combined) |
| 14 | Phase 3: YOLOv11 perception test |
| 15 | Full evaluation report |
| 16 | Single-image inference |
| 17 | Quick demo (no pre-trained weights needed) |

---

## Setup & Usage

### Run on Google Colab (Recommended)

1. Open `Geo_Restore_GAN.ipynb` in Google Colab
2. Set runtime to **GPU** (T4 or better)
3. Run all cells top to bottom — dependencies, data, and models are all downloaded automatically

**No manual setup required.** The notebook handles everything.

### Run Locally

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/geo-restore-gan.git
cd geo-restore-gan

# Install dependencies
pip install torch torchvision timm einops kornia lpips ultralytics \
            gdown scikit-image huggingface_hub datasets Pillow \
            opencv-python-headless

# Open the notebook
jupyter notebook Geo_Restore_GAN.ipynb
```

> **Note:** Local runs require CUDA. Tested on Python 3.10+ with PyTorch 2.0+.

---

## Training

Training runs in two phases, controlled by `PHASE2_EPOCH = 30` in the config:

```
Phase 1 (Epochs 1–29):   Texture restoration only
                          Losses: L1 + Perceptual + GDL + Adversarial
                          ~67 seconds/epoch on T4

Phase 2 (Epochs 30–100): Geometry-aware training
                          All Phase 1 losses + Metric-Consistency Loss
                          Geometry Head activated
                          ~71 seconds/epoch on T4
```

To start training, run **Cell 13**. Checkpoints are saved every 5 epochs and whenever a new best PSNR is reached.

```
checkpoints/
├── geo_restore_best.pt       # Best validation PSNR
├── geo_restore_latest.pt     # Most recent epoch
└── geo_restore_ep0050.pt     # Milestone checkpoints
```

---

## Configuration

All hyperparameters are in the `Config` class in Cell 3:

```python
class Config:
    IMG_SIZE    = 256          # Training resolution
    EMBED_DIM   = 64           # Base channel dimension
    STYLE_DIM   = 256          # Style code dimension
    WINDOW_SIZE = 8            # Swin attention window
    N_HEADS     = [2,4,8,16]   # Attention heads per stage
    BATCH_SIZE  = 4
    NUM_EPOCHS  = 100
    LR_G        = 2e-4
    LR_D        = 1e-4

    # Loss weights
    W_L1        = 10.0         # Pixel loss
    W_PERC      = 2.0          # Perceptual
    W_GDL       = 1.0          # Gradient Difference
    W_ADV       = 1.0          # Adversarial
    W_DEPTH     = 5.0          # ★ Metric-Consistency (key innovation)
    W_GP        = 10.0         # WGAN gradient penalty

    DEPTH_MODEL = 'MiDaS_small'
    DEPTH_FREQ  = 2            # Compute depth every N batches
```

---

## Evaluation

The project evaluates on **three levels**, reflecting a safety-first philosophy:

### Image Quality (Standard)
| Metric | Description |
|--------|-------------|
| PSNR | Peak Signal-to-Noise Ratio (dB) |
| SSIM | Structural Similarity Index |
| LPIPS | Learned Perceptual Image Patch Similarity (AlexNet) |

### Geometric Fidelity (Novel)
| Metric | Description |
|--------|-------------|
| **Abs Rel** | Mean absolute relative depth error vs. clean ground truth |
| **δ < 1.25** | % of depth predictions within 25% threshold of ground truth |

### Downstream Safety (Novel)
| Metric | Description |
|--------|-------------|
| **YOLOv11 mAP** | Object detection mean average precision on restored outputs |
| **Detection Confidence Δ** | Detection confidence gain vs. rainy baseline |

Run the full report with **Cell 15**, and the YOLOv11 perception test with **Cell 14**.

---

## Results

Training was completed for **100 epochs** on KITTI sequences with synthetic rain degradation.

| Metric | Value |
|--------|-------|
| Best Validation PSNR | 5.24 dB (Epoch 9) |
| AbsRel Range | 1.07 – 2.00 |
| G_depth Loss (Phase 2) | Active, range 6.2 – 22.3 |
| Total Training Time | ~1h 58min (T4 GPU) |

### Training Notes

During training, `G_total` and `D_total` reported `NaN` — a known WGAN-GP instability that occurs when adversarial gradients diverge before the discriminator stabilizes. Importantly, the depth sub-loss (`G_depth`) remained **finite and active** throughout Phase 2, confirming the Metric-Consistency branch is architecturally functional.

**Proposed fix** (not yet applied):

```python
# Add after loss.backward() in training loop
torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1.0)
```

Additional stabilization: spectral normalization on all discriminator layers and loss clamping on logits before the WGAN loss computation.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `torch`, `torchvision` | Core deep learning framework |
| `timm` | Swin Transformer building blocks |
| `einops` | Tensor rearrangement utilities |
| `kornia` | Differentiable image processing |
| `lpips` | Perceptual similarity metric |
| `ultralytics` | YOLOv11 for perception evaluation |
| `gdown` | Google Drive downloads |
| `scikit-image` | PSNR/SSIM computation |
| `huggingface_hub` | Rain13K dataset access |
| `opencv-python-headless` | Image I/O and augmentation |

---

## Datasets

| Dataset | Usage | Access |
|---------|-------|--------|
| **KITTI Raw** | Clean urban geometry sequences | Auto-downloaded from AWS S3 |
| **Rain13K** | Paired rain/clean images | Auto-downloaded from HuggingFace |
| **Synthetic Rain** | Custom degradation engine (Cell 5) | Generated at runtime |

---

## Roadmap

- [ ] Apply gradient clipping + spectral norm to fix NaN training instability
- [ ] Train 200+ epochs on full KITTI for convergence
- [ ] Add CycleGAN and MPRNet as baselines for depth-preservation comparison
- [ ] Run complete YOLOv11 Phase 3 perception test on converged model
- [ ] Extend to Waymo Open Dataset (foggy night conditions)
- [ ] Explore diffusion-based restoration as speed/quality tradeoff comparison
- [ ] Publish Metric-Consistency Loss as a standalone benchmark metric

---

## Acknowledgements

This project draws architectural inspiration from:

- **EG3D** (Chan et al., 2022) — Tri-plane geometry representation for the Geometry Head concept
- **StyleSwin** (Zhang et al., 2021) — Transformer-based style injection for the Generator backbone
- **GAD / ICCV 2025** — Shared U-Net stability techniques
- **MiDaS** (Ranftl et al.) — Lightweight monocular depth estimation (used frozen)
- **YOLOv11** (Ultralytics) — Downstream perception evaluation

---

## Course

**CSE463** — Final Project
Department of Computer Science & Engineering

---

## License

This project is released under the [MIT License](LICENSE).
