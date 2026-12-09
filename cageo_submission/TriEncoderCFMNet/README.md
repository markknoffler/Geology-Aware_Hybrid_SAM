# TriEncoderCFMNet

Official PyTorch implementation of **TriEncoderCFMNet** (*TriEncoderCFMNet: A Trimodal Gated Fusion with Conditional Flow Matching Cross-Regional Landslide Segmentations*), by Samreedh Bhuyan, Hridoy Jyoti Mahanta, Debasish Saikia, and VM Tiwari.

## Overview

`TriEncoderCFMNet` is an end-to-end multimodal segmentation network for automated landslide mapping from optical imagery, digital elevation models (DEMs), and derived morphometric/spectral context layers. The architecture combines:

1. **Three Modality-Specific CNN Pyramids (`encoders/cnn_pyramid.py`):** Three-scale encoder pyramids (widths `[W, 2W, 3W]` at strides `4`, `8`, `16`, default `W = 48`) independently processing:
   - RGB imagery (`stream_rgb`, 3 channels)
   - Digital Elevation Model (`stream_dem`, 1 channel; internally augments input with finite-difference Sobel slope magnitude)
   - Geomorphic / spectral context (`stream_ctx`, 6 channels on Landslide4Sense: `[R, G, B, NDVI, B13, DEM]`; 4 channels on Bijie: `[R, G, B, DEM]`)
2. **Trimodal Gated Fusion (`encoders/multiscale_fusion.py`):** Learns adaptive Softmax channel gates and depthwise spatial modulation $\gamma \in [0, 1]$ at each of the three pyramid levels.
3. **Conditional Flow Matching + Auxiliary Segmentation Head (`decoders/velocity_unet.py`, `tri_cfm_net.py`):** Models continuous linear-interpolation velocity fields $v_\theta(x_t, t \mid c)$ in logit-space with $K = 6$ Euler ODE integration steps at inference, fused via residual combination (`flow_combine_scale = 0.5`) with an auxiliary convolutional decoder.
4. **Geomorphology-Aware Composite Objective (`losses/`):** Combines Conditional Flow Matching MSE (`fm_weight=1.0`), Tversky segmentation loss (`tversky_alpha=0.6`, `tversky_beta=0.4`, `seg_weight=2.0`), DEM-gradient alignment regularisation (`geo_weight=0.15`), and temporal velocity smoothness (`vsmooth_weight=0.05`).

---

## Repository Structure

```text
TriEncoderCFMNet/
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
├── examples/
│   └── quick_test.py                          # Synthetic CPU/GPU verification & 1-epoch smoke test
└── model_architecture_cfm_landseg/
    ├── __init__.py
    ├── tri_cfm_net.py                         # Full TriEncoderCFMNet model & ODE inference
    ├── data/
    │   ├── datasets.py                        # L4STripleStreamDataset, BijieTripleStreamDataset, augmentations
    │   └── splits.py                          # Stratified L4S (70/20/10) & Bijie (70/20/10) splits
    ├── encoders/
    │   ├── cnn_pyramid.py                     # 3-scale ResBlock CNN pyramid encoder
    │   └── multiscale_fusion.py               # Trimodal Gated Fusion & MultiScaleFusionStack
    ├── decoders/
    │   ├── time_embedding.py                  # Time-conditioning MLP for flow matching
    │   └── velocity_unet.py                   # FiLM-conditioned hourglass UNet velocity field
    ├── losses/
    │   ├── composite.py                       # TriCFMCompositeLoss
    │   ├── geomorph.py                        # Geomorphological DEM-slope alignment penalty
    │   └── tversky_module.py                  # Tversky segmentation loss
    ├── training/
    │   └── train.py                           # Unified training & validation CLI (AdamW + ReduceLROnPlateau)
    ├── eval/
    │   ├── eval_landslide_presence.py         # Image-level AUROC, AUPRC, Sensitivity, Specificity, F1
    │   └── export_qualitative_segmentation_samples.py  # Validation probability heatmaps & mask exports
    └── utils/
        └── metrics.py                         # Pixel-level & instance-based image-level metrics
```

---

## Requirements & Installation

- **Operating System:** Linux, macOS, or Windows
- **Python:** >= 3.10
- **Hardware:** NVIDIA GPU (e.g., 16+ GB VRAM for full-resolution `256x256` training with batch size 8) recommended; CPU execution is supported for inference and the synthetic quick test.
- **Dependencies:** Listed in `requirements.txt` (`torch`, `numpy`, `h5py`, `opencv-python-headless`, `Pillow`, `matplotlib`, `tqdm`).

Clone the repository and install dependencies:

```bash
git clone https://github.com/markknoffler/TriEncoderCFMNet.git
cd TriEncoderCFMNet
pip install -r requirements.txt
```

Optionally install the package in editable mode:

```bash
pip install -e .
```

---

## Quick Test (Synthetic Example)

A self-contained synthetic verification script (`examples/quick_test.py`) runs end-to-end without requiring external datasets. It verifies:
1. Model instantiation (`5,941,533` parameters for `ctx_ch=6`; `5,936,829` parameters for `ctx_ch=4`), training forward pass, composite loss backpropagation, and `K=6` Euler ODE sampling.
2. Pixel-level (`acc`, `precision`, `recall`, `f1`, `iou`) and connected-component image-level (`auroc`, `auprc`, `best_f1`) metrics at `threshold=0.6`.
3. A 1-epoch `train_loop` smoke test on synthetic Bijie-structured PNG images, DEMs, and masks written to a temporary directory.

Run the quick test from the repository root:

```bash
python3 examples/quick_test.py
```

Expected output:

```text
Running TriEncoderCFMNet quick test on device: cpu
[PASS] Landslide4Sense-like (ctx_ch=6) | params=5,941,533 | ...
[PASS] Bijie-like (ctx_ch=4) | params=5,936,829 | ...
...
[PASS] Synthetic 1-epoch train_loop completed | checkpoint=best.pt
All TriEncoderCFMNet quick tests passed.
```

---

## Datasets & Directory Layout

`TriEncoderCFMNet` expects two public landslide benchmarks arranged as follows:

1. **Landslide4Sense** (HDF5 `.h5` patches with 14 Sentinel-2/DEM bands under `TrainData/`):
   ```text
   <L4S_ROOT>/
   └── TrainData/
       ├── img/     # image_1.h5, ...
       └── mask/    # mask_1.h5, ...
   ```
2. **Bijie Landslide Dataset** (PNG RGB images, DEM tiles, and binary masks):
   ```text
   <BIJIE_ROOT>/
   ├── landslide/
   │   ├── image/   # *.png
   │   ├── mask/    # *.png
   │   └── dem/     # *.png
   └── non-landslide/
       ├── image/   # *.png
       └── dem/     # *.png
   ```

Both `build_l4s_split` and `build_bijie_split` automatically partition the data into **70% training / 20% validation / 10% test** splits (`seed=42`).

---

## Training & Evaluation

### 1. Train `TriEncoderCFMNet`

**Landslide4Sense** (200 epochs, `ctx_ch=6`, `batch_size=8`, `lr=3e-4`):

```bash
python3 -m model_architecture_cfm_landseg.training.train \
  --dataset landslide4sense \
  --dataset_root /path/to/Landslide4Sense \
  --output_dir ./runs/l4s_tri_cfm \
  --experiment_name tri_cfm_l4s
```

**Bijie** (150 epochs, `ctx_ch=4`, `batch_size=8`, `lr=3e-4`):

```bash
python3 -m model_architecture_cfm_landseg.training.train \
  --dataset bijie \
  --dataset_root /path/to/Bijie \
  --output_dir ./runs/bijie_tri_cfm \
  --experiment_name tri_cfm_bijie
```

### 2. Image-Level Landslide Presence Evaluation

Compute image-level AUROC, AUPRC, optimal F1, sensitivity, specificity, and score-separation histograms across both validation splits:

```bash
python3 -m model_architecture_cfm_landseg.eval.eval_landslide_presence \
  --bijie-root /path/to/Bijie \
  --l4s-root /path/to/Landslide4Sense \
  --bijie-checkpoint ./runs/bijie_tri_cfm/bijie/tri_cfm_bijie/checkpoint/best.pt \
  --l4s-checkpoint ./runs/l4s_tri_cfm/landslide4sense/tri_cfm_l4s/checkpoint/best.pt \
  --bijie-epoch 150 \
  --l4s-epoch 200 \
  --output-dir ./runs/presence_report
```

### 3. Export Qualitative Segmentation Masks & Probability Heatmaps

Export RGB inputs, ground-truth masks, binary prediction masks, and continuous sigmoid probability heatmaps (`{stem}_heatmap.png`) from both validation splits:

```bash
python3 -m model_architecture_cfm_landseg.eval.export_qualitative_segmentation_samples \
  --bijie-root /path/to/Bijie \
  --l4s-root /path/to/Landslide4Sense \
  --bijie-checkpoint ./runs/bijie_tri_cfm/bijie/tri_cfm_bijie/checkpoint/best.pt \
  --l4s-checkpoint ./runs/l4s_tri_cfm/landslide4sense/tri_cfm_l4s/checkpoint/best.pt \
  --output-dir ./runs/qualitative_export
```

---

## License

This project is released under the **MIT License**. See [LICENSE](LICENSE) for details.
