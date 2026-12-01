# PolarSkip-DINO

**Real-Time Single-Frame Millimeter-Wave Radar 2D Point Cloud Reconstruction via Visual Priors and Native Polar Echoes**

**English** | [简体中文](README_zh.md)

![PolarSkip-DINO Teaser](assets/fig1_teaser.png)

PolarSkip-DINO reconstructs dense, LiDAR-like 2D point clouds from a **single 77 GHz mmWave radar frame** at **38.7 Hz (`25.8 ms` end-to-end, FP16)** on a single RTX 4090 D GPU (`Batch=1`) with **2.50M trainable parameters**.

### Highlights
- **Frozen Visual Backbone + Isotropic Cartesian Decoding**: Transfers a completely frozen **DINOv3-S/16** encoder onto an isotropic metric Cartesian grid (`42.19 mm/cell`) via analytical inverse bilinear projection and fuses it inside a lightweight Cartesian U-Net decoder.
- **Lightweight PolarSkip Branch (`+0.19M` params)**: Preserves all 64 native azimuth bins with azimuth-dilated residual blocks (`dilation=(1, 2)`) to tighten wall centerlines (`70.7 -> 58.8 mm` overall; `69.1 -> 56.0 mm` across `105,864` commonly supported wall patches) and boost fine-tolerance alignment (`F1@5cm: 28.63% -> 29.81%`).
- **Training-Free Dual-Tier Readout (`<1 ms` CPU)**: Reserves a deterministic uniform-sampling quota over the weak-support probability band to recover distant (`≥6 m`) wall segments and enable zero-retraining density control (`d = 0.35 -> 0.25`, `-19.9%` points).
- **Single-Step Real-Time Efficiency**: Runs at **38.7 Hz (`25.8 ms`)** with **2.50M trainable parameters** (`24.10M` total, `63.08 GFLOPs`) — **163.7× faster** than 50-step diffusion (`RadarSFD`) and **2.3× faster** than single-step consistency-distilled diffusion (`Zhang et al. [26]`).

---

## Architecture Overview

![PolarSkip-DINO Architecture](assets/fig2_architecture.png)

Frozen **DINOv3-S/16** and the trainable **PolarSkip** branch extract global structural context and native local echo cues in parallel from a single $256 \times 64$ polar heatmap. Both feature streams project analytically onto an isotropic metric Cartesian grid, fuse across scales in one forward pass, and convert to a 2D metric point cloud via sub-millisecond dual-tier probability readout.

![Coordinate Mapping and Dual-Tier Readout Mechanism](assets/fig3_mechanism.png)

---

## Main Results

### 1. RadarHD Benchmark (All `18,575` Official Test Frames, 19 Trajectories)

Readout hyperparameters are selected strictly on three held-out training trajectories (`116, 127, 138`), keeping the official test set isolated solely for final evaluation.

| Method | History | Params (Total / Trainable) | GFLOPs ↓ | Latency (FPS) ↓ | Points | CD (m) ↓ | MHD (m) ↓ | F1@20 ↑ | F1@10 ↑ | F1@5 ↑ | ≥6m Recall ↑ | $c_{\mathrm{off}}$ (mm) ↓ | unsup ↓ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bilinear | 0 s | — | — | — | 3,706 | 0.6189 | 0.8994 | 29.06% | 17.44% | 10.19% | — | — | — |
| U-Net (Scratch) | 0 s | 1.93M / 1.93M | 36.88 | 6.6 ms (151.8 Hz) | 1,398 | 0.6222 | 0.8762 | 35.96% | 25.52% | 17.40% | 8.12% | 60.2 | 60.7% |
| RadarHD (41-frame) | 2.0 s | 17.51M / 17.51M | 54.54 | 18.4 ms (54.3 Hz) | 1,761 | 0.4587 | 0.5793 | 47.83% | 34.67% | 23.72% | 22.29% | 72.9 | 41.9% |
| RadarSFD (50-step) | 0 s | 868.37M / 865.92M | 18,755.73 | 4,228.8 ms (0.24 Hz) | 945 | 0.3546 | 0.4121 | 52.92% | 38.24% | 25.52% | 21.81% | 80.6 | 36.1% |
| Zhang et al. [26] (1-step CD) | 0 s | 33.99M / 33.99M | 53.02 | 59.4 ms (16.8 Hz) | 460 | 0.3228 | 0.3748 | 57.87% | 39.06% | 23.18% | 33.77% | 74.3 | 31.0% |
| **PolarSkip-DINO** | 0 s | 24.10M / 2.50M | 63.08 | **25.8 ms (38.7 Hz)** | 1,535 | **0.2950** | **0.3729** | **60.60%** | **43.33%** | **29.81%** | **35.23%** | **58.8** | **20.4%** |
| *RadarSFD (Same-K)* | *0 s* | *868.37M / 865.92M* | *18,755.73* | *4,228.8 ms (0.24 Hz)* | *944* | *0.3546* | *0.4121* | *52.92%* | *38.24%* | *25.52%* | *21.80%* | *80.6* | *36.1%* |
| ***PolarSkip-DINO (Same-K)*** | *0 s* | *24.10M / 2.50M* | *63.08* | *25.8 ms (38.7 Hz)* | *944* | ***0.3087*** | ***0.3783*** | ***58.79%*** | ***41.77%*** | ***28.43%*** | ***29.59%*** | ***59.9*** | ***23.7%*** |

*Notes:*
- *Evaluated against RadarHD's official LiDAR `.pcd` ground truth across all `18,575` test frames (`147,324` LiDAR wall patches). On commonly supported patches, PolarSkip-DINO tightens median wall offset from `79.1` to `53.0 mm` against RadarSFD (`87,073` patches) and from `72.7` to `53.3 mm` against Zhang et al. [26] (`94,027` patches). At matched FP32 precision, PolarSkip-DINO runs in `30.4 ms (32.9 Hz)`, still `1.95×` faster than Zhang et al. [26].*
- *Under per-frame Same-K against Zhang et al. [26] (`460` pts/frame), Zhang et al. hold an edge in coarse `F1@20cm` (`57.87%` vs. `55.78%`), while PolarSkip-DINO maintains its lead in fine-tolerance accuracy (`F1@5cm`: `24.93%` vs. `23.18%`) and wall alignment (`60.3` vs. `74.3 mm`).*

![RadarHD Qualitative Reconstruction](assets/fig4_radarhd_qualitative.png)

### 2. Downstream Registration & Radar-Only Self-Odometry Mapping (All 19 Test Trajectories)

| Method | Adj. ICP ↓ | Stride-2 ICP ↓ | Self-Pose ATE (m) ↓ | Map IoU ↑ | Map P / R ↑ |
|---|---:|---:|---:|---:|---:|
| Raw Radar* | 0.97 cm / 0.21° | 2.00 cm / 0.46° | 0.311 | 24.6% | 32.5% / 49.1% |
| RadarSFD [8] | 9.50 cm / 1.03° | 10.78 cm / 1.19° | 0.715 | 30.8% | **54.1%** / 39.8% |
| Zhang et al. [26] | 11.56 cm / 1.24° | 12.07 cm / 1.37° | 0.767 | 34.7% | 50.5% / 55.3% |
| **PolarSkip-DINO** | **2.02 cm / 0.33°** | **3.80 cm / 0.57°** | **0.453** | **37.8%** | 44.5% / **66.9%** |

*Note: Raw Radar\* is a non-learned raw-echo reference (low ICP jitter, but severe multipath clutter limits map precision to 32.5% and IoU to 24.6%); bold marks the best learned method. ICP columns evaluate 1,900 sampled consecutive frame pairs spanning all 19 trajectories (≥99.95% convergence for all learned methods; 100% for PolarSkip-DINO); self-pose ATE and 0.10 m occupancy mapping chain each method's own ICP poses over 120 frames per trajectory (2,280 frames total, hit count ≥5).*

![Per-Trajectory Accuracy, Sequential ICP, and Runtime Breakdown](assets/fig5_quantitative_analysis.png)

### 3. Cross-Platform & Cross-Scene Generalization on ColoRadar (`300` Unseen Frames Across 3 Environments)

| Protocol | Method | `ec_hallways` | `arpg_lab` | `aspen` | Mean CD ↓ | Mean F1@20 ↑ | Mean F1@30 ↑ | ≥5m Recall ↑ | Capped F1@20 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw Observation Reference | Raw Radar | 39.28% | 48.75% | 43.14% | 0.4873 | 43.73% | 52.86% | 53.58% | — |
| Zero-Shot Transfer | RadarSFD | 23.97% | 31.83% | 17.12% | 0.7735 | 24.31% | 32.92% | 6.84% | 24.31% |
| Zero-Shot Transfer | **PolarSkip-DINO** | **35.64%** | **47.71%** | **26.18%** | **0.5824** | **36.51%** | **46.68%** | **19.08%** | **32.87%** |
| 3-Fold LOBO Fine-Tuning | U-Net (Scratch, 2000 st) | 42.16% | 42.94% | 43.24% | 0.5701 | 42.78% | 52.25% | 13.23% | 41.35% |
| 3-Fold LOBO Fine-Tuning | **PolarSkip-DINO (4 min, 800 st)** | **49.08%** | **55.71%** | **44.86%** | **0.5367** | **49.88%** | **58.63%** | **19.49%** | **47.13%** |

![ColoRadar Zero-Shot Generalization](assets/fig6_coloradar_zeroshot.png)

---

## Repository Structure

```text
PolarSkip-DINO/
├── README.md                            # English documentation
├── README_zh.md                         # Simplified Chinese documentation
├── configs/
│   ├── radarhd.yaml                     # RadarHD training & readout config
│   └── coloradar.yaml                   # ColoRadar zero-shot & 3-fold LOBO config
├── polarskip_dino/
│   ├── geometry.py                      # Exact cell-center polar <-> Cartesian grids
│   ├── model.py                         # Frozen DINOv3-S/16 + PolarSkip + Cartesian U-Net
│   ├── loss.py                          # ROI-normalized WBCE + linear Soft-Dice loss
│   ├── readout.py                       # Training-free continuous dual-tier budgeted readout
│   ├── dataset.py                       # RadarHD dataset_5 loader & ColoRadar slice_mid2 helper
│   └── metrics.py                       # CD, MHD, F1@20/10/5cm, >=6m recall, wall-patch c_off
├── scripts/
│   ├── train.py                         # Train PolarSkip-DINO (Full or Lite)
│   ├── eval_radarhd.py                  # Full 18,575-frame RadarHD evaluator (+ Same-K & wall patches)
│   ├── eval_downstream_icp_mapping.py   # All-19-trajectory ICP registration & self-odometry mapping
│   ├── eval_coloradar.py                # ColoRadar zero-shot & 3-fold LOBO evaluator
│   ├── infer_single.py                  # Single-frame inference & BEV visualization
│   └── benchmark_latency.py             # Batch=1 single-frame latency profiler
├── checkpoints/                         # Pretrained decoder weights (seed45 included, 9.7 MB)
├── assets/                              # Publication figures (Fig. 1–6)
└── requirements.txt
```

---

## Installation

```bash
conda create -n polarskip python=3.11 -y
conda activate polarskip
pip install -r requirements.txt
```

Clone Meta's official [DINOv3](https://github.com/facebookresearch/dinov3) repository (or let `torch.hub` fetch it) and obtain `dinov3_vits16_pretrain_lvd1689m-08c60483.pth`. The default pretrained RadarHD decoder checkpoint (`checkpoints/polarskip_dino_radarhd_seed45.pth`, `9.7 MB`) is included directly in this repository (see [`checkpoints/README.md`](checkpoints/README.md)).

---

## Quick Start

### 1. Single-Frame Inference Demo
```bash
python scripts/infer_single.py \
  --radar-png /path/to/RadarHD/dataset_5/test/radar/R_232_354.png \
  --lidar-png /path/to/RadarHD/dataset_5/test/lidar/L_232_354.png \
  --checkpoint checkpoints/polarskip_dino_radarhd_seed45.pth \
  --dino-weights /path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --dinov3-repo /path/to/dinov3 \
  --out-prefix outputs/demo_232_354
```
For **Compact Mode** (zero retraining, `1,535 -> 1,229` points, `-19.9%`), pass `--budget-frac 0.25`.

### 2. Evaluate on All `18,575` Official RadarHD Test Frames
```bash
python scripts/eval_radarhd.py \
  --config configs/radarhd.yaml \
  --data-root /path/to/RadarHD/dataset_5 \
  --gt-pcd-dir /path/to/RadarHD/gt_pcd \
  --dino-weights /path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --dinov3-repo /path/to/dinov3 \
  --checkpoint checkpoints/polarskip_dino_radarhd_seed45.pth \
  --wall-patches \
  --precision fp16 \
  --output-json outputs/radarhd_eval_18575.json
```
Add `--same-k-ref-dir /path/to/baseline_pcds` for paired per-frame Same-K evaluation.

### 3. Train from Scratch (~40 min on a Single GPU)
```bash
python scripts/train.py \
  --config configs/radarhd.yaml \
  --data-root /path/to/RadarHD/dataset_5 \
  --dino-weights /path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --dinov3-repo /path/to/dinov3 \
  --variant full \
  --seed 45
```

### 4. Benchmark Single-Frame `Batch=1` Latency
```bash
python scripts/benchmark_latency.py \
  --dino-weights /path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --dinov3-repo /path/to/dinov3 \
  --checkpoint checkpoints/polarskip_dino_radarhd_seed45.pth \
  --radar-dir /path/to/RadarHD/dataset_5/test/radar \
  --precision fp16
```

### 5. Downstream All-19-Trajectory ICP & ColoRadar Evaluation
```bash
python scripts/eval_downstream_icp_mapping.py --help
python scripts/eval_coloradar.py --help
```

---

## Datasets & Acknowledgements

- **RadarHD**: Download `dataset_5` from [akarsh-prabhakara/RadarHD](https://github.com/akarsh-prabhakara/RadarHD).
- **ColoRadar**: Download sequences and calibration files from [arpg.github.io/coloradar](https://arpg.github.io/coloradar/).
- Built upon frozen representations from [Meta DINOv3](https://github.com/facebookresearch/dinov3).

## Citation

```bibtex
@article{polarskip_dino_2026,
  title   = {PolarSkip-DINO: Real-Time Single-Frame Millimeter-Wave Radar 2D Point Cloud Reconstruction via Visual Priors and Native Polar Echoes},
  author  = {Author List},
  year    = {2026}
}
```
