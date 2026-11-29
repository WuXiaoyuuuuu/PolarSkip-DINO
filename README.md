# PolarSkip-DINO

**Real-Time Single-Frame Millimeter-Wave Radar 2D Point Cloud Reconstruction via Visual Priors and Native Polar Echoes**

**English** | [简体中文](README_zh.md)

![PolarSkip-DINO Teaser](assets/fig1_teaser.png)

PolarSkip-DINO reconstructs dense, LiDAR-like 2D point clouds from a **single 77 GHz mmWave radar frame** at **40.8 Hz (`24.5 ms` end-to-end FP16; `25.8 ms / 38.7 Hz` synced)** and **32.9 Hz (`30.4 ms` FP32)** on a single RTX 4090 D GPU (`Batch=1`) with **2.50M trainable parameters**.

### Highlights
- **Frozen Visual Backbone + Isotropic Cartesian Decoding**: Transfers a completely frozen **DINOv3-S/16** encoder onto an isotropic metric Cartesian grid (`42.19 mm/cell`) via analytical inverse bilinear projection and fuses it inside a lightweight Cartesian U-Net decoder.
- **Lightweight PolarSkip Branch (`+0.19M` params)**: Preserves all 64 native azimuth bins with azimuth-dilated residual blocks (`dilation=(1, 2)`) to tighten wall centerlines (`71.9 -> 63.8 mm`; `69.1 -> 56.0 mm` across `105,864` common-supported wall patches) and boost fine-tolerance alignment (`F1@5cm: 28.18% -> 29.56%`).
- **Training-Free Dual-Tier Readout (`<1 ms` CPU)**: Reserves a deterministic uniform-sampling quota over the weak-support probability band to recover distant (`≥6 m`) wall segments and enable zero-retraining density control (`d = 0.35 -> 0.25`).
- **Matched-Precision Real-Time Efficiency**: Runs at **40.8 Hz** (`24.5 ms`, FP16) / **32.9 Hz** (`30.4 ms`, FP32) with **2.50M trainable parameters** (`24.10M` total, `63.08 GFLOPs`): **1.95× faster** than single-step consistency-distilled diffusion (`Zhang et al. [26]`) at matched FP32 (**2.90×** at matched FP16) and **172.6× faster** than 50-step latent diffusion (`RadarSFD`).

---

## Architecture Overview

![PolarSkip-DINO Architecture](assets/fig2_architecture.png)

Frozen **DINOv3-S/16** and the trainable **PolarSkip** branch extract global structural context and native local echo cues in parallel from a single $256 \times 64$ polar heatmap. Both feature streams project analytically onto an isotropic metric Cartesian grid, fuse across scales in one forward pass, and convert to a 2D metric point cloud via sub-millisecond dual-tier probability readout.

![Coordinate Mapping and Dual-Tier Readout Mechanism](assets/fig3_mechanism.png)

---

## Main Results

### 1. RadarHD Benchmark (All `18,575` Official Test Frames, 19 Trajectories, Zero-Leakage Protocol)

Readout hyperparameters are locked strictly on training-side validation trajectories (`116, 127, 138`) without touching any test frame. Main PolarSkip-DINO rows average three independent runs (seeds `43, 44, 45`).

| Method | History | Params (Total / Trainable) | GFLOPs ↓ | FP32 / FP16 Latency | CD (m) ↓ | MHD (m) ↓ | P@20 ↑ | F1@20 ↑ | F1@10 ↑ | F1@5 ↑ | ≥6m Rec. ↑ | $c_{\mathrm{off}}$ (mm) ↓ | unsup ↓ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net (Scratch)$^\dagger$ | 0 s | 1.93M / 1.93M | 36.88 | 6.6 ms / — | 0.5938 | — | — | 37.10% | 25.67% | 16.26% | 9.58% | 68.9 | 59.6% |
| RadarHD (41-frame) | 2.0 s | 17.51M / 17.51M | 54.54 | 18.4 ms / — | 0.4587 | 0.5793 | 49.48% | 47.83% | 34.67% | 23.72% | 22.29% | 72.9 | 41.9% |
| RadarSFD (50-step) | 0 s | 868.37M / 865.92M | 18,755.73 | — / 4,228.8 ms | 0.3546 | 0.4121 | 52.24% | 52.92% | 38.24% | 25.52% | 21.81% | 80.6 | 36.1% |
| Zhang et al. [26] (1-step CD) | 0 s | 33.99M / 33.99M | 53.02 | 59.4 ms / 71.0 ms | 0.3228 | 0.3748 | 56.18% | 57.87% | 39.06% | 23.18% | **33.77%** | 74.3 | 31.0% |
| **PolarSkip-DINO (Default)** | 0 s | 24.10M / 2.50M | 63.08 | 30.4 ms / 24.5 ms | **0.2997** | 0.3782 | 55.34% | 60.60±0.06% | 43.25% | 29.56±0.19% | 32.59% | 63.8±3.7 | **21.2%** |
| **PolarSkip-DINO (Max-F1)** | 0 s | 24.10M / 2.50M | 63.08 | 30.4 ms / 24.5 ms | 0.3078 | **0.3738** | **59.07%** | **61.14±0.29%** | **43.87%** | **29.87±0.54%** | 26.62% | **63.7±3.5** | 25.8% |
| *RadarSFD (Same-K, 942 pts)* | *0 s* | *868.37M / 865.92M* | *18,755.73* | *— / 4,228.8 ms* | *0.3546* | *0.4121* | *52.24%* | *52.92%* | *38.24%* | *25.51%* | *21.80%* | *80.6* | *36.1%* |
| ***PolarSkip-DINO (Same-K, 942 pts)*** | *0 s* | *24.10M / 2.50M* | *63.08* | *30.4 / 24.5 ms* | ***0.3113*** | ***0.3832*** | ***55.35%*** | ***59.04±0.26%*** | ***41.87%*** | ***28.34±0.06%*** | ***28.04%*** | ***64.6*** | ***24.1%*** |

#### Zero-Leakage Split & Readout Verification (All `18,575` Official Test Frames)

| Training Trajectories | Train-Side Readout Lock | Points | CD (m) ↓ | F1@20 ↑ | F1@5 ↑ | Same-K vs. RadarSFD | Traj. Wins |
|---|---|---:|---:|---:|---:|---:|---:|
| All 25 official train trajs | Min-CD (`0.006/0.002/0.35`) | 1,433 | 0.2997 | 60.60% | 29.56% | 59.04% vs. 52.92% | 18 / 19 |
| All 25 official train trajs | Max-F1 (`0.010/0.00333/0.40`) | 1,096 | 0.3078 | 61.14% | 29.87% | 60.46% vs. 52.92% | 19 / 19 |
| Remaining 22 train trajs | Held-out Min-CD (`0.006/0.002/0.35`) | 1,238 | 0.3022 | 60.73% | 29.04% | 59.64% vs. 52.92% | 19 / 19 |
| Remaining 22 train trajs | Held-out Max-F1 (`0.010/0.00333/0.40`) | 924 | 0.3184 | 60.19% | 28.53% | 59.82% vs. 52.75% | 19 / 19 |

*Notes:*
- *Evaluated against RadarHD's official LiDAR `.pcd` ground truth (`--gt-pcd-dir` containing flat `120_{sid}_label.pcd` files across all `18,575` frames and `147,324` LiDAR wall patches). $^\dagger$U-Net reports the archived `18,075`-frame evaluation.*
- *Same-K vs. Zhang et al. [26] (`460` pts/frame, 3-run average): Zhang et al. yield higher coarse `F1@20cm` (`57.87%` vs. `56.04%`) and `≥6m` recall (`33.77%` vs. `20.58%`), while PolarSkip-DINO retains higher fine-tolerance `F1@5cm` (`24.91%` vs. `23.18%`), lower wall centerline offset (`65.0` vs. `74.3 mm`), and fewer unsupported walls (`29.9%` vs. `31.0%`).*
- *Downstream ICP across **all 19 test trajectories** (`1,900` frame pairs): PolarSkip-DINO reaches **2.09 cm / 0.34°** adjacent error (**4.5×** lower than RadarSFD `9.50 cm / 1.03°`, **5.5×** lower than Zhang et al. `11.56 cm / 1.24°`), and improves reference-pose occupancy mapping (`43.4%` IoU, `71.1%` recall on `traj_230`).*

![RadarHD Qualitative Reconstruction](assets/fig4_radarhd_qualitative.png)

![Per-Trajectory Accuracy, Occupancy Map, and Runtime Breakdown](assets/fig5_quantitative_analysis.png)

### 2. Cross-Platform & Cross-Scene Generalization on ColoRadar (`300` Unseen Frames Across 3 Environments)

| Protocol | Method | `ec_hallways` | `arpg_lab` | `aspen` | Mean CD ↓ | Mean F1@20 ↑ | Mean F1@30 ↑ | ≥5m Recall ↑ | Capped F1@20 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw Sensor Reference | Raw Radar | 39.28% | 48.75% | 43.14% | 0.4873 | 43.73% | 52.86% | 53.58% | — |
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
│   ├── radarhd.yaml                     # RadarHD zero-leakage training & readout config
│   ├── coloradar.yaml                   # ColoRadar zero-shot & 3-fold LOBO config
│   └── dev500_sids.json                 # Legacy 500-frame ID list (kept for compatibility only)
├── polarskip_dino/
│   ├── geometry.py                      # Exact cell-center polar <-> Cartesian grids
│   ├── model.py                         # Frozen DINOv3-S/16 + PolarSkip + Cartesian U-Net
│   ├── loss.py                          # ROI-normalized WBCE + linear Soft-Dice loss
│   ├── readout.py                       # Training-free continuous dual-tier budgeted readout
│   ├── dataset.py                       # RadarHD dataset_5 loader & ColoRadar slice_mid2 helper
│   └── metrics.py                       # CD, MHD, P@20, F1@20/10/5cm, >=6m recall, wall-patch c_off
├── scripts/
│   ├── train.py                         # Train PolarSkip-DINO (Full or Lite)
│   ├── eval_radarhd.py                  # Full 18,575-frame RadarHD evaluator (+ Same-K & wall patches)
│   ├── eval_downstream_icp_mapping.py   # All-19-trajectory ICP registration & 2D occupancy mapping
│   ├── eval_coloradar.py                # ColoRadar zero-shot & 3-fold LOBO evaluator
│   ├── infer_single.py                  # Single-frame inference & BEV visualization
│   └── benchmark_latency.py             # Strict Batch=1 matched-precision FP32/FP16 profiler
├── checkpoints/                         # Pretrained decoder weights (released upon acceptance)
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

Clone Meta's official [DINOv3](https://github.com/facebookresearch/dinov3) repository (or let `torch.hub` fetch it) and obtain `dinov3_vits16_pretrain_lvd1689m-08c60483.pth`. Pretrained lightweight decoder checkpoints (`9.7 MB`) will be released upon acceptance (see [`checkpoints/README.md`](checkpoints/README.md)).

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
For **Compact Mode** (zero retraining, ~22% fewer points), pass `--budget-frac 0.25`.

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
Add `--same-k-ref-dir /path/to/baseline_pcds` for paired per-frame Same-K evaluation, or `--tau-hi 0.01 --tau-lo 0.00333 --budget-frac 0.40` for the Max-F1 readout lock.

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
Pass `--exclude-trajs 116 127 138` to reproduce the held-out 22-trajectory training split.

### 4. Benchmark Matched-Precision `Batch=1` Latency (FP32 / FP16)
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
