# Pretrained Checkpoints

Because PolarSkip-DINO keeps DINOv3-S/16 completely frozen, each checkpoint stores **only the trainable decoder + PolarSkip weights (~9.7 MB for Full, ~8.9 MB for Lite)**.

## Required Backbone

Download the official **DINOv3 ViT-S/16** pretrained checkpoint (`dinov3_vits16_pretrain_lvd1689m-08c60483.pth`) from Meta's [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) repository under its license.

## PolarSkip-DINO Weights

| File | Variant | Dataset | Size | Paper Result (All 18,575 Test Frames) |
|---|---|---|---:|---|
| [`polarskip_dino_radarhd_seed45.pth`](polarskip_dino_radarhd_seed45.pth) | Full (`2.50M` trainable) | RadarHD | ~9.7 MB | Default paper checkpoint (`60.60% F1@20`, `0.2950 m CD`, `58.8 mm c_off`) |
| `polarskip_dino_lite_seed45.pth` | Lite w/o PolarSkip (`2.31M`) | RadarHD | ~8.9 MB | Ablation checkpoint (`60.21% F1@20`, `0.2970 m CD`, `70.7 mm c_off`) |
| `polarskip_dino_coloradar_fold{1..3}.pth` | Full (LOBO, 4 min) | ColoRadar | ~9.7 MB | 3-fold LOBO (`49.88%` macro `F1@20`, `0.5367 m CD`) |

All training, evaluation, and latency scripts are self-contained and reproduce the reported metrics from scratch (~40 min on one RTX 4090 D GPU).
