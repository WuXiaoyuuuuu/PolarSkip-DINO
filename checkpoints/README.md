# Pretrained Checkpoints

Because PolarSkip-DINO keeps DINOv3-S/16 completely frozen, each released checkpoint stores **only the trainable decoder + PolarSkip weights (~9.7 MB for Full, ~8.9 MB for Lite)**.

## Required Backbone

Download the official **DINOv3 ViT-S/16** pretrained checkpoint (`dinov3_vits16_pretrain_lvd1689m-08c60483.pth`) from Meta's [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) repository under its license.

## PolarSkip-DINO Weights (Release Schedule)

Pretrained decoder checkpoints (`~9.7 MB` for Full, `~8.9 MB` for Lite) will be published via GitHub Releases upon paper acceptance. All training, evaluation, and latency scripts are self-contained and reproduce the reported metrics from scratch (~40 min on one RTX 4090 D GPU).

| File | Variant | Dataset | Size | Paper Result |
|---|---|---|---:|---|
| `polarskip_dino_radarhd_seed45.pth` | Full (`2.50M` trainable) | RadarHD | 9.7 MB | Default checkpoint (3-run mean on all 18,575 frames: `60.60±0.06% F1@20`, `0.2997 m CD`) |
| `polarskip_dino_radarhd_seed43.pth` | Full (`2.50M` trainable) | RadarHD | 9.7 MB | Multi-seed evaluation checkpoint |
| `polarskip_dino_radarhd_seed44.pth` | Full (`2.50M` trainable) | RadarHD | 9.7 MB | Multi-seed evaluation checkpoint |
| `polarskip_dino_lite_seed45.pth` | Lite w/o PolarSkip (`2.31M`) | RadarHD | 8.9 MB | `59.97 GFLOPs`, `59.73±0.40% F1@20` (3-run) ablation |
| `polarskip_dino_coloradar_fold1_aspen.pth` | Full (LOBO, 4 min) | ColoRadar | 9.7 MB | Trained on `ec_hallways + arpg_lab`, tested on `aspen` |
| `polarskip_dino_coloradar_fold2_arpg_lab.pth` | Full (LOBO, 4 min) | ColoRadar | 9.7 MB | Trained on `ec_hallways + aspen`, tested on `arpg_lab` |
| `polarskip_dino_coloradar_fold3_ec_hallways.pth` | Full (LOBO, 4 min) | ColoRadar | 9.7 MB | Trained on `arpg_lab + aspen`, tested on `ec_hallways` |
