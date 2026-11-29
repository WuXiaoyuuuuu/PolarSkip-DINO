# PolarSkip-DINO

**融合视觉先验与原生极坐标回波的实时单帧毫米波雷达二维点云重建**

[English](README.md) | **简体中文**

![PolarSkip-DINO 综合性能与单帧重建对比](assets/fig1_teaser.png)

PolarSkip-DINO 仅需**单帧 77 GHz 毫米波雷达极坐标热图**，即可在单张 RTX 4090 D 显卡（`Batch=1`）上以 **FP16 40.8 Hz（`24.5 ms` 端到端；逐模块同步 `25.8 ms / 38.7 Hz`）**、**FP32 32.9 Hz（`30.4 ms`）** 的实时速率重建稠密的类激光雷达二维点云，可训练参数量仅为 **2.50M**。

### 核心亮点
- **冻结视觉主干 + 等比例笛卡尔解码**：将完全冻结的自监督视觉主干 **DINOv3-S/16** 经解析逆向双线性映射对齐至等比例米制笛卡尔网格（`42.19 mm/格`），由轻量 U-Net 解码器单步融合重建，消除极坐标横向尺度随距离畸变。
- **轻量极坐标空洞跳连分支 PolarSkip（`+0.19M` 参数）**：全程保留全部 64 个原生方位角采样，配合方位向空洞残差块（`dilation=(1, 2)`）显著收紧墙体中轴定位（全量墙段 `71.9 -> 63.8 mm`；`105,864` 个共同支持墙段 `69.1 -> 56.0 mm`）并提升精细容差对齐（`F1@5cm: 28.18% -> 29.56%`）。
- **免训练双档概率读出（CPU `<1 ms`）**：在弱支持概率带内预留确定性均匀采样配额，有效找回 6 m 以上远场墙段，并支持通过单一密度参数（`d = 0.35 -> 0.25`）免重训切换高覆盖与紧凑输出模式。
- **同精度实时高效**：总参数量 `24.10M`（可训练 `2.50M`）、`63.08 GFLOPs`，FP32 `30.4 ms (32.9 Hz)` / FP16 `24.5 ms (40.8 Hz)`，同精度 FP32 较单步一致性蒸馏扩散基线（`Zhang 等人 [26]`，`59.4 ms`）提速 **1.95 倍**（同 FP16 提速 **2.90 倍**），较 50 步扩散基线（`RadarSFD`）提速 **172.6 倍**。

---

## 网络架构与机理总览

![PolarSkip-DINO 网络架构](assets/fig2_architecture.png)

冻结的 **DINOv3-S/16** 与可训练的 **PolarSkip** 分支并行处理单帧 $256 \times 64$ 极坐标雷达热图，分别提取全局空间结构特征与原生局部回波线索；两路特征经精确逆向双线性映射投影至等比例米制笛卡尔平面，在轻量 U-Net 解码器中单步多尺度融合输出连续占据概率图，最后经亚毫秒级 CPU 双档读出还原为二维米制点云。

![坐标映射与双档读出机理](assets/fig3_mechanism.png)

---

## 主要实验结果

### 1. RadarHD 基准测试（全部 `18,575` 帧官方测试集，19 条轨迹，零泄漏协议）

全部读出超参数仅在训练侧验证轨迹（`116, 127, 138`）上锁定，测试集在选参阶段完全隔离。PolarSkip-DINO 主行汇报三次独立训练（种子 `43, 44, 45`）均值与标准差。

| 方法 | 历史窗口 | 参数量（总 / 可训） | GFLOPs ↓ | FP32 / FP16 延迟 | CD (m) ↓ | MHD (m) ↓ | P@20 ↑ | F1@20 ↑ | F1@10 ↑ | F1@5 ↑ | ≥6m 召回 ↑ | $c_{\mathrm{off}}$ (mm) ↓ | unsup ↓ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net（从头训练）$^\dagger$ | 0 s | 1.93M / 1.93M | 36.88 | 6.6 ms / — | 0.5938 | — | — | 37.10% | 25.67% | 16.26% | 9.58% | 68.9 | 59.6% |
| RadarHD（41 帧滑窗） | 2.0 s | 17.51M / 17.51M | 54.54 | 18.4 ms / — | 0.4587 | 0.5793 | 49.48% | 47.83% | 34.67% | 23.72% | 22.29% | 72.9 | 41.9% |
| RadarSFD（50 步） | 0 s | 868.37M / 865.92M | 18,755.73 | — / 4,228.8 ms | 0.3546 | 0.4121 | 52.24% | 52.92% | 38.24% | 25.52% | 21.81% | 80.6 | 36.1% |
| Zhang 等人 [26]（1 步 CD） | 0 s | 33.99M / 33.99M | 53.02 | 59.4 ms / 71.0 ms | 0.3228 | 0.3748 | 56.18% | 57.87% | 39.06% | 23.18% | **33.77%** | 74.3 | 31.0% |
| **PolarSkip-DINO（默认）** | 0 s | 24.10M / 2.50M | 63.08 | 30.4 ms / 24.5 ms | **0.2997** | 0.3782 | 55.34% | 60.60±0.06% | 43.25% | 29.56±0.19% | 32.59% | 63.8±3.7 | **21.2%** |
| **PolarSkip-DINO（Max-F1）** | 0 s | 24.10M / 2.50M | 63.08 | 30.4 ms / 24.5 ms | 0.3078 | **0.3738** | **59.07%** | **61.14±0.29%** | **43.87%** | **29.87±0.54%** | 26.62% | **63.7±3.5** | 25.8% |
| *RadarSFD（Same-K，942 点）* | *0 s* | *868.37M / 865.92M* | *18,755.73* | *— / 4,228.8 ms* | *0.3546* | *0.4121* | *52.24%* | *52.92%* | *38.24%* | *25.51%* | *21.80%* | *80.6* | *36.1%* |
| ***PolarSkip-DINO（Same-K，942 点）*** | *0 s* | *24.10M / 2.50M* | *63.08* | *30.4 / 24.5 ms* | ***0.3113*** | ***0.3832*** | ***55.35%*** | ***59.04±0.26%*** | ***41.87%*** | ***28.34±0.06%*** | ***28.04%*** | ***64.6*** | ***24.1%*** |

#### 零泄漏数据划分与读出选参核查（全部 `18,575` 帧官方测试集）

| 权重训练轨迹 | 训练侧读出锁定准则 | 点数 | CD (m) ↓ | F1@20 ↑ | F1@5 ↑ | Same-K（对 RadarSFD） | 轨迹胜率 |
|---|---|---:|---:|---:|---:|---:|---:|
| 全部 25 条官方训练轨迹 | Min-CD（`0.006/0.002/0.35`） | 1,433 | 0.2997 | 60.60% | 29.56% | 59.04% 对 52.92% | 18 / 19 |
| 全部 25 条官方训练轨迹 | Max-F1（`0.010/0.00333/0.40`） | 1,096 | 0.3078 | 61.14% | 29.87% | 60.46% 对 52.92% | 19 / 19 |
| 留出后的 22 条训练轨迹 | 留出 Min-CD（`0.006/0.002/0.35`） | 1,238 | 0.3022 | 60.73% | 29.04% | 59.64% 对 52.92% | 19 / 19 |
| 留出后的 22 条训练轨迹 | 留出 Max-F1（`0.010/0.00333/0.40`） | 924 | 0.3184 | 60.19% | 28.53% | 59.82% 对 52.75% | 19 / 19 |

*说明：*
- *基于 RadarHD 官方 LiDAR `.pcd` 真值点云评测（将 `120_{sid}_label.pcd` 文件平铺存放于 `--gt-pcd-dir` 对应目录，全量 `18,575` 帧共 `147,324` 个墙段）；$^\dagger$U-Net 沿用已归档 `18,075` 帧评测。*
- *与 Zhang 等人 [26] 的逐帧等点数（`460` 点/帧，三轮均值）核查：后者在 20 cm 宽容差 F1（`57.87%` 对 `56.04%`）与远场召回（`33.77%` 对 `20.58%`）上更高，而 PolarSkip-DINO 在 5 cm 精细容差（`24.91%` 对 `23.18%`）、墙体中轴偏移（`65.0` 对 `74.3 mm`）与漏墙率（`29.9%` 对 `31.0%`）上依然占优。*
- *下游**全部 19 条测试轨迹**（`1,900` 组帧对）ICP 配准：相邻帧误差降至 **2.09 cm / 0.34°**，较 RadarSFD（`9.50 cm / 1.03°`）缩小 **4.5 倍**，较 Zhang 等人（`11.56 cm / 1.24°`）缩小 **5.5 倍**；`traj_230` 参考位姿二维占据建图达到 `43.4%` IoU、`71.1%` 召回。*

![RadarHD 单帧重建定性对比](assets/fig4_radarhd_qualitative.png)

![轨迹级精度、占据建图与单帧耗时拆解](assets/fig5_quantitative_analysis.png)

### 2. ColoRadar 跨平台与跨场景泛化（3 处未见场景共 `300` 帧）

| 评测协议 | 方法 | `ec_hallways` | `arpg_lab` | `aspen` | 均值 CD ↓ | 均值 F1@20 ↑ | 均值 F1@30 ↑ | ≥5m 召回 ↑ | 限点 F1@20 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原始观测参考 | Raw Radar | 39.28% | 48.75% | 43.14% | 0.4873 | 43.73% | 52.86% | 53.58% | — |
| 零样本迁移 | RadarSFD | 23.97% | 31.83% | 17.12% | 0.7735 | 24.31% | 32.92% | 6.84% | 24.31% |
| 零样本迁移 | **PolarSkip-DINO** | **35.64%** | **47.71%** | **26.18%** | **0.5824** | **36.51%** | **46.68%** | **19.08%** | **32.87%** |
| 三折留一微调（LOBO） | U-Net（从头训练，2000 步） | 42.16% | 42.94% | 43.24% | 0.5701 | 42.78% | 52.25% | 13.23% | 41.35% |
| 三折留一微调（LOBO） | **PolarSkip-DINO（4 分钟，800 步）** | **49.08%** | **55.71%** | **44.86%** | **0.5367** | **49.88%** | **58.63%** | **19.49%** | **47.13%** |

![ColoRadar 跨平台三处未见场景零样本对比](assets/fig6_coloradar_zeroshot.png)

---

## 仓库目录结构

```text
PolarSkip-DINO/
├── README.md                            # 英文说明文档
├── README_zh.md                         # 简体中文说明文档
├── configs/
│   ├── radarhd.yaml                     # RadarHD 零泄漏训练与读出配置
│   ├── coloradar.yaml                   # ColoRadar 零样本与三折留一微调配置
│   └── dev500_sids.json                 # 历史兼容 ID 列表（默认不再排除）
├── polarskip_dino/
│   ├── geometry.py                      # 精确栅格中心极坐标 <-> 笛卡尔投影网格
│   ├── model.py                         # 冻结 DINOv3-S/16 + PolarSkip + 笛卡尔 U-Net
│   ├── loss.py                          # ROI 归一化加权 BCE + 线性 Soft-Dice 联合损失
│   ├── readout.py                       # 免训练连续浮点双档概率读出
│   ├── dataset.py                       # RadarHD dataset_5 加载与 ColoRadar 水平切片辅助
│   └── metrics.py                       # CD、MHD、P@20、F1@20/10/5cm、远场召回与墙段偏移
├── scripts/
│   ├── train.py                         # 训练 PolarSkip-DINO（Full 或 Lite）
│   ├── eval_radarhd.py                  # 全量 18,575 帧 RadarHD 评估脚本（含 Same-K 与墙段）
│   ├── eval_downstream_icp_mapping.py   # 全 19 条轨迹 ICP 配准与二维占据建图脚本
│   ├── eval_coloradar.py                # ColoRadar 零样本与三折留一评估脚本
│   ├── infer_single.py                  # 单帧推理与鸟瞰图可视化示例
│   └── benchmark_latency.py             # 严格 Batch=1 同精度 FP32/FP16 时延测试
├── checkpoints/                         # 预训练解码器权重（论文录用后公开）
├── assets/                              # 论文主图资源（图 1–6）
└── requirements.txt
```

---

## 环境安装

```bash
conda create -n polarskip python=3.11 -y
conda activate polarskip
pip install -r requirements.txt
```

请克隆 Meta 官方 [DINOv3](https://github.com/facebookresearch/dinov3) 仓库（或通过 `torch.hub` 自动拉取）并准备 `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` 预训练权重。轻量解码器权重（约 `9.7 MB`）将在论文录用后公开，存放方式见 [`checkpoints/README.md`](checkpoints/README.md)。

---

## 快速开始

### 1. 单帧推理示例
```bash
python scripts/infer_single.py \
  --radar-png /path/to/RadarHD/dataset_5/test/radar/R_232_354.png \
  --lidar-png /path/to/RadarHD/dataset_5/test/lidar/L_232_354.png \
  --checkpoint checkpoints/polarskip_dino_radarhd_seed45.pth \
  --dino-weights /path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --dinov3-repo /path/to/dinov3 \
  --out-prefix outputs/demo_232_354
```
如需切换至**紧凑模式**（免重训，输出点数减少约 22%），附加参数 `--budget-frac 0.25` 即可。

### 2. 在 RadarHD 全部 `18,575` 帧官方测试集上评估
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
附加 `--same-k-ref-dir /path/to/baseline_pcds` 可运行逐帧等点数配对评测，附加 `--tau-hi 0.01 --tau-lo 0.00333 --budget-frac 0.40` 可切换至 Max-F1 读出工作点。

### 3. 从头训练（单卡约 40 分钟）
```bash
python scripts/train.py \
  --config configs/radarhd.yaml \
  --data-root /path/to/RadarHD/dataset_5 \
  --dino-weights /path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --dinov3-repo /path/to/dinov3 \
  --variant full \
  --seed 45
```
传入 `--exclude-trajs 116 127 138` 可复现严格留出训练侧验证轨迹的 22 轨重训协议。

### 4. 严格 `Batch=1` 同精度推理时延测试（FP32 / FP16）
```bash
python scripts/benchmark_latency.py \
  --dino-weights /path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --dinov3-repo /path/to/dinov3 \
  --checkpoint checkpoints/polarskip_dino_radarhd_seed45.pth \
  --radar-dir /path/to/RadarHD/dataset_5/test/radar \
  --precision fp16
```

### 5. 全 19 条轨迹下游 ICP 与 ColoRadar 跨平台评估
```bash
python scripts/eval_downstream_icp_mapping.py --help
python scripts/eval_coloradar.py --help
```

---

## 数据集与致谢

- **RadarHD**：从 [akarsh-prabhakara/RadarHD](https://github.com/akarsh-prabhakara/RadarHD) 下载 `dataset_5`。
- **ColoRadar**：从 [arpg.github.io/coloradar](https://arpg.github.io/coloradar/) 下载序列与标定文件。
- 本项目基于 [Meta DINOv3](https://github.com/facebookresearch/dinov3) 的冻结自监督视觉表征构建。

## 引用

```bibtex
@article{polarskip_dino_2026,
  title   = {PolarSkip-DINO: Real-Time Single-Frame Millimeter-Wave Radar 2D Point Cloud Reconstruction via Visual Priors and Native Polar Echoes},
  author  = {Author List},
  year    = {2026}
}
```
