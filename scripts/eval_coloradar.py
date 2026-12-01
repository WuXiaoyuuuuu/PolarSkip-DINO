#!/usr/bin/env python3
"""Zero-shot transfer and 3-fold Leave-One-Building-Out (LOBO) fine-tuning/evaluation on ColoRadar."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskip_dino import (
    PolarSkipDINO,
    RadarGeometry,
    compute_cartesian_target,
    compute_pointcloud_metrics,
    compute_roi_wbce_dice_loss,
    dual_tier_readout,
    polar_lidar_to_points,
    subsample_same_k,
)


class ColoRadarProjectedDataset(Dataset):
    """Dataset of projected 256x64 polar radar PNGs and paired 256x512 polar LiDAR PNGs."""

    def __init__(self, scene_dirs: List[Path]):
        self.pairs = []
        for sdir in scene_dirs:
            rdir, ldir = sdir / "radar", sdir / "lidar"
            for rp in sorted(rdir.glob("R_*.png")):
                sid = rp.stem[2:]
                lp = ldir / f"L_{sid}.png"
                if lp.is_file():
                    self.pairs.append((f"{sdir.name}_{sid}", rp, lp))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        sid, rp, lp = self.pairs[idx]
        raw = np.asarray(Image.open(rp).convert("L"), dtype=np.float32) / 255.0
        lid_u8 = np.asarray(Image.open(lp).convert("L"), dtype=np.uint8)
        return {
            "sample_id": sid,
            "raw_polar": torch.from_numpy(raw).unsqueeze(0),
            "lidar_polar": torch.from_numpy((lid_u8 > 0).astype(np.float32)).unsqueeze(0),
            "lidar_u8": lid_u8,
        }


def _infinite_loader(ds: Dataset, batch_size: int, num_workers: int = 2):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    while True:
        for batch in loader:
            yield batch


def eval_scene(
    model: PolarSkipDINO,
    scene_dir: Path,
    geom: RadarGeometry,
    device: torch.device,
    readout_cfg: dict,
    cap_k: Optional[int],
) -> dict:
    ds = ColoRadarProjectedDataset([scene_dir])
    model.eval()
    rows, capped = [], []
    with torch.inference_mode():
        for i in range(len(ds)):
            item = ds[i]
            raw = item["raw_polar"].unsqueeze(0).to(device)
            prob = (torch.sigmoid(model(raw, geom)) * geom.m_roi_256.float()).squeeze().cpu().numpy()
            pred = dual_tier_readout(
                prob,
                sample_id=str(item["sample_id"]),
                tau_hi=float(readout_cfg["tau_hi"]),
                tau_lo=float(readout_cfg["tau_lo"]),
                budget_frac=float(readout_cfg.get("budget_frac", 0.35)),
                weak_frac=float(readout_cfg.get("weak_frac", 0.15)),
                max_points=int(readout_cfg.get("max_points", 1750)),
                roi_mask=geom.m_roi_256_np,
            )
            gt = polar_lidar_to_points(item["lidar_u8"])
            rows.append(compute_pointcloud_metrics(pred, gt, thresholds=(0.20, 0.30), far_range_m=5.0))
            if cap_k is not None:
                pred_cap = subsample_same_k(pred, min(len(pred), cap_k), sample_id=str(item["sample_id"]))
                capped.append(compute_pointcloud_metrics(pred_cap, gt, thresholds=(0.20,), far_range_m=5.0))
    out = {
        "n_frames": len(rows),
        "cd": float(np.mean([r["cd"] for r in rows if r["cd"] is not None])),
        "mhd": float(np.mean([r["mhd"] for r in rows if r["mhd"] is not None])),
        "f1_20cm": float(np.mean([r["f1_20cm"] for r in rows])),
        "f1_30cm": float(np.mean([r["f1_30cm"] for r in rows])),
        "recall_ge5m": float(np.mean([r["far_recall"] for r in rows if r["far_recall"] is not None])),
    }
    if capped:
        out["capped_f1_20cm"] = float(np.mean([r["f1_20cm"] for r in capped]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot and 3-fold LOBO fine-tuning/evaluation on ColoRadar")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs/coloradar.yaml"))
    parser.add_argument("--projected-root", type=str, required=True, help="Directory with {ec_hallways,arpg_lab,aspen}/{train,eval}/{radar,lidar}")
    parser.add_argument("--checkpoint", type=str, required=True, help="RadarHD pretrained decoder .pth")
    parser.add_argument("--dino-weights", type=str, required=True)
    parser.add_argument("--dinov3-repo", type=str, default=None)
    parser.add_argument("--mode", choices=["zeroshot", "lobo"], default="zeroshot")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    scenes = list(cfg["data"]["scenes"])
    cap_k = int(cfg.get("evaluation", {}).get("capped_points", 945))
    root = Path(args.projected_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    geom = RadarGeometry(device=device)
    results = {}

    if args.mode == "zeroshot":
        model = PolarSkipDINO(args.dino_weights, dinov3_repo=args.dinov3_repo, use_polar_skip=True).to(device)
        model.load_decoder_checkpoint(args.checkpoint)
        rcfg = cfg["readout_zeroshot"]
        for sc in scenes:
            results[sc] = eval_scene(model, root / sc / "eval", geom, device, readout_cfg=rcfg, cap_k=cap_k)
    else:
        acfg = cfg["lobo_adapt"]
        rcfg = cfg["readout_lobo"]
        total_steps = int(acfg["steps"])
        batch_size = int(acfg["batch_size"])
        pos_weight = float(acfg.get("pos_weight", 3.0))

        for held_out in scenes:
            src_scenes = [s for s in scenes if s != held_out]
            half_bs = max(1, batch_size // len(src_scenes))
            src_iters = [
                _infinite_loader(ColoRadarProjectedDataset([root / s / "train"]), batch_size=half_bs)
                for s in src_scenes
            ]
            model = PolarSkipDINO(args.dino_weights, dinov3_repo=args.dinov3_repo, use_polar_skip=True).to(device)
            model.load_decoder_checkpoint(args.checkpoint)
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=float(acfg["lr"]), weight_decay=float(acfg["weight_decay"]))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-6)
            model.train()
            for _ in range(total_steps):
                batches = [next(it) for it in src_iters]
                raw = torch.cat([b["raw_polar"] for b in batches], dim=0).to(device)
                lid = torch.cat([b["lidar_polar"] for b in batches], dim=0).to(device)
                loss, _, _ = compute_roi_wbce_dice_loss(
                    model(raw, geom),
                    compute_cartesian_target(lid, geom),
                    geom.m_roi_256,
                    pos_weight=pos_weight,
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
            results[held_out] = eval_scene(model, root / held_out / "eval", geom, device, readout_cfg=rcfg, cap_k=cap_k)

    print(json.dumps(results, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
