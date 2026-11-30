#!/usr/bin/env python3
"""Downstream 2D Point-to-Point ICP registration, self-odometry ATE, and 2D occupancy grid mapping."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polarskip_dino import PolarSkipDINO, RadarGeometry, dual_tier_readout, polar_lidar_to_points


def _pts_to_pcd(pts: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    if len(pts) > 0:
        pcd.points = o3d.utility.Vector3dVector(np.column_stack([pts[:, :2], np.zeros(len(pts))]).astype(np.float64))
    return pcd


def icp_pair(src: np.ndarray, dst: np.ndarray, max_corr: float = 0.30) -> Tuple[bool, np.ndarray]:
    """Run 2D point-to-point ICP with fixed convergence gate (fitness >= 0.30, RMSE < 0.20 m)."""
    if len(src) < 10 or len(dst) < 10:
        return False, np.eye(4)
    reg = o3d.pipelines.registration.registration_icp(
        _pts_to_pcd(src),
        _pts_to_pcd(dst),
        max_corr,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
    )
    return bool(reg.fitness >= 0.30 and reg.inlier_rmse < 0.20), reg.transformation


def rasterize_occupancy(pts_world_list: List[np.ndarray], bounds: Tuple[float, float, float, float], res: float = 0.10) -> np.ndarray:
    """Accumulate per-frame occupancy hits on a 0.10 m 2D grid."""
    xmin, xmax, ymin, ymax = bounds
    nx, ny = int(np.ceil((xmax - xmin) / res)), int(np.ceil((ymax - ymin) / res))
    counts = np.zeros((nx, ny), dtype=np.int32)
    for pts in pts_world_list:
        if len(pts) == 0:
            continue
        ix = np.floor((pts[:, 0] - xmin) / res).astype(np.int64)
        iy = np.floor((pts[:, 1] - ymin) / res).astype(np.int64)
        mask = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        if mask.any():
            counts.flat[np.unique(ix[mask] * ny + iy[mask])] += 1
    return counts


def occupancy_metrics(pred_grid: np.ndarray, gt_grid: np.ndarray) -> Dict[str, float]:
    inter = int(np.logical_and(pred_grid, gt_grid).sum())
    union = int(np.logical_or(pred_grid, gt_grid).sum())
    tp_fp, tp_fn = int(pred_grid.sum()), int(gt_grid.sum())
    return {
        "iou": float(inter / union) if union > 0 else 0.0,
        "precision": float(inter / tp_fp) if tp_fp > 0 else 0.0,
        "recall": float(inter / tp_fn) if tp_fn > 0 else 0.0,
    }


def chain_poses(pts_list: List[np.ndarray]) -> List[np.ndarray]:
    """Chain consecutive-frame 2D point-to-point ICP transforms into a self-odometry pose trajectory."""
    poses = [np.eye(4)]
    for i in range(len(pts_list) - 1):
        ok, T = icp_pair(pts_list[i + 1], pts_list[i])
        poses.append(poses[-1] @ (T if ok else np.eye(4)))
    return poses


def ate_rmse_xy(pred_poses: List[np.ndarray], gt_poses: List[np.ndarray]) -> float:
    """Compute 2D Absolute Trajectory Error (ATE RMSE in meters) from initial-aligned pose chains."""
    errs = [float(np.hypot(p[0, 3] - g[0, 3], p[1, 3] - g[1, 3])) for p, g in zip(pred_poses, gt_poses)]
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else 0.0


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate consecutive-frame ICP, self-odometry ATE, & 2D occupancy mapping")
    parser.add_argument("--data-root", type=str, required=True, help="RadarHD dataset_5 root")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dino-weights", type=str, required=True)
    parser.add_argument("--dinov3-repo", type=str, default=None)
    parser.add_argument("--variant", choices=["full", "lite"], default="full")
    parser.add_argument("--traj", type=str, default=None, help="Optional single trajectory ID (e.g. 230); omit for all 19")
    parser.add_argument("--start-idx", type=int, default=None)
    parser.add_argument("--end-idx", type=int, default=None)
    parser.add_argument("--map-frames", type=int, default=120, help="Contiguous frames per trajectory for self-odometry mapping")
    parser.add_argument("--hit-thresh", type=int, default=5)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    geom = RadarGeometry(device=device)
    model = PolarSkipDINO(args.dino_weights, dinov3_repo=args.dinov3_repo, use_polar_skip=(args.variant == "full")).to(device).eval()
    model.load_decoder_checkpoint(args.checkpoint)

    radar_dir = Path(args.data_root) / "test" / "radar"
    lidar_dir = Path(args.data_root) / "test" / "lidar"
    by_traj: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for p in sorted(radar_dir.glob("R_*.png")):
        sid = p.stem[2:]
        tr, idx_s = sid.split("_")
        idx = int(idx_s)
        if args.traj and tr != args.traj:
            continue
        if args.start_idx is not None and idx < args.start_idx:
            continue
        if args.end_idx is not None and idx > args.end_idx:
            continue
        by_traj[tr].append((idx, sid))

    t1_dt, t1_dyaw, t2_dt, t2_dyaw = [], [], [], []
    t1_total, t1_conv, t2_total, t2_conv = 0, 0, 0, 0
    per_traj_map: Dict[str, Dict[str, float]] = {}

    for tr in sorted(by_traj):
        frames = sorted(by_traj[tr])
        if args.start_idx is None and args.end_idx is None and len(frames) > args.map_frames:
            frames = frames[: args.map_frames]
        preds, gts = {}, {}
        for _, sid in frames:
            raw = np.asarray(Image.open(radar_dir / f"R_{sid}.png").convert("L"), dtype=np.float32) / 255.0
            lid = np.asarray(Image.open(lidar_dir / f"L_{sid}.png").convert("L"), dtype=np.uint8)
            gts[sid] = polar_lidar_to_points(lid)[:, :2]
            t_raw = torch.from_numpy(raw).unsqueeze(0).unsqueeze(0).to(device)
            prob = (torch.sigmoid(model(t_raw, geom)) * geom.m_roi_256.float()).squeeze().cpu().numpy()
            preds[sid] = dual_tier_readout(prob, sample_id=sid, roi_mask=geom.m_roi_256_np)[:, :2]

        ordered_sids = [sid for _, sid in frames]
        gt_poses = [np.eye(4)]
        pred_poses = [np.eye(4)]
        for i in range(len(ordered_sids) - 1):
            s0, s1 = ordered_sids[i], ordered_sids[i + 1]
            ok_gt, T_gt = icp_pair(gts[s1], gts[s0])
            gt_poses.append(gt_poses[-1] @ (T_gt if ok_gt else np.eye(4)))
            ok_p, T_p = icp_pair(preds[s1], preds[s0])
            pred_poses.append(pred_poses[-1] @ (T_p if ok_p else np.eye(4)))
            if ok_gt:
                t1_total += 1
                if ok_p:
                    t1_conv += 1
                    dT = np.linalg.inv(T_gt) @ T_p
                    t1_dt.append(float(np.hypot(dT[0, 3], dT[1, 3])) * 100.0)
                    t1_dyaw.append(float(abs(np.degrees(np.arctan2(dT[1, 0], dT[0, 0])))))
        for i in range(len(ordered_sids) - 2):
            s0, s2 = ordered_sids[i], ordered_sids[i + 2]
            ok_gt, T_gt = icp_pair(gts[s2], gts[s0])
            ok_p, T_p = icp_pair(preds[s2], preds[s0])
            if ok_gt:
                t2_total += 1
                if ok_p:
                    t2_conv += 1
                    dT = np.linalg.inv(T_gt) @ T_p
                    t2_dt.append(float(np.hypot(dT[0, 3], dT[1, 3])) * 100.0)
                    t2_dyaw.append(float(abs(np.degrees(np.arctan2(dT[1, 0], dT[0, 0])))))

        w_gt = [gts[s] @ gt_poses[i][:2, :2].T + gt_poses[i][:2, 3] for i, s in enumerate(ordered_sids)]
        w_pr_self = [preds[s] @ pred_poses[i][:2, :2].T + pred_poses[i][:2, 3] for i, s in enumerate(ordered_sids)]
        w_pr_ref = [preds[s] @ gt_poses[i][:2, :2].T + gt_poses[i][:2, 3] for i, s in enumerate(ordered_sids)]
        cat = np.concatenate(w_gt + w_pr_self + w_pr_ref, axis=0)
        bounds = (float(cat[:, 0].min() - 0.5), float(cat[:, 0].max() + 0.5), float(cat[:, 1].min() - 0.5), float(cat[:, 1].max() + 0.5))
        gt_occ = rasterize_occupancy(w_gt, bounds) >= 1
        self_m = occupancy_metrics(rasterize_occupancy(w_pr_self, bounds) >= args.hit_thresh, gt_occ)
        ref_m = occupancy_metrics(rasterize_occupancy(w_pr_ref, bounds) >= args.hit_thresh, gt_occ)
        per_traj_map[tr] = {
            "ate_rmse_m": ate_rmse_xy(pred_poses, gt_poses),
            "self_iou": self_m["iou"],
            "self_precision": self_m["precision"],
            "self_recall": self_m["recall"],
            "ref_iou": ref_m["iou"],
        }

    summary: Dict[str, object] = {
        "n_trajs": len(per_traj_map),
        "adj_icp_cm": float(np.mean(t1_dt)) if t1_dt else None,
        "adj_icp_deg": float(np.mean(t1_dyaw)) if t1_dyaw else None,
        "adj_conv_rate": float(t1_conv / t1_total) if t1_total else None,
        "stride2_icp_cm": float(np.mean(t2_dt)) if t2_dt else None,
        "stride2_icp_deg": float(np.mean(t2_dyaw)) if t2_dyaw else None,
        "stride2_conv_rate": float(t2_conv / t2_total) if t2_total else None,
        "self_ate_rmse_m": float(np.mean([v["ate_rmse_m"] for v in per_traj_map.values()])) if per_traj_map else None,
        "self_map_iou": float(np.mean([v["self_iou"] for v in per_traj_map.values()])) if per_traj_map else None,
        "self_map_precision": float(np.mean([v["self_precision"] for v in per_traj_map.values()])) if per_traj_map else None,
        "self_map_recall": float(np.mean([v["self_recall"] for v in per_traj_map.values()])) if per_traj_map else None,
        "per_traj": per_traj_map,
    }
    print(json.dumps(summary, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
