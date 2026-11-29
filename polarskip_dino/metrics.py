"""Point-cloud evaluation metrics: CD, MHD, multi-tolerance F1, far-field recall, and wall-patch alignment."""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

WALL_PATCH_PARAMS = {
    "anchor_bucket_m": 0.50,
    "fit_radius_m": 0.40,
    "minimum_fit_points": 12,
    "minimum_eigenvalue_ratio": 8.0,
    "minimum_tangent_q90_q10_m": 0.45,
    "maximum_gt_normal_q90_q10_m": 0.18,
    "multiline_normal_gap_m": 0.08,
    "multiline_min_points_each_side": 4,
    "minimum_center_spacing_m": 0.90,
    "maximum_patches_per_frame": 20,
    "tangent_endpoint_margin_m": 0.05,
    "continuity_normal_tolerance_m": 0.20,
}


def compute_pointcloud_metrics(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    thresholds: Sequence[float] = (0.20, 0.10, 0.05),
    far_range_m: float = 6.0,
) -> Dict[str, Optional[float]]:
    """Compute bidirectional CD, MHD, multi-tolerance Precision/Recall/F1, and far-field recall."""
    n_pred = int(len(pred_pts))
    n_gt = int(len(gt_pts))
    res: Dict[str, Optional[float]] = {
        "pts": float(n_pred),
        "cd": None,
        "mhd": None,
        "p2g": None,
        "g2p": None,
        "far_recall": None,
    }
    for thr in thresholds:
        cm = int(round(thr * 100))
        res[f"f1_{cm}cm"] = 0.0
        res[f"p_{cm}cm"] = 0.0
        res[f"r_{cm}cm"] = 0.0

    if n_gt == 0:
        return res
    gt_xy = gt_pts[:, :2].astype(np.float64)
    gt_r = np.hypot(gt_xy[:, 0], gt_xy[:, 1])
    far_mask = gt_r >= far_range_m
    has_far = bool(far_mask.any())

    if n_pred == 0:
        if has_far:
            res["far_recall"] = 0.0
        return res

    pred_xy = pred_pts[:, :2].astype(np.float64)
    d_p2g = cKDTree(gt_xy).query(pred_xy, k=1)[0]
    d_g2p = cKDTree(pred_xy).query(gt_xy, k=1)[0]

    p2g = float(np.mean(d_p2g))
    g2p = float(np.mean(d_g2p))
    res["p2g"] = p2g
    res["g2p"] = g2p
    res["cd"] = 0.5 * (p2g + g2p)
    res["mhd"] = max(p2g, g2p)

    for thr in thresholds:
        cm = int(round(thr * 100))
        p = float(np.mean(d_p2g <= thr))
        r = float(np.mean(d_g2p <= thr))
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
        res[f"p_{cm}cm"] = p
        res[f"r_{cm}cm"] = r
        res[f"f1_{cm}cm"] = f1

    if has_far:
        res["far_recall"] = float(np.mean(d_g2p[far_mask] <= 0.20))
    return res


def _canonical_axis(v: np.ndarray) -> np.ndarray:
    v = v / np.linalg.norm(v)
    if v[0] < 0 or (abs(v[0]) < 1e-12 and v[1] < 0):
        v = -v
    return v


def extract_gt_wall_patches(gt_pts: np.ndarray, sample_id: str) -> List[Dict]:
    """Extract deterministic local linear wall patches from LiDAR reference points."""
    gt_xy = gt_pts[:, :2].astype(np.float64)
    if len(gt_xy) < WALL_PATCH_PARAMS["minimum_fit_points"]:
        return []
    bucket = WALL_PATCH_PARAMS["anchor_bucket_m"]
    buckets: Dict[Tuple[int, int], List[int]] = {}
    bx = np.floor(gt_xy[:, 0] / bucket).astype(int)
    by = np.floor(gt_xy[:, 1] / bucket).astype(int)
    for idx, key in enumerate(zip(bx.tolist(), by.tolist())):
        buckets.setdefault(key, []).append(idx)

    cands: List[Dict] = []
    r2 = WALL_PATCH_PARAMS["fit_radius_m"] ** 2
    for key in sorted(buckets):
        anchor = np.mean(gt_xy[buckets[key]], axis=0)
        rel_all = gt_xy - anchor
        local = gt_xy[np.einsum("ij,ij->i", rel_all, rel_all) <= r2]
        if len(local) < WALL_PATCH_PARAMS["minimum_fit_points"]:
            continue
        center = np.mean(local, axis=0)
        centered = local - center
        cov = centered.T @ centered / max(len(local), 1)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)
        minor, major = float(vals[order[0]]), float(vals[order[1]])
        if major / max(minor, 1e-12) < WALL_PATCH_PARAMS["minimum_eigenvalue_ratio"]:
            continue
        tangent = _canonical_axis(vecs[:, order[1]])
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        t = centered @ tangent
        n = centered @ normal
        if float(np.quantile(t, 0.90) - np.quantile(t, 0.10)) < WALL_PATCH_PARAMS["minimum_tangent_q90_q10_m"]:
            continue
        if float(np.quantile(n, 0.90) - np.quantile(n, 0.10)) > WALL_PATCH_PARAMS["maximum_gt_normal_q90_q10_m"]:
            continue
        ordered_n = np.sort(n)
        m_side = WALL_PATCH_PARAMS["multiline_min_points_each_side"]
        if any(
            ordered_n[i] - ordered_n[i - 1] > WALL_PATCH_PARAMS["multiline_normal_gap_m"]
            for i in range(m_side, len(ordered_n) - m_side + 1)
        ):
            continue
        cands.append({
            "origin": center,
            "tangent": tangent,
            "normal": normal,
            "t_min": float(np.quantile(t, 0.05) - WALL_PATCH_PARAMS["tangent_endpoint_margin_m"]),
            "t_max": float(np.quantile(t, 0.95) + WALL_PATCH_PARAMS["tangent_endpoint_margin_m"]),
            "gt_n_median": float(np.median(n)),
            "selection_hash": hashlib.sha256(f"{sample_id}|{key[0]}|{key[1]}".encode()).hexdigest(),
        })

    cands.sort(key=lambda p: p["selection_hash"])
    selected: List[Dict] = []
    min_sp = WALL_PATCH_PARAMS["minimum_center_spacing_m"]
    for patch in cands:
        if any(np.hypot(*(patch["origin"] - p["origin"])) < min_sp for p in selected):
            continue
        selected.append(patch)
        if len(selected) >= WALL_PATCH_PARAMS["maximum_patches_per_frame"]:
            break
    return selected


def compute_wall_patch_offsets(pred_pts: np.ndarray, patches: List[Dict]) -> Tuple[List[float], int]:
    """Compute absolute centerline normal offsets (meters) on supported patches and unsupported count."""
    if not patches:
        return [], 0
    pred_xy = pred_pts[:, :2].astype(np.float64) if len(pred_pts) > 0 else np.empty((0, 2), dtype=np.float64)
    tol = WALL_PATCH_PARAMS["continuity_normal_tolerance_m"]
    offsets: List[float] = []
    unsup = 0
    for patch in patches:
        if len(pred_xy) == 0:
            unsup += 1
            continue
        rel = pred_xy - patch["origin"]
        t = rel @ patch["tangent"]
        n = rel @ patch["normal"]
        in_band = (t >= patch["t_min"]) & (t <= patch["t_max"]) & (np.abs(n - patch["gt_n_median"]) <= tol)
        if np.any(in_band):
            offsets.append(abs(float(np.median(n[in_band])) - patch["gt_n_median"]))
        else:
            unsup += 1
    return offsets, unsup
