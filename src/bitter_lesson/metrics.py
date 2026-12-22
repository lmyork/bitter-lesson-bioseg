"""Shared decoding, alignment diagnostics, and segmentation evaluation primitives."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy import ndimage, optimize

VIVID_PALETTE_BGR = np.array(
    [
        [45, 45, 255],
        [255, 230, 30],
        [30, 235, 255],
        [240, 50, 240],
        [50, 255, 50],
        [255, 95, 45],
        [35, 145, 255],
        [255, 120, 180],
        [180, 255, 40],
        [135, 65, 255],
        [30, 255, 185],
        [220, 40, 140],
        [255, 200, 130],
        [110, 185, 255],
        [140, 255, 140],
        [190, 160, 255],
        [45, 195, 255],
        [255, 175, 40],
        [95, 255, 235],
        [255, 70, 120],
        [80, 100, 255],
        [200, 255, 210],
        [170, 50, 220],
        [40, 205, 110],
        [255, 145, 225],
        [120, 230, 255],
        [245, 220, 180],
        [150, 150, 255],
    ],
    dtype=np.uint8,
)


def aspect_tuple(aspect_ratio: str) -> tuple[int, int]:
    w_s, h_s = aspect_ratio.split(":")
    return int(w_s), int(h_s)


def pad_to_aspect(
    img: np.ndarray,
    aspect_ratio: str,
    pad_val: tuple[int, int, int] = (0, 0, 0),
) -> tuple[np.ndarray, dict[str, int]]:
    aw, ah = aspect_tuple(aspect_ratio)
    h, w = img.shape[:2]
    target_ar = aw / ah
    cur_ar = w / h
    if cur_ar < target_ar:
        new_w, new_h = round(h * target_ar), h
    else:
        new_w, new_h = w, round(w / target_ar)
    pl = (new_w - w) // 2
    pr = new_w - w - pl
    pt = (new_h - h) // 2
    pb = new_h - h - pt
    padded = cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=pad_val)
    return padded, {"w": w, "h": h, "new_w": new_w, "new_h": new_h, "pl": pl, "pr": pr, "pt": pt, "pb": pb}


def unpad_roi(out_bgr: np.ndarray, pad_info: dict[str, int]) -> np.ndarray:
    nh, nw = pad_info["new_h"], pad_info["new_w"]
    oh, ow = out_bgr.shape[:2]
    sx0 = max(0, round(pad_info["pl"] / nw * ow))
    sx1 = min(ow, round((pad_info["pl"] + pad_info["w"]) / nw * ow))
    sy0 = max(0, round(pad_info["pt"] / nh * oh))
    sy1 = min(oh, round((pad_info["pt"] + pad_info["h"]) / nh * oh))
    return out_bgr[sy0:sy1, sx0:sx1]


def decode_nearest_palette(
    out_bgr: np.ndarray,
    palette_bgr: np.ndarray,
    target_hw: tuple[int, int] | None = None,
    include_qc90: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Map generated BGR pixels to nearest discrete palette class ID with zero medianBlur."""
    diff = out_bgr[:, :, None, :].astype(np.int32) - palette_bgr[None, None, :, :].astype(np.int32)
    dist2 = np.sum(diff * diff, axis=3)
    cls_nat = np.argmin(dist2, axis=2).astype(np.uint8)
    min_dist = np.sqrt(np.min(dist2, axis=2))
    qc: dict[str, Any] = {
        "palette_qc_pct_60": round(float(np.mean(min_dist < 60.0) * 100.0), 3),
        "mean_rgb_residual": round(float(np.mean(min_dist)), 3),
    }
    if include_qc90:
        qc["palette_qc_pct_90"] = round(float(np.mean(min_dist < 90.0) * 100.0), 3)
    if target_hw is not None:
        th, tw = target_hw
        cls_nat = cv2.resize(cls_nat, (tw, th), interpolation=cv2.INTER_NEAREST)
    return cls_nat, qc


def boundary_f1(pred: np.ndarray, gt: np.ndarray, radius: int = 5) -> float:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    pd = cv2.dilate(pred.astype(np.uint8), k) > 0
    gd = cv2.dilate(gt.astype(np.uint8), k) > 0
    p = float((pred & gd).sum()) / float(pred.sum()) if pred.sum() else 0.0
    r = float((gt & pd).sum()) / float(gt.sum()) if gt.sum() else 0.0
    return (2.0 * p * r / (p + r)) if (p + r) else 0.0


def binary_stats(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float, float, tuple[int, int, int]]:
    tp = int((pred & gt).sum())
    fp = int((pred & (~gt)).sum())
    fn = int(((~pred) & gt).sum())
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return iou, f1, prec, rec, (tp, fp, fn)


def shift_diagnostic(
    pred: np.ndarray,
    gt: np.ndarray,
    max_shift: int = 8,
    step: int = 2,
    downsample_hw: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Check whether integer translation shifts improve binary IoU (misalignment check)."""
    scale = 1
    p_arr = pred.astype(np.uint8)
    g_arr = gt.astype(np.uint8)
    if downsample_hw is not None:
        dw, dh = downsample_hw
        scale = max(1, round(pred.shape[1] / dw))
        p_arr = cv2.resize(p_arr, (dw, dh), interpolation=cv2.INTER_NEAREST)
        g_arr = cv2.resize(g_arr, (dw, dh), interpolation=cv2.INTER_NEAREST)
        rng = range(-max_shift // scale, max_shift // scale + 1)
    else:
        rng = range(-max_shift, max_shift + 1, step)

    p_b = p_arr > 0
    g_b = g_arr > 0
    u0 = float((p_b | g_b).sum())
    base = float((p_b & g_b).sum()) / u0 if u0 else 0.0
    best_iou, best_dx, best_dy = base, 0, 0
    h, w = p_arr.shape
    for dy in rng:
        for dx in rng:
            if dx == 0 and dy == 0:
                continue
            mat = np.float32([[1, 0, dx], [0, 1, dy]])
            sh = cv2.warpAffine(p_arr, mat, (w, h), flags=cv2.INTER_NEAREST) > 0
            u = float((sh | g_b).sum())
            sc = float((sh & g_b).sum()) / u if u else 0.0
            if sc > best_iou:
                best_iou, best_dx, best_dy = sc, dx * scale, dy * scale
    return {"best_shift_dx_px": best_dx, "best_shift_dy_px": best_dy, "iou_gain": round(best_iou - base, 4)}


def compute_confusion_matrix(pred_cls: np.ndarray, gt_cls: np.ndarray, n_classes: int) -> np.ndarray:
    idx = gt_cls.astype(np.int64) * n_classes + pred_cls.astype(np.int64)
    return np.bincount(idx.ravel(), minlength=n_classes * n_classes).reshape((n_classes, n_classes))


def pearson_corr(gt_vals: np.ndarray, pred_vals: np.ndarray) -> dict[str, Any]:
    if len(gt_vals) >= 2 and np.std(gt_vals) > 0 and np.std(pred_vals) > 0:
        r_v = float(np.corrcoef(gt_vals, pred_vals)[0, 1])
        return {"pearson_r": round(r_v, 4), "r2": round(r_v ** 2, 4), "mae_pp": round(float(np.mean(np.abs(pred_vals - gt_vals))), 3)}
    return {"pearson_r": 0.0, "r2": 0.0, "mae_pp": round(float(np.mean(np.abs(pred_vals - gt_vals))) if len(gt_vals) else 0.0, 3)}


def decode_vivid_instances(
    out_bgr: np.ndarray,
    target_size: int,
    *,
    val_min: int,
    sat_min: int,
    val_hi: int,
    min_blob_ref: int,
    close_k: int,
    min_seed_ref: int,
    seed_floor: int,
    edt_radius_ref: float,
    post_min_area: int = 0,
    out_dtype: Any = np.uint16,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Shared vivid-color instance decoder: foreground cleanup -> bilateral flatness -> EDT Voronoi."""
    H, W = out_bgr.shape[:2]
    val = np.max(out_bgr, axis=2).astype(np.int32)
    sat = val - np.min(out_bgr, axis=2).astype(np.int32)
    fg_raw = (val > val_min) & ((sat > sat_min) | (val > val_hi))

    scale_area = (H * W) / float(1024 * 1024)
    min_blob = max(30, round(min_blob_ref * scale_area))
    n_fg, fg_lbl, fg_stats, _ = cv2.connectedComponentsWithStats(fg_raw.astype(np.uint8), connectivity=8)
    fg_clean = np.zeros((H, W), dtype=bool)
    for cid in range(1, n_fg):
        if fg_stats[cid, cv2.CC_STAT_AREA] >= min_blob:
            fg_clean[fg_lbl == cid] = True

    fg_closed = (
        cv2.morphologyEx(
            fg_clean.astype(np.uint8),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)),
        )
        > 0
    )

    smooth = cv2.bilateralFilter(out_bgr, d=7, sigmaColor=28, sigmaSpace=7).astype(np.float32)
    max_step = np.zeros((H, W), dtype=np.float32)
    dr = np.sqrt(np.sum((smooth[:, 1:] - smooth[:, :-1]) ** 2, axis=2))
    max_step[:, :-1] = np.maximum(max_step[:, :-1], dr)
    max_step[:, 1:] = np.maximum(max_step[:, 1:], dr)
    dd = np.sqrt(np.sum((smooth[1:, :] - smooth[:-1, :]) ** 2, axis=2))
    max_step[:-1, :] = np.maximum(max_step[:-1, :], dd)
    max_step[1:, :] = np.maximum(max_step[1:, :], dd)
    fg_flatness_pct = float(np.mean(max_step[fg_clean] < 25.0) * 100.0) if np.any(fg_clean) else 0.0

    cores = fg_clean & (max_step < 42.0)
    cores_eroded = cv2.erode(cores.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(cores_eroded, connectivity=4)

    min_seed_px = max(seed_floor, round(min_seed_ref * scale_area))
    seeds = np.zeros((H, W), dtype=np.int32)
    kept_ids = []
    dropped = 0
    for cid in range(1, n_cc):
        if cc_stats[cid, cv2.CC_STAT_AREA] >= min_seed_px:
            kept_ids.append(cid)
        else:
            dropped += 1
    kept_ids.sort(key=lambda c: int(cc_stats[c, cv2.CC_STAT_AREA]), reverse=True)
    for new_id, old_id in enumerate(kept_ids, start=1):
        seeds[cc_lbl == old_id] = new_id

    inst_nat = np.zeros((H, W), dtype=np.int32)
    if kept_ids:
        dist, indices = ndimage.distance_transform_edt(seeds == 0, return_distances=True, return_indices=True)
        valid_fill = fg_closed & (dist <= edt_radius_ref * (H / 1024.0))
        inst_nat[valid_fill] = seeds[indices[0, valid_fill], indices[1, valid_fill]]

    inst_raw = cv2.resize(inst_nat.astype(np.uint16), (target_size, target_size), interpolation=cv2.INTER_NEAREST)
    uvals, ucnts = np.unique(inst_raw, return_counts=True)
    kept_final = [int(v) for v, c in zip(uvals, ucnts) if v > 0 and c >= post_min_area]
    inst_out = np.zeros((target_size, target_size), dtype=out_dtype)
    for k, old_v in enumerate(kept_final, start=1):
        inst_out[inst_raw == old_v] = k

    return inst_out, {
        "n_raw_seeds_dropped": int(dropped),
        "n_decoded_instances": len(kept_final),
        "fg_flatness_pct": round(fg_flatness_pct, 2),
        "fg_area_pct": round(float((inst_out > 0).mean() * 100.0), 2),
    }


def instance_overlap_matrices(pred_inst: np.ndarray, gt_inst: np.ndarray) -> dict[str, Any]:
    """Compute exact Scharr BestDice (both directions + SBD) and pairwise IoU matrix."""
    ids_p = [int(v) for v in np.unique(pred_inst) if v > 0]
    ids_g = [int(v) for v in np.unique(gt_inst) if v > 0]
    if not ids_p and not ids_g:
        return {"iou_mat": np.zeros((0, 0)), "bd_pg": 1.0, "bd_gp": 1.0, "sbd": 1.0}
    if not ids_p or not ids_g:
        return {"iou_mat": np.zeros((len(ids_p), len(ids_g))), "bd_pg": 0.0, "bd_gp": 0.0, "sbd": 0.0}

    stride = int(gt_inst.max()) + 1
    idx = pred_inst.astype(np.int64) * stride + gt_inst.astype(np.int64)
    mat = np.bincount(idx.ravel(), minlength=(int(pred_inst.max()) + 1) * stride).reshape((-1, stride))
    areas_p = mat.sum(axis=1)
    areas_g = mat.sum(axis=0)
    sub = mat[np.ix_(ids_p, ids_g)].astype(np.float64)
    ap = areas_p[ids_p][:, None].astype(np.float64)
    ag = areas_g[ids_g][None, :].astype(np.float64)
    iou = sub / np.maximum(1.0, ap + ag - sub)
    dice = 2.0 * sub / np.maximum(1.0, ap + ag)
    bd_pg = float(np.mean(np.max(dice, axis=1)))
    bd_gp = float(np.mean(np.max(dice, axis=0)))
    return {"iou_mat": iou, "bd_pg": bd_pg, "bd_gp": bd_gp, "sbd": min(bd_pg, bd_gp)}


def hungarian_f1_sweep(iou_mat: np.ndarray) -> dict[str, float]:
    """Instance F1 at IoU thresholds 0.50-0.90. Convention: one one-to-one assignment that maximises total IoU is
    made first, and a pair counts as a match at a threshold when its IoU reaches it. This can count fewer matches
    than an assignment chosen per threshold to maximise the number of pairs above it (a high-IoU pair may displace
    two pairs just above the threshold); rescoring the Study 2 cell outputs with per-threshold maximum matching
    changed no score."""
    n_p, n_g = iou_mat.shape
    if n_p > 0 and n_g > 0:
        r_ind, c_ind = optimize.linear_sum_assignment(-iou_mat)
        matched = iou_mat[r_ind, c_ind]
    else:
        matched = np.array([], dtype=np.float64)
    out: dict[str, float] = {}
    for thr in np.arange(0.50, 0.91, 0.05):
        tp = int((matched >= thr - 1e-9).sum())
        denom = n_p + n_g
        out[f"{thr:.2f}"] = (2.0 * tp / denom) if denom else 0.0
    return out


def render_vivid_instances(inst_map: np.ndarray, draw_black_borders: bool = True) -> np.ndarray:
    """Graph-color instances cleanly across narrow black seams via Voronoi adjacency."""
    max_id = int(inst_map.max())
    if max_id == 0:
        return np.zeros((*inst_map.shape, 3), dtype=np.uint8)
    _, indices = ndimage.distance_transform_edt(inst_map == 0, return_distances=True, return_indices=True)
    voronoi = inst_map[indices[0], indices[1]]
    adj: dict[int, set[int]] = {i: set() for i in range(1, max_id + 1)}
    h_diff = voronoi[:, :-1] != voronoi[:, 1:]
    for a, b in zip(voronoi[:, :-1][h_diff], voronoi[:, 1:][h_diff]):
        if a and b:
            adj[int(a)].add(int(b))
            adj[int(b)].add(int(a))
    v_diff = voronoi[:-1, :] != voronoi[1:, :]
    for a, b in zip(voronoi[:-1, :][v_diff], voronoi[1:, :][v_diff]):
        if a and b:
            adj[int(a)].add(int(b))
            adj[int(b)].add(int(a))

    order = sorted(adj.keys(), key=lambda u: len(adj[u]), reverse=True)
    color_idx: dict[int, int] = {}
    n_pal = len(VIVID_PALETTE_BGR)
    for node in order:
        used = {color_idx[nb] for nb in adj[node] if nb in color_idx}
        chosen = next((c for c in range(n_pal) if c not in used), node % n_pal)
        color_idx[node] = chosen

    vis = np.zeros((*inst_map.shape, 3), dtype=np.uint8)
    for nid, cidx in color_idx.items():
        vis[inst_map == nid] = VIVID_PALETTE_BGR[cidx]
    if draw_black_borders:
        b = np.zeros(inst_map.shape, dtype=bool)
        b[:, 1:] |= (inst_map[:, 1:] != inst_map[:, :-1]) & (inst_map[:, 1:] > 0) & (inst_map[:, :-1] > 0)
        b[1:, :] |= (inst_map[1:, :] != inst_map[:-1, :]) & (inst_map[1:, :] > 0) & (inst_map[:-1, :] > 0)
        vis[b] = 0
    return vis
