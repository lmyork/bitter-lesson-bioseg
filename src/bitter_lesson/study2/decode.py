"""Decoders from a model's colour output to labels (design §5.3).

All decoders run on the output grid (content region only); resampling to reference resolution is
done afterwards with pixel-centred nearest neighbour, so labels are never mixed."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from . import config as C


def nearest_palette(out_bgr: np.ndarray, palette_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Class index of the nearest palette colour per pixel, and the RGB distance to it."""
    pal = np.asarray(palette_bgr, np.int32)
    flat = out_bgr.reshape(-1, 3).astype(np.int32)
    best = np.zeros(len(flat), np.uint8)
    bestd = np.full(len(flat), np.iinfo(np.int64).max, np.int64)
    for k, c in enumerate(pal):
        d = ((flat - c) ** 2).sum(1)
        upd = d < bestd
        best[upd], bestd[upd] = k, d[upd]
    h, w = out_bgr.shape[:2]
    return best.reshape(h, w), np.sqrt(bestd).reshape(h, w)


def resize_labels(labels: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    if labels.shape[1] == wh[0] and labels.shape[0] == wh[1]:
        return labels.copy()
    lab = labels.astype(np.uint16) if labels.dtype in (np.int32, np.int64, np.uint32) and labels.max() < 65536 else labels
    return cv2.resize(lab, wh, interpolation=cv2.INTER_NEAREST_EXACT).astype(labels.dtype)


# ------------------------------------------------------------------ instance decoder (rosettes, cells)
# Thresholds are frozen per study; they were set in paper 1 and are re-tested on synthetic labels drawn in
# non-NB3 palettes at every model's grid (tests/study2/test_decoders.py, supplement S1).
INSTANCE_PARAMS = {
    "rosettes": dict(val_min=55, sat_min=28, val_hi=140, min_blob_ref=250, close_k=11, min_seed_ref=220,
                     seed_floor=55, edt_radius_ref=16.0, post_min_area_ref=0),
    "cells": dict(val_min=52, sat_min=24, val_hi=130, min_blob_ref=120, close_k=9, min_seed_ref=100,
                  seed_floor=30, edt_radius_ref=10.0, post_min_area_ref=30),
}


def vivid_instances(out_bgr: np.ndarray, *, val_min: int, sat_min: int, val_hi: int, min_blob_ref: int,
                    close_k: int, min_seed_ref: int, seed_floor: int, edt_radius_ref: float,
                    post_min_area_ref: int = 0) -> tuple[np.ndarray, dict]:
    """Instances painted as distinct flat colours on black -> instance IDs on the output grid.

    Foreground = bright or saturated pixels; seeds = flat-colour cores; each foreground pixel joins the
    nearest seed within edt_radius. Sizes given *_ref are for a 1024 x 1024 grid and scale with area."""
    H, W = out_bgr.shape[:2]
    val = out_bgr.max(2).astype(np.int32)
    sat = val - out_bgr.min(2).astype(np.int32)
    fg_raw = (val > val_min) & ((sat > sat_min) | (val > val_hi))
    sa = (H * W) / float(1024 * 1024)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(fg_raw.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= max(30, round(min_blob_ref * sa))
    fg = keep[lbl]
    fg_closed = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))) > 0
    sm = cv2.bilateralFilter(out_bgr, d=7, sigmaColor=28, sigmaSpace=7).astype(np.float32)
    step = np.zeros((H, W), np.float32)
    dr = np.sqrt(((sm[:, 1:] - sm[:, :-1]) ** 2).sum(2))
    step[:, :-1] = np.maximum(step[:, :-1], dr)
    step[:, 1:] = np.maximum(step[:, 1:], dr)
    dd = np.sqrt(((sm[1:] - sm[:-1]) ** 2).sum(2))
    step[:-1] = np.maximum(step[:-1], dd)
    step[1:] = np.maximum(step[1:], dd)
    cores = cv2.erode((fg & (step < 42.0)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n_cc, cc, cst, _ = cv2.connectedComponentsWithStats(cores, connectivity=4)
    min_seed = max(seed_floor, round(min_seed_ref * sa))
    ids = sorted((c for c in range(1, n_cc) if cst[c, cv2.CC_STAT_AREA] >= min_seed),
                 key=lambda c: -int(cst[c, cv2.CC_STAT_AREA]))
    remap = np.zeros(n_cc, np.int32)
    for new, old in enumerate(ids, 1):
        remap[old] = new
    seeds = remap[cc]
    inst = np.zeros((H, W), np.int32)
    if ids:
        dist, (iy, ix) = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
        ok = fg_closed & (dist <= edt_radius_ref * (H / 1024.0))
        inst[ok] = seeds[iy[ok], ix[ok]]
    if post_min_area_ref:
        u, c = np.unique(inst, return_counts=True)
        small = u[(u > 0) & (c < post_min_area_ref * sa)]
        inst[np.isin(inst, small)] = 0
    inst = relabel(inst)
    return inst, {"n_instances": int(inst.max()), "fg_pct": round(float((inst > 0).mean() * 100), 3),
                  "n_seeds_dropped": int(n_cc - 1 - len(ids))}


def relabel(inst: np.ndarray) -> np.ndarray:
    u = np.unique(inst)
    u = u[u > 0]
    lut = np.zeros(int(inst.max()) + 1, np.int32)
    lut[u] = np.arange(1, len(u) + 1)
    return lut[inst]


# ------------------------------------------------------------------ colonies
def colony_components(out_bgr: np.ndarray, palette_bgr: np.ndarray, grid_scale: float) -> list[dict]:
    """Colonies painted as separate filled blobs (palette index 1) on black (index 0).

    grid_scale = output pixels per 1024-grid pixel; the minimum area (4 px on the 1024 grid) scales with
    its square. 4-connectivity, so a 1-px black line separates touching colonies. Returns components with centroid, bbox and area on the output grid."""
    cls, _ = nearest_palette(out_bgr, palette_bgr)
    fg = (cls == 1).astype(np.uint8)
    n, lbl, st, cen = cv2.connectedComponentsWithStats(fg, connectivity=4)
    min_area = max(1, int(round(C.COLONY_MIN_AREA_OUT_PX * grid_scale ** 2)))
    comps = []
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < min_area:
            continue
        x, y, w, h = (int(v) for v in st[i, :4])
        comps.append({"cx": float(cen[i, 0]), "cy": float(cen[i, 1]), "x": x, "y": y, "w": w, "h": h, "area": a})
    return comps
