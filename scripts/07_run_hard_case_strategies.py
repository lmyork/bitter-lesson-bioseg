#!/usr/bin/env python3
"""Stage 7: Execute and evaluate 7 targeted prompt/tiling rescue strategies on the hardest case per study."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, optimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bitter_lesson.datasets import (  # noqa: E402
    arabidopsis_aled,
    plant_cells,
    plantseg_disease,
    populus_veins,
    root_anatomy,
    roots_prmi,
    wheat_gwfss,
)
from bitter_lesson.datasets.base import load_manifest, palette_bgr_from_spec, resolve_rel_path  # noqa: E402
from bitter_lesson.metrics import (  # noqa: E402
    decode_nearest_palette,
    decode_vivid_instances,
    instance_overlap_matrices,
    pad_to_aspect,
    render_vivid_instances,
    unpad_roi,
)
from bitter_lesson.openrouter_client import OpenRouterImageClient, encode_image_data_uri  # noqa: E402
from bitter_lesson.registry import BenchmarkRegistry, load_registry, resolve_repo_root  # noqa: E402

HARD_CASE_SPECS: list[tuple[str, str, str, str]] = [
    ("populus_veins", "C_1_14_18_bot", "vein_iou", "4x1 Vertical Strips (2K) + CLAHE + Closed-Areole Prompt"),
    ("wheat_gwfss", "gwfss_0200", "head_iou", "5-Class Awn/Bristle Decoy Prompt (#FF00FF -> Non-Head)"),
    ("arabidopsis_aled", "aled_04_d31", "sbd", "Adaptive Rosette Crop Zoom (1.27x) + Meristem 16-Color Prompt"),
    ("plant_cells", "cell_03", "sbd", "2K Resolution + Stomata-Unification & Lobe-Continuity Prompt"),
    ("plantseg_disease", "pseg_03_basil", "lesion_iou", "4-Class Pathology Decomposition (Chlorosis Yellow U Necrosis Red)"),
    ("root_anatomy", "root_10_sorghum_123", "miou_9cls", "2x2 Overlapping Quadrants (2K) + Hollow-Lumen Wall Schema"),
    ("roots_prmi", "prmi_04_cotton", "root_iou", "Magenta Spatial-Anchor Frame + 2x2 CLAHE Tiles + Crack Decoy"),
]

SHORT_STRATEGY_LABELS: dict[str, str] = {
    "populus_veins": "4x1 Vertical Strips (2K) + CLAHE + Closed-Areole",
    "wheat_gwfss": "5-Class Awn Decoy Prompt (#FF00FF -> Non-Head)",
    "arabidopsis_aled": "Adaptive Rosette Crop Zoom (1.27x) + Meristem",
    "plant_cells": "2K + Stomata-Unify & Lobe-Continuity Prompt",
    "plantseg_disease": "4-Class Pathology (Chlorosis Y U Necrosis R)",
    "root_anatomy": "2x2 Quadrants (2K) + Hollow-Lumen Wall Schema",
    "roots_prmi": "Magenta Anchor Frame + 2x2 CLAHE + Crack Decoy",
}


def _apply_lab_clahe(img_bgr: np.ndarray, clip_limit: float, tile_grid: tuple[int, int], alpha: float) -> np.ndarray:
    """Apply contrast-limited adaptive histogram equalization to luminance only."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)
    eq_bgr = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blended = alpha * eq_bgr.astype(np.float32) + (1.0 - alpha) * img_bgr.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _find_baseline_row(out_dir: Path, stem: str) -> dict[str, Any]:
    res = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    for key in ("runs", "per_image_zero_shot", "per_plant_zero_shot", "zero_shot"):
        rows = res.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if row.get("arm", "zero_shot") == "zero_shot" and row.get("stem") == stem:
                return row
    raise KeyError(f"Baseline zero_shot row not found for {out_dir.name}/{stem}")


def _exg_rosette_bbox(img_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """GT-free fallback foreground bounding box using Excess Green index."""
    b, g, r = [ch.astype(np.float32) for ch in cv2.split(img_bgr)]
    exg = 2.0 * g - r - b
    mask = (exg > 28.0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return 64, 64, 448, 448
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _detect_non_magenta_interior(
    out_bgr: np.ndarray,
    bordered_pad_info: dict[str, int],
    border_px: int,
    inner_w: int,
    inner_h: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Locate the interior non-magenta frame to undo generative shift/scale drift."""
    magenta = np.array([255, 0, 255], dtype=np.float32)
    dist_mag = np.linalg.norm(out_bgr.astype(np.float32) - magenta[None, None, :], axis=2)
    interior = (dist_mag > 95.0).astype(np.uint8)
    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(interior, connectivity=8)

    oh, ow = out_bgr.shape[:2]
    exp_unpadded = unpad_roi(out_bgr, bordered_pad_info)
    eh, ew = exp_unpadded.shape[:2]
    b_scale_x = (ew / float(bordered_pad_info["w"])) * border_px
    b_scale_y = (eh / float(bordered_pad_info["h"])) * border_px
    exp_iw = max(1.0, ew - 2.0 * b_scale_x)
    exp_ih = max(1.0, eh - 2.0 * b_scale_y)

    best_box = None
    best_area = 0
    for cid in range(1, n_cc):
        x, y, bw, bh, area = [int(v) for v in cc_stats[cid]]
        if area > best_area and bw >= int(0.60 * exp_iw) and bh >= int(0.60 * exp_ih):
            best_area = area
            best_box = (x, y, x + bw, y + bh)

    if best_box is not None:
        ix0, iy0, ix1, iy1 = best_box
        diag = {
            "anchor_mode": "magenta_bbox",
            "detected_xyxy": [ix0, iy0, ix1, iy1],
            "expected_wh": [round(exp_iw, 1), round(exp_ih, 1)],
        }
        return out_bgr[iy0:iy1, ix0:ix1], diag

    # Clean fallback: geometric unpad + proportional border strip
    bx = max(0, round(b_scale_x))
    by = max(0, round(b_scale_y))
    fallback = exp_unpadded[by : max(by + 1, eh - by), bx : max(bx + 1, ew - bx)]
    diag = {
        "anchor_mode": "fallback_unpad",
        "fallback_wh": [int(fallback.shape[1]), int(fallback.shape[0])],
        "expected_wh": [round(exp_iw, 1), round(exp_ih, 1)],
    }
    return fallback, diag


# ---------------------------------------------------------------------------
# Strategy runners (1 per study)
# ---------------------------------------------------------------------------


def run_populus_strategy(
    reg: BenchmarkRegistry,
    client: OpenRouterImageClient | None,
    model_id: str,
    hc_dir: Path,
    force: bool,
    dry_run: bool,
) -> dict[str, Any]:
    did, stem = "populus_veins", "C_1_14_18_bot"
    spec = reg.by_id[did]
    prep_dir = ROOT / "data" / "prepared" / did
    manifest = load_manifest(prep_dir)
    rec = next(r for r in manifest["records"] if r["stem"] == stem)
    base_row = _find_baseline_row(ROOT / "output" / did, stem)
    if dry_run:
        return {"dataset_id": did, "stem": stem, "planned_calls": 4, "config": "4x1 vertical strips @ 2K 1:1 + CLAHE"}

    assert client is not None
    palette_bgr = palette_bgr_from_spec(spec)
    im = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
    H, W = im.shape[:2]
    x0, y0, x1, y1 = rec["roi_xyxy"]
    roi_enh = _apply_lab_clahe(im[y0:y1, x0:x1], clip_limit=2.8, tile_grid=(16, 16), alpha=0.75)

    ys = np.linspace(y0, y1, 5, dtype=int).tolist()
    ov = 140
    prompt = (
        "Create a flat, unshaded 3-color semantic segmentation label map with the exact same framing, scale, "
        "and pixel alignment as this contrast-enhanced horizontal strip of a poplar leaf scan (zero crop, zero zoom, zero shift). "
        "Paint every pixel using ONLY these 3 solid flat colors with zero gradients and zero text:\n"
        "- Pure Black (#000000): white/bright flatbed scanner background outside the leaf edge (omit if the strip is all leaf)\n"
        "- Pure Green (#00FF00): interveinal leaf blade surface (lamina) between veins\n"
        "- Pure Red (#FF0000): ALL visible leaf venation (central midrib, lateral primary/secondary veins, AND fine reticulated "
        "tertiary polygonal vein loops).\n"
        "Strict Connectivity Rules:\n"
        "- Trace tertiary vein networks continuously so they form CLOSED polygonal loops across lamina, never broken into isolated red dots.\n"
        "- Follow thin veins straight across brown spots, leaf folds, or faint shadows at their true 1-3 px width.\n"
        "- Keep exact pixel alignment with the input leaf strip."
    )

    full_cls = np.zeros((H, W), dtype=np.uint8)
    tiles_info, qcs = [], []
    sdir = hc_dir / did
    sdir.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        ay0, ay1 = ys[i], ys[i + 1]
        sy0 = max(y0, ay0 - (ov if i > 0 else 0))
        sy1 = min(y1, ay1 + (ov if i < 3 else 0))
        strip = roi_enh[sy0 - y0 : sy1 - y0, :]
        padded, pinfo = pad_to_aspect(strip, "1:1", (255, 255, 255))
        uri = encode_image_data_uri(padded, is_mask=False, max_dim=2400)
        out_bgr, telem = client.generate_segmentation_image(
            [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": uri}}],
            cache_path=sdir / f"{stem}_strip{i+1}_raw.jpg",
            model_id=model_id,
            aspect_ratio="1:1",
            image_size="2K",
            force=force,
        )
        cls_strip, qc = populus_veins._decode_unpad(out_bgr, pinfo, palette_bgr)
        full_cls[ay0:ay1, x0:x1] = cls_strip[ay0 - sy0 : ay1 - sy0, :]
        tiles_info.append(dict(telem, strip=i + 1, y_band=[ay0, ay1], qc_60=qc["palette_qc_pct_60"]))
        qcs.append(qc["palette_qc_pct_60"])

    cv2.imwrite(str(sdir / f"{stem}_vein.png"), ((full_cls == 2).astype(np.uint8) * 255))
    cv2.imwrite(str(sdir / f"{stem}_cls.png"), palette_bgr[full_cls].astype(np.uint8))
    metrics = populus_veins._eval_fullres(
        full_cls,
        resolve_rel_path(prep_dir, rec["vein_mask_path"]),
        resolve_rel_path(prep_dir, rec["leaf_pred_path"]),
    )
    bm, rm = base_row["metrics"], metrics
    return {
        "dataset_id": did,
        "dataset_short": spec.short_name,
        "stem": stem,
        "strategy_name": "4x1 Vertical Strips (2K) + CLAHE + Closed-Areole Prompt",
        "primary_metric": "vein_iou",
        "baseline_score": round(float(bm["vein_iou"]), 4),
        "strategy_score": round(float(rm["vein_iou"]), 4),
        "delta": round(float(rm["vein_iou"] - bm["vein_iou"]), 4),
        "cost_usd": round(float(sum(t["cost_usd"] for t in tiles_info)), 4),
        "n_calls": 4,
        "qc_pct": round(float(np.mean(qcs)), 2),
        "baseline_metrics": bm,
        "strategy_metrics": rm,
        "tiles": tiles_info,
    }


def run_wheat_strategy(
    reg: BenchmarkRegistry,
    client: OpenRouterImageClient | None,
    model_id: str,
    hc_dir: Path,
    force: bool,
    dry_run: bool,
) -> dict[str, Any]:
    did, stem = "wheat_gwfss", "gwfss_0200"
    spec = reg.by_id[did]
    prep_dir = ROOT / "data" / "prepared" / did
    manifest = load_manifest(prep_dir)
    rec = next(r for r in manifest["records"] if r["stem"] == stem)
    base_row = _find_baseline_row(ROOT / "output" / did, stem)
    if dry_run:
        return {"dataset_id": did, "stem": stem, "planned_calls": 1, "config": "5-class awn-decoy prompt @ 1K 1:1"}

    assert client is not None
    palette_4_bgr = palette_bgr_from_spec(spec)
    palette_5_bgr = np.vstack([palette_4_bgr, np.array([[255, 0, 255]], dtype=np.uint8)])  # 4: #FF00FF Magenta decoy

    img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
    gt_cls = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_cls_path"])), cv2.IMREAD_UNCHANGED)
    prompt = (
        "Create a flat, unshaded 5-color semantic segmentation label map with the exact same framing, scale, "
        "and pixel alignment as this field wheat canopy photo (zero crop, zero zoom, zero shift). Paint every pixel using ONLY "
        "these 5 solid flat colors with zero gradients, zero shading, and zero text:\n"
        "- Pure Black (#000000): dark canopy shadows, soil, detached dead straw litter on ground\n"
        "- Pure Yellow (#FFFF00): COMPACT grain-bearing cylindrical wheat ear/spike kernel bodies ONLY (strictly exclude long "
        "hair-like awns/bristles projecting off the head, and NEVER paint sunlit leaves yellow)\n"
        "- Pure Magenta (#FF00FF): thin whisker-like wheat awns/bristles projecting outward around wheat spikes and dead bleached chaff bristles\n"
        "- Pure Blue (#0000FF): cylindrical vertical or tilted wheat stems/culms and peduncles\n"
        "- Pure Green (#00FF00): ALL wheat leaf blades (including brightly sunlit, pale green, yellowish-green, or foreground shiny leaves).\n"
        "Precision Rule: Do NOT over-expand Yellow (#FFFF00) into protruding awns or sunlit leaves—paint awns #FF00FF and sunlit leaves #00FF00."
    )

    sdir = hc_dir / did
    sdir.mkdir(parents=True, exist_ok=True)
    out_bgr, telem = client.generate_segmentation_image(
        [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": encode_image_data_uri(img_bgr, is_mask=False)}}],
        cache_path=sdir / f"{stem}_raw.jpg",
        model_id=model_id,
        aspect_ratio="1:1",
        image_size="1K",
        force=force,
    )
    cls_5, qc = decode_nearest_palette(out_bgr, palette_5_bgr, target_hw=(512, 512), include_qc90=True)
    decoy_frac = float(np.mean(cls_5 == 4) * 100.0)
    pred_cls = cls_5.copy()
    decoy_mask = pred_cls == 4
    if np.any(decoy_mask):
        valid_non_head = (pred_cls == 0) | (pred_cls == 2) | (pred_cls == 3)
        if np.any(valid_non_head):
            _, idx = ndimage.distance_transform_edt(~valid_non_head, return_indices=True)
            pred_cls[decoy_mask] = pred_cls[idx[0, decoy_mask], idx[1, decoy_mask]]
        else:
            pred_cls[decoy_mask] = 0

    cv2.imwrite(str(sdir / f"{stem}_cls.png"), pred_cls)
    cv2.imwrite(str(sdir / f"{stem}_cls5_vis.png"), palette_5_bgr[cls_5].astype(np.uint8))
    cv2.imwrite(str(sdir / f"{stem}_vis.png"), palette_4_bgr[pred_cls].astype(np.uint8))
    metrics, _ = wheat_gwfss._eval_image(pred_cls, gt_cls)
    metrics["decoy_awn_pct"] = round(decoy_frac, 2)
    bm, rm = base_row["metrics"], metrics
    return {
        "dataset_id": did,
        "dataset_short": spec.short_name,
        "stem": stem,
        "strategy_name": "5-Class Awn/Bristle Decoy Prompt (#FF00FF -> Non-Head)",
        "primary_metric": "head_iou",
        "baseline_score": round(float(bm["head_iou"]), 4),
        "strategy_score": round(float(rm["head_iou"]), 4),
        "delta": round(float(rm["head_iou"] - bm["head_iou"]), 4),
        "cost_usd": round(float(telem.get("cost_usd", 0.0)), 4),
        "n_calls": 1,
        "qc_pct": round(float(qc["palette_qc_pct_60"]), 2),
        "baseline_metrics": bm,
        "strategy_metrics": rm,
        "telemetry": telem,
    }


def run_arabidopsis_strategy(
    reg: BenchmarkRegistry,
    client: OpenRouterImageClient | None,
    model_id: str,
    hc_dir: Path,
    force: bool,
    dry_run: bool,
) -> dict[str, Any]:
    did, stem = "arabidopsis_aled", "aled_04_d31"
    spec = reg.by_id[did]
    prep_dir = ROOT / "data" / "prepared" / did
    manifest = load_manifest(prep_dir)
    rec = next(r for r in manifest["records"] if r["stem"] == stem)
    base_row = _find_baseline_row(ROOT / "output" / did, stem)
    if dry_run:
        return {"dataset_id": did, "stem": stem, "planned_calls": 1, "config": "Tight rosette crop zoom @ 1K 1:1"}

    assert client is not None
    img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
    gt_inst = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_inst_path"])), cv2.IMREAD_UNCHANGED)
    base_inst_p = ROOT / "output" / did / "zero_shot" / f"{stem}_inst.png"
    if base_inst_p.is_file():
        bmask = cv2.imread(str(base_inst_p), cv2.IMREAD_UNCHANGED)
        ys, xs = np.where(bmask > 0)
        bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    else:
        bx0, by0, bx1, by1 = _exg_rosette_bbox(img_bgr)

    bw, bh = bx1 - bx0, by1 - by0
    side = min(512, max(192, int(round(1.28 * max(bw, bh)))))
    cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
    cx0 = max(0, min(512 - side, cx - side // 2))
    cy0 = max(0, min(512 - side, cy - side // 2))
    crop_upscaled = cv2.resize(img_bgr[cy0 : cy0 + side, cx0 : cx0 + side], (1024, 1024), interpolation=cv2.INTER_CUBIC)

    prompt = (
        "Create a flat, unshaded, pixel-aligned leaf instance segmentation label map of this zoomed Arabidopsis thaliana "
        "rosette (exact same framing and scale as this close-up crop, zero extra zoom, zero shift, zero text inside the image).\n"
        "Rules:\n"
        "- Paint ALL compost soil, grit sand, pot edges, and shadows Pure Black (#000000).\n"
        "- Paint EVERY SINGLE visible leaf—CRITICAL: look closely into the crowded center crown/meristem and give each tiny newly "
        "emerged inner leaf its OWN completely separate vivid solid flat color (red, cyan, yellow, magenta, lime, blue, orange, "
        "pink, purple, turquoise, chartreuse, coral, sky blue, gold, violet, emerald) NEVER merging tiny inner leaves into older leaves!\n"
        "- Include each leaf's thin petiole stalk with the SAME color as its own blade all the way back to the central stem.\n"
        "- Draw a thin 2 px Pure Black (#000000) seam wherever any two leaves touch or overlap."
    )

    sdir = hc_dir / did
    sdir.mkdir(parents=True, exist_ok=True)
    out_bgr, telem = client.generate_segmentation_image(
        [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": encode_image_data_uri(crop_upscaled, is_mask=False, max_dim=1200)}}],
        cache_path=sdir / f"{stem}_zoom_raw.jpg",
        model_id=model_id,
        aspect_ratio="1:1",
        image_size="1K",
        force=force,
    )
    dec_kw = dict(val_min=55, sat_min=28, val_hi=140, min_blob_ref=250, close_k=11, min_seed_ref=220, seed_floor=55, edt_radius_ref=16.0, post_min_area=0, out_dtype=np.uint8)
    crop_inst, qc = decode_vivid_instances(out_bgr, target_size=side, **dec_kw)
    full_inst = np.zeros((512, 512), dtype=np.uint8)
    full_inst[cy0 : cy0 + side, cx0 : cx0 + side] = crop_inst

    cv2.imwrite(str(sdir / f"{stem}_inst.png"), full_inst)
    cv2.imwrite(str(sdir / f"{stem}_vis.png"), render_vivid_instances(full_inst, draw_black_borders=True))
    metrics = arabidopsis_aled._eval_plant(full_inst, gt_inst, None)
    metrics["crop_box_xyxy"] = [cx0, cy0, cx0 + side, cy0 + side]
    metrics["zoom_factor_linear"] = round(512.0 / side, 2)
    bm, rm = base_row["metrics"], metrics
    return {
        "dataset_id": did,
        "dataset_short": spec.short_name,
        "stem": stem,
        "strategy_name": "Adaptive Rosette Crop Zoom (1.27x) + Meristem 16-Color Prompt",
        "primary_metric": "sbd",
        "baseline_score": round(float(bm["sbd"]), 4),
        "strategy_score": round(float(rm["sbd"]), 4),
        "delta": round(float(rm["sbd"] - bm["sbd"]), 4),
        "cost_usd": round(float(telem.get("cost_usd", 0.0)), 4),
        "n_calls": 1,
        "qc_pct": round(float(qc["fg_flatness_pct"]), 2),
        "baseline_metrics": bm,
        "strategy_metrics": rm,
        "telemetry": telem,
    }


def run_plant_cells_strategy(
    reg: BenchmarkRegistry,
    client: OpenRouterImageClient | None,
    model_id: str,
    hc_dir: Path,
    force: bool,
    dry_run: bool,
) -> dict[str, Any]:
    did, stem = "plant_cells", "cell_03"
    spec = reg.by_id[did]
    prep_dir = ROOT / "data" / "prepared" / did
    manifest = load_manifest(prep_dir)
    rec = next(r for r in manifest["records"] if r["stem"] == stem)
    base_row = _find_baseline_row(ROOT / "output" / did, stem)
    if dry_run:
        return {"dataset_id": did, "stem": stem, "planned_calls": 1, "config": "Topology prompt @ 2K 1:1"}

    assert client is not None
    img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
    gt_inst = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_inst_path"])), cv2.IMREAD_UNCHANGED)
    img_1024 = cv2.resize(img_bgr, (1024, 1024), interpolation=cv2.INTER_CUBIC)
    prompt = (
        "Create a flat, unshaded, pixel-aligned instance segmentation label map of ALL plant epidermal cells (large "
        "interlocking jigsaw pavement cells and smaller oval stomatal complexes) in this micrograph (exact framing, zero crop, "
        "zero zoom, zero shift, zero text).\n"
        "Strict Topological Rules (CRITICAL—do not over-split!):\n"
        "1. UNIFIED STOMATA: Each small oval stomatal complex consists of TWO kidney-shaped guard cells flanking a central pore slit. "
        "Paint the ENTIRE oval stomatal complex (left guard cell + central pore + right guard cell) as ONE SINGLE solid flat color—NEVER "
        "split one stoma into 2 or 3 separate colors!\n"
        "2. NO LOBE PINCHING: Pavement cells have narrow wavy jigsaw neck lobes. Paint EVERY connected cytoplasmic region enclosed inside one "
        "continuous closed bright white anticlinal cell wall loop with ONE SINGLE uniform flat solid color. NEVER switch colors mid-lobe unless "
        "a clear bright white cell wall cuts straight across!\n"
        "3. DISTINCT ADJACENT COLORS & BLACK WALLS: Adjacent touching cells must have contrasting bright vivid colors (cyan, yellow, red, magenta, "
        "lime, blue, orange, pink, purple, gold, turquoise, emerald) separated ONLY by crisp 2 px Pure Black (#000000) lines traced exactly on the closed cell walls."
    )

    sdir = hc_dir / did
    sdir.mkdir(parents=True, exist_ok=True)
    out_bgr, telem = client.generate_segmentation_image(
        [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": encode_image_data_uri(img_1024, is_mask=False, max_dim=1200)}}],
        cache_path=sdir / f"{stem}_2k_raw.jpg",
        model_id=model_id,
        aspect_ratio="1:1",
        image_size="2K",
        force=force,
    )
    dec_kw = dict(val_min=52, sat_min=24, val_hi=130, min_blob_ref=120, close_k=9, min_seed_ref=100, seed_floor=30, edt_radius_ref=10.0, post_min_area=30, out_dtype=np.uint16)
    pred_inst, qc = decode_vivid_instances(out_bgr, target_size=512, **dec_kw)
    cv2.imwrite(str(sdir / f"{stem}_inst.png"), pred_inst.astype(np.uint16))
    cv2.imwrite(str(sdir / f"{stem}_vis.png"), render_vivid_instances(pred_inst, draw_black_borders=True))
    metrics = plant_cells._eval_cells(pred_inst, gt_inst)
    bm, rm = base_row["metrics"], metrics
    return {
        "dataset_id": did,
        "dataset_short": spec.short_name,
        "stem": stem,
        "strategy_name": "2K Resolution + Stomata-Unification & Lobe-Continuity Prompt",
        "primary_metric": "sbd",
        "baseline_score": round(float(bm["sbd"]), 4),
        "strategy_score": round(float(rm["sbd"]), 4),
        "delta": round(float(rm["sbd"] - bm["sbd"]), 4),
        "cost_usd": round(float(telem.get("cost_usd", 0.0)), 4),
        "n_calls": 1,
        "qc_pct": round(float(qc["fg_flatness_pct"]), 2),
        "baseline_metrics": bm,
        "strategy_metrics": rm,
        "telemetry": telem,
    }


def run_plantseg_strategy(
    reg: BenchmarkRegistry,
    client: OpenRouterImageClient | None,
    model_id: str,
    hc_dir: Path,
    force: bool,
    dry_run: bool,
) -> dict[str, Any]:
    did, stem = "plantseg_disease", "pseg_03_basil"
    spec = reg.by_id[did]
    prep_dir = ROOT / "data" / "prepared" / did
    manifest = load_manifest(prep_dir)
    rec = next(r for r in manifest["records"] if r["stem"] == stem)
    base_row = _find_baseline_row(ROOT / "output" / did, stem)
    if dry_run:
        return {"dataset_id": did, "stem": stem, "planned_calls": 1, "config": "4-class pathology decomposition @ 1K 4:3"}

    assert client is not None
    img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
    gt_bin = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_bin_path"])), cv2.IMREAD_UNCHANGED) > 128
    h, w = gt_bin.shape

    palette_4_bgr = np.array(
        [
            [0, 0, 0],        # 0: #000000 Non-leaf background
            [0, 255, 0],      # 1: #00FF00 Healthy uniform green leaf
            [0, 255, 255],    # 2: #FFFF00 Pale-yellow / chlorotic downy mildew zone
            [0, 0, 255],      # 3: #FF0000 Dark brown/black necrotic lesion
        ],
        dtype=np.uint8,
    )
    prompt = (
        "Create a flat, unshaded 4-color plant pathology semantic segmentation map with the exact same framing, scale, "
        "and pixel alignment as this field leaf photograph (zero crop, zero zoom, zero shift, zero text).\n"
        "Partition EVERY pixel cleanly using ONLY these 4 flat solid colors:\n"
        "- Pure Black (#000000): ALL non-leaf background outside the leaf edge (dark soil, table, sky, shadow)\n"
        "- Pure Green (#00FF00): STRICTLY healthy, deeply pigmented normal green leaf tissue only\n"
        "- Pure Yellow (#FFFF00): ALL subtle pale-yellow, yellowed, chlorotic, bleached, or vein-bounded downy-mildew blotches across the leaf blade\n"
        "- Pure Red (#FF0000): dark brown, tan, gray, or black necrotic tissue and visible fungal sporulation patches.\n"
        "CRITICAL: Even faint or broad pale-yellow chlorosis between leaf veins is diseased—paint it Pure Yellow (#FFFF00), NOT Pure Green (#00FF00)!"
    )

    sdir = hc_dir / did
    sdir.mkdir(parents=True, exist_ok=True)
    out_bgr, telem = client.generate_segmentation_image(
        [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": encode_image_data_uri(img_bgr, is_mask=False)}}],
        cache_path=sdir / f"{stem}_4cls_raw.jpg",
        model_id=model_id,
        aspect_ratio="4:3",
        image_size="1K",
        force=force,
    )
    cls_4, qc = decode_nearest_palette(out_bgr, palette_4_bgr, target_hw=(h, w), include_qc90=True)
    pred_bin = (cls_4 == 2) | (cls_4 == 3)
    cv2.imwrite(str(sdir / f"{stem}_cls4_vis.png"), palette_4_bgr[cls_4].astype(np.uint8))
    cv2.imwrite(str(sdir / f"{stem}_bin.png"), (pred_bin.astype(np.uint8) * 255))
    metrics, _ = plantseg_disease._eval_lesion(pred_bin, gt_bin)
    metrics["chlorosis_yellow_pct"] = round(float(np.mean(cls_4 == 2) * 100.0), 2)
    metrics["necrosis_red_pct"] = round(float(np.mean(cls_4 == 3) * 100.0), 2)
    bm, rm = base_row["metrics"], metrics
    return {
        "dataset_id": did,
        "dataset_short": spec.short_name,
        "stem": stem,
        "strategy_name": "4-Class Pathology Decomposition (Chlorosis Yellow U Necrosis Red)",
        "primary_metric": "lesion_iou",
        "baseline_score": round(float(bm["lesion_iou"]), 4),
        "strategy_score": round(float(rm["lesion_iou"]), 4),
        "delta": round(float(rm["lesion_iou"] - bm["lesion_iou"]), 4),
        "cost_usd": round(float(telem.get("cost_usd", 0.0)), 4),
        "n_calls": 1,
        "qc_pct": round(float(qc["palette_qc_pct_60"]), 2),
        "baseline_metrics": bm,
        "strategy_metrics": rm,
        "telemetry": telem,
    }


def run_root_anatomy_strategy(
    reg: BenchmarkRegistry,
    client: OpenRouterImageClient | None,
    model_id: str,
    hc_dir: Path,
    force: bool,
    dry_run: bool,
) -> dict[str, Any]:
    did, stem = "root_anatomy", "root_10_sorghum_123"
    spec = reg.by_id[did]
    prep_dir = ROOT / "data" / "prepared" / did
    manifest = load_manifest(prep_dir)
    rec = next(r for r in manifest["records"] if r["stem"] == stem)
    base_row = _find_baseline_row(ROOT / "output" / did, stem)
    if dry_run:
        return {"dataset_id": did, "stem": stem, "planned_calls": 4, "config": "2x2 overlapping quadrants @ 2K 1:1 + hollow-lumen prompt"}

    assert client is not None
    palette_bgr = palette_bgr_from_spec(spec)
    img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
    gt_cls = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_cls_path"])), cv2.IMREAD_UNCHANGED)

    quads = [
        ("tl", 0, 0, 608, 608, 0, 0, 512, 512),
        ("tr", 416, 0, 1024, 608, 512, 0, 1024, 512),
        ("bl", 0, 416, 608, 1024, 0, 512, 512, 1024),
        ("br", 416, 416, 1024, 1024, 512, 512, 1024, 1024),
    ]
    prompt = (
        "Create a flat, unshaded 9-color histological segmentation label map with the exact same framing, scale, and pixel alignment "
        "as this zoomed quadrant crop of a Sorghum root fluorescence cross-section (zero crop, zero zoom, zero shift, zero text).\n"
        "CRITICAL HOLLOW-LUMEN SCHEMA RULES:\n"
        "- Paint EVERY glowing bright-blue fluorescent CELL WALL itself Pure Black (#000000)! Paint ONLY the dark interior cell LUMENS "
        "with tissue colors so individual cell walls remain crisp black networks just like human histology masks.\n"
        "- Strict 9-color concentric tissue classes (outside -> center):\n"
        "  1) Pure Black (#000000): exterior dark slide background outside the root AND all bright blue cell walls\n"
        "  2) Pure White (#FFFFFF): epidermis — ONLY the outermost single 1-cell ring on the perimeter (never thick ribbons)\n"
        "  3) Pure Magenta (#FF00FF): sclerenchyma — thin 1-2 cell ring of thick-walled small hypodermal cells immediately beneath epidermis\n"
        "  4) Pure Green (#00FF00): intact round cortex parenchyma cell lumens between hypodermis and endodermis\n"
        "  5) Pure Yellow (#FFFF00): aerenchyma — ONLY genuinely broken, ragged multi-cell empty air lacuna cavities (do NOT paint intact small cells yellow!)\n"
        "  6) Orange (#FF8000): endodermis — ONLY the single 1-cell ring enclosing the central stele\n"
        "  7) Pure Blue (#0000FF): central stele pith/parenchyma fill inside endodermis\n"
        "  8) Pure Red (#FF0000): large circular metaxylem vessel lumens arranged around the stele\n"
        "  9) Pure Cyan (#00FFFF): small bright vascular-bundle/phloem cell clusters tucked immediately between metaxylem vessels along the outer stele."
    )

    full_cls = np.zeros((1024, 1024), dtype=np.uint8)
    tiles_info, qcs = [], []
    sdir = hc_dir / did
    sdir.mkdir(parents=True, exist_ok=True)
    for qname, qx0, qy0, qx1, qy1, ax0, ay0, ax1, ay1 in quads:
        tile_2x = cv2.resize(img_bgr[qy0:qy1, qx0:qx1], (1216, 1216), interpolation=cv2.INTER_CUBIC)
        uri = encode_image_data_uri(tile_2x, is_mask=False, max_dim=1400)
        out_bgr, telem = client.generate_segmentation_image(
            [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": uri}}],
            cache_path=sdir / f"{stem}_tile_{qname}_raw.jpg",
            model_id=model_id,
            aspect_ratio="1:1",
            image_size="2K",
            force=force,
        )
        cls_q, qc = decode_nearest_palette(out_bgr, palette_bgr, target_hw=(qy1 - qy0, qx1 - qx0), include_qc90=True)
        full_cls[ay0:ay1, ax0:ax1] = cls_q[ay0 - qy0 : ay1 - qy0, ax0 - qx0 : ax1 - qx0]
        tiles_info.append(dict(telem, tile=qname, qc_60=qc["palette_qc_pct_60"]))
        qcs.append(qc["palette_qc_pct_60"])

    cv2.imwrite(str(sdir / f"{stem}_cls.png"), full_cls)
    cv2.imwrite(str(sdir / f"{stem}_vis.png"), palette_bgr.astype(np.uint8)[full_cls])
    metrics, _ = root_anatomy._eval_anatomy(full_cls, gt_cls)
    bm, rm = base_row["metrics"], metrics
    return {
        "dataset_id": did,
        "dataset_short": spec.short_name,
        "stem": stem,
        "strategy_name": "2x2 Overlapping Quadrants (2K) + Hollow-Lumen Wall Schema",
        "primary_metric": "miou_9cls",
        "baseline_score": round(float(bm["miou_9cls"]), 4),
        "strategy_score": round(float(rm["miou_9cls"]), 4),
        "delta": round(float(rm["miou_9cls"] - bm["miou_9cls"]), 4),
        "cost_usd": round(float(sum(t["cost_usd"] for t in tiles_info)), 4),
        "n_calls": 4,
        "qc_pct": round(float(np.mean(qcs)), 2),
        "baseline_metrics": bm,
        "strategy_metrics": rm,
        "tiles": tiles_info,
    }


def run_roots_prmi_strategy(
    reg: BenchmarkRegistry,
    client: OpenRouterImageClient | None,
    model_id: str,
    hc_dir: Path,
    force: bool,
    dry_run: bool,
) -> dict[str, Any]:
    did, stem = "roots_prmi", "prmi_04_cotton"
    spec = reg.by_id[did]
    prep_dir = ROOT / "data" / "prepared" / did
    manifest = load_manifest(prep_dir)
    rec = next(r for r in manifest["records"] if r["stem"] == stem)
    base_row = _find_baseline_row(ROOT / "output" / did, stem)
    if dry_run:
        return {"dataset_id": did, "stem": stem, "planned_calls": 4, "config": "Magenta anchor frame + 2x2 CLAHE tiles @ 1K 4:3"}

    assert client is not None
    img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
    gt_bin = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_bin_path"])), cv2.IMREAD_UNCHANGED) > 128
    H, W = gt_bin.shape  # 552 x 736
    img_enh = _apply_lab_clahe(img_bgr, clip_limit=3.5, tile_grid=(8, 8), alpha=0.85)

    mx, my, ov = W // 2, H // 2, 48
    quads = [
        ("tl", 0, 0, mx + ov, my + ov, 0, 0, mx, my),
        ("tr", mx - ov, 0, W, my + ov, mx, 0, W, my),
        ("bl", 0, my - ov, mx + ov, H, 0, my, mx, H),
        ("br", mx - ov, my - ov, W, H, mx, my, W, H),
    ]
    border_px = 24
    palette_3_bgr = np.array([[0, 0, 0], [0, 255, 0], [255, 0, 0]], dtype=np.uint8)  # bg, root, soil-crack decoy
    prompt = (
        "Segment this contrast-enhanced minirhizotron soil-root tile wrapped inside a solid Pure Magenta (#FF00FF) outer anchor frame.\n"
        "Alignment & Framing Rules:\n"
        "- Keep the outer Pure Magenta (#FF00FF) border frame EXACTLY in place (same border thickness, zero shift, zero zoom, zero crop of the inner soil photo!).\n"
        "- Inside the magenta frame, paint every pixel using ONLY these 3 solid flat colors with zero gradients and zero text:\n"
        "  * Pure Black (#000000): soil matrix, sand grains, pebbles, glass tube glare/moisture droplets, and diffuse soil voids\n"
        "  * Pure Blue (#0000FF): dark thin soil cracks/fissures, faint glass scratches, and dark shadow edges beside roots (decoy clutter)\n"
        "  * Pure Green (#00FF00): ONLY actual cylindrical living plant root cores & lateral root segments at their exact true diameter—do NOT thicken roots into neighboring cracks (#0000FF)!"
    )

    full_pred = np.zeros((H, W), dtype=bool)
    tiles_info, qcs = [], []
    sdir = hc_dir / did
    sdir.mkdir(parents=True, exist_ok=True)
    for qname, qx0, qy0, qx1, qy1, ax0, ay0, ax1, ay1 in quads:
        tile = img_enh[qy0:qy1, qx0:qx1]
        tw, th = tile.shape[1], tile.shape[0]
        framed = cv2.copyMakeBorder(tile, border_px, border_px, border_px, border_px, cv2.BORDER_CONSTANT, value=(255, 0, 255))
        padded, pinfo = pad_to_aspect(framed, "4:3", (255, 0, 255))
        padded_2x = cv2.resize(padded, (padded.shape[1] * 2, padded.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
        out_bgr, telem = client.generate_segmentation_image(
            [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": encode_image_data_uri(padded_2x, is_mask=False, max_dim=1400)}}],
            cache_path=sdir / f"{stem}_tile_{qname}_raw.jpg",
            model_id=model_id,
            aspect_ratio="4:3",
            image_size="1K",
            force=force,
        )
        interior_bgr, anchor_diag = _detect_non_magenta_interior(out_bgr, pinfo, border_px, tw, th)
        cls_t, qc = decode_nearest_palette(interior_bgr, palette_3_bgr, target_hw=(th, tw), include_qc90=True)
        root_t = cls_t == 1
        full_pred[ay0:ay1, ax0:ax1] = root_t[ay0 - qy0 : ay1 - qy0, ax0 - qx0 : ax1 - qx0]
        tiles_info.append(dict(telem, tile=qname, qc_60=qc["palette_qc_pct_60"], **anchor_diag))
        qcs.append(qc["palette_qc_pct_60"])

    cv2.imwrite(str(sdir / f"{stem}_bin.png"), (full_pred.astype(np.uint8) * 255))
    metrics, _ = roots_prmi._eval_root(full_pred, gt_bin)
    bm, rm = base_row["metrics"], metrics
    return {
        "dataset_id": did,
        "dataset_short": spec.short_name,
        "stem": stem,
        "strategy_name": "Magenta Anchor Frame + 2x2 CLAHE Tiles + Crack Decoy",
        "primary_metric": "root_iou",
        "baseline_score": round(float(bm["root_iou"]), 4),
        "strategy_score": round(float(rm["root_iou"]), 4),
        "delta": round(float(rm["root_iou"] - bm["root_iou"]), 4),
        "cost_usd": round(float(sum(t["cost_usd"] for t in tiles_info)), 4),
        "n_calls": 4,
        "qc_pct": round(float(np.mean(qcs)), 2),
        "baseline_metrics": bm,
        "strategy_metrics": rm,
        "tiles": tiles_info,
    }


RUNNERS = {
    "populus_veins": run_populus_strategy,
    "wheat_gwfss": run_wheat_strategy,
    "arabidopsis_aled": run_arabidopsis_strategy,
    "plant_cells": run_plant_cells_strategy,
    "plantseg_disease": run_plantseg_strategy,
    "root_anatomy": run_root_anatomy_strategy,
    "roots_prmi": run_roots_prmi_strategy,
}


# ---------------------------------------------------------------------------
# Diff rendering & Figure 4 generation
# ---------------------------------------------------------------------------


def _fit_max_side(img_rgb: np.ndarray, max_side: int = 520, is_mask: bool = False) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    if max(h, w) <= max_side:
        return img_rgb
    sc = max_side / float(max(h, w))
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(img_rgb, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=interp)


def _bin_blend_diff(raw_bgr: np.ndarray, pred_bin: np.ndarray, gt_bin: np.ndarray) -> np.ndarray:
    canvas = (raw_bgr.astype(np.float32) * 0.42).copy()
    tp, fp, fn = pred_bin & gt_bin, pred_bin & (~gt_bin), (~pred_bin) & gt_bin
    canvas[tp] = canvas[tp] * 0.25 + np.array([65, 225, 110], dtype=np.float32) * 0.75
    canvas[fp] = canvas[fp] * 0.25 + np.array([250, 210, 40], dtype=np.float32) * 0.75
    canvas[fn] = canvas[fn] * 0.25 + np.array([150, 50, 245], dtype=np.float32) * 0.75
    return cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)


def _cls_agree_diff(pred_cls: np.ndarray, gt_cls: np.ndarray) -> np.ndarray:
    out = np.full((*gt_cls.shape, 3), (20, 24, 34), dtype=np.uint8)
    out[(pred_cls > 0) & (pred_cls == gt_cls)] = (34, 197, 94)
    out[(pred_cls > 0) & (gt_cls > 0) & (pred_cls != gt_cls)] = (245, 158, 11)
    out[(pred_cls > 0) != (gt_cls > 0)] = (239, 68, 68)
    return out


def _inst_iou_diff(pred_inst: np.ndarray, gt_inst: np.ndarray) -> np.ndarray:
    out = np.full((*gt_inst.shape, 3), (20, 24, 34), dtype=np.uint8)
    ids_p = [int(v) for v in np.unique(pred_inst) if v > 0]
    ids_g = [int(v) for v in np.unique(gt_inst) if v > 0]
    iou_mat = instance_overlap_matrices(pred_inst, gt_inst)["iou_mat"]
    matched_p, matched_g = {}, set()
    if iou_mat.size > 0:
        ri, ci = optimize.linear_sum_assignment(-iou_mat)
        for r_i, c_i in zip(ri, ci):
            val = float(iou_mat[r_i, c_i])
            if val > 0.05:
                matched_p[ids_p[r_i]] = val
                matched_g.add(ids_g[c_i])
    out[np.isin(gt_inst, [g for g in ids_g if g not in matched_g]) & (pred_inst == 0)] = (217, 70, 239)
    for pid in ids_p:
        val = matched_p.get(pid, 0.0)
        out[pred_inst == pid] = (34, 197, 94) if val >= 0.70 else ((245, 158, 11) if val >= 0.50 else (56, 189, 248))
    b = np.zeros(pred_inst.shape, dtype=bool)
    b[:, 1:] |= (pred_inst[:, 1:] != pred_inst[:, :-1]) & ((pred_inst[:, 1:] > 0) | (pred_inst[:, :-1] > 0))
    b[1:, :] |= (pred_inst[1:, :] != pred_inst[:-1, :]) & ((pred_inst[1:, :] > 0) | (pred_inst[:-1, :] > 0))
    out[b] = (15, 18, 24)
    return out


def _load_visual_triplet(did: str, stem: str, hc_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    prep_dir = ROOT / "data" / "prepared" / did
    zdir = ROOT / "output" / did / "zero_shot"
    sdir = hc_dir / did
    rec = next(r for r in load_manifest(prep_dir)["records"] if r["stem"] == stem)

    if did == "populus_veins":
        x0, y0, x1, y1 = rec["roi_xyxy"]
        raw_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)[y0:y1, x0:x1]
        gt_vis = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_vis_path"])), cv2.IMREAD_COLOR)[y0:y1, x0:x1]
        gt_raw = cv2.imread(str(resolve_rel_path(prep_dir, rec["vein_mask_path"])), cv2.IMREAD_UNCHANGED)
        if gt_raw.ndim == 3:
            gt_raw = gt_raw[:, :, 0]
        gt_bin = gt_raw[y0:y1, x0:x1] > 128
        b_bin = (cv2.imread(str(zdir / f"{stem}_vein.png"), cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1]) > 128
        s_bin = (cv2.imread(str(sdir / f"{stem}_vein.png"), cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1]) > 128
        return cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB), _bin_blend_diff(raw_bgr, b_bin, gt_bin), _bin_blend_diff(raw_bgr, s_bin, gt_bin)

    if did == "wheat_gwfss":
        raw_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
        gt_vis = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_vis_path"])), cv2.IMREAD_COLOR)
        gt_cls = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_cls_path"])), cv2.IMREAD_UNCHANGED)
        b_cls = cv2.imread(str(zdir / f"{stem}_cls.png"), cv2.IMREAD_UNCHANGED)
        s_cls = cv2.imread(str(sdir / f"{stem}_cls.png"), cv2.IMREAD_UNCHANGED)
        return cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB), _cls_agree_diff(b_cls, gt_cls), _cls_agree_diff(s_cls, gt_cls)

    if did in ("arabidopsis_aled", "plant_cells"):
        raw_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
        gt_vis = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_vis_path"])), cv2.IMREAD_COLOR)
        gt_inst = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_inst_path"])), cv2.IMREAD_UNCHANGED)
        b_inst = cv2.imread(str(zdir / f"{stem}_inst.png"), cv2.IMREAD_UNCHANGED)
        s_inst = cv2.imread(str(sdir / f"{stem}_inst.png"), cv2.IMREAD_UNCHANGED)
        return cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB), _inst_iou_diff(b_inst, gt_inst), _inst_iou_diff(s_inst, gt_inst)

    if did in ("plantseg_disease", "roots_prmi"):
        raw_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
        gt_vis = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_vis_path"])), cv2.IMREAD_COLOR)
        gt_bin = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_bin_path"])), cv2.IMREAD_UNCHANGED) > 128
        b_bin = cv2.imread(str(zdir / f"{stem}_bin.png"), cv2.IMREAD_UNCHANGED) > 128
        s_bin = cv2.imread(str(sdir / f"{stem}_bin.png"), cv2.IMREAD_UNCHANGED) > 128
        return cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB), _bin_blend_diff(raw_bgr, b_bin, gt_bin), _bin_blend_diff(raw_bgr, s_bin, gt_bin)

    raw_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
    gt_vis = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_vis_path"])), cv2.IMREAD_COLOR)
    gt_cls = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_cls_path"])), cv2.IMREAD_UNCHANGED)
    b_cls = cv2.imread(str(zdir / f"{stem}_cls.png"), cv2.IMREAD_UNCHANGED)
    s_cls = cv2.imread(str(sdir / f"{stem}_cls.png"), cv2.IMREAD_UNCHANGED)
    return cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB), _cls_agree_diff(b_cls, gt_cls), _cls_agree_diff(s_cls, gt_cls)


def _secondary_summary_lines(res_row: dict[str, Any]) -> tuple[str, str]:
    did = res_row["dataset_id"]
    bm, rm = res_row["baseline_metrics"], res_row["strategy_metrics"]
    if did == "populus_veins":
        return f"Rec {bm['vein_recall']:.2f}->{rm['vein_recall']:.2f}", f"BF5 {bm['vein_bf5']:.3f}->{rm['vein_bf5']:.3f}"
    if did == "wheat_gwfss":
        return f"Prec {bm['head_precision']:.2f}->{rm['head_precision']:.2f}", f"BF5 {bm['head_boundary_f1_5px']:.3f}->{rm['head_boundary_f1_5px']:.3f}"
    if did == "arabidopsis_aled":
        return f"Cnt {bm['pred_leaf_count']}->{rm['pred_leaf_count']} (GT {rm['gt_leaf_count']})", f"FBD {bm['fbd']:.3f}->{rm['fbd']:.3f}"
    if did == "plant_cells":
        return f"Cnt {bm['pred_cell_count']}->{rm['pred_cell_count']} (GT {rm['gt_cell_count']})", f"F1@0.5 {bm['f1_050']:.3f}->{rm['f1_050']:.3f}"
    if did == "plantseg_disease":
        return f"Rec {bm['lesion_recall']:.2f}->{rm['lesion_recall']:.2f}", f"BF5 {bm['lesion_bf5']:.3f}->{rm['lesion_bf5']:.3f}"
    if did == "root_anatomy":
        return f"LumAcc {bm['lumen_8cls_acc']:.3f}->{rm['lumen_8cls_acc']:.3f}", f"Root {bm['root_iou']:.3f}->{rm['root_iou']:.3f}"
    return f"Rec {bm['root_recall']:.2f}->{rm['root_recall']:.2f}", f"BF5 {bm['root_bf5']:.3f}->{rm['root_bf5']:.3f}"


def generate_fig4_comparison(rows: list[dict[str, Any]], hc_dir: Path, out_path: Path) -> Path:
    n_rows = len(rows)
    fig, axes = plt.subplots(
        n_rows,
        5,
        figsize=(22.0, 3.05 * n_rows + 1.2),
        dpi=200,
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 1.25]},
    )
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_headers = ["Raw Input", "Human Ground Truth", "Baseline 0-Shot Diff", "Rescued Strategy Diff", "Before -> After Metric Delta"]
    for ci, ch in enumerate(col_headers):
        axes[0, ci].set_title(ch, fontsize=11.0, fontweight="bold", color="#0f172a", pad=12)

    for ri, row in enumerate(rows):
        did, stem = row["dataset_id"], row["stem"]
        raw_rgb, gt_rgb, base_diff, strat_diff = _load_visual_triplet(did, stem, hc_dir)
        imgs = [_fit_max_side(x, max_side=500, is_mask=(idx > 0)) for idx, x in enumerate((raw_rgb, gt_rgb, base_diff, strat_diff))]
        line1, line2 = _secondary_summary_lines(row)

        img_titles = [
            f"{row['dataset_short']}\n{stem}",
            "Human GT Reference",
            f"0-Shot {row['primary_metric']} = {row['baseline_score']:.4f}",
            f"Strategy = {row['strategy_score']:.4f} ({row['delta']:+.4f})",
        ]
        for ci, (im, ttl) in enumerate(zip(imgs, img_titles)):
            ax = axes[ri, ci]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.8)
            color = "#065f46" if (ci == 3 and row["delta"] >= 0) else ("#9a3412" if (ci == 3 and row["delta"] < 0) else "#1e293b")
            ax.set_xlabel(ttl, fontsize=8.4, fontweight="bold" if ci >= 2 else "normal", color=color, labelpad=4)

        ax_bar = axes[ri, 4]
        ax_bar.barh([1, 0], [row["baseline_score"], row["strategy_score"]], height=0.44, color=["#64748b", "#009E73" if row["delta"] >= 0 else "#D55E00"])
        ax_bar.set_yticks([1, 0])
        ax_bar.set_yticklabels(["Baseline", "Strategy"], fontsize=8.5, fontweight="bold", color="#1e293b")
        ax_bar.set_xlim(0, 1.05)
        ax_bar.set_ylim(-0.55, 1.65)
        ax_bar.grid(axis="x", linestyle="--", color="#e2e8f0")
        ax_bar.set_axisbelow(True)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.text(min(0.98, row["baseline_score"] + 0.02), 1, f"{row['baseline_score']:.3f}", va="center", ha="left", fontsize=8.4, color="#334155", fontweight="bold")
        ax_bar.text(min(0.98, row["strategy_score"] + 0.02), 0, f"{row['strategy_score']:.3f} ({row['delta']:+.3f})", va="center", ha="left", fontsize=8.4, color="#065f46" if row["delta"] >= 0 else "#9a3412", fontweight="bold")
        short_lbl = SHORT_STRATEGY_LABELS.get(did, row["strategy_name"])
        ax_bar.set_xlabel(f"{short_lbl}\n{line1} | {line2} | ${row['cost_usd']:.2f}", fontsize=7.6, color="#334155", labelpad=4)

    fig.suptitle(
        "Figure 4. Hardest Zero-Shot Failure Per Study vs. Targeted Prompt / Tiling Rescue Strategies (Before -> After)",
        color="#0f172a",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.975])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="all", help="Dataset ID, comma-separated IDs, or 'all'")
    ap.add_argument("--model", default=None, help="OpenRouter model ID (default from datasets.xml)")
    ap.add_argument("--env-file", type=Path, default=None, help="Optional .env path containing OPENROUTER_API_KEY")
    ap.add_argument("--cache-only", action="store_true", help="Re-decode & score cached outputs offline with zero API calls")
    ap.add_argument("--force", action="store_true", help="Ignore cached hard-case outputs and re-query OpenRouter")
    ap.add_argument("--dry-run", action="store_true", help="Print planned runs without calling OpenRouter")
    ap.add_argument("--skip-figure", action="store_true", help="Skip generating fig4_hard_case_rescue.png")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    root = resolve_repo_root()
    reg = load_registry(root / "datasets.xml")
    model_id = args.model or reg.default_model

    if args.dataset.strip().lower() == "all":
        targets = [d[0] for d in HARD_CASE_SPECS]
    else:
        targets = [x.strip() for x in args.dataset.split(",") if x.strip()]
        for did in targets:
            if did not in RUNNERS:
                raise SystemExit(f"Unknown dataset {did!r}. Available: {list(RUNNERS)}")

    client = None if args.dry_run else OpenRouterImageClient(env_file=args.env_file, cache_only=args.cache_only)
    snap_before = client.fetch_key_usage_snapshot() if client and not args.cache_only else None
    hc_dir = root / "output" / "hard_cases"
    hc_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for did in targets:
        print(f"[07_hard_cases] {did} | model={model_id} | cache_only={args.cache_only}")
        res = RUNNERS[did](reg, client, model_id, hc_dir, args.force, args.dry_run)
        results.append(res)
        if args.dry_run:
            print("  ->", res)
        else:
            print(
                f"  -> {res['stem']}: {res['primary_metric']} {res['baseline_score']:.4f} -> {res['strategy_score']:.4f} "
                f"({res['delta']:+.4f}) | cost=${res['cost_usd']:.4f} | qc={res['qc_pct']:.1f}%"
            )

    if args.dry_run:
        total_calls = sum(r["planned_calls"] for r in results)
        print(f"DRY RUN: {len(results)} studies, {total_calls} planned OpenRouter calls.")
        return 0

    snap_after = client.fetch_key_usage_snapshot() if client and not args.cache_only else None
    total_cost = round(float(sum(r["cost_usd"] for r in results)), 4)
    total_calls = int(sum(r["n_calls"] for r in results))
    payload = {
        "model_id": model_id,
        "n_studies": len(results),
        "total_calls": total_calls,
        "total_cost_usd": total_cost,
        "key_snapshot_before": snap_before,
        "key_snapshot_after": snap_after,
        "results": results,
    }
    (hc_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_fields = ["dataset_id", "dataset_short", "stem", "strategy_name", "primary_metric", "baseline_score", "strategy_score", "delta", "n_calls", "cost_usd", "qc_pct"]
    with (hc_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in csv_fields})

    if not args.skip_figure and len(results) >= 1:
        fig_path = root / "output" / "figures" / "paper" / "fig4_hard_case_rescue.png"
        generate_fig4_comparison(results, hc_dir, fig_path)
        print(f"Saved Figure 4: {fig_path}")

    print(f"Saved {hc_dir / 'results.json'} & {hc_dir / 'summary.csv'} | total_cost=${total_cost:.4f} ({total_calls} calls)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
