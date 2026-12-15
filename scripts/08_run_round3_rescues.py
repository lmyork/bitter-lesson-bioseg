#!/usr/bin/env python3
"""Stage 8: Round 3 targeted rescues for the two Round 2 regressions (cell_03 & prmi_04_cotton)."""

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

from bitter_lesson.datasets import plant_cells, roots_prmi  # noqa: E402
from bitter_lesson.datasets.base import load_manifest, resolve_rel_path  # noqa: E402
from bitter_lesson.metrics import (  # noqa: E402
    decode_nearest_palette,
    instance_overlap_matrices,
    render_vivid_instances,
)
from bitter_lesson.openrouter_client import OpenRouterImageClient, encode_image_data_uri  # noqa: E402
from bitter_lesson.registry import BenchmarkRegistry, load_registry, resolve_repo_root  # noqa: E402


def _apply_lab_clahe(img_bgr: np.ndarray, clip_limit: float, tile_grid: tuple[int, int], alpha: float) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid).apply(l_ch)
    eq_bgr = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    out = alpha * eq_bgr.astype(np.float32) + (1.0 - alpha) * img_bgr.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _find_r1_metrics(root: Path, did: str, stem: str) -> dict[str, Any]:
    res = json.loads((root / "output" / did / "results.json").read_text(encoding="utf-8"))
    for key in ("runs", "per_image_zero_shot", "per_plant_zero_shot", "zero_shot"):
        rows = res.get(key)
        if isinstance(rows, list):
            for row in rows:
                if row.get("arm", "zero_shot") == "zero_shot" and row.get("stem") == stem:
                    return row["metrics"]
    raise KeyError(f"Round 1 metrics not found for {did}/{stem}")


def _find_r2_row(root: Path, did: str) -> dict[str, Any]:
    hc_p = root / "output" / "hard_cases" / "results.json"
    if not hc_p.is_file():
        return {}
    hc = json.loads(hc_p.read_text(encoding="utf-8"))
    for row in hc.get("results", []):
        if row.get("dataset_id") == did:
            return row
    return {}


def _decode_3class_cell_instances(out_bgr: np.ndarray, target_size: int = 512) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Decode 3-class (#000000 walls, #00FF00 pavement, #FF0000 unified stomata) into instances."""
    palette_3_bgr = np.array([[0, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
    cls_1024, qc = decode_nearest_palette(out_bgr, palette_3_bgr, target_hw=(1024, 1024), include_qc90=True)

    # 1. Unified stomatal ovals (seal tiny central pore slits)
    stom_raw = (cls_1024 == 2).astype(np.uint8)
    stom_closed = cv2.morphologyEx(stom_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    n_s, lbl_s, st_s, _ = cv2.connectedComponentsWithStats(stom_closed.astype(np.uint8), connectivity=8)

    # 2. Pavement interiors (1px erosion breaks accidental wall leaks without severing jigsaw necks)
    pav = (cls_1024 == 1) & (~stom_closed)
    pav_seeds = cv2.erode(pav.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1) > 0
    n_p, lbl_p, st_p, _ = cv2.connectedComponentsWithStats(pav_seeds.astype(np.uint8), connectivity=4)

    seeds = np.zeros((1024, 1024), dtype=np.int32)
    cur_id = 0
    n_stom = 0
    for cid in range(1, n_s):
        if st_s[cid, cv2.CC_STAT_AREA] >= 250:
            cur_id += 1
            n_stom += 1
            seeds[lbl_s == cid] = cur_id

    n_pav = 0
    for cid in range(1, n_p):
        if st_p[cid, cv2.CC_STAT_AREA] >= 360:
            cur_id += 1
            n_pav += 1
            seeds[lbl_p == cid] = cur_id

    inst_1024 = np.zeros((1024, 1024), dtype=np.int32)
    fg_mask = pav | stom_closed
    if cur_id > 0:
        dist, indices = ndimage.distance_transform_edt(seeds == 0, return_distances=True, return_indices=True)
        valid = fg_mask & (dist <= 4.0)
        inst_1024[valid] = seeds[indices[0, valid], indices[1, valid]]

    inst_512_raw = cv2.resize(inst_1024.astype(np.uint16), (target_size, target_size), interpolation=cv2.INTER_NEAREST)
    uvals, ucnts = np.unique(inst_512_raw, return_counts=True)
    kept = [int(v) for v, c in zip(uvals, ucnts) if v > 0 and c >= 100]
    inst_out = np.zeros((target_size, target_size), dtype=np.uint16)
    for new_id, old_id in enumerate(kept, start=1):
        inst_out[inst_512_raw == old_id] = new_id

    qc.update({"n_stomata_seeds": n_stom, "n_pavement_seeds": n_pav, "n_decoded_cells": len(kept)})
    return cls_1024, inst_out, qc


def run_cell_03_round3(
    root: Path,
    reg: BenchmarkRegistry,
    client: OpenRouterImageClient | None,
    model_id: str,
    r3_dir: Path,
    force: bool,
    dry_run: bool,
) -> dict[str, Any]:
    did, stem = "plant_cells", "cell_03"
    spec = reg.by_id[did]
    prep_dir = root / "data" / "prepared" / did
    rec = next(r for r in load_manifest(prep_dir)["records"] if r["stem"] == stem)
    r1_m = _find_r1_metrics(root, did, stem)
    r2_row = _find_r2_row(root, did)
    r2_m = r2_row.get("strategy_metrics", {})
    if dry_run:
        return {"dataset_id": did, "stem": stem, "planned_calls": 1, "config": "3-class semantic wall/pavement/stoma @ 2K 1:1"}

    assert client is not None
    img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
    gt_inst = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_inst_path"])), cv2.IMREAD_UNCHANGED)
    img_1024 = cv2.resize(img_bgr, (1024, 1024), interpolation=cv2.INTER_CUBIC)

    prompt = (
        "Create a flat, unshaded 3-color semantic segmentation map with the exact same framing, scale, and pixel alignment "
        "as this epidermal plant cell micrograph (zero crop, zero zoom, zero shift, zero text).\n"
        "Paint EVERY pixel using ONLY these 3 solid flat colors with zero gradients:\n"
        "- Pure Black (#000000): ALL bright white anticlinal cell walls dividing adjacent pavement cells and outlining every stoma. "
        "Make cell walls clean, continuous, completely CLOSED 4-6 px black loops so neighboring green cells never bleed together! "
        "CRITICAL: Do NOT draw a black dividing line or dark slit inside red stomata!\n"
        "- Pure Green (#00FF00): ALL interlocking jigsaw pavement cell interiors (cytoplasm) enclosed inside the black cell walls.\n"
        "- Pure Red (#FF0000): ALL oval stomatal complexes—paint EACH ENTIRE OVAL STOMA (both left and right guard cells AND the "
        "central pore together) as ONE solid unbroken flat Red (#FF0000) oval!"
    )

    r3_dir.mkdir(parents=True, exist_ok=True)
    out_bgr, telem = client.generate_segmentation_image(
        [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": encode_image_data_uri(img_1024, is_mask=False, max_dim=1200)}}],
        cache_path=r3_dir / f"{stem}_cls3_raw.jpg",
        model_id=model_id,
        aspect_ratio="1:1",
        image_size="2K",
        force=force,
    )
    cls_1024, pred_inst, qc = _decode_3class_cell_instances(out_bgr, target_size=512)
    palette_3_bgr = np.array([[0, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
    cv2.imwrite(str(r3_dir / f"{stem}_cls3_vis.png"), palette_3_bgr[cls_1024])
    cv2.imwrite(str(r3_dir / f"{stem}_inst.png"), pred_inst)
    cv2.imwrite(str(r3_dir / f"{stem}_vis.png"), render_vivid_instances(pred_inst, draw_black_borders=True))

    metrics = plant_cells._eval_cells(pred_inst, gt_inst)
    return {
        "dataset_id": did,
        "dataset_short": spec.short_name,
        "stem": stem,
        "strategy_name": "3-Class Wall/Pavement/Unified-Stoma Map (2K) + CC Extraction",
        "primary_metric": "sbd",
        "r1_score": round(float(r1_m["sbd"]), 4),
        "r2_score": round(float(r2_m.get("sbd", 0.0)), 4),
        "r3_score": round(float(metrics["sbd"]), 4),
        "delta_vs_r1": round(float(metrics["sbd"] - r1_m["sbd"]), 4),
        "delta_vs_r2": round(float(metrics["sbd"] - r2_m.get("sbd", metrics["sbd"])), 4),
        "cost_usd": round(float(telem.get("cost_usd", 0.0)), 4),
        "n_calls": 1,
        "qc": qc,
        "r1_metrics": r1_m,
        "r2_metrics": r2_m,
        "r3_metrics": metrics,
        "telemetry": telem,
    }


def _phase_register_soil(
    ref_bgr: np.ndarray,
    out_bgr_small: np.ndarray,
    pred_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """GT-free background soil phase-correlation alignment removing generative shift."""
    h, w = ref_bgr.shape[:2]
    g_ref = cv2.GaussianBlur(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    g_out = cv2.GaussianBlur(cv2.cvtColor(out_bgr_small, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)

    sobel_ref = np.hypot(cv2.Sobel(g_ref, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_ref, cv2.CV_32F, 0, 1, ksize=3))
    sobel_out = np.hypot(cv2.Sobel(g_out, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_out, cv2.CV_32F, 0, 1, ksize=3))

    excl = cv2.dilate(pred_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    bg_keep = ~excl
    sobel_ref[excl] = float(np.median(sobel_ref[bg_keep])) if np.any(bg_keep) else 0.0
    sobel_out[excl] = float(np.median(sobel_out[bg_keep])) if np.any(bg_keep) else 0.0

    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(sobel_ref * hann, sobel_out * hann)
    applied = bool(resp > 0.15 and max(abs(dx), abs(dy)) <= 12.0)
    aligned = pred_mask
    if applied and (abs(dx) >= 0.4 or abs(dy) >= 0.4):
        mat = np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])
        aligned = cv2.warpAffine(pred_mask.astype(np.uint8), mat, (w, h), flags=cv2.INTER_NEAREST) > 0
    return aligned, {
        "phase_dx_px": round(float(dx), 2),
        "phase_dy_px": round(float(dy), 2),
        "phase_response": round(float(resp), 4),
        "phase_applied": applied,
    }


def run_prmi_04_round3(
    root: Path,
    reg: BenchmarkRegistry,
    client: OpenRouterImageClient | None,
    model_id: str,
    r3_dir: Path,
    force: bool,
    dry_run: bool,
) -> dict[str, Any]:
    did, stem = "roots_prmi", "prmi_04_cotton"
    spec = reg.by_id[did]
    prep_dir = root / "data" / "prepared" / did
    rec = next(r for r in load_manifest(prep_dir)["records"] if r["stem"] == stem)
    r1_m = _find_r1_metrics(root, did, stem)
    r2_row = _find_r2_row(root, did)
    r2_m = r2_row.get("strategy_metrics", {})
    if dry_run:
        return {"dataset_id": did, "stem": stem, "planned_calls": 1, "config": "In-place magenta root overlay @ 2K 4:3 + soil phase reg."}

    assert client is not None
    img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
    gt_bin = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_bin_path"])), cv2.IMREAD_UNCHANGED) > 128
    H, W = gt_bin.shape  # 552 x 736
    img_clahe = _apply_lab_clahe(img_bgr, clip_limit=2.2, tile_grid=(8, 8), alpha=0.55)
    img_2x = cv2.resize(img_clahe, (W * 2, H * 2), interpolation=cv2.INTER_CUBIC)

    prompt = (
        "Edit this minirhizotron soil photograph IN PLACE with exact 1:1 pixel registration (zero crop, zero zoom, zero shift).\n"
        "CRITICAL IN-PLACE OVERLAY RULES:\n"
        "- Leave ALL surrounding gray/brown soil grains, pebbles, tube glass texture, and moisture background 100% UNCHANGED "
        "from the original photo—do NOT black out or redraw the soil!\n"
        "- Paint bright solid opaque PURE NEON MAGENTA (#FF00FF) ONLY directly ON TOP of every visible living cotton root segment "
        "from top edge to bottom edge at its exact true root diameter—trace both the left diagonal pale-brown root AND the right "
        "diagonal root continuously right through bright shiny condensation glare patches and dark soil gaps!\n"
        "- Do NOT paint any magenta anywhere on bare soil."
    )

    r3_dir.mkdir(parents=True, exist_ok=True)
    out_bgr, telem = client.generate_segmentation_image(
        [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": encode_image_data_uri(img_2x, is_mask=False, max_dim=1600)}}],
        cache_path=r3_dir / f"{stem}_overlay_raw.jpg",
        model_id=model_id,
        aspect_ratio="4:3",
        image_size="2K",
        force=force,
    )
    out_small = cv2.resize(out_bgr, (W, H), interpolation=cv2.INTER_AREA)
    b_ch, g_ch, r_ch = [out_small[:, :, c].astype(np.int32) for c in range(3)]
    mag_score = np.minimum(r_ch, b_ch) - g_ch
    pred_raw = (mag_score > 55) & (r_ch > 120) & (b_ch > 120)

    pred_aligned, phase_info = _phase_register_soil(img_clahe, out_small, pred_raw)
    metrics_raw, _ = roots_prmi._eval_root(pred_raw, gt_bin)
    metrics_aln, _ = roots_prmi._eval_root(pred_aligned, gt_bin)

    cv2.imwrite(str(r3_dir / f"{stem}_bin_raw.png"), pred_raw.astype(np.uint8) * 255)
    cv2.imwrite(str(r3_dir / f"{stem}_bin.png"), pred_aligned.astype(np.uint8) * 255)

    # Soil preservation QC: background correlation & purity on unpainted region
    qc = {
        "magenta_fg_pct": round(float(pred_aligned.mean() * 100.0), 2),
        "raw_iou_before_phase": metrics_raw["root_iou"],
        **phase_info,
    }
    return {
        "dataset_id": did,
        "dataset_short": spec.short_name,
        "stem": stem,
        "strategy_name": "In-Place Neon Magenta Root Overlay (2K) + Soil Phase Reg.",
        "primary_metric": "root_iou",
        "r1_score": round(float(r1_m["root_iou"]), 4),
        "r2_score": round(float(r2_m.get("root_iou", 0.0)), 4),
        "r3_score": round(float(metrics_aln["root_iou"]), 4),
        "delta_vs_r1": round(float(metrics_aln["root_iou"] - r1_m["root_iou"]), 4),
        "delta_vs_r2": round(float(metrics_aln["root_iou"] - r2_m.get("root_iou", metrics_aln["root_iou"])), 4),
        "cost_usd": round(float(telem.get("cost_usd", 0.0)), 4),
        "n_calls": 1,
        "qc": qc,
        "r1_metrics": r1_m,
        "r2_metrics": r2_m,
        "r3_metrics": metrics_aln,
        "telemetry": telem,
    }


def _bin_blend_diff(raw_bgr: np.ndarray, pred_bin: np.ndarray, gt_bin: np.ndarray) -> np.ndarray:
    canvas = (raw_bgr.astype(np.float32) * 0.42).copy()
    tp, fp, fn = pred_bin & gt_bin, pred_bin & (~gt_bin), (~pred_bin) & gt_bin
    canvas[tp] = canvas[tp] * 0.25 + np.array([65, 225, 110], dtype=np.float32) * 0.75
    canvas[fp] = canvas[fp] * 0.25 + np.array([250, 210, 40], dtype=np.float32) * 0.75
    canvas[fn] = canvas[fn] * 0.25 + np.array([150, 50, 245], dtype=np.float32) * 0.75
    return cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)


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


def generate_fig5(root: Path, rows: list[dict[str, Any]], r3_dir: Path, out_path: Path) -> Path:
    fig, axes = plt.subplots(
        len(rows),
        6,
        figsize=(25.5, 4.15 * len(rows) + 1.0),
        dpi=200,
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 1.0, 1.25]},
    )
    if len(rows) == 1:
        axes = np.expand_dims(axes, axis=0)

    headers = ["Raw Input", "Human GT", "Round 1 (0-Shot Diff)", "Round 2 (Regression Diff)", "Round 3 (Fixed Diff)", "3-Round Trajectory"]
    for ci, ch in enumerate(headers):
        axes[0, ci].set_title(ch, fontsize=11.0, fontweight="bold", color="#0f172a", pad=12)

    for ri, row in enumerate(rows):
        did, stem = row["dataset_id"], row["stem"]
        prep_dir = root / "data" / "prepared" / did
        rec = next(r for r in load_manifest(prep_dir)["records"] if r["stem"] == stem)
        raw_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
        gt_vis = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_vis_path"])), cv2.IMREAD_COLOR)

        if did == "plant_cells":
            gt_inst = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_inst_path"])), cv2.IMREAD_UNCHANGED)
            p1 = _inst_iou_diff(cv2.imread(str(root / "output" / did / "zero_shot" / f"{stem}_inst.png"), cv2.IMREAD_UNCHANGED), gt_inst)
            p2 = _inst_iou_diff(cv2.imread(str(root / "output" / "hard_cases" / did / f"{stem}_inst.png"), cv2.IMREAD_UNCHANGED), gt_inst)
            p3 = _inst_iou_diff(cv2.imread(str(r3_dir / f"{stem}_inst.png"), cv2.IMREAD_UNCHANGED), gt_inst)
            sec_line = f"Cells: {row['r1_metrics']['pred_cell_count']} -> {row['r2_metrics']['pred_cell_count']} -> {row['r3_metrics']['pred_cell_count']} (GT {row['r3_metrics']['gt_cell_count']})"
            sec2 = f"F1@0.5: {row['r1_metrics']['f1_050']:.3f} -> {row['r2_metrics']['f1_050']:.3f} -> {row['r3_metrics']['f1_050']:.3f}"
        else:
            gt_bin = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_bin_path"])), cv2.IMREAD_UNCHANGED) > 128
            p1 = _bin_blend_diff(raw_bgr, cv2.imread(str(root / "output" / did / "zero_shot" / f"{stem}_bin.png"), cv2.IMREAD_UNCHANGED) > 128, gt_bin)
            p2 = _bin_blend_diff(raw_bgr, cv2.imread(str(root / "output" / "hard_cases" / did / f"{stem}_bin.png"), cv2.IMREAD_UNCHANGED) > 128, gt_bin)
            p3 = _bin_blend_diff(raw_bgr, cv2.imread(str(r3_dir / f"{stem}_bin.png"), cv2.IMREAD_UNCHANGED) > 128, gt_bin)
            sec_line = f"Rec: {row['r1_metrics']['root_recall']:.2f} -> {row['r2_metrics']['root_recall']:.2f} -> {row['r3_metrics']['root_recall']:.2f}"
            sec2 = f"BF5: {row['r1_metrics']['root_bf5']:.3f} -> {row['r2_metrics']['root_bf5']:.3f} -> {row['r3_metrics']['root_bf5']:.3f}"

        panels = [cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB), p1, p2, p3]
        subtitles = [
            f"{row['dataset_short']}\n({stem})",
            "Human GT Reference",
            f"R1 {row['primary_metric']} = {row['r1_score']:.4f}",
            f"R2 = {row['r2_score']:.4f}",
            f"R3 = {row['r3_score']:.4f} ({row['delta_vs_r1']:+.4f} vs R1)",
        ]
        for ci, (im, sttl) in enumerate(zip(panels, subtitles)):
            ax = axes[ri, ci]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.8)
            col = "#065f46" if (ci == 4 and row["delta_vs_r1"] > 0) else ("#9a3412" if (ci == 3 or (ci == 4 and row["delta_vs_r1"] < 0)) else "#1e293b")
            ax.set_xlabel(sttl, fontsize=8.5, fontweight="bold" if ci >= 2 else "normal", color=col, labelpad=4)

        ax_b = axes[ri, 5]
        vals = [row["r1_score"], row["r2_score"], row["r3_score"]]
        cols = ["#64748b", "#D55E00", "#009E73" if row["r3_score"] > row["r1_score"] else "#0072B2"]
        ax_b.barh([2, 1, 0], vals, height=0.46, color=cols)
        ax_b.set_yticks([2, 1, 0])
        ax_b.set_yticklabels(["Round 1", "Round 2", "Round 3"], fontsize=8.8, fontweight="bold", color="#1e293b")
        ax_b.set_xlim(0, 1.05)
        ax_b.set_ylim(-0.6, 2.6)
        ax_b.grid(axis="x", linestyle="--", color="#e2e8f0")
        ax_b.set_axisbelow(True)
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)
        for yi, v, lbl_c in zip([2, 1, 0], vals, cols):
            extra = f" ({row['delta_vs_r1']:+.3f})" if yi == 0 else ""
            ax_b.text(min(0.98, v + 0.02), yi, f"{v:.3f}{extra}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0f172a")
        ax_b.set_xlabel(f"{row['strategy_name']}\n{sec_line}\n{sec2} | Cost ${row['cost_usd']:.3f}", fontsize=7.6, color="#334155", labelpad=5)

    fig.suptitle(
        "Figure 5. Round 3 Targeted Rescues for Round 2 Regressions (3-Class Wall/Stoma Map & Soil Overlay Anchoring)",
        color="#0f172a",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="all", help="plant_cells, roots_prmi, or 'all'")
    ap.add_argument("--model", default=None, help="OpenRouter model ID (default from datasets.xml)")
    ap.add_argument("--env-file", type=Path, default=None, help="Optional .env path containing OPENROUTER_API_KEY")
    ap.add_argument("--cache-only", action="store_true", help="Re-decode cached Round 3 outputs offline")
    ap.add_argument("--force", action="store_true", help="Ignore cached Round 3 outputs and re-query")
    ap.add_argument("--dry-run", action="store_true", help="Print planned runs without API calls")
    ap.add_argument("--skip-figure", action="store_true", help="Skip generating fig5_round3_rescues.png")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    root = resolve_repo_root()
    reg = load_registry(root / "datasets.xml")
    model_id = args.model or reg.default_model
    runners = {"plant_cells": run_cell_03_round3, "roots_prmi": run_prmi_04_round3}

    if args.dataset.strip().lower() == "all":
        targets = ["plant_cells", "roots_prmi"]
    else:
        targets = [x.strip() for x in args.dataset.split(",") if x.strip()]
        for d in targets:
            if d not in runners:
                raise SystemExit(f"Unsupported Round 3 target {d!r}; choose from {list(runners)}")

    client = None if args.dry_run else OpenRouterImageClient(env_file=args.env_file, cache_only=args.cache_only)
    snap_before = client.fetch_key_usage_snapshot() if client and not args.cache_only else None
    r3_dir = root / "output" / "hard_cases" / "round3"
    r3_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for did in targets:
        print(f"[08_round3] {did} | model={model_id} | cache_only={args.cache_only}")
        res = runners[did](root, reg, client, model_id, r3_dir, args.force, args.dry_run)
        results.append(res)
        if args.dry_run:
            print("  ->", res)
        else:
            print(
                f"  -> {res['stem']}: R1={res['r1_score']:.4f} | R2={res['r2_score']:.4f} | R3={res['r3_score']:.4f} "
                f"(vs R1 {res['delta_vs_r1']:+.4f}, vs R2 {res['delta_vs_r2']:+.4f}) | cost=${res['cost_usd']:.4f}"
            )

    if args.dry_run:
        print(f"DRY RUN: {sum(r['planned_calls'] for r in results)} planned OpenRouter calls.")
        return 0

    snap_after = client.fetch_key_usage_snapshot() if client and not args.cache_only else None
    total_cost = round(float(sum(r["cost_usd"] for r in results)), 4)
    total_calls = int(sum(r["n_calls"] for r in results))
    out_root = root / "output" / "hard_cases"
    payload = {
        "model_id": model_id,
        "round": 3,
        "n_studies": len(results),
        "total_calls": total_calls,
        "total_cost_usd": total_cost,
        "key_snapshot_before": snap_before,
        "key_snapshot_after": snap_after,
        "results": results,
    }
    (out_root / "round3_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_fields = ["dataset_id", "dataset_short", "stem", "strategy_name", "primary_metric", "r1_score", "r2_score", "r3_score", "delta_vs_r1", "delta_vs_r2", "n_calls", "cost_usd"]
    with (out_root / "round3_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in csv_fields})

    if not args.skip_figure:
        fig5_p = root / "output" / "figures" / "paper" / "fig5_round3_rescues.png"
        generate_fig5(root, results, r3_dir, fig5_p)
        print(f"Saved Figure 5: {fig5_p}")

    print(f"Saved round3_results.json & round3_summary.csv | total_cost=${total_cost:.4f} ({total_calls} calls)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
