#!/usr/bin/env python3
"""Stage 5: Generate main paper figures (Fig 1-3) and supplemental all-image grids (S1-S7)."""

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
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D
from scipy import optimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bitter_lesson.datasets.base import load_manifest, resolve_rel_path  # noqa: E402
from bitter_lesson.metrics import instance_overlap_matrices, render_vivid_instances  # noqa: E402
from bitter_lesson.registry import DatasetSpec, load_registry  # noqa: E402

DOMAIN_COLORS = {
    "plant_cells": "#0072B2",
    "root_anatomy": "#D55E00",
    "populus_veins": "#CC79A7",
    "roots_prmi": "#8C564B",
    "plantseg_disease": "#E69F00",
    "arabidopsis_aled": "#009E73",
    "wheat_gwfss": "#56B4E9",
}

SCALE_ORDER = [
    "plant_cells",
    "root_anatomy",
    "populus_veins",
    "roots_prmi",
    "plantseg_disease",
    "arabidopsis_aled",
    "wheat_gwfss",
]

HEADLINE_STEMS = {
    "plant_cells": "cell_08",
    "root_anatomy": "root_05_millet_30",
    "populus_veins": "C_1_8_12_bot",
    "roots_prmi": "prmi_03_cotton",
    "plantseg_disease": "pseg_08_cabbage",
    "arabidopsis_aled": "aled_07_d37",
    "wheat_gwfss": "gwfss_0400",
}

SCALE_TAGS = {
    "plant_cells": "Microscopy · µm",
    "root_anatomy": "Histology · µm–mm",
    "populus_veins": "Scanner · cm",
    "roots_prmi": "Rhizotron · mm–cm",
    "plantseg_disease": "Pathology · cm–dm",
    "arabidopsis_aled": "Rosette · 10 cm",
    "wheat_gwfss": "Field · m² canopy",
}


def _fit_max_side(img_rgb: np.ndarray, max_side: int = 560, is_mask: bool = False) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    if max(h, w) <= max_side:
        return img_rgb
    sc = max_side / float(max(h, w))
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(img_rgb, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=interp)


def _bin_blend_diff(raw_bgr: np.ndarray, pred_bin: np.ndarray, gt_bin: np.ndarray) -> np.ndarray:
    canvas = (raw_bgr.astype(np.float32) * 0.42).copy()
    tp = pred_bin & gt_bin
    fp = pred_bin & (~gt_bin)
    fn = (~pred_bin) & gt_bin
    canvas[tp] = canvas[tp] * 0.25 + np.array([65, 225, 110], dtype=np.float32) * 0.75
    canvas[fp] = canvas[fp] * 0.25 + np.array([250, 210, 40], dtype=np.float32) * 0.75
    canvas[fn] = canvas[fn] * 0.25 + np.array([150, 50, 245], dtype=np.float32) * 0.75
    return cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)


def _cls_agree_diff(pred_cls: np.ndarray, gt_cls: np.ndarray) -> np.ndarray:
    out = np.zeros((*gt_cls.shape, 3), dtype=np.uint8)
    out[(pred_cls == 0) & (gt_cls == 0)] = (20, 24, 34)
    out[(pred_cls > 0) & (pred_cls == gt_cls)] = (34, 197, 94)
    out[(pred_cls > 0) & (gt_cls > 0) & (pred_cls != gt_cls)] = (245, 158, 11)
    out[(pred_cls > 0) != (gt_cls > 0)] = (239, 68, 68)
    return out


def _inst_iou_diff(pred_inst: np.ndarray, gt_inst: np.ndarray) -> np.ndarray:
    """Color each predicted instance by Hungarian-matched GT IoU (>=0.70 green, 0.5-0.7 amber, <0.5 cyan) & missed GT magenta."""
    out = np.full((*gt_inst.shape, 3), (20, 24, 34), dtype=np.uint8)
    ids_p = [int(v) for v in np.unique(pred_inst) if v > 0]
    ids_g = [int(v) for v in np.unique(gt_inst) if v > 0]
    ov = instance_overlap_matrices(pred_inst, gt_inst)
    iou_mat = ov["iou_mat"]
    matched_p: dict[int, float] = {}
    matched_g: set[int] = set()
    if iou_mat.size > 0:
        ri, ci = optimize.linear_sum_assignment(-iou_mat)
        for r_i, c_i in zip(ri, ci):
            val = float(iou_mat[r_i, c_i])
            if val > 0.05:
                matched_p[ids_p[r_i]] = val
                matched_g.add(ids_g[c_i])

    # Paint missed GT regions first
    missed_gt = np.isin(gt_inst, [g for g in ids_g if g not in matched_g]) & (pred_inst == 0)
    out[missed_gt] = (217, 70, 239)

    for pid in ids_p:
        val = matched_p.get(pid, 0.0)
        if val >= 0.70:
            col = (34, 197, 94)
        elif val >= 0.50:
            col = (245, 158, 11)
        else:
            col = (56, 189, 248)
        out[pred_inst == pid] = col

    # Draw crisp dark boundaries between predicted instances
    b = np.zeros(pred_inst.shape, dtype=bool)
    b[:, 1:] |= (pred_inst[:, 1:] != pred_inst[:, :-1]) & ((pred_inst[:, 1:] > 0) | (pred_inst[:, :-1] > 0))
    b[1:, :] |= (pred_inst[1:, :] != pred_inst[:-1, :]) & ((pred_inst[1:, :] > 0) | (pred_inst[:-1, :] > 0))
    out[b] = (15, 18, 24)
    return out


def _load_panels_for_sample(
    did: str,
    stem: str,
    rec: dict[str, Any],
    run_row: dict[str, Any],
    prep_dir: Path,
    out_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    m = run_row["metrics"]
    qc = run_row["qc"]
    zdir = out_dir / "zero_shot"

    if did == "populus_veins":
        x0, y0, x1, y1 = rec["roi_xyxy"]
        raw_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)[y0:y1, x0:x1]
        gt_vis = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_vis_path"])), cv2.IMREAD_COLOR)[y0:y1, x0:x1]
        gt_raw = cv2.imread(str(resolve_rel_path(prep_dir, rec["vein_mask_path"])), cv2.IMREAD_UNCHANGED)
        if gt_raw.ndim == 3:
            gt_raw = gt_raw[:, :, 0]
        gt_bin = gt_raw[y0:y1, x0:x1] > 128
        pred_cls = cv2.imread(str(zdir / f"{stem}_cls.png"), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1]
        pred_vein_p = zdir / f"{stem}_vein.png"
        pred_raw = cv2.imread(str(pred_vein_p), cv2.IMREAD_UNCHANGED)
        if pred_raw.ndim == 3:
            pred_raw = pred_raw[:, :, 0]
        pred_bin = pred_raw[y0:y1, x0:x1] > 128
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
        gt_rgb = cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB)
        pred_rgb = cv2.cvtColor(pred_cls, cv2.COLOR_BGR2RGB)
        diff_rgb = _bin_blend_diff(raw_bgr, pred_bin, gt_bin)
        caps = [
            f"{stem} ({run_row['split']})",
            f"GT Vein Density={m['vein_density_gt_pct']:.1f}%",
            f"NB3 0-Shot (QC={qc['palette_qc_pct_60']:.1f}%)",
            f"Vein IoU={m['vein_iou']:.3f} | Dice={m['vein_dice']:.3f} | BF5={m['vein_bf5']:.3f}",
        ]
    elif did == "wheat_gwfss":
        raw_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
        gt_vis = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_vis_path"])), cv2.IMREAD_COLOR)
        pred_vis = cv2.imread(str(zdir / f"{stem}_vis.png"), cv2.IMREAD_COLOR)
        gt_cls = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_cls_path"])), cv2.IMREAD_UNCHANGED)
        pred_cls = cv2.imread(str(zdir / f"{stem}_cls.png"), cv2.IMREAD_UNCHANGED)
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
        gt_rgb = cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB)
        pred_rgb = cv2.cvtColor(pred_vis, cv2.COLOR_BGR2RGB)
        diff_rgb = _cls_agree_diff(pred_cls, gt_cls)
        caps = [
            f"{stem} (GWFSS 4-Class)",
            f"GT Head Area={m['head_area_gt_pct']:.1f}%",
            f"Pred Head={m['head_area_pred_pct']:.1f}% | QC={qc['palette_qc_pct_60']:.1f}%",
            f"Head IoU={m['head_iou']:.3f} | BF5={m['head_boundary_f1_5px']:.3f} | mIoU={m['miou']:.3f}",
        ]
    elif did in ("arabidopsis_aled", "plant_cells"):
        raw_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
        gt_vis = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_vis_path"])), cv2.IMREAD_COLOR)
        gt_inst = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_inst_path"])), cv2.IMREAD_UNCHANGED)
        pred_inst = cv2.imread(str(zdir / f"{stem}_inst.png"), cv2.IMREAD_UNCHANGED)
        vis_p = zdir / f"{stem}_vis.png"
        pred_vis = cv2.imread(str(vis_p), cv2.IMREAD_COLOR) if vis_p.is_file() else render_vivid_instances(pred_inst, True)
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
        gt_rgb = cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB)
        pred_rgb = cv2.cvtColor(pred_vis, cv2.COLOR_BGR2RGB)
        diff_rgb = _inst_iou_diff(pred_inst, gt_inst)
        if did == "arabidopsis_aled":
            caps = [
                f"{stem} ({rec['das']} DAS)",
                f"GT Rosette={m['gt_leaf_count']} leaves",
                f"Pred={m['pred_leaf_count']} leaves | Flat={qc['fg_flatness_pct']:.1f}%",
                f"SBD={m['sbd']:.3f} | FBD={m['fbd']:.3f} | DiC={m['dic']:+d}",
            ]
        else:
            caps = [
                f"{stem} ({rec['orig_stem'][:14]})",
                f"GT Cells={m['gt_cell_count']} (Stom={rec['gt_stomata_count']})",
                f"Pred={m['pred_cell_count']} | Flat={qc['fg_flatness_pct']:.1f}%",
                f"SBD={m['sbd']:.3f} | F1@0.5={m['f1_050']:.3f} | FBD={m['fbd']:.3f}",
            ]
    elif did == "plantseg_disease":
        raw_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
        gt_vis = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_vis_path"])), cv2.IMREAD_COLOR)
        gt_bin = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_bin_path"])), cv2.IMREAD_UNCHANGED) > 128
        pred_bin = cv2.imread(str(zdir / f"{stem}_bin.png"), cv2.IMREAD_UNCHANGED) > 128
        pred_vis = np.zeros_like(raw_bgr)
        pred_vis[pred_bin] = (0, 0, 255)
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
        gt_rgb = cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB)
        pred_rgb = cv2.cvtColor(pred_vis, cv2.COLOR_BGR2RGB)
        diff_rgb = _bin_blend_diff(raw_bgr, pred_bin, gt_bin)
        caps = [
            f"{rec['plant']} - {rec['disease'][:20]}",
            f"GT Lesion={m['gt_lesion_pct']:.1f}%",
            f"Pred Lesion={m['pred_lesion_pct']:.1f}% | QC={qc['palette_qc_pct_60']:.1f}%",
            f"IoU={m['lesion_iou']:.3f} | F1={m['lesion_f1']:.3f} | BF5={m['lesion_bf5']:.3f}",
        ]
    elif did == "root_anatomy":
        raw_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
        gt_vis = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_vis_path"])), cv2.IMREAD_COLOR)
        pred_vis = cv2.imread(str(zdir / f"{stem}_vis.png"), cv2.IMREAD_COLOR)
        gt_cls = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_cls_path"])), cv2.IMREAD_UNCHANGED)
        pred_cls = cv2.imread(str(zdir / f"{stem}_cls.png"), cv2.IMREAD_UNCHANGED)
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
        gt_rgb = cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB)
        pred_rgb = cv2.cvtColor(pred_vis, cv2.COLOR_BGR2RGB)
        diff_rgb = _cls_agree_diff(pred_cls, gt_cls)
        aer = m["per_class"]["aerenchyma"]["iou"]
        aer_s = f"Aer={aer:.2f}" if aer is not None else "Aer=N/A"
        caps = [
            f"{rec['species']} ({stem})",
            f"GT Stele={m['traits']['gt_stele_frac_of_root_pct']:.1f}% | 9-Cls",
            f"ClosedRoot={m['closed_root_iou']:.3f} | LumAcc={m['lumen_8cls_acc']:.3f}",
            f"9-Cls mIoU={m['miou_9cls']:.3f} | MX={m['per_class']['metaxylem']['iou']:.2f} {aer_s}",
        ]
    elif did == "roots_prmi":
        raw_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
        gt_vis = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_vis_path"])), cv2.IMREAD_COLOR)
        gt_bin = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_bin_path"])), cv2.IMREAD_UNCHANGED) > 128
        pred_bin = cv2.imread(str(zdir / f"{stem}_bin.png"), cv2.IMREAD_UNCHANGED) > 128
        pred_vis = np.zeros_like(raw_bgr)
        pred_vis[pred_bin] = (0, 255, 0)
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
        gt_rgb = cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB)
        pred_rgb = cv2.cvtColor(pred_vis, cv2.COLOR_BGR2RGB)
        diff_rgb = _bin_blend_diff(raw_bgr, pred_bin, gt_bin)
        caps = [
            f"{rec['species']} ({stem})",
            f"GT Root={m['gt_root_pct']:.2f}%",
            f"Pred Root={m['pred_root_pct']:.2f}% | QC={qc['palette_qc_pct_60']:.1f}%",
            f"Root IoU={m['root_iou']:.3f} | F1={m['root_f1']:.3f} | BF5={m['root_bf5']:.3f}",
        ]
    else:
        raise KeyError(did)

    return (
        _fit_max_side(raw_rgb, 560, False),
        _fit_max_side(gt_rgb, 560, True),
        _fit_max_side(pred_rgb, 560, True),
        _fit_max_side(diff_rgb, 560, True),
        caps,
    )


def build_fig1_headline(reg: Any, master: dict[str, Any], img_meta_by_key: dict[tuple[str, str], dict[str, Any]], out_path: Path) -> Path:
    n = len(SCALE_ORDER)
    fig, axes = plt.subplots(n, 4, figsize=(13.6, 3.05 * n + 1.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    col_headers = ["Raw Input Image", "Human Ground Truth", "Nano Banana 3 (Zero-Shot)", "Agreement & Error Map"]

    for r_idx, did in enumerate(SCALE_ORDER):
        ds: DatasetSpec = reg.by_id[did]
        prep_dir = ROOT / "data" / "prepared" / did
        out_dir = ROOT / "output" / did
        manifest = load_manifest(prep_dir)
        rec_by_stem = {r["stem"]: r for r in manifest["records"]}
        results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        stem = HEADLINE_STEMS[did]
        run_row = next(r for r in results["runs"] if r["arm"] == "zero_shot" and r["stem"] == stem)
        geom = img_meta_by_key[(did, stem)]
        dom_meta = master["domains"][did]["meta"]

        raw_rgb, gt_rgb, pred_rgb, diff_rgb, caps = _load_panels_for_sample(did, stem, rec_by_stem[stem], run_row, prep_dir, out_dir)
        panels = [raw_rgb, gt_rgb, pred_rgb, diff_rgb]

        caps[0] = f"{ds.short_name} ({SCALE_TAGS[did]})\n{caps[0]}"
        caps[1] = f"{caps[1]} | w={geom['width_out_px']:.1f}px ΔE={geom['local_lab_de']:.0f}"
        caps[3] = f"{caps[3]}\nDomain mean={dom_meta['zero_shot_macro_mean']:.3f} ({geom['quadrant'].split('_')[0]})"

        for c in range(4):
            ax = axes[r_idx, c]
            ax.imshow(panels[c])
            ttl = f"{col_headers[c]}\n{caps[c]}" if r_idx == 0 else caps[c]
            ax.set_title(ttl, color="#0f172a", fontsize=7.9, fontweight="bold" if (r_idx == 0 or c == 0) else "normal", pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.9)

    handles = [
        mpatches.Patch(color="#22c55e", label="Exact Match / Matched Inst (IoU>=0.70)"),
        mpatches.Patch(color="#f59e0b", label="Class Confusion / Partial Match (0.50-0.70)"),
        mpatches.Patch(color="#06b6d4", label="False Positive / Split Fragment"),
        mpatches.Patch(color="#d946ef", label="Missed GT (False Negative)"),
        mpatches.Patch(color="#ef4444", label="FG/BG Mismatch (Multiclass)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.974), ncol=3, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.0)
    fig.suptitle(
        "Figure 1. Cross-Scale Visual Verification of Zero-Shot Nano Banana 3 Across 7 Plant Domains (µm → m²)",
        color="#0f172a", fontsize=12.4, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.948])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_fig2_synthesis(master: dict[str, Any], out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # ---- Panel A: NB3 Zero-Shot vs Published In-Domain & OOD ----
    ax = axes[0, 0]
    labels = [
        "Arabidopsis Rosettes\n[SBD, n=10]",
        "Wheat Canopy Heads\n[Pooled IoU, n=10]",
        "Epidermal Plant Cells\n[F1@0.50, n=10]",
        "PlantSeg Lesions*\n[Macro Binary vs 115-Cls]",
        "PRMI Soil Roots\n[Pooled IoU, n=10]",
        "Populus Leaf Veins\n[Mean IoU, n=8]",
        "Root Anatomy 9-Cls*\n[Pooled mIoU, n=10]",
    ]
    nb3_vals = [84.3, 70.4, 73.5, 68.0, 52.4, 48.6, 37.1]
    indom_vals = [71.0, 82.9, 82.5, 44.5, 34.5, 62.3, 61.3]  # plant_cells midpoint 75-90 shown as range!
    ood_vals = [58.0, 66.1, None, None, None, None, 28.8]     # ALED 37 DAS harder / SegFormer OOD / Root OOD S->M

    y = np.arange(len(labels))[::-1]
    h = 0.26
    ax.barh(y + h, nb3_vals, height=h, color="#0072B2", label="NB3 Zero-Shot")
    # Plot In-Domain bars (and range bar for Epidermal cells)
    for idx, (yi, iv) in enumerate(zip(y, indom_vals)):
        if idx == 2:
            ax.barh(yi, 75.0, height=h, color="#009E73", alpha=0.35)
            ax.barh(yi, 15.0, left=75.0, height=h, color="#009E73", alpha=0.85)
            ax.text(91.0, yi, "75-90% lit.", va="center", fontsize=7.6, color="#0f766e")
        else:
            lbl = "Published Supervised (In-Domain)" if idx == 0 else None
            ax.barh(yi, iv, height=h, color="#009E73", label=lbl)
            ax.text(iv + 1.0, yi, f"{iv:.1f}%", va="center", fontsize=7.6, color="#065f46")
    for idx, (yi, ov) in enumerate(zip(y, ood_vals)):
        if ov is not None:
            lbl = "Published Hard Split / OOD" if idx == 0 else None
            ax.barh(yi - h, ov, height=h, color="#E69F00", label=lbl)
            ax.text(ov + 1.0, yi - h, f"{ov:.1f}%", va="center", fontsize=7.6, color="#92400e")
    for yi, nv in zip(y, nb3_vals):
        ax.text(nv + 1.0, yi + h, f"{nv:.1f}%", va="center", fontsize=8.0, fontweight="bold", color="#075985")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3, color="#1e293b")
    ax.set_xlim(0, 112)
    ax.set_ylim(-0.65, 7.65)
    ax.set_xlabel("Segmentation Score (%)", fontsize=9.5, color="#1e293b")
    ax.set_title("A. Zero-Shot NB3 vs. Specialist Supervised & OOD Baselines", fontsize=11, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(axis="x", linestyle="--", color="#e2e8f0", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")
    ax.text(0.01, -0.14, "*PlantSeg baseline = 115-class SegNeXt-L mIoU; Root Anatomy GT omits ~37% black cell walls (NB3 ClosedRoot=93.5%).", transform=ax.transAxes, fontsize=7.3, color="#475569")

    # ---- Panel B: Strict Overlap vs Boundary/Silhouette vs Trait r ----
    ax = axes[0, 1]
    doms_b = ["arabidopsis_aled", "wheat_gwfss", "plant_cells", "plantseg_disease", "roots_prmi", "populus_veins", "root_anatomy"]
    names_b = ["Arabidopsis\n(ALED)", "Wheat\n(GWFSS)", "Plant Cells\n(StomataQuant)", "PlantSeg\n(Lesions)", "PRMI\n(Soil Roots)", "Populus\n(Veins)", "Root Anatomy\n(9-Cls)"]
    strict_v = [0.843, 0.726, 0.714, 0.680, 0.480, 0.486, 0.359]
    bound_v = [0.967, 0.913, 0.942, 0.903, 0.848, 0.873, 0.935]
    trait_r = [0.976, 0.899, 0.728, 0.790, 0.947, 0.954, 0.920]

    xb = np.arange(len(doms_b))
    w = 0.25
    ax.bar(xb - w, strict_v, width=w, color="#0072B2", label="Strict Pixel Score (IoU / mIoU / SBD)")
    ax.bar(xb, bound_v, width=w, color="#14b8a6", label="Boundary / Silhouette (BF5 / FBD / ClosedRoot)")
    ax.bar(xb + w, trait_r, width=w, color="#8b5cf6", label="Downstream Trait Corr. r (or Leaf IoU)")
    for i, (s, b, tr) in enumerate(zip(strict_v, bound_v, trait_r)):
        ax.text(i - w - 0.01, s + 0.014, f"{s:.2f}", ha="center", fontsize=6.4, fontweight="bold", color="#075985")
        ax.text(i, b + 0.062 if abs(b - tr) < 0.035 else b + 0.014, f"{b:.2f}", ha="center", fontsize=6.4, color="#0f766e")
        ax.text(i + w + 0.01, tr + 0.014, f"{tr:.2f}", ha="center", fontsize=6.4, color="#5b21b6")
    ax.set_xticks(xb)
    ax.set_xticklabels(names_b, fontsize=8.0, color="#1e293b")
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Normalized Score / Pearson r", fontsize=9.5, color="#1e293b")
    ax.set_title("B. Strict Pixel Metrics Lag High Boundary & Phenotypic Signal", fontsize=11, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(axis="y", linestyle="--", color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=1, fontsize=7.4, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    # ---- Panel C: 2-Shot Calibration Dichotomy ----
    ax = axes[1, 0]
    ts_items = [
        ("PRMI Soil Roots\n(3 hard crops)", +6.70, "Suppresses soil tube glare"),
        ("PlantSeg Lesions\n(Carrot +14.7 pp)", +4.14, "Learns coarse human polygons"),
        ("Wheat Canopy Heads\n(3 low/med frames)", +3.36, "Refines awn-exclusion boundary"),
        ("Populus Leaf Veins\n(2 VAL leaves)", +1.91, "Slight recall (+9.6 pp w/ tiling)"),
        ("Arabidopsis Rosettes\n(|DiC| 1.67 -> 1.33)", -0.90, "Better leaf count, softer seams"),
        ("Root Anatomy 9-Cls\n(3 Millet/Sorghum)", -6.85, "Hallucinates 1-2px shifted cell walls"),
        ("Epidermal Plant Cells\n(3 complex dicots)", -8.35, "Over-splits pavement lobes & stomata"),
    ]
    ts_items_rev = list(reversed(ts_items))
    yc = np.arange(len(ts_items_rev))
    deltas = [x[1] for x in ts_items_rev]
    cols_c = ["#009E73" if d > 0 else "#D55E00" for d in deltas]
    ax.barh(yc, deltas, height=0.56, color=cols_c)
    ax.axvline(0.0, color="#334155", linewidth=1.1)
    for yi, (lbl, d, note) in enumerate(ts_items_rev):
        if d >= 0:
            ax.text(d + 0.35, yi, f"{d:+.2f} pp  ({note})", va="center", ha="left", fontsize=7.8, color="#065f46")
        else:
            ax.text(d - 0.35, yi, f"{d:+.2f} pp", va="center", ha="right", fontsize=8.0, fontweight="bold", color="#9a3412")
            ax.text(0.45, yi, note, va="center", ha="left", fontsize=7.8, color="#9a3412")
    ax.set_yticks(yc)
    ax.set_yticklabels([x[0] for x in ts_items_rev], fontsize=8.2, color="#1e293b")
    ax.set_xlim(-12.5, 22.0)
    ax.set_xlabel("2-Shot Subset Delta vs. Zero-Shot (percentage points)", fontsize=9.5, color="#1e293b")
    ax.set_title("C. The 2-Shot Calibration Paradox Across Tasks", fontsize=11, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(axis="x", linestyle="--", color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ---- Panel D: Bitter Lesson Hybrid Distillation Economics ----
    ax = axes[1, 1]
    N = np.logspace(0, 4, 200)
    cost_nb3 = 0.0406 * N
    cost_manual_unet = 1500.0 + 0.001 * N
    cost_hybrid_distill = 13.20 + 0.001 * N
    be_n = 13.20 / (0.0406 - 0.001)

    ax.loglog(N, cost_manual_unet, color="#94a3b8", linestyle="--", linewidth=2.2, label="Manual GT ($1,500) + U-Net Inf. (0.1¢/img)")
    ax.loglog(N, cost_nb3, color="#0072B2", linewidth=2.5, label="Direct Zero-Shot NB3 ($0.041/img)")
    ax.loglog(N, cost_hybrid_distill, color="#009E73", linewidth=2.5, label="Hybrid Distillation (200 NB3 labels + U-Net = $13.20 base)")
    ax.scatter([68], [2.76], color="#0072B2", s=75, zorder=5, edgecolor="#0f172a")
    ax.annotate("This 7-domain study\n(n=68, $2.76)", xy=(68, 2.76), xytext=(22, 0.14), arrowprops=dict(arrowstyle="->", color="#075985"), fontsize=8.0, color="#075985", fontweight="bold")
    be_y = 13.20 + 0.001 * be_n
    ax.scatter([be_n], [be_y], color="#D55E00", s=85, zorder=6, edgecolor="#0f172a")
    ax.annotate(f"Distillation Break-Even\nN ≈ {round(be_n)} imgs (~${be_y:.1f})", xy=(be_n, be_y), xytext=(800, 1.8), arrowprops=dict(arrowstyle="->", color="#9a3412"), fontsize=8.0, color="#9a3412", fontweight="bold")
    ax.xaxis.set_major_locator(mticker.FixedLocator([1, 10, 100, 1000, 10000]))
    ax.xaxis.set_major_formatter(mticker.FixedFormatter(["1", "10", "100", "1k", "10k"]))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_major_locator(mticker.FixedLocator([0.1, 1, 10, 100, 1000, 10000]))
    ax.yaxis.set_major_formatter(mticker.FixedFormatter(["$0.1", "$1", "$10", "$100", "$1k", "$10k"]))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylim(0.03, 18000)

    ax.set_xlabel("Dataset Scale (Number of Plant Images, Log Scale)", fontsize=9.5, color="#1e293b")
    ax.set_ylabel("Total Compute + Labeling Cost (USD, Log Scale)", fontsize=9.5, color="#1e293b")
    ax.set_title("D. Annotation & Distillation Economics Break-Even", fontsize=11, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(True, which="both", linestyle=":", color="#e2e8f0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    fig.suptitle(
        "Figure 2. The Bitter Lesson Synthesis: Generalist Transfer, Failure Modes, and Hybrid Distillation Economics",
        color="#0f172a", fontsize=13.0, fontweight="bold", y=0.988,
    )
    plt.tight_layout(rect=[0.0, 0.02, 1.0, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_fig3_quadrants(
    master: dict[str, Any],
    quad_stats: dict[str, Any],
    zero_rows: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    w_thr = quad_stats["thresholds"]["width_out_px"]
    c_thr = quad_stats["thresholds"]["local_lab_de"]
    q_by_name = {q["quadrant"]: q for q in quad_stats["quadrants"]}

    # ---- Panel A: Resolution x Contrast 4-Quadrant Scatter (n=68) ----
    ax = axes[0, 0]
    # Soft quadrant backdrop tints
    ax.axvspan(1.1, w_thr, ymin=0, ymax=1, color="#fff7ed", alpha=0.55, zorder=0)
    ax.axvspan(w_thr, 260, ymin=0, ymax=1, color="#f0fdf4", alpha=0.55, zorder=0)
    ax.axvline(w_thr, color="#334155", linestyle="--", linewidth=1.2, zorder=2)
    ax.axhline(c_thr, color="#334155", linestyle="--", linewidth=1.2, zorder=2)

    for did in SCALE_ORDER:
        sub = [r for r in zero_rows if r["dataset_id"] == did]
        xs = [r["width_out_px"] for r in sub]
        ys = [r["local_lab_de"] for r in sub]
        col = DOMAIN_COLORS[did]
        ax.scatter(xs, ys, c=col, s=36, alpha=0.68, edgecolors="#ffffff", linewidth=0.5, zorder=3)
        ax.scatter([np.median(xs)], [np.median(ys)], c=col, s=155, edgecolors="#0f172a", linewidth=1.3, zorder=5, label=master["domains"][did]["meta"]["short_name"])

    q1 = q_by_name["Q1_Macro_HighContrast"]
    q2 = q_by_name["Q2_Macro_SubtleContrast"]
    q3 = q_by_name["Q3_Fine_HighContrast"]
    q4 = q_by_name["Q4_Fine_LowContrast"]

    badge_kw = dict(boxstyle="round,pad=0.35", alpha=0.92, linewidth=0.9)
    ax.text(245, 97, f"Q1: Macro & High Contrast (n={q1['n_images']})\nScore = {q1['mean_primary']:.3f}±{q1['sd_primary']:.3f} | Sec={q1['mean_secondary']:.3f}", ha="right", va="top", fontsize=7.4, color="#065f46", fontweight="bold", bbox={**badge_kw, "facecolor": "#dcfce7", "edgecolor": "#16a34a"}, zorder=6)
    ax.text(245, 5, f"Q2: Macro & Subtle Contrast (n={q2['n_images']})\nScore = {q2['mean_primary']:.3f}±{q2['sd_primary']:.3f} | Sec={q2['mean_secondary']:.3f}", ha="right", va="bottom", fontsize=7.4, color="#075985", fontweight="bold", bbox={**badge_kw, "facecolor": "#e0f2fe", "edgecolor": "#0284c7"}, zorder=6)
    ax.text(1.22, 97, f"Q3: Fine & High Contrast (n={q3['n_images']})\nScore = {q3['mean_primary']:.3f}±{q3['sd_primary']:.3f} | Sec={q3['mean_secondary']:.3f}", ha="left", va="top", fontsize=7.4, color="#92400e", fontweight="bold", bbox={**badge_kw, "facecolor": "#fef3c7", "edgecolor": "#d97706"}, zorder=6)
    ax.text(1.22, 5, f"Q4: Fine & Low Contrast (n={q4['n_images']})\nScore = {q4['mean_primary']:.3f}±{q4['sd_primary']:.3f} | Sec={q4['mean_secondary']:.3f}", ha="left", va="bottom", fontsize=7.4, color="#9a3412", fontweight="bold", bbox={**badge_kw, "facecolor": "#ffedd5", "edgecolor": "#ea580c"}, zorder=6)

    ax.set_xscale("log")
    q_ticks = [2, 5, 10, 15, 30, 60, 120, 200]
    ax.xaxis.set_major_locator(mticker.FixedLocator(q_ticks))
    ax.xaxis.set_major_formatter(mticker.FixedFormatter([str(t) for t in q_ticks]))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(1.1, 280)
    ax.set_ylim(1, 124)
    ax.set_xlabel("Target Feature Width on NB3 Output Grid (px, Log Scale)", fontsize=9.5, color="#1e293b")
    ax.set_ylabel("Local Foreground-vs-Ring Contrast (CIELAB ΔE)", fontsize=9.5, color="#1e293b")
    ax.set_title(f"A. Quantitative Resolution × Contrast Quadrants (n=68, Kruskal H={quad_stats['tests']['quadrants_kruskal_h']:.1f}, p={quad_stats['tests']['quadrants_kruskal_p']:.1e})", fontsize=10.4, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(True, which="both", linestyle=":", color="#cbd5e1", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=3, fontsize=6.9, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", markerscale=0.72, columnspacing=0.9)

    # ---- Panel B: Resolution Scaling Law & Causal Tiling Jump ----
    ax = axes[0, 1]
    widths = np.array([r["width_out_px"] for r in zero_rows], dtype=np.float64)
    scores = np.array([r["primary_score"] for r in zero_rows], dtype=np.float64)
    secs = np.array([r["secondary_boundary_or_fg"] for r in zero_rows], dtype=np.float64)

    for did in SCALE_ORDER:
        sub = [r for r in zero_rows if r["dataset_id"] == did]
        ax.scatter([r["width_out_px"] for r in sub], [r["primary_score"] for r in sub], c=DOMAIN_COLORS[did], s=42, alpha=0.82, edgecolors="#ffffff", linewidth=0.5, zorder=3)
    ax.scatter(widths, secs, marker="D", s=24, c="#0f766e", alpha=0.45, zorder=2, label="Boundary / Silhouette Fidelity (BF5/FBD/ClosedRoot)")

    cdict = quad_stats["correlations"]
    xg = np.logspace(np.log10(1.5), np.log10(200), 100)
    yg = cdict["log10_width_slope"] * np.log10(xg) + cdict["log10_width_intercept"]
    ax.plot(xg, yg, color="#0f172a", linewidth=2.2, linestyle="-", zorder=4, label=f"Log-linear fit (r={cdict['log10_width_pearson_r']:+.3f}, ρ={cdict['width_out_px_spearman_rho']:+.3f}, p={cdict['width_out_px_spearman_p']:.1e})")
    ax.axvline(w_thr, color="#64748b", linestyle="--", linewidth=1.0)

    # Causal 2x2 tiling intervention for Populus C_1_14_18_bot
    pop_c1 = next(r for r in zero_rows if r["dataset_id"] == "populus_veins" and r["stem"] == "C_1_14_18_bot")
    pop_res = json.loads((ROOT / "output/populus_veins/results.json").read_text())
    tiled_iou = next(r["metrics"]["vein_iou"] for r in pop_res["runs"] if r["arm"] == "tiled_2x2")
    w0 = pop_c1["width_out_px"]
    w_tiled = w0 * 1.9
    ax.scatter([w0, w_tiled], [pop_c1["primary_score"], tiled_iou], c=["#CC79A7", "#be185d"], s=95, marker="*", zorder=6, edgecolors="#0f172a")
    ax.annotate("", xy=(w_tiled, tiled_iou), xytext=(w0, pop_c1["primary_score"]), arrowprops=dict(arrowstyle="-|>", color="#be185d", lw=2.0), zorder=5)
    ax.annotate(
        f"Causal 2×2 Tiling\n({pop_c1['primary_score']:.3f}→{tiled_iou:.3f}, +9.6 pp)",
        xy=(w_tiled, tiled_iou), xytext=(1.55, 0.64),
        arrowprops=dict(arrowstyle="->", color="#be185d", lw=1.2),
        fontsize=7.5, color="#9d174d", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff1f2", edgecolor="#be185d", lw=0.8),
        zorder=7,
    )

    ax.set_xscale("log")
    b_ticks = [2, 5, 10, 15, 30, 60, 120, 200]
    ax.xaxis.set_major_locator(mticker.FixedLocator(b_ticks))
    ax.xaxis.set_major_formatter(mticker.FixedFormatter([str(t) for t in b_ticks]))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(1.3, 240)
    ax.set_ylim(0.10, 1.07)
    ax.set_xlabel("Target Feature Width on NB3 Output Grid (px, Log Scale)", fontsize=9.5, color="#1e293b")
    ax.set_ylabel("Segmentation Score / Fidelity", fontsize=9.5, color="#1e293b")
    ax.set_title("B. Resolution Scaling Law & Causal Tiling Verification", fontsize=11, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(True, which="both", linestyle=":", color="#cbd5e1", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    # ---- Panel C: Palette/Flatness QC & Spatial Shift Registration ----
    ax = axes[1, 0]
    short_names_c = ["Plant Cells", "Root Anat.", "Populus", "PRMI Roots", "PlantSeg", "ALED", "Wheat"]
    xc = np.arange(len(SCALE_ORDER))
    qc_means, qc_stds, sh_meds, sh_q25s, sh_q75s = [], [], [], [], []
    for did in SCALE_ORDER:
        sub = [r for r in zero_rows if r["dataset_id"] == did]
        qcs = [r["qc_pct"] for r in sub if r["qc_pct"] is not None]
        shs = [r["shift_mag_px"] for r in sub if r["shift_mag_px"] is not None]
        qc_means.append(np.mean(qcs))
        qc_stds.append(np.std(qcs))
        sh_meds.append(np.median(shs) if shs else np.nan)
        sh_q25s.append(np.percentile(shs, 25) if shs else np.nan)
        sh_q75s.append(np.percentile(shs, 75) if shs else np.nan)

    ax.bar(xc - 0.19, qc_means, width=0.31, yerr=qc_stds, capsize=3, color="#0072B2", alpha=0.88, label="Output Purity (Palette/Flatness QC %, left)")
    for xi, qm, qs in zip(xc, qc_means, qc_stds):
        ax.text(xi - 0.21, qm + qs + 0.9, f"{qm:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#075985")
    ax.set_ylim(72, 121)
    ax.set_ylabel("Output Purity / Flatness QC (%)", fontsize=9.5, color="#075985")

    ax2 = ax.twinx()
    valid_sh = [(xi + 0.19, sm, sq25, sq75) for xi, sm, sq25, sq75 in zip(xc, sh_meds, sh_q25s, sh_q75s) if not np.isnan(sm)]
    yerr_sh = [
        [max(0.0, sm - sq25) for _, sm, sq25, _ in valid_sh],
        [max(0.0, sq75 - sm) for _, sm, _, sq75 in valid_sh],
    ]
    ax2.bar([v[0] for v in valid_sh], [v[1] for v in valid_sh], width=0.30, yerr=yerr_sh, capsize=3, color="#D55E00", alpha=0.85, label="Median Optimal Shift (px, right)")
    for xv, sm, sq25, sq75 in valid_sh:
        ax2.text(xv + 0.03, max(sm, sq75) + 0.55, f"{sm:.1f}px", ha="center", va="bottom", fontsize=6.9, color="#9a3412", fontweight="bold")
    ax2.text(xc[0] + 0.19, 0.35, "Inst.\n(N/A)", ha="center", fontsize=6.8, color="#64748b")
    ax2.set_ylim(0, 15.0)
    ax2.set_ylabel("Median Optimal Alignment Shift (px)", fontsize=9.5, color="#9a3412")

    ax.set_xticks(xc)
    ax.set_xticklabels(short_names_c, fontsize=8.2, color="#1e293b")
    ax.set_title("C. Output Purity & Zero-Shot Geometric Alignment (n=68)", fontsize=11, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(axis="y", linestyle="--", color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center", ncol=2, fontsize=7.2, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    # ---- Panel D: Annotation Convention vs Biological Signal Decomposition ----
    ax = axes[1, 1]
    schema_groups = [
        ("Root Anatomy (9-Cls)", [("Raw 9-Cls mIoU (black cell walls)", 0.359, "#94a3b8"), ("Lumen 8-Class Pixel Acc.", 0.775, "#0072B2"), ("Closed-Root Silhouette IoU", 0.935, "#009E73")]),
        ("Populus Leaf Veins", [("Vein Pixel IoU", 0.486, "#94a3b8"), ("2×2 Tiled Vein IoU (C_1_14_18)", 0.516, "#E69F00"), ("Vein ±5px Boundary F1", 0.873, "#0072B2"), ("Whole Leaf Blade IoU", 0.954, "#009E73")]),
        ("PlantSeg Wild Diseases", [("Macro Lesion IoU (vs coarse poly)", 0.680, "#94a3b8"), ("Macro Lesion F1", 0.796, "#0072B2"), ("Lesion ±5px Boundary F1", 0.903, "#009E73")]),
        ("Epidermal Plant Cells", [("Symmetric Best Dice (stomata split)", 0.714, "#94a3b8"), ("Hungarian Instance F1@0.50", 0.735, "#0072B2"), ("Foreground Epidermis FBD", 0.942, "#009E73")]),
    ]
    y_pos = []
    y_lbls = []
    y_vals = []
    y_cols = []
    grp_centers = []
    cur = 0
    for gname, items in reversed(schema_groups):
        start = cur
        for ilbl, val, col in items:
            y_pos.append(cur)
            y_lbls.append(ilbl)
            y_vals.append(val)
            y_cols.append(col)
            cur += 1
        grp_centers.append(((start + cur - 1) / 2.0, gname))
        cur += 0.9  # group gap

    ax.barh(y_pos, y_vals, height=0.68, color=y_cols)
    for yp, yv in zip(y_pos, y_vals):
        ax.text(yv + 0.015, yp, f"{yv:.3f}", va="center", fontsize=7.6, fontweight="bold", color="#0f172a")
    for gc, gn in grp_centers:
        ax.text(1.06, gc, gn, va="center", ha="left", fontsize=8.0, fontweight="bold", color="#334155")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_lbls, fontsize=7.8, color="#1e293b")
    ax.set_xlim(0, 1.38)
    ax.set_xlabel("Metric Value (0–1 Scale)", fontsize=9.5, color="#1e293b")
    ax.set_title("D. True Anatomy Understanding vs. Dataset Schema Quirks", fontsize=11, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(axis="x", linestyle="--", color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Figure 3. Quantitative Drivers of Foundation-Model Performance: Resolution × Contrast & Schema Decomposition",
        color="#0f172a", fontsize=12.8, fontweight="bold", y=0.988,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_supplemental_grid(
    did: str,
    s_idx: int,
    reg: Any,
    img_meta_by_key: dict[tuple[str, str], dict[str, Any]],
    out_path: Path,
) -> Path:
    ds = reg.by_id[did]
    prep_dir = ROOT / "data" / "prepared" / did
    out_dir = ROOT / "output" / did
    manifest = load_manifest(prep_dir)
    rec_by_stem = {r["stem"]: r for r in manifest["records"]}
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    zero_runs = [r for r in results["runs"] if r["arm"] == "zero_shot"]

    n = len(zero_runs)
    fig, axes = plt.subplots(n, 4, figsize=(13.6, 2.85 * n + 1.25), dpi=140)
    fig.patch.set_facecolor("#ffffff")
    headers = ["Raw Input", "Human GT", "NB3 Zero-Shot", "Agreement / Diff Map"]

    for i, run_row in enumerate(zero_runs):
        stem = run_row["stem"]
        geom = img_meta_by_key[(did, stem)]
        raw_rgb, gt_rgb, pred_rgb, diff_rgb, caps = _load_panels_for_sample(did, stem, rec_by_stem[stem], run_row, prep_dir, out_dir)
        caps[1] = f"{caps[1]} | w={geom['width_out_px']:.1f}px ΔE={geom['local_lab_de']:.0f}"
        caps[3] = f"{caps[3]} [{geom['quadrant'].split('_')[0]}]"
        panels = [raw_rgb, gt_rgb, pred_rgb, diff_rgb]
        for c in range(4):
            ax = axes[i, c]
            ax.imshow(panels[c])
            ttl = f"{headers[c]}\n{caps[c]}" if i == 0 else caps[c]
            ax.set_title(ttl, color="#0f172a", fontsize=7.6, fontweight="bold" if (i == 0 or c == 3) else "normal", pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.8)

    fig.suptitle(
        f"Figure S{s_idx}. Complete Held-Out Zero-Shot Verification — {ds.title} (n={n})",
        color="#0f172a", fontsize=11.8, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.968])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xml", type=Path, default=ROOT / "datasets.xml")
    ap.add_argument("--skip-supplemental", action="store_true")
    args = ap.parse_args()

    reg = load_registry(args.xml)
    master = json.loads((ROOT / "output/analysis/master_summary.json").read_text(encoding="utf-8"))
    quad_stats = json.loads((ROOT / "output/analysis/quadrant_summary.json").read_text(encoding="utf-8"))
    with open(ROOT / "output/analysis/all_68_images.csv", encoding="utf-8") as fh:
        raw_rows = list(csv.DictReader(fh))

    zero_rows: list[dict[str, Any]] = []
    img_meta_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for r in raw_rows:
        if r["arm"] != "zero_shot":
            continue
        parsed = {
            **r,
            "primary_score": float(r["primary_score"]),
            "secondary_boundary_or_fg": float(r["secondary_boundary_or_fg"]),
            "qc_pct": float(r["qc_pct"]) if r["qc_pct"] else None,
            "shift_mag_px": float(r["shift_mag_px"]) if r["shift_mag_px"] else None,
            "width_out_px": float(r["width_out_px"]),
            "local_lab_de": float(r["local_lab_de"]),
        }
        zero_rows.append(parsed)
        img_meta_by_key[(r["dataset_id"], r["stem"])] = parsed

    paper_dir = ROOT / "output/figures/paper"
    supp_dir = ROOT / "output/figures/supplemental"

    f1 = build_fig1_headline(reg, master, img_meta_by_key, paper_dir / "fig1_headline_7domains.png")
    print(f"Saved {f1}")
    f2 = build_fig2_synthesis(master, paper_dir / "fig2_bitter_lesson_synthesis.png")
    print(f"Saved {f2}")
    f3 = build_fig3_quadrants(master, quad_stats, zero_rows, paper_dir / "fig3_resolution_quadrants.png")
    print(f"Saved {f3}")

    if not args.skip_supplemental:
        for s_idx, did in enumerate([d.id for d in reg.datasets], start=1):
            sp = build_supplemental_grid(did, s_idx, reg, img_meta_by_key, supp_dir / f"S{s_idx}_{did}.png")
            print(f"Saved {sp}")


if __name__ == "__main__":
    main()
