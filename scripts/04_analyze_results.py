#!/usr/bin/env python3
"""Stage 4: Aggregate all 7 dataset outputs and compute Resolution x Contrast quadrant statistics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import ndimage, stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bitter_lesson.datasets.base import load_manifest, resolve_rel_path  # noqa: E402
from bitter_lesson.registry import load_registry  # noqa: E402

WIDTH_THRESHOLD_PX = 15.0
CONTRAST_THRESHOLD_DE = 38.0
QUADRANT_ORDER = [
    "Q1_Macro_HighContrast",
    "Q2_Macro_SubtleContrast",
    "Q3_Fine_HighContrast",
    "Q4_Fine_LowContrast",
]


def _extract_primary(dataset_id: str, row: dict[str, Any]) -> tuple[str, float, float | None, float | None]:
    """Return (primary_metric_name, primary_value, boundary_or_fbd, cost_usd)."""
    m = row["metrics"]
    cost = row.get("telemetry", {}).get("cost_usd", row.get("total_cost_usd", 0.0))
    if dataset_id == "populus_veins":
        return "vein_iou", round(float(m["vein_iou"]), 4), round(float(m["vein_bf5"]), 4), float(cost)
    if dataset_id == "wheat_gwfss":
        return "head_iou", round(float(m["head_iou"]), 4), round(float(m["head_boundary_f1_5px"]), 4), float(cost)
    if dataset_id == "arabidopsis_aled":
        return "sbd", round(float(m["sbd"]), 4), round(float(m["fbd"]), 4), float(cost)
    if dataset_id == "plant_cells":
        return "sbd", round(float(m["sbd"]), 4), round(float(m["fbd"]), 4), float(cost)
    if dataset_id == "plantseg_disease":
        return "lesion_iou", round(float(m["lesion_iou"]), 4), round(float(m["lesion_bf5"]), 4), float(cost)
    if dataset_id == "root_anatomy":
        return "miou_9cls", round(float(m["miou_9cls"]), 4), round(float(m["closed_root_iou"]), 4), float(cost)
    if dataset_id == "roots_prmi":
        return "root_iou", round(float(m["root_iou"]), 4), round(float(m["root_bf5"]), 4), float(cost)
    raise KeyError(dataset_id)


def _compute_image_geometry(
    did: str,
    rec: dict[str, Any],
    prep_dir: Path,
    raw_out_path: Path,
) -> dict[str, Any]:
    """Measure GT structure thickness (in NB3 output pixels), boundary density, and CIELAB contrast."""
    out_im = cv2.imread(str(raw_out_path), cv2.IMREAD_COLOR)
    if out_im is None:
        raise FileNotFoundError(f"Missing NB3 output at {raw_out_path}")
    out_h, out_w = out_im.shape[:2]
    img = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Missing input image for {did}/{rec['stem']}")

    if did == "populus_veins":
        x0, y0, x1, y1 = rec["roi_xyxy"]
        gt = cv2.imread(str(resolve_rel_path(prep_dir, rec["vein_mask_path"])), cv2.IMREAD_UNCHANGED)
        if gt.ndim == 3:
            gt = gt[:, :, 0]
        fg = gt[y0:y1, x0:x1] > 128
        gt_h, gt_w = fg.shape
        scale = min(out_w / gt_w, out_h / gt_h)
        b = np.zeros(fg.shape, dtype=bool)
        b[:, 1:] |= (fg[:, 1:] != fg[:, :-1])
        b[1:, :] |= (fg[1:, :] != fg[:-1, :])
        edt = ndimage.distance_transform_edt(fg)
        vals = edt[fg]
        b_density_gt = float(b.sum() / max(1, fg.sum()))
        fg_pct = float(fg.mean() * 100.0)
        img_s = cv2.resize(img[y0:y1, x0:x1], (512, 512), interpolation=cv2.INTER_AREA)
        fg_s = cv2.resize(fg.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
    elif did == "wheat_gwfss":
        cls = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_cls_path"])), cv2.IMREAD_UNCHANGED)
        fg = cls == 1
        gt_h, gt_w = cls.shape
        scale = min(out_w / gt_w, out_h / gt_h)
        b = np.zeros(cls.shape, dtype=bool)
        b[:, 1:] |= (cls[:, 1:] != cls[:, :-1])
        b[1:, :] |= (cls[1:, :] != cls[:-1, :])
        edt = ndimage.distance_transform_edt(fg)
        vals = edt[fg]
        b_density_gt = float(b.sum() / max(1, (cls > 0).sum()))
        fg_pct = float(fg.mean() * 100.0)
        img_s, fg_s = img, fg
    elif did in ("arabidopsis_aled", "plant_cells"):
        inst = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_inst_path"])), cv2.IMREAD_UNCHANGED)
        fg = inst > 0
        gt_h, gt_w = inst.shape
        scale = min(out_w / gt_w, out_h / gt_h)
        b = np.zeros(inst.shape, dtype=bool)
        b[:, 1:] |= (inst[:, 1:] != inst[:, :-1])
        b[1:, :] |= (inst[1:, :] != inst[:-1, :])
        sep = fg & (~b)
        edt = ndimage.distance_transform_edt(sep)
        vals = edt[sep]
        b_density_gt = float(b.sum() / max(1, fg.sum()))
        fg_pct = float(fg.mean() * 100.0)
        img_s, fg_s = img, fg
    elif did == "root_anatomy":
        cls = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_cls_path"])), cv2.IMREAD_UNCHANGED)
        fg = cls > 0
        gt_h, gt_w = cls.shape
        scale = min(out_w / gt_w, out_h / gt_h)
        b = np.zeros(cls.shape, dtype=bool)
        b[:, 1:] |= (cls[:, 1:] != cls[:, :-1])
        b[1:, :] |= (cls[1:, :] != cls[:-1, :])
        sep = fg & (~b)
        edt = ndimage.distance_transform_edt(sep)
        vals = edt[sep]
        b_density_gt = float(b.sum() / max(1, fg.sum()))
        fg_pct = float(fg.mean() * 100.0)
        img_s, fg_s = img, fg
    else:
        m = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_bin_path"])), cv2.IMREAD_UNCHANGED)
        fg = m > 128
        gt_h, gt_w = fg.shape
        scale = min(out_w / gt_w, out_h / gt_h)
        b = np.zeros(fg.shape, dtype=bool)
        b[:, 1:] |= (fg[:, 1:] != fg[:, :-1])
        b[1:, :] |= (fg[1:, :] != fg[:-1, :])
        edt = ndimage.distance_transform_edt(fg)
        vals = edt[fg]
        b_density_gt = float(b.sum() / max(1, fg.sum()))
        fg_pct = float(fg.mean() * 100.0)
        img_s, fg_s = img, fg

    width_out_px = float(2.0 * np.median(vals) * scale) if len(vals) else 0.0
    downscale_ratio = float(max(gt_h, gt_w) / max(out_h, out_w))
    b_density_out = float(b_density_gt * downscale_ratio)

    lab = cv2.cvtColor(img_s, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = (cv2.dilate(fg_s.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0) & (~fg_s)
    if not np.any(ring):
        ring = ~fg_s
    local_de = float(np.linalg.norm(lab[fg_s].mean(axis=0) - lab[ring].mean(axis=0))) if (np.any(fg_s) and np.any(ring)) else 0.0

    if width_out_px >= WIDTH_THRESHOLD_PX and local_de >= CONTRAST_THRESHOLD_DE:
        quad = "Q1_Macro_HighContrast"
    elif width_out_px >= WIDTH_THRESHOLD_PX:
        quad = "Q2_Macro_SubtleContrast"
    elif local_de >= CONTRAST_THRESHOLD_DE:
        quad = "Q3_Fine_HighContrast"
    else:
        quad = "Q4_Fine_LowContrast"

    return {
        "width_out_px": round(width_out_px, 2),
        "local_lab_de": round(local_de, 2),
        "boundary_density_gt": round(b_density_gt, 4),
        "boundary_density_out": round(b_density_out, 4),
        "fg_pct": round(fg_pct, 2),
        "downscale_ratio": round(downscale_ratio, 3),
        "quadrant": quad,
    }


def _compute_quadrant_stats(zero_image_rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = np.array([r["primary_score"] for r in zero_image_rows], dtype=np.float64)
    secs = np.array([r["secondary_boundary_or_fg"] for r in zero_image_rows], dtype=np.float64)
    widths = np.array([r["width_out_px"] for r in zero_image_rows], dtype=np.float64)
    des = np.array([r["local_lab_de"] for r in zero_image_rows], dtype=np.float64)
    bd_out = np.array([r["boundary_density_out"] for r in zero_image_rows], dtype=np.float64)
    bd_gt = np.array([r["boundary_density_gt"] for r in zero_image_rows], dtype=np.float64)

    rho_w, p_w = stats.spearmanr(widths, scores)
    rho_de, p_de = stats.spearmanr(des, scores)
    rho_bo, p_bo = stats.spearmanr(bd_out, scores)
    rho_bg, p_bg = stats.spearmanr(bd_gt, scores)

    log_w = np.log10(np.maximum(1.0, widths))
    lin = stats.linregress(log_w, scores)

    macro_mask = widths >= WIDTH_THRESHOLD_PX
    mw_u, mw_p = stats.mannwhitneyu(scores[macro_mask], scores[~macro_mask], alternative="greater")

    q_groups = []
    quad_rows: list[dict[str, Any]] = []
    for qid in QUADRANT_ORDER:
        sub = [r for r in zero_image_rows if r["quadrant"] == qid]
        q_sc = np.array([r["primary_score"] for r in sub], dtype=np.float64)
        q_sec = np.array([r["secondary_boundary_or_fg"] for r in sub], dtype=np.float64)
        q_w = np.array([r["width_out_px"] for r in sub], dtype=np.float64)
        q_de = np.array([r["local_lab_de"] for r in sub], dtype=np.float64)
        q_groups.append(q_sc)
        dom_counts: dict[str, int] = {}
        for r in sub:
            dom_counts[r["dataset_id"]] = dom_counts.get(r["dataset_id"], 0) + 1
        quad_rows.append({
            "quadrant": qid,
            "n_images": len(sub),
            "mean_primary": round(float(np.mean(q_sc)), 4),
            "sd_primary": round(float(np.std(q_sc, ddof=1)) if len(q_sc) > 1 else 0.0, 4),
            "mean_secondary": round(float(np.mean(q_sec)), 4),
            "sd_secondary": round(float(np.std(q_sec, ddof=1)) if len(q_sec) > 1 else 0.0, 4),
            "median_width_out_px": round(float(np.median(q_w)), 2),
            "median_lab_de": round(float(np.median(q_de)), 2),
            "domains_json": json.dumps(dom_counts),
        })

    kw_h, kw_p = stats.kruskal(*q_groups)
    return {
        "thresholds": {"width_out_px": WIDTH_THRESHOLD_PX, "local_lab_de": CONTRAST_THRESHOLD_DE},
        "n_zero_shot": len(zero_image_rows),
        "correlations": {
            "width_out_px_spearman_rho": round(float(rho_w), 4),
            "width_out_px_spearman_p": float(f"{p_w:.4e}"),
            "log10_width_pearson_r": round(float(lin.rvalue), 4),
            "log10_width_r2": round(float(lin.rvalue ** 2), 4),
            "log10_width_p": float(f"{lin.pvalue:.4e}"),
            "log10_width_slope": round(float(lin.slope), 4),
            "log10_width_intercept": round(float(lin.intercept), 4),
            "local_lab_de_spearman_rho": round(float(rho_de), 4),
            "local_lab_de_spearman_p": float(f"{p_de:.4e}"),
            "boundary_density_gt_spearman_rho": round(float(rho_bg), 4),
            "boundary_density_gt_spearman_p": float(f"{p_bg:.4e}"),
            "boundary_density_out_spearman_rho": round(float(rho_bo), 4),
            "boundary_density_out_spearman_p": float(f"{p_bo:.4e}"),
        },
        "tests": {
            "macro_vs_fine_mann_whitney_u": round(float(mw_u), 2),
            "macro_vs_fine_p": float(f"{mw_p:.4e}"),
            "macro_n": int(macro_mask.sum()),
            "macro_mean_primary": round(float(np.mean(scores[macro_mask])), 4),
            "fine_n": int((~macro_mask).sum()),
            "fine_mean_primary": round(float(np.mean(scores[~macro_mask])), 4),
            "quadrants_kruskal_h": round(float(kw_h), 3),
            "quadrants_kruskal_p": float(f"{kw_p:.4e}"),
        },
        "quadrants": quad_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xml", type=Path, default=ROOT / "datasets.xml")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "output")
    args = ap.parse_args()

    reg = load_registry(args.xml)
    out_root = args.output_dir.resolve()
    analysis_dir = out_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    domain_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []
    zero_image_rows: list[dict[str, Any]] = []
    by_domain_summary: dict[str, Any] = {}

    total_zero_images = 0
    total_zero_cost = 0.0
    total_all_cost = 0.0

    for ds in reg.datasets:
        rpath = out_root / ds.id / "results.json"
        if not rpath.is_file():
            raise FileNotFoundError(f"Missing {rpath}. Run scripts/03_run_nanobanana.py --dataset {ds.id} first.")
        data = json.loads(rpath.read_text(encoding="utf-8"))
        prep_dir = ROOT / "data" / "prepared" / ds.id
        manifest = load_manifest(prep_dir)
        rec_by_stem = {r["stem"]: r for r in manifest["records"]}

        runs = data.get("runs", [])
        zero_runs = [r for r in runs if r.get("arm") == "zero_shot"]
        two_runs = [r for r in runs if r.get("arm") == "two_shot"]
        tiled_runs = [r for r in runs if r.get("arm") == "tiled_2x2"]

        for r in runs:
            pname, pval, sec_val, cost = _extract_primary(ds.id, r)
            qc = r.get("qc", {})
            qc_val = qc.get("palette_qc_pct_60", qc.get("fg_flatness_pct", r.get("palette_qc_pct_60_mean")))
            lat = r.get("telemetry", {}).get("latency_s", r.get("total_latency_s", 0.0))
            sh = r.get("metrics", {}).get("shift")
            sh_mag = round(float(np.hypot(sh["best_shift_dx_px"], sh["best_shift_dy_px"])), 2) if isinstance(sh, dict) else None

            geom: dict[str, Any] = {
                "width_out_px": None,
                "local_lab_de": None,
                "boundary_density_gt": None,
                "boundary_density_out": None,
                "fg_pct": None,
                "downscale_ratio": None,
                "quadrant": "",
            }
            if r["arm"] == "zero_shot":
                raw_out_p = out_root / ds.id / "zero_shot" / f"{r['stem']}_raw.jpg"
                geom = _compute_image_geometry(ds.id, rec_by_stem[r["stem"]], prep_dir, raw_out_p)

            row_entry = {
                "dataset_id": ds.id,
                "dataset_short": ds.short_name,
                "task_type": ds.task_type,
                "arm": r["arm"],
                "stem": r["stem"],
                "primary_metric": pname,
                "primary_score": pval,
                "secondary_boundary_or_fg": sec_val,
                "qc_pct": round(float(qc_val), 2) if qc_val is not None else None,
                "shift_mag_px": sh_mag,
                "cost_usd": round(float(cost), 4),
                "latency_s": round(float(lat), 2),
                **geom,
            }
            image_rows.append(row_entry)
            if r["arm"] == "zero_shot":
                zero_image_rows.append(row_entry)

        c0 = round(sum(float(r.get("telemetry", {}).get("cost_usd", 0.0)) for r in zero_runs), 4)
        c2 = round(sum(float(r.get("telemetry", {}).get("cost_usd", 0.0)) for r in two_runs), 4)
        ct = round(sum(float(r.get("total_cost_usd", 0.0)) for r in tiled_runs), 4)
        total_zero_images += len(zero_runs)
        total_zero_cost += c0
        total_all_cost += c0 + c2 + ct

        agg0 = data.get("aggregate_zero_shot_all10") or data.get("aggregate_zero_shot_all") or {}
        sub0 = data.get("aggregate_zero_shot_subset3") or data.get("aggregate_zero_shot_subset_val") or {}
        sub2 = data.get("aggregate_two_shot_subset3") or data.get("aggregate_two_shot_subset_val") or {}

        pname, _, _, _ = _extract_primary(ds.id, zero_runs[0])
        z_vals = [float(_extract_primary(ds.id, r)[1]) for r in zero_runs]
        z_mean = round(float(np.mean(z_vals)), 4)

        ds_zero_geom = [z for z in zero_image_rows if z["dataset_id"] == ds.id]
        domain_entry: dict[str, Any] = {
            "order": ds.order,
            "dataset_id": ds.id,
            "short_name": ds.short_name,
            "biological_scale": ds.biological_scale,
            "task_type": ds.task_type,
            "dataset_doi": ds.citation.get("dataset_doi"),
            "n_test": len(zero_runs),
            "n_two_shot": len(two_runs),
            "primary_metric": pname,
            "zero_shot_macro_mean": z_mean,
            "mean_width_out_px": round(float(np.mean([z["width_out_px"] for z in ds_zero_geom])), 2),
            "mean_local_lab_de": round(float(np.mean([z["local_lab_de"] for z in ds_zero_geom])), 2),
            "zero_shot_cost_usd": c0,
            "two_shot_cost_usd": c2,
            "tiled_cost_usd": ct,
        }

        if ds.id == "populus_veins":
            domain_entry["headline_label"] = f"Vein IoU {z_mean:.4f} (Dice {agg0['macro_mean']['vein_dice']:.4f}, Tiled 2x2 {tiled_runs[0]['metrics']['vein_iou']:.4f})"
            domain_entry["two_shot_delta"] = round(sub2["vein_iou_mean"] - sub0["vein_iou_mean"], 4)
            domain_entry["trait_corr"] = f"Leaf IoU {agg0['macro_mean']['leaf_iou_with_petiole']:.4f}"
        elif ds.id == "wheat_gwfss":
            domain_entry["headline_label"] = f"Pooled Head IoU {agg0['pooled']['head_iou']:.4f} (Macro {z_mean:.4f}, 4-Cls mIoU {agg0['pooled']['miou']:.4f})"
            domain_entry["two_shot_delta"] = round(sub2["pooled"]["head_iou"] - sub0["pooled"]["head_iou"], 4)
            domain_entry["trait_corr"] = f"Head area r={agg0['head_area_correlation']['pearson_r']:.4f}"
        elif ds.id == "arabidopsis_aled":
            domain_entry["headline_label"] = f"SBD {agg0['sbd_mean']:.4f} (FBD {agg0['fbd_mean']:.4f}, |DiC| {agg0['abs_dic_mean']:.2f})"
            domain_entry["two_shot_delta"] = round(sub2["sbd_mean"] - sub0["sbd_mean"], 4)
            domain_entry["trait_corr"] = f"Leaf count r={agg0['count_pearson_r']:.4f}"
        elif ds.id == "plant_cells":
            domain_entry["headline_label"] = f"SBD {agg0['sbd_mean']:.4f}, F1@0.50 {agg0['f1_050_mean']:.4f} (FBD {agg0['fbd_mean']:.4f})"
            domain_entry["two_shot_delta"] = round(sub2["sbd_mean"] - sub0["sbd_mean"], 4)
            domain_entry["trait_corr"] = f"Cell count r={agg0['count_pearson_r']:.4f}"
        elif ds.id == "plantseg_disease":
            domain_entry["headline_label"] = f"Macro Lesion IoU {z_mean:.4f} (Pooled {agg0['pooled']['lesion_iou']:.4f}, F1 {agg0['macro_mean']['lesion_f1']:.4f})"
            domain_entry["two_shot_delta"] = round(sub2["pooled"]["lesion_iou"] - sub0["pooled"]["lesion_iou"], 4)
            domain_entry["trait_corr"] = f"Severity r={agg0['severity_correlation']['pearson_r']:.4f}"
        elif ds.id == "root_anatomy":
            domain_entry["headline_label"] = f"Pooled 9-Cls mIoU {agg0['pooled']['miou_9cls']:.4f} (ClosedRoot {agg0['macro_mean']['closed_root_iou']:.4f}, LumAcc {agg0['macro_mean']['lumen_8cls_acc']:.4f})"
            domain_entry["two_shot_delta"] = round(sub2["macro_mean"]["miou_9cls"] - sub0["macro_mean"]["miou_9cls"], 4)
            domain_entry["trait_corr"] = f"Stele r={agg0['trait_correlations']['stele_frac_of_root']['pearson_r']:.4f}, Aer r={agg0['trait_correlations']['aerenchyma_frac_of_cortex']['pearson_r']:.4f}"
        elif ds.id == "roots_prmi":
            domain_entry["headline_label"] = f"Pooled Root IoU {agg0['pooled']['root_iou']:.4f} (Macro {z_mean:.4f}, F1 {agg0['pooled']['root_f1']:.4f})"
            domain_entry["two_shot_delta"] = round(sub2["pooled"]["root_iou"] - sub0["pooled"]["root_iou"], 4)
            domain_entry["trait_corr"] = f"Root area r={agg0['root_area_correlation']['pearson_r']:.4f}"

        domain_rows.append(domain_entry)
        by_domain_summary[ds.id] = {
            "meta": domain_entry,
            "aggregate_zero_shot": agg0,
            "aggregate_zero_shot_subset": sub0,
            "aggregate_two_shot_subset": sub2,
            "published_baselines": data.get("published_baselines") or data.get("published_baselines_115cls") or {},
        }

    quad_stats = _compute_quadrant_stats(zero_image_rows)

    master = {
        "benchmark": reg.name,
        "model_id": reg.default_model,
        "n_domains": len(domain_rows),
        "n_zero_shot_test_images": total_zero_images,
        "n_total_evaluated_runs": len(image_rows),
        "logged_zero_shot_cost_usd": round(total_zero_cost, 4),
        "logged_total_cost_usd": round(total_all_cost, 4),
        "quadrant_analysis": quad_stats,
        "domains": by_domain_summary,
    }
    (analysis_dir / "master_summary.json").write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")
    (analysis_dir / "quadrant_summary.json").write_text(json.dumps(quad_stats, indent=2) + "\n", encoding="utf-8")

    with open(analysis_dir / "quadrant_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(quad_stats["quadrants"][0].keys()))
        w.writeheader()
        w.writerows(quad_stats["quadrants"])

    with open(analysis_dir / "domain_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(domain_rows[0].keys()))
        w.writeheader()
        w.writerows(domain_rows)

    with open(analysis_dir / "all_68_images.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(image_rows[0].keys()))
        w.writeheader()
        w.writerows(image_rows)

    print(f"=== BITTER LESSON 7-DOMAIN & QUADRANT ANALYSIS ({total_zero_images} test images) ===")
    c = quad_stats["correlations"]
    t = quad_stats["tests"]
    print(
        f"Scaling: width_out Spearman rho={c['width_out_px_spearman_rho']:+.4f} (p={c['width_out_px_spearman_p']:.2e}) | "
        f"log10(width) r={c['log10_width_pearson_r']:+.4f} | LAB dE rho={c['local_lab_de_spearman_rho']:+.4f} (p={c['local_lab_de_spearman_p']:.2e})"
    )
    print(
        f"Tests:   Macro (n={t['macro_n']}, mean={t['macro_mean_primary']:.3f}) > Fine (n={t['fine_n']}, mean={t['fine_mean_primary']:.3f}) "
        f"[Mann-Whitney U={t['macro_vs_fine_mann_whitney_u']}, p={t['macro_vs_fine_p']:.2e}] | "
        f"Kruskal H={t['quadrants_kruskal_h']} (p={t['quadrants_kruskal_p']:.2e})"
    )
    for q in quad_stats["quadrants"]:
        print(f"  {q['quadrant']:26s} n={q['n_images']:2d} | primary={q['mean_primary']:.3f}±{q['sd_primary']:.3f} | sec={q['mean_secondary']:.3f} | {q['domains_json']}")


if __name__ == "__main__":
    main()
