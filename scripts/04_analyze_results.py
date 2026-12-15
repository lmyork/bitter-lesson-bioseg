#!/usr/bin/env python3
"""Stage 4: Aggregate all 7 dataset outputs into publication-ready summary JSON & tidy CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bitter_lesson.registry import load_registry  # noqa: E402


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
    by_domain_summary: dict[str, Any] = {}

    total_zero_images = 0
    total_zero_cost = 0.0
    total_all_cost = 0.0

    for ds in reg.datasets:
        rpath = out_root / ds.id / "results.json"
        if not rpath.is_file():
            raise FileNotFoundError(f"Missing {rpath}. Run scripts/03_run_nanobanana.py --dataset {ds.id} first.")
        data = json.loads(rpath.read_text(encoding="utf-8"))
        runs = data.get("runs", [])
        zero_runs = [r for r in runs if r.get("arm") == "zero_shot"]
        two_runs = [r for r in runs if r.get("arm") == "two_shot"]
        tiled_runs = [r for r in runs if r.get("arm") == "tiled_2x2"]

        for r in runs:
            pname, pval, sec_val, cost = _extract_primary(ds.id, r)
            qc = r.get("qc", {})
            qc_val = qc.get("palette_qc_pct_60", qc.get("fg_flatness_pct", r.get("palette_qc_pct_60_mean")))
            lat = r.get("telemetry", {}).get("latency_s", r.get("total_latency_s", 0.0))
            image_rows.append({
                "dataset_id": ds.id,
                "dataset_short": ds.short_name,
                "task_type": ds.task_type,
                "arm": r["arm"],
                "stem": r["stem"],
                "primary_metric": pname,
                "primary_score": pval,
                "secondary_boundary_or_fg": sec_val,
                "qc_pct": round(float(qc_val), 2) if qc_val is not None else None,
                "cost_usd": round(float(cost), 4),
                "latency_s": round(float(lat), 2),
            })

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

    master = {
        "benchmark": reg.name,
        "model_id": reg.default_model,
        "n_domains": len(domain_rows),
        "n_zero_shot_test_images": total_zero_images,
        "n_total_evaluated_runs": len(image_rows),
        "logged_zero_shot_cost_usd": round(total_zero_cost, 4),
        "logged_total_cost_usd": round(total_all_cost, 4),
        "domains": by_domain_summary,
    }
    (analysis_dir / "master_summary.json").write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")

    with open(analysis_dir / "domain_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(domain_rows[0].keys()))
        w.writeheader()
        w.writerows(domain_rows)

    with open(analysis_dir / "all_68_images.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(image_rows[0].keys()))
        w.writeheader()
        w.writerows(image_rows)

    print(f"=== BITTER LESSON 7-DOMAIN ANALYSIS ({total_zero_images} test images, {len(image_rows)} total runs) ===")
    print(f"Logged cost: zero_shot=${total_zero_cost:.4f} | total=${total_all_cost:.4f}")
    for d in domain_rows:
        print(f"  {d['order']}. {d['short_name']:26s} | {d['headline_label']} | 2-shot delta={d['two_shot_delta']:+.4f} | {d['trait_corr']}")
    print(f"\nWrote:\n  {analysis_dir / 'master_summary.json'}\n  {analysis_dir / 'domain_summary.csv'}\n  {analysis_dir / 'all_68_images.csv'}")


if __name__ == "__main__":
    main()
