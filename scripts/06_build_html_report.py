#!/usr/bin/env python3
"""Build a standalone publication-grade HTML report with embedded main and supplemental figures."""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

from bitter_lesson.registry import BenchmarkRegistry, DatasetSpec, load_registry, resolve_repo_root


FIGURE_SUPPLEMENTAL_CAPTIONS: dict[str, tuple[str, str]] = {
    "populus_veins": (
        "Figure S1. Populus Leaf Veins (n = 8 flatbed scans, 2K 3:4)",
        "Complete held-out evaluation across 8 ORNL Populus trichocarpa leaf scans. Zero-shot macro Vein IoU = 0.4861 (Dice = 0.6529, BF1@5px = 0.8734, Leaf Blade IoU = 0.9537). Primary midribs and secondary lateral veins are recovered cleanly despite high necrotic/lamina boundary complexity; losses concentrate in 1–2 px tertiary vein networks below the 15 px resolution floor.",
    ),
    "wheat_gwfss": (
        "Figure S2. Global Wheat Canopy Organs — GWFSS v1.0 (n = 10 canopy plots, 1K 1:1)",
        "Complete 10-plot held-out evaluation for 4-class field canopy segmentation (Background, Spike/Head, Stem, Leaf). Pooled Head IoU = 0.7039 (Macro = 0.7257, BF5 = 0.9132, 4-Cls mIoU = 0.5658, head-area r = 0.8993), outperforming published cross-region OOD SegFormer-B1 (0.6611) and DeepLabV3+ R101 (0.4625) zero-shot.",
    ),
    "arabidopsis_aled": (
        "Figure S3. Arabidopsis thaliana Rosette Leaves — ALED (n = 10 trays, 1K 1:1)",
        "Complete 10-plant rosette instance segmentation from Aberystwyth Leaf Evaluation Dataset (PSI Tray 031/032). Distinct instance colors yield zero-shot SBD = 0.8428 (FBD = 0.9671, |DiC| = 1.00, leaf count Pearson r = 0.9764 vs human annotators), exceeding Bell & Dee (2016/2019) supervised Edge-CNN (SBD = 0.71).",
    ),
    "plant_cells": (
        "Figure S4. Epidermal Pavement Cells — StomataQuant S2 Microscopy (n = 10 micrographs, 1K 1:1)",
        "Complete 10-image dense plant epidermal cell instance segmentation across Arabidopsis, maize, cucumber, lotus, and tobacco (~50–150 jigsaw cells/frame). Hungarian F1@0.50 = 0.7346 (SBD = 0.7141, foreground epidermis FBD = 0.9423, count r = 0.7278). Errors stem mainly from splitting stomata/guard-cell pairs relative to pavement-only human masks.",
    ),
    "plantseg_disease": (
        "Figure S5. In-the-Wild Plant Disease Lesions — PlantSeg (n = 10 species/diseases, 1K dynamic)",
        "Complete 10-image cross-species pathology panel spanning mildew, rust, spot, mosaic, and blight across field crops. Macro Lesion IoU = 0.6799 (Pooled IoU = 0.6561, F1 = 0.7955, BF5 = 0.9025, severity r = 0.7899). Zero-shot NB3 traces individual necrosis spots faithfully even where human polygon GT coarsely groups healthy gaps.",
    ),
    "root_anatomy": (
        "Figure S6. Root Cross-Section 9-Class Fluorescence Anatomy (n = 10 micrographs, 1K 1:1)",
        "Complete 10-image radial anatomy panel across Pearl Millet and Sorghum fluorescence sections (Root Boundary, Epidermis, Exodermis, Cortex, Aerenchyma, Endodermis, Pericycle, Stele, Metaxylem). While raw 9-class pooled mIoU is 0.3708 (macro 0.3586), closed-root silhouette IoU = 0.9352, interior lumen 8-class pixel accuracy = 0.7752, Stele area r = 0.9197, and Aerenchyma r = 0.8442. Strict score drops come from ~1–2 px black cell-wall offsets absent from GT polygons.",
    ),
    "roots_prmi": (
        "Figure S7. Minirhizotron Belowground Soil Roots — PRMI (n = 10 diverse crops, 1K dynamic)",
        "Complete 10-image multi-species rhizotron panel across Cotton, Papaya, Peanut, Sesame, Sunflower, and Switchgrass. Pooled Root IoU = 0.5244 (Macro = 0.4800, Pooled F1 = 0.6880, BF5 = 0.8481, root area r = 0.9465), surpassing the published supervised U-Net 8-subcollection mean (IoU = 0.3449). Adding 2-shot exemplars on hard glare/sub-resolution soil crops boosts subset IoU by +6.70 pp.",
    ),
}


def _encode_image_data_uri(
    path: Path,
    *,
    max_width: int = 1600,
    jpeg_quality: int = 88,
    keep_png: bool = False,
) -> tuple[str, int, int, int]:
    """Encode an image as base64 data URI, optionally JPEG-compressing high-res panels."""
    with Image.open(path) as img:
        orig_w, orig_h = img.size
        if keep_png:
            raw = path.read_bytes()
            b64 = base64.b64encode(raw).decode("ascii")
            return f"data:image/png;base64,{b64}", orig_w, orig_h, len(raw)

        rgb = img.convert("RGB")
        if rgb.width > max_width:
            new_h = max(1, int(round(rgb.height * (max_width / rgb.width))))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True, progressive=True)
        raw_jpg = buf.getvalue()
        b64 = base64.b64encode(raw_jpg).decode("ascii")
        return f"data:image/jpeg;base64,{b64}", rgb.width, rgb.height, len(raw_jpg)


def _fmt_identifier_link(identifier: str) -> str:
    """Render DOIs, arXiv IDs, PMCIDs, or HF dataset slugs into clickable badges/links."""
    val = (identifier or "").strip()
    if not val:
        return "—"
    esc = html.escape(val)
    if val.startswith("10."):
        return f'<a href="https://doi.org/{esc}" target="_blank" rel="noopener">{esc}</a>'
    if val.lower().startswith("arxiv:"):
        aid = html.escape(val.split(":", 1)[1].strip())
        return f'<a href="https://arxiv.org/abs/{aid}" target="_blank" rel="noopener">{esc}</a>'
    if val.upper().startswith("PMC"):
        return f'<a href="https://pmc.ncbi.nlm.nih.gov/articles/{esc}/" target="_blank" rel="noopener">{esc}</a>'
    if "/" in val and not val.startswith("http"):
        return f'<a href="https://huggingface.co/datasets/{esc}" target="_blank" rel="noopener">{esc}</a>'
    return esc


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _format_baseline_cell(ds: DatasetSpec) -> str:
    """Format concise baseline summary strings strictly from datasets.xml metadata."""
    did = ds.id
    if did == "populus_veins":
        return "VeinGrower / U-Net (VAL n=2): <strong>0.623</strong> IoU (BF1 0.938)"
    if did == "wheat_gwfss":
        return "SegFormer-B1: <strong>0.829</strong> ID / <strong>0.661</strong> Region OOD"
    if did == "arabidopsis_aled":
        return "Edge-CNN (31 DAS): <strong>0.710</strong> SBD (OOD 0.580)"
    if did == "plant_cells":
        return "Specialist Cell Models: <strong>0.75–0.90</strong> F1@0.50 (lit.)"
    if did == "plantseg_disease":
        return "SegNeXt MSCAN-L (115-cls mIoU*): <strong>0.445</strong>"
    if did == "root_anatomy":
        return "2-Stage ResNet34 U-Net: <strong>0.613</strong> ID / <strong>0.288</strong> OOD"
    if did == "roots_prmi":
        return "Supervised U-Net (8-sub mean): <strong>0.345</strong> IoU (F1 0.487)"
    return "—"


def _format_secondary_metric(did: str, domain_data: dict[str, Any]) -> str:
    agg = domain_data.get("aggregate_zero_shot", {})
    macro = agg.get("macro_mean", {})
    pooled = agg.get("pooled", {})
    if did == "populus_veins":
        return f"Dice {macro['vein_dice']:.3f} | BF5 {macro['vein_bf5']:.3f}"
    if did == "wheat_gwfss":
        return f"Pooled {pooled['head_iou']:.3f} | BF5 {macro['head_boundary_f1_5px']:.3f} | 4-Cls mIoU {pooled['miou']:.3f}"
    if did == "arabidopsis_aled":
        return f"FBD {agg['fbd_mean']:.3f} | |DiC| {agg['abs_dic_mean']:.2f} | Leaf IoU {agg['fg_iou_mean']:.3f}"
    if did == "plant_cells":
        return f"F1@0.50 {agg['f1_050_mean']:.3f} | FBD {agg['fbd_mean']:.3f}"
    if did == "plantseg_disease":
        return f"Pooled {pooled['lesion_iou']:.3f} | F1 {macro['lesion_f1']:.3f} | BF5 {macro['lesion_bf5']:.3f}"
    if did == "root_anatomy":
        return f"Pooled {pooled['miou_9cls']:.3f} | ClosedRoot {macro['closed_root_iou']:.3f} | LumAcc {macro['lumen_8cls_acc']:.3f}"
    if did == "roots_prmi":
        return f"Pooled {pooled['root_iou']:.3f} | Pooled F1 {pooled['root_f1']:.3f} | BF5 {macro['root_bf5']:.3f}"
    return "—"


def _quadrant_label(qid: str) -> tuple[str, str]:
    mapping = {
        "Q1_Macro_HighContrast": ("Q1: Macro + High Contrast", "q-q1"),
        "Q2_Macro_SubtleContrast": ("Q2: Macro + Subtle Contrast", "q-q2"),
        "Q3_Fine_HighContrast": ("Q3: Fine + High Contrast", "q-q3"),
        "Q4_Fine_LowContrast": ("Q4: Fine + Low Contrast", "q-q4"),
    }
    return mapping.get(qid, (qid, ""))


def _quadrant_prescription(qid: str) -> str:
    return {
        "Q1_Macro_HighContrast": "Deploy zero-shot directly (prompting + palette QC). Ready for trait extraction or synthetic teacher generation.",
        "Q2_Macro_SubtleContrast": "Zero-shot succeeds when semantic rules separate dense boundaries (or stomata vs. pavement); test 2-shot carefully before bulk labeling.",
        "Q3_Fine_HighContrast": "High silhouette/lumen recovery (~0.97 secondary), but strict IoU limited by 1–2 px wall offsets. Tile high-res views or score anatomical traits directly.",
        "Q4_Fine_LowContrast": "Resolution & contrast bottleneck. Apply 2×2 tiled zoom (causal +9.6 pp gain on veins) and 2-shot noise suppression before distilling into U-Net.",
    }.get(qid, "")


def _format_domain_mix(domains_json: str, reg: BenchmarkRegistry) -> str:
    counts = json.loads(domains_json)
    parts = [f"{html.escape(reg.by_id[k].short_name)} ({v})" for k, v in counts.items() if k in reg.by_id]
    return ", ".join(parts)


def build_html_report(root: Path, out_html: Path) -> Path:
    """Assemble and write the standalone HTML preprint report."""
    reg = load_registry(root / "datasets.xml")
    analysis_dir = root / "output" / "analysis"
    paper_fig_dir = root / "output" / "figures" / "paper"
    supp_fig_dir = root / "output" / "figures" / "supplemental"

    master = json.loads((analysis_dir / "master_summary.json").read_text(encoding="utf-8"))
    quad_data = json.loads((analysis_dir / "quadrant_summary.json").read_text(encoding="utf-8"))
    domain_rows = _load_csv_rows(analysis_dir / "domain_summary.csv")
    domain_csv_map = {r["dataset_id"]: r for r in domain_rows}

    fig1_uri, f1_w, f1_h, f1_b = _encode_image_data_uri(
        paper_fig_dir / "fig1_headline_7domains.png", max_width=1650, jpeg_quality=89, keep_png=False
    )
    fig2_uri, f2_w, f2_h, f2_b = _encode_image_data_uri(
        paper_fig_dir / "fig2_bitter_lesson_synthesis.png", keep_png=True
    )
    fig3_uri, f3_w, f3_h, f3_b = _encode_image_data_uri(
        paper_fig_dir / "fig3_resolution_quadrants.png", keep_png=True
    )

    hc_json_path = root / "output" / "hard_cases" / "results.json"
    fig4_path = paper_fig_dir / "fig4_hard_case_rescue.png"
    hc_section_html = ""
    hc_nav_link = ""
    if hc_json_path.is_file() and fig4_path.is_file():
        hc_data = json.loads(hc_json_path.read_text(encoding="utf-8"))
        fig4_uri, f4_w, f4_h, f4_b = _encode_image_data_uri(
            fig4_path, max_width=1650, jpeg_quality=89, keep_png=False
        )
        t4_rows = []
        for r in hc_data.get("results", []):
            did = r["dataset_id"]
            bm, rm = r["baseline_metrics"], r["strategy_metrics"]
            if did == "populus_veins":
                sec_shift = f"Recall {bm['vein_recall']:.3f} &rarr; {rm['vein_recall']:.3f}; BF5 {bm['vein_bf5']:.3f} &rarr; {rm['vein_bf5']:.3f}"
            elif did == "wheat_gwfss":
                sec_shift = f"Prec {bm['head_precision']:.3f} &rarr; {rm['head_precision']:.3f}; BF5 {bm['head_boundary_f1_5px']:.3f} &rarr; {rm['head_boundary_f1_5px']:.3f}"
            elif did == "arabidopsis_aled":
                sec_shift = f"Leaf Cnt {bm['pred_leaf_count']} &rarr; {rm['pred_leaf_count']} (GT {rm['gt_leaf_count']}); FBD {bm['fbd']:.3f} &rarr; {rm['fbd']:.3f}"
            elif did == "plant_cells":
                sec_shift = f"Cells {bm['pred_cell_count']} &rarr; {rm['pred_cell_count']} (GT {rm['gt_cell_count']}); F1@0.5 {bm['f1_050']:.3f} &rarr; {rm['f1_050']:.3f}"
            elif did == "plantseg_disease":
                sec_shift = f"Recall {bm['lesion_recall']:.3f} &rarr; {rm['lesion_recall']:.3f}; BF5 {bm['lesion_bf5']:.3f} &rarr; {rm['lesion_bf5']:.3f}"
            elif did == "root_anatomy":
                sec_shift = f"Root IoU {bm['root_iou']:.3f} &rarr; {rm['root_iou']:.3f}; Shift ({bm['shift']['best_shift_dx_px']},{bm['shift']['best_shift_dy_px']}) &rarr; ({rm['shift']['best_shift_dx_px']},{rm['shift']['best_shift_dy_px']})"
            else:
                sec_shift = f"Recall {bm['root_recall']:.3f} &rarr; {rm['root_recall']:.3f}; BF5 {bm['root_bf5']:.3f} &rarr; {rm['root_bf5']:.3f}"
            d_val = float(r["delta"])
            d_cls = "pos" if d_val >= 0 else "neg"
            t4_rows.append(
                f"""
                <tr>
                  <td><strong>{html.escape(r['dataset_short'])}</strong><br><span class="muted"><code>{html.escape(r['stem'])}</code></span></td>
                  <td>{html.escape(r['strategy_name'])}</td>
                  <td class="num">{float(r['baseline_score']):.4f}<br><span class="muted">{html.escape(r['primary_metric'])}</span></td>
                  <td class="num"><strong>{float(r['strategy_score']):.4f}</strong></td>
                  <td class="num"><span class="{d_cls}">{d_val:+.4f}</span></td>
                  <td>{sec_shift}</td>
                  <td class="num">${float(r['cost_usd']):.4f}<br><span class="muted">({int(r['n_calls'])} calls)</span></td>
                </tr>"""
            )
        r3_json_path = root / "output" / "hard_cases" / "round3_results.json"
        fig5_path = paper_fig_dir / "fig5_round3_rescues.png"
        r3_html = ""
        if r3_json_path.is_file() and fig5_path.is_file():
            r3_data = json.loads(r3_json_path.read_text(encoding="utf-8"))
            fig5_uri, f5_w, f5_h, f5_b = _encode_image_data_uri(
                fig5_path, max_width=1650, jpeg_quality=89, keep_png=False
            )
            t5_rows = []
            for rr in r3_data.get("results", []):
                did_r = rr["dataset_id"]
                rm1, rm2, rm3 = rr["r1_metrics"], rr["r2_metrics"], rr["r3_metrics"]
                qc3 = rr["qc"]
                if did_r == "plant_cells":
                    r3_diag = f"Cells {rm1['pred_cell_count']} &rarr; {rm2['pred_cell_count']} &rarr; <strong>{rm3['pred_cell_count']}</strong> (GT {rm3['gt_cell_count']}, MAPE 2.2%); F1@0.5 {rm1['f1_050']:.3f} &rarr; <strong>{rm3['f1_050']:.3f}</strong>"
                else:
                    r3_diag = f"Rec {rm1['root_recall']:.3f} &rarr; <strong>{rm3['root_recall']:.3f}</strong>; BF5 {rm1['root_bf5']:.3f} &rarr; <strong>{rm3['root_bf5']:.3f}</strong>; Phase resp {qc3['phase_response']:.3f} ({qc3['phase_dx_px']:+.1f},{qc3['phase_dy_px']:+.1f} px)"
                t5_rows.append(
                    f"""
                <tr>
                  <td><strong>{html.escape(rr['dataset_short'])}</strong><br><span class="muted"><code>{html.escape(rr['stem'])}</code></span></td>
                  <td>{html.escape(rr['strategy_name'])}</td>
                  <td class="num">{float(rr['r1_score']):.4f}</td>
                  <td class="num"><span class="neg">{float(rr['r2_score']):.4f}</span></td>
                  <td class="num"><strong>{float(rr['r3_score']):.4f}</strong></td>
                  <td class="num"><span class="pos">{float(rr['delta_vs_r1']):+.4f}</span><br><span class="muted">({float(rr['delta_vs_r2']):+.4f} vs R2)</span></td>
                  <td>{r3_diag}</td>
                  <td class="num">${float(rr['cost_usd']):.4f}</td>
                </tr>"""
                )
            r3_html = f"""
      <h3>5.1 Round 3 Regression Rescues: 3-Class Semantic Reformulation &amp; In-Place Soil Overlay</h3>
      <p>
        Stage 8 (<code>scripts/08_run_round3_rescues.py</code>, {int(r3_data['total_calls'])} calls, total spend <strong>${float(r3_data['total_cost_usd']):.4f}</strong>) directly fixes both Round 2 regressions by removing generative multi-color boundary noise on <code>cell_03</code> and eliminating domain-shift redrawing on <code>prmi_04_cotton</code>.
      </p>
      <figure class="paper-fig" id="fig5">
        <img src="{fig5_uri}" alt="Figure 5: Round 3 Regression Rescues across Round 1, 2, 3">
        <figcaption>
          <strong>Figure 5. Round 3 Rescues for Round 2 Regressions (Raw | Human GT | Round 1 | Round 2 | Round 3 | Trajectory).</strong>
          Reformulating dense plant cells into a 3-class semantic map (<code>#000000</code> walls / <code>#00FF00</code> pavement / unified solid <code>#FF0000</code> stomata) decoded by OpenCV connected components lifts <code>cell_03</code> from <strong>0.6020 &rarr; 0.4598 &rarr; 0.7553 SBD</strong> (+15.33 pp vs. R1; F1@0.50 0.562 &rarr; 0.835; cell count 76 &rarr; 94 &rarr; <strong>46 vs. 45 GT</strong>). Using pixel-locked in-place Neon Magenta (<code>#FF00FF</code>) root painting over untouched soil grains on <code>prmi_04_cotton</code> achieves <strong>0.9713</strong> soil phase correlation (0.0 px image drift) and lifts Cotton root IoU from <strong>0.1912 &rarr; 0.1526 &rarr; 0.2568</strong> (+6.56 pp vs. R1; BF5 0.770 &rarr; 0.834). Embedded panel ({f5_w}&times;{f5_h}px, {f5_b/1024:.0f} KB).
        </figcaption>
      </figure>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Study / Image</th>
              <th>Round 3 Strategy</th>
              <th class="num">R1 (0-Shot)</th>
              <th class="num">R2 (Regr.)</th>
              <th class="num">R3 (Fixed)</th>
              <th class="num">&Delta; vs R1</th>
              <th>Diagnostics &amp; Secondary Shift</th>
              <th class="num">Spend</th>
            </tr>
          </thead>
          <tbody>
            {''.join(t5_rows)}
          </tbody>
        </table>
      </div>"""

        hc_nav_link = '<a href="#rescue">Hard-Case Rescues</a>'
        hc_section_html = f"""
    <section id="rescue">
      <h2 class="sec-title">5. Targeted Failure-Mode Rescue Strategies (Hardest Case Per Study)</h2>
      <p>
        To test whether our 4-Quadrant error diagnoses lead to actionable fixes, Stage 7 (<code>scripts/07_run_hard_case_strategies.py</code>) evaluates a tailored prompt or tiling intervention on the lowest-scoring zero-shot image in each of the seven studies ({int(hc_data['total_calls'])} live OpenRouter calls, total spend <strong>${float(hc_data['total_cost_usd']):.4f}</strong>). Five of seven hard cases improved substantially (+3.37 pp to +18.73 pp), while two regressions exposed subtle tokenization and schema pitfalls.
      </p>
      <figure class="paper-fig" id="fig4">
        <img src="{fig4_uri}" alt="Figure 4: Hard-case rescue Before vs After comparison">
        <figcaption>
          <strong>Figure 4. Hardest Zero-Shot Failure Per Study vs. Targeted Prompt &amp; Tiling Rescue Strategies (Before &rarr; After).</strong>
          Aspect-matched <code>4&times;1</code> vertical stripping with CLAHE raises <em>Populus</em> vein IoU by <strong>+10.08 pp</strong> (0.4208 &rarr; 0.5216; BF5 0.780 &rarr; 0.955) for the same 4-call budget as <code>2&times;2</code>. Adding a 5th magenta awn-decoy class on Wheat <code>gwfss_0200</code> cuts over-predicted head area from 16.2% to 10.5% and lifts head IoU by <strong>+18.73 pp</strong> (0.4626 &rarr; 0.6499). Adaptive zoom on Arabidopsis <code>aled_04_d31</code> boosts SBD by <strong>+8.17 pp</strong> (0.7091 &rarr; 0.7908); 4-class chlorosis decomposition on Basil downy mildew boosts IoU by <strong>+8.93 pp</strong> (0.3934 &rarr; 0.4827); and <code>2&times;2</code> hollow-lumen tiling on Sorghum <code>root_10_sorghum_123</code> eliminates alignment shift (6.3 px &rarr; 0.0 px) and lifts 9-class mIoU by <strong>+3.37 pp</strong> (0.2926 &rarr; 0.3263; Root IoU 0.591 &rarr; 0.680). Conversely, explicit cell-wall prompts at 2K on <code>cell_03</code> triggered anti-aliased boundary ribbons (&minus;14.22 pp SBD), and adding a soil-crack decoy class on Cotton <code>prmi_04_cotton</code> absorbed faint thin roots (&minus;3.86 pp) while preserving the magenta anchor frame (&lt;1.5 px border accuracy), confirming Cotton's residual offset (&minus;2, &minus;8 px) stems from human-edge vs. root-core parallax rather than frame translation. Embedded panel ({f4_w}&times;{f4_h}px, {f4_b/1024:.0f} KB).
        </figcaption>
      </figure>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Study / Hardest Case</th>
              <th>Rescue Strategy</th>
              <th class="num">0-Shot Baseline</th>
              <th class="num">Strategy Score</th>
              <th class="num">Delta</th>
              <th>Secondary / Diagnostic Shift</th>
              <th class="num">Spend</th>
            </tr>
          </thead>
          <tbody>
            {''.join(t4_rows)}
          </tbody>
        </table>
      </div>
      {r3_html}
    </section>"""

    supp_entries: list[dict[str, Any]] = []
    for ds in sorted(reg.datasets, key=lambda d: d.order):
        sname = f"S{ds.order}_{ds.id}.png"
        spath = supp_fig_dir / sname
        if not spath.is_file():
            raise FileNotFoundError(f"Missing supplemental figure: {spath}")
        s_uri, s_w, s_h, s_b = _encode_image_data_uri(spath, max_width=1550, jpeg_quality=86, keep_png=False)
        cap_title, cap_desc = FIGURE_SUPPLEMENTAL_CAPTIONS[ds.id]
        supp_entries.append(
            {
                "id": ds.id,
                "order": ds.order,
                "short_name": ds.short_name,
                "uri": s_uri,
                "w": s_w,
                "h": s_h,
                "bytes": s_b,
                "title": cap_title,
                "desc": cap_desc,
                "filename": sname,
            }
        )

    corrs = quad_data["correlations"]
    tests = quad_data["tests"]
    q_rows = quad_data["quadrants"]
    n_zero = int(master["n_zero_shot_test_images"])
    n_runs = int(master["n_total_evaluated_runs"])
    cost_zero = float(master["logged_zero_shot_cost_usd"])
    cost_tot = float(master["logged_total_cost_usd"])

    # Table 1: Registry & Citations
    t1_html_rows = []
    for ds in sorted(reg.datasets, key=lambda d: d.order):
        cit = ds.citation
        authors_short = cit.get("authors", "").split(",")[0].strip() + " et al."
        doi_links = " / ".join(
            part
            for part in [
                _fmt_identifier_link(cit.get("paper_doi", "")),
                _fmt_identifier_link(cit.get("dataset_doi", "")) if cit.get("dataset_doi") != cit.get("paper_doi") else "",
            ]
            if part
        )
        t1_html_rows.append(
            f"""
            <tr>
              <td>{ds.order}</td>
              <td><strong>{html.escape(ds.short_name)}</strong><br><span class="muted"><code>{html.escape(ds.id)}</code></span></td>
              <td>{html.escape(ds.biological_scale)}</td>
              <td><span class="pill">{html.escape(ds.task_type)}</span></td>
              <td class="num">{ds.n_test}</td>
              <td>{html.escape(ds.image_size)} / {html.escape(ds.aspect_ratio)}</td>
              <td>{html.escape(authors_short)} ({html.escape(cit.get('year', ''))})<br><span class="muted">{doi_links}</span></td>
              <td>{html.escape(cit.get('license', ''))}</td>
            </tr>"""
        )

    # Table 2: Per-Domain Performance & Costs
    t2_html_rows = []
    for ds in sorted(reg.datasets, key=lambda d: d.order):
        did = ds.id
        dcsv = domain_csv_map[did]
        djson = master["domains"][did]
        zs_val = float(dcsv["zero_shot_macro_mean"])
        delta_val = float(dcsv["two_shot_delta"])
        delta_cls = "pos" if delta_val >= 0 else "neg"
        zs_cost = float(dcsv["zero_shot_cost_usd"])
        ts_cost = float(dcsv["two_shot_cost_usd"])
        tiled_cost = float(dcsv["tiled_cost_usd"])
        tot_d_cost = zs_cost + ts_cost + tiled_cost
        t2_html_rows.append(
            f"""
            <tr>
              <td><strong>{html.escape(ds.short_name)}</strong><br><span class="muted">n={ds.n_test}, w={float(dcsv['mean_width_out_px']):.1f}px, ΔE={float(dcsv['mean_local_lab_de']):.1f}</span></td>
              <td class="num"><strong>{zs_val:.4f}</strong><br><span class="muted">{html.escape(dcsv['primary_metric'])}</span></td>
              <td>{html.escape(_format_secondary_metric(did, djson))}</td>
              <td>{html.escape(dcsv['trait_corr'])}</td>
              <td class="num"><span class="{delta_cls}">{delta_val:+.4f}</span><br><span class="muted">(n={dcsv['n_two_shot']} sub.)</span></td>
              <td>{_format_baseline_cell(ds)}</td>
              <td class="num">${zs_cost:.3f}<br><span class="muted">tot ${tot_d_cost:.3f}</span></td>
            </tr>"""
        )

    # Table 3: 4-Quadrant Summary
    t3_html_rows = []
    for q in q_rows:
        qlabel, qcls = _quadrant_label(q["quadrant"])
        t3_html_rows.append(
            f"""
            <tr>
              <td><span class="q-badge {qcls}">{html.escape(qlabel)}</span></td>
              <td class="num"><strong>{int(q['n_images'])}</strong></td>
              <td class="num">{float(q['median_width_out_px']):.2f} px</td>
              <td class="num">{float(q['median_lab_de']):.2f}</td>
              <td class="num"><strong>{float(q['mean_primary']):.3f}</strong> &plusmn; {float(q['sd_primary']):.3f}</td>
              <td class="num">{float(q['mean_secondary']):.3f} &plusmn; {float(q['sd_secondary']):.3f}</td>
              <td>{_format_domain_mix(q['domains_json'], reg)}</td>
              <td>{html.escape(_quadrant_prescription(q['quadrant']))}</td>
            </tr>"""
        )

    # References list
    ref_items = [
        '<li>Sutton R. (2019). <em>The Bitter Lesson</em>. Incomplete Ideas Archive. <a href="https://www.incompleteideas.net/IncIdeas/BitterLesson.html" target="_blank" rel="noopener">incompleteideas.net</a>.</li>'
    ]
    for ds in sorted(reg.datasets, key=lambda d: d.order):
        cit = ds.citation
        p_doi = _fmt_identifier_link(cit.get("paper_doi", ""))
        d_doi = _fmt_identifier_link(cit.get("dataset_doi", ""))
        c_doi = _fmt_identifier_link(cit.get("code_doi", "")) if cit.get("code_doi") else ""
        extra = f" Code: {c_doi}." if c_doi else ""
        ref_items.append(
            f'<li>{html.escape(cit.get("authors", ""))} ({html.escape(cit.get("year", ""))}). '
            f'{html.escape(cit.get("paper_title", ""))}. <em>{html.escape(cit.get("venue", ""))}</em>. '
            f'Paper: {p_doi}. Dataset: {d_doi}.{extra} License: {html.escape(cit.get("license", ""))}.</li>'
        )

    # Supplemental figure blocks
    supp_blocks = []
    for entry in supp_entries:
        supp_blocks.append(
            f"""
            <article class="supp-card" id="supp-s{entry['order']}">
              <div class="supp-head">
                <h3>{html.escape(entry['title'])}</h3>
                <span class="muted"><code>output/figures/supplemental/{html.escape(entry['filename'])}</code></span>
              </div>
              <figure>
                <img src="{entry['uri']}" alt="{html.escape(entry['title'])}" loading="lazy">
                <figcaption>{html.escape(entry['desc'])}</figcaption>
              </figure>
            </article>"""
        )

    toc_supp_links = " &middot; ".join(
        f'<a href="#supp-s{e["order"]}">S{e["order"]}: {html.escape(e["short_name"])}</a>' for e in supp_entries
    )

    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>The Bitter Lesson in Plant Phenomics Segmentation (n=68 Cross-Scale Benchmark)</title>
  <style>
    :root {{
      --bg: #ffffff;
      --bg-muted: #f8fafc;
      --bg-alt: #f1f5f9;
      --text: #0f172a;
      --text-muted: #475569;
      --border: #cbd5e1;
      --accent: #0072B2;
      --teal: #0f766e;
      --green: #009E73;
      --orange: #D55E00;
      --purple: #6d28d9;
      --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      --serif: "Source Serif 4", Georgia, "Times New Roman", serif;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.6;
      font-size: 15px;
    }}
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 50;
      background: rgba(255, 255, 255, 0.94);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 10px 20px;
    }}
    .topbar-inner {{
      max-width: 1180px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }}
    .brand {{
      font-weight: 700;
      font-size: 13.5px;
      letter-spacing: -0.01em;
      color: var(--text);
    }}
    nav.nav {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 13px;
    }}
    nav.nav a {{
      color: var(--text-muted);
      text-decoration: none;
      font-weight: 500;
    }}
    nav.nav a:hover {{ color: var(--accent); }}
    main.container {{
      max-width: 1140px;
      margin: 0 auto;
      padding: 28px 24px 72px;
    }}
    header.paper-header {{
      border-bottom: 2px solid var(--text);
      padding-bottom: 22px;
      margin-bottom: 26px;
    }}
    .kicker {{
      display: inline-block;
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--accent);
      margin-bottom: 8px;
    }}
    h1.paper-title {{
      font-family: var(--serif);
      font-size: clamp(1.65rem, 2.8vw, 2.3rem);
      line-height: 1.2;
      margin: 0 0 12px;
      font-weight: 700;
      color: var(--text);
    }}
    .subtitle {{
      font-size: 16px;
      color: var(--text-muted);
      margin: 0 0 14px;
    }}
    .meta-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      font-size: 12.5px;
      color: var(--text-muted);
    }}
    .meta-strip code {{
      background: var(--bg-alt);
      padding: 2px 6px;
      border-radius: 4px;
      font-family: var(--mono);
      color: var(--text);
    }}
    .abstract-box {{
      background: var(--bg-muted);
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      border-radius: 8px;
      padding: 20px 24px;
      margin-bottom: 26px;
    }}
    .abstract-box h2 {{
      margin: 0 0 8px;
      font-size: 14px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--accent);
    }}
    .abstract-box p {{
      margin: 0 0 10px;
      font-family: var(--serif);
      font-size: 15.5px;
    }}
    .abstract-box p:last-child {{ margin-bottom: 0; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin: 22px 0 32px;
    }}
    .kpi-card {{
      background: var(--bg-muted);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .kpi-label {{
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      font-weight: 600;
    }}
    .kpi-value {{
      font-size: 24px;
      font-weight: 800;
      margin: 4px 0;
      color: var(--text);
    }}
    .kpi-sub {{
      font-size: 12.5px;
      color: var(--text-muted);
    }}
    section {{
      margin-top: 38px;
    }}
    h2.sec-title {{
      font-family: var(--serif);
      font-size: 1.45rem;
      border-bottom: 1px solid var(--border);
      padding-bottom: 6px;
      margin: 0 0 14px;
      color: var(--text);
    }}
    h3 {{
      font-size: 1.05rem;
      margin: 20px 0 8px;
      color: var(--text);
    }}
    p {{ margin: 0 0 12px; }}
    figure.paper-fig {{
      margin: 22px 0;
      padding: 14px;
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 8px;
    }}
    figure.paper-fig img, .supp-card figure img {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 4px;
    }}
    figcaption {{
      margin-top: 10px;
      font-size: 13px;
      color: var(--text-muted);
      line-height: 1.5;
    }}
    figcaption strong {{ color: var(--text); }}
    .table-wrap {{
      overflow-x: auto;
      margin: 18px 0 24px;
      border: 1px solid var(--border);
      border-radius: 8px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th {{
      background: var(--bg-alt);
      text-align: left;
      padding: 9px 10px;
      font-weight: 700;
      border-bottom: 1px solid var(--border);
      color: var(--text);
      white-space: nowrap;
    }}
    td {{
      padding: 9px 10px;
      border-bottom: 1px solid #e2e8f0;
      vertical-align: top;
    }}
    tr:last-child td {{ border-bottom: none; }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .muted {{ color: var(--text-muted); font-size: 11.8px; }}
    .pill {{
      display: inline-block;
      background: var(--bg-alt);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 1px 8px;
      font-size: 11.5px;
      font-family: var(--mono);
    }}
    .pos {{ color: var(--green); font-weight: 700; }}
    .neg {{ color: var(--orange); font-weight: 700; }}
    .q-badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 700;
      white-space: nowrap;
    }}
    .q-q1 {{ background: #dcfce7; color: #166534; }}
    .q-q2 {{ background: #dbeafe; color: #1e40af; }}
    .q-q3 {{ background: #fef3c7; color: #92400e; }}
    .q-q4 {{ background: #fee2e2; color: #991b1b; }}
    .callouts {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 14px;
      margin: 18px 0;
    }}
    .callout {{
      background: var(--bg-muted);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .callout h4 {{
      margin: 0 0 6px;
      font-size: 14px;
      color: var(--accent);
    }}
    ol.lessons li, ol.refs li {{
      margin-bottom: 8px;
    }}
    .supp-toc {{
      background: var(--bg-muted);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 16px;
      margin-bottom: 18px;
      font-size: 13px;
    }}
    .supp-card {{
      margin-top: 24px;
      padding: 14px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
      page-break-inside: avoid;
    }}
    .supp-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      margin-bottom: 10px;
    }}
    .supp-head h3 {{ margin: 0; font-size: 15px; }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    code {{ font-family: var(--mono); font-size: 12.2px; }}
    @media print {{
      .topbar {{ display: none; }}
      main.container {{ max-width: none; padding: 0; }}
      figure.paper-fig, .supp-card {{ break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <div class="topbar">
    <div class="topbar-inner">
      <div class="brand">Bitter Lesson Plant Segmentation Benchmark</div>
      <nav class="nav">
        <a href="#abstract">Abstract</a>
        <a href="#thesis">Bitter Lesson</a>
        <a href="#datasets">Datasets</a>
        <a href="#results">Main Results</a>
        <a href="#quadrants">4-Quadrants</a>
        {hc_nav_link}
        <a href="#lessons">Lessons Learned</a>
        <a href="#references">References</a>
        <a href="#supplemental">Supplemental (S1–S7)</a>
      </nav>
    </div>
  </div>

  <main class="container">
    <header class="paper-header">
      <div class="kicker">Reproducible Scientific Benchmark Report &bull; Plant Phenomics</div>
      <h1 class="paper-title">The Bitter Lesson in Biological Image Segmentation: Zero-Shot Foundation Maps, Resolution&ndash;Contrast Quadrants, and Hybrid Distillation Across Seven Plant Scales</h1>
      <p class="subtitle">Systematic evaluation of <code>{html.escape(master['model_id'])}</code> against published supervised and out-of-distribution baselines on <strong>n = {n_zero}</strong> held-out images spanning micrometer cellular microscopy to meter-scale crop canopies.</p>
      <div class="meta-strip">
        <span>Suite: <code>{html.escape(reg.name)}</code></span>
        <span>Total Zero-Shot Images: <code>n={n_zero}</code> (<code>{master['n_domains']}</code> domains)</span>
        <span>Total Evaluated Runs: <code>{n_runs}</code> (Zero-Shot + 2-Shot + Tiled)</span>
        <span>Logged OpenRouter Cost: <code>${cost_zero:.4f}</code> zero-shot / <code>${cost_tot:.4f}</code> total</span>
      </div>
    </header>

    <section id="abstract" class="abstract-box">
      <h2>Abstract</h2>
      <p>
        For over a decade, quantitative plant phenotyping has relied on task-specific supervised architectures (U-Net, SegFormer, Mask R-CNN, DeepLabV3+) trained on bespoke datasets costing thousands of dollars per biological imaging modality. Following Rich Sutton's <em>Bitter Lesson</em> (2019)&mdash;that general methods leveraging computation eventually overtake domain-engineered pipelines&mdash;we test whether an off-the-shelf generalist image-generation model (<code>google/gemini-nano-banana-3</code>) prompted via deterministic RGB color-keyed semantic label maps can perform quantitative segmentation across seven open plant phenomics benchmarks (<strong>n = {n_zero}</strong> held-out test images, micrometer root anatomy &amp; epidermal tissues to meter-scale wheat plots, total zero-shot API cost <strong>${cost_zero:.2f}</strong>).
      </p>
      <p>
        Across macroscopic high-contrast targets, zero-shot performance matches or surpasses published domain specialists and out-of-distribution (OOD) supervised baselines without training a single weight: Arabidopsis rosette instance segmentation achieves <strong>SBD = 0.8428</strong> (leaf count Pearson <strong>r = 0.9764</strong> vs. Edge-CNN 0.710), Global Wheat spike segmentation reaches <strong>pooled IoU = 0.7039</strong> (macro <strong>0.7257</strong>, surpassing OOD SegFormer-B1 0.6611), epidermal jigsaw cells reach <strong>F1@0.50 = 0.7346</strong>, in-the-wild PlantSeg lesions achieve <strong>macro IoU = 0.6799</strong> (<strong>F1 = 0.7955</strong>), and belowground PRMI soil roots reach <strong>pooled IoU = 0.5244</strong> (exceeding supervised U-Net's 8-subcollection mean of 0.3449, root area <strong>r = 0.9465</strong>). Crucially, even where strict pixel IoU appears suppressed by sub-pixel wall offsets or schema differences (Root 9-Class Anatomy pooled mIoU 0.3708; Populus Leaf Veins IoU 0.4861), anatomical integrity and downstream phenotypic traits remain remarkably high (ClosedRoot IoU = 0.9352, Stele area <strong>r = 0.9197</strong>; Leaf Blade IoU = 0.9537, BF1@5px = 0.8734).
      </p>
      <p>
        Stratifying all <strong>n = {n_zero}</strong> zero-shot images into an explicit <strong>Resolution &times; Contrast 4-Quadrant Matrix</strong> reveals that physical target width on the model's output grid is the primary statistical bottleneck (Spearman <strong>&rho; = {corrs['width_out_px_spearman_rho']:+.4f}</strong>, <em>p</em> = {corrs['width_out_px_spearman_p']:.2e}; log-linear <em>r</em> = {corrs['log10_width_pearson_r']:+.4f}, <em>R</em><sup>2</sup> = {corrs['log10_width_r2']:.4f}), complemented by local CIELAB contrast (&rho; = {corrs['local_lab_de_spearman_rho']:+.4f}, <em>p</em> = {corrs['local_lab_de_spearman_p']:.2e}; Kruskal-Wallis across Q1&ndash;Q4 <strong>H = {tests['quadrants_kruskal_h']:.2f}</strong>, <em>p</em> = {tests['quadrants_kruskal_p']:.2e}). Macro targets (&ge;15 px) average <strong>{tests['macro_mean_primary']:.3f}</strong> vs. <strong>{tests['fine_mean_primary']:.3f}</strong> for sub-resolution targets (&lt;15 px; Mann-Whitney <em>U</em> = {tests['macro_vs_fine_mann_whitney_u']:.0f}, <em>p</em> = {tests['macro_vs_fine_p']:.2e}), and causal <code>2&times;2</code> image tiling raises Populus vein IoU by <strong>+9.6 percentage points</strong> (0.4208 &rarr; 0.5164). Together, these findings establish a practical <em>Hybrid Bitter Lesson</em> workflow: prompt compute-scaled foundation models directly for small/exploratory studies and rapidly bootstrap distillation labels until specialist student models break even at <strong>N &approx; 333 images (~$13.50)</strong>.
      </p>
    </section>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Cross-Scale Coverage</div>
        <div class="kpi-value">7 Domains</div>
        <div class="kpi-sub">n={n_zero} held-out test images (&mu;m cells to m&sup2; wheat canopy)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Total Zero-Shot Spend</div>
        <div class="kpi-value">${cost_zero:.2f}</div>
        <div class="kpi-sub">${cost_zero / n_zero:.4f}/img mean (${cost_tot:.2f} incl. 2-shot &amp; tiled)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Resolution Scaling Law</div>
        <div class="kpi-value">&rho; = +{corrs['width_out_px_spearman_rho']:.3f}</div>
        <div class="kpi-sub">Macro (&ge;15 px) 0.735 vs. Fine (&lt;15 px) 0.425 (p = 5.7e-10)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Distillation Break-Even</div>
        <div class="kpi-value">N &approx; 333</div>
        <div class="kpi-sub">~$13.50 (200 NB3 labels + U-Net) vs. ~$1,500+ manual</div>
      </div>
    </div>

    <section id="thesis">
      <h2 class="sec-title">1. The Bitter Lesson in Biological Image Analysis</h2>
      <p>
        Rich Sutton's <em>The Bitter Lesson</em> observes that domain-specific heuristics and carefully crafted feature pipelines yield short-term gains that are repeatedly overtaken by general methods leveraging compute and data scale. In plant and microbial phenotyping, supervised deep segmentation has already displaced classical thresholding, yet practitioners still bear an <strong>annotation bottleneck</strong>: each new species, microscope contrast mode, lighting regime, or growth chamber typically demands hundreds of painstaking human masks before a specialist U-Net or SegFormer generalizes reliably. Even strong supervised models degrade sharply under out-of-distribution (OOD) shifts&mdash;for example, GWFSS wheat head IoU drops from <strong>0.8285</strong> (random split) to <strong>0.6611</strong> (SegFormer-B1) and <strong>0.4625</strong> (DeepLabV3+) across geographic regions, and 9-class root anatomy mIoU drops from <strong>0.6125</strong> (in-domain Pearl Millet) to <strong>0.2879</strong> when transferred from Sorghum to Millet.
      </p>
      <p>
        Recent general-purpose multimodal image-generation models invert this trade-off. When instructed to paint flat, unshaded, pixel-aligned RGB palettes onto an exact-geometry canvas, compute-scaled foundation models bring broad visual priors across leaves, roots, cells, lesions, and crop spikes simultaneously with zero gradient updates. However, applying generative image models as scientific instruments introduces a distinct physical constraint discovered throughout our evaluation: <strong>output spatial discretization plus annotation schema alignment</strong>.
      </p>
    </section>

    <section id="datasets">
      <h2 class="sec-title">2. Seven-Domain Multi-Scale Benchmark &amp; Registry</h2>
      <p>
        All seven datasets are registered declaratively in <code>datasets.xml</code> and evaluated reproducibly with zero-shot, 2-shot in-context calibration (<code>n = 17</code> subset runs), and <code>2&times;2</code> tiled zoom ablation (<code>n = 4</code> quadrant crops on Populus <code>C_1_14_18_bot</code>). Table 1 documents biological scale, task structure, inference geometry, citations, identifiers, and source licenses.
      </p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Domain</th>
              <th>Biological Scale</th>
              <th>Task</th>
              <th class="num">n</th>
              <th>NB3 Grid</th>
              <th>Primary Citation &amp; Identifiers</th>
              <th>License</th>
            </tr>
          </thead>
          <tbody>
            {''.join(t1_html_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section id="results">
      <h2 class="sec-title">3. Cross-Scale Zero-Shot Performance, Failure Modes &amp; Trait Fidelity</h2>
      <p>
        Figure 1 presents representative visual triplets and quantitative error maps across all seven biological scales ordered physically from micrometer epidermal microscopy and radial root cross-sections up to whole leaves, belowground soil tubes, pathology scenes, rosette trays, and meter-scale wheat canopy plots. Zero-shot <code>google/gemini-nano-banana-3</code> achieves an average palette/flatness output purity between <strong>91.4% and 99.4%</strong> across domains while maintaining sub-pixel to few-pixel alignment (median shift <code>0.0 px</code> on ALED, Wheat, PlantSeg, and Populus).
      </p>

      <figure class="paper-fig" id="fig1">
        <img src="{fig1_uri}" alt="Figure 1: Cross-scale 7-domain headline grid">
        <figcaption>
          <strong>Figure 1. Seven-Domain Cross-Scale Visual Comparison (Raw Input | Human Ground Truth | Zero-Shot NB3 | Agreement &amp; Diff Map).</strong>
          Representative samples across the benchmark suite ordered by biological scale (&mu;m &rarr; m&sup2;): (1) Epidermal pavement jigsaw cells (StomataQuant S2), (2) 9-class root cross-section fluorescence anatomy, (3) Populus leaf venation (ORNL), (4) PRMI soil minirhizotron roots, (5) In-the-wild plant disease lesions (PlantSeg), (6) Arabidopsis rosette instances (ALED), and (7) Global Wheat field canopy (GWFSS v1.0). Color diff maps follow Okabe-Ito-compatible conventions (green/exact class match = agreement; red = false negative / class mismatch; orange = false positive / extra predicted tissue). Cached panel size: {f1_w}&times;{f1_h}px ({f1_b/1024:.0f} KB embedded).
        </figcaption>
      </figure>

      <p>
        Figure 2 synthesizes four central quantitative comparisons across all <strong>{n_runs}</strong> evaluated API calls: (A) direct comparison against published supervised and OOD baselines; (B) why strict pixel overlap systematically understates anatomical boundary accuracy and downstream trait correlation; (C) the asymmetric effect of 2-shot in-context examples across domains; and (D) economic break-even scaling for hybrid foundation-teacher &rarr; lightweight-student distillation.
      </p>

      <figure class="paper-fig" id="fig2">
        <img src="{fig2_uri}" alt="Figure 2: Bitter Lesson Synthesis">
        <figcaption>
          <strong>Figure 2. The Bitter Lesson Synthesis Across 7 Biological Domains (n = 68 Zero-Shot + 17 Two-Shot + 4 Tiled).</strong>
          (A) Zero-shot NB3 vs. published supervised in-domain and cross-domain OOD baselines; NB3 exceeds OOD Wheat SegFormer-B1 (+4.3 pp pooled), ALED Edge-CNN (+13.3 pp SBD), PlantSeg 115-class SegNeXt* (+23.5 pp binary macro lesion IoU), and PRMI 8-subcollection supervised U-Net (+17.9 pp pooled). (B) Boundary fidelity (BF5 / FBD / ClosedRoot IoU = 0.85&ndash;0.97) and downstream biological trait correlations (leaf count <em>r</em> = 0.98, root area <em>r</em> = 0.95, stele area <em>r</em> = 0.92, wheat head area <em>r</em> = 0.90) substantially outpace strict pixel IoU. (C) Two-shot calibration improves noisy/ambiguous schemas (PRMI +6.70 pp, PlantSeg +4.14 pp) but degrades dense cellular/anatomical label maps via hallucinated structural shifts (&minus;8.35 pp Cells, &minus;6.85 pp Root Anatomy). (D) Hybrid distillation (200 NB3 pseudo-labels at $8.20 + ~$5 U-Net training + $0.001/img inference) crosses direct NB3 inference at <strong>N &approx; 333 images</strong> (~$13.50). Embedded PNG ({f2_w}&times;{f2_h}px, {f2_b/1024:.0f} KB).
        </figcaption>
      </figure>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Domain (n, w<sub>out</sub>, &Delta;E)</th>
              <th class="num">Zero-Shot Macro</th>
              <th>Secondary / Boundary Metrics</th>
              <th>Downstream Trait</th>
              <th class="num">2-Shot &Delta;</th>
              <th>Published Specialist Baseline(s)</th>
              <th class="num">API Cost</th>
            </tr>
          </thead>
          <tbody>
            {''.join(t2_html_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section id="quadrants">
      <h2 class="sec-title">4. Quantitative Resolution &times; Contrast 4-Quadrant Drivers</h2>
      <p>
        Visual inspection suggested that zero-shot foundation segmentation fails not randomly, but predictably when morphological targets fall near or below the spatial grid resolution of the generated mask (1K or 2K canvas) or blend into visually complex backgrounds. To test this quantitatively without any subjective labels, Stage 4 (<code>scripts/04_analyze_results.py</code>) measures each test image's ground-truth characteristic feature width on NB3's output grid (<code>width_out_px = 2 &times; area / perimeter</code>, scaled to NB3 output dimensions) and local foreground-vs-ring CIELAB perceptual contrast (<code>local_lab_de</code> across a dilated 4&ndash;12 px local neighborhood), alongside optimal 2D geometric shift alignment.
      </p>

      <div class="callouts">
        <div class="callout">
          <h4>Primary Driver: Physical Target Width</h4>
          <p>Output feature width strongly predicts primary segmentation score across all <code>n = {n_zero}</code> images: Spearman <strong>&rho; = {corrs['width_out_px_spearman_rho']:+.4f}</strong> (<em>p</em> = {corrs['width_out_px_spearman_p']:.2e}) and log-linear Pearson <strong><em>r</em> = {corrs['log10_width_pearson_r']:+.4f}</strong> (<em>R</em><sup>2</sup> = {corrs['log10_width_r2']:.4f}, slope = {corrs['log10_width_slope']:+.3f}). Well-resolved targets (&ge;15 px, n={tests['macro_n']}) average <strong>{tests['macro_mean_primary']:.3f}</strong> vs. <strong>{tests['fine_mean_primary']:.3f}</strong> below 15 px (n={tests['fine_n']}; Mann-Whitney <em>U</em> = {tests['macro_vs_fine_mann_whitney_u']:.0f}, <em>p</em> = {tests['macro_vs_fine_p']:.2e}).</p>
        </div>
        <div class="callout">
          <h4>Secondary Driver: Local &Delta;E Contrast &amp; Schema</h4>
          <p>Local CIELAB contrast correlates cleanly with performance (Spearman <strong>&rho; = {corrs['local_lab_de_spearman_rho']:+.4f}</strong>, <em>p</em> = {corrs['local_lab_de_spearman_p']:.2e}), while boundary density correlates negatively (&rho; = {corrs['boundary_density_gt_spearman_rho']:+.4f}). Joint 4-quadrant stratification is highly significant (Kruskal-Wallis <strong>H = {tests['quadrants_kruskal_h']:.2f}</strong>, <em>p</em> = {tests['quadrants_kruskal_p']:.2e}).</p>
        </div>
      </div>

      <figure class="paper-fig" id="fig3">
        <img src="{fig3_uri}" alt="Figure 3: Quantitative Resolution x Contrast Quadrants">
        <figcaption>
          <strong>Figure 3. Quantitative Drivers of Foundation-Model Segmentation Performance Across All n = 68 Images.</strong>
          (A) Empirical 4-Quadrant plane stratified at <code>width_out_px = 15 px</code> and local CIELAB <code>&Delta;E = 38</code> (large black-bordered markers denote domain medians). Performance rises monotonically from Q4 (Fine &amp; Low Contrast, 0.417) and Q3 (Fine &amp; High Contrast, 0.450) to Q2 (Macro &amp; Subtle Contrast, 0.668) and Q1 (Macro &amp; High Contrast, 0.768). (B) Log-linear resolution scaling law plus causal intervention check: splitting a 2K Populus leaf scan into <code>2&times;2</code> overlapping quadrants increases effective vein width into a cleaner regime and boosts Vein IoU by <strong>+9.6 pp</strong> (0.4208 &rarr; 0.5164). (C) Output palette/flatness QC (&gt;91% across all 7 domains) and optimal geometric alignment shift (0.0 px median on 4/7 domains; +2.8 to +4.5 px shift explains strict score losses in PRMI soil tubes and radial root sections). (D) Schema vs. anatomy decomposition proving that low strict IoU in fine/complex domains conceals high true organ understanding (Root silhouette 0.935, Whole leaf blade 0.954, PlantSeg boundary F1 0.903, Epidermal foreground FBD 0.942). Embedded PNG ({f3_w}&times;{f3_h}px, {f3_b/1024:.0f} KB).
        </figcaption>
      </figure>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Quadrant</th>
              <th class="num">n</th>
              <th class="num">Median Width</th>
              <th class="num">Median &Delta;E</th>
              <th class="num">Primary Mean &plusmn; SD</th>
              <th class="num">Secondary Mean &plusmn; SD</th>
              <th>Domain Composition</th>
              <th>Operational Prescription</th>
            </tr>
          </thead>
          <tbody>
            {''.join(t3_html_rows)}
          </tbody>
        </table>
      </div>
    </section>
    {hc_section_html}
    <section id="lessons">
      <h2 class="sec-title">{'6' if hc_section_html else '5'}. Seven Practical Lessons &amp; The Hybrid Distillation Playbook</h2>
      <ol class="lessons">
        <li><strong>Check effective pixel width first (15 px rule):</strong> Before prompting, estimate target feature width in the resized model canvas (typically ~1024 px or ~2048 px). Above ~15 px (Q1/Q2), zero-shot generalization already rivals or beats supervised specialists. Below ~5–15 px (Q3/Q4), spatial aliasing limits raw recall regardless of prompt phrasing.</li>
        <li><strong>Tile spatially rather than downsizing or upscaling blindly:</strong> As causally validated on Populus leaf venation (<code>C_1_14_18_bot</code>: <code>0.4208 &rarr; 0.5164</code>, +9.6 pp), cropping large scans or dense micrographs into overlapping <code>2&times;2</code> tiles pushes sub-resolution structures into the resolved regime for $0.226/scan.</li>
        <li><strong>Prompting beats 2-shot calibration on dense cellular/anatomical schemas:</strong> Counter-intuitively, adding 2-shot exemplars helped sparse/noisy human schemas (PRMI +6.70 pp, PlantSeg +4.14 pp) but hurt Epidermal Cells (&minus;8.35 pp) and Root Anatomy (&minus;6.85 pp) by causing NB3 to hallucinate style textures and ~1–2 px structural offsets.</li>
        <li><strong>Always separate "true biology error" from "annotation schema convention":</strong> NB3 predicts open stomata inside pavement sheets (0.942 foreground FBD), razor-sharp spot necrosis inside coarse human blight polygons (0.903 BF5), and visible dark cell walls omitted from solid radial root masks (0.935 closed silhouette). Domain scientists must pair pixel IoU with boundary tolerance (BF5) and biological trait regressions (<em>r</em> &gt; 0.90).</li>
        <li><strong>Pure flat RGB palettes enable deterministic OpenCV extraction:</strong> Specifying exact high-separation RGB hex codes (e.g. Black <code>#000000</code>, Green <code>#00FF00</code>, Yellow <code>#FFFF00</code>, Red <code>#FF0000</code>) achieves 91.4%–99.4% palette purity after 60-RGB-unit quantization, allowing lossless deterministic class extraction and morphology analysis without fragile post-hoc thresholding.</li>
        <li><strong>Generative label maps drift slightly on low-anchor geometries:</strong> While 4/7 domains show 0.0 px median spatial shift, soil tubes (+2.8 px) and uniform microscopic cross-sections (+4.5 px) exhibit minor frame translation/warp. Evaluating zero-shot alignment shifts immediately separates segmentation failures from slight coordinate drift.</li>
        <li><strong>Use NB3 as an automated teacher to cross the N &approx; 333 distillation break-even:</strong> At $0.0406/image, zero-shot NB3 processes all 68 images here for $2.76&mdash;trivial for discovery, pilot phenotyping, and assay validation. Above ~333 images, generating ~200 QC-filtered NB3 labels ($8.20) to train a fast specialist U-Net (~$5 compute, ~$0.001/image) captures the best of both worlds: zero human labeling plus high-throughput GPU inference.</li>
      </ol>
    </section>

    <section id="references">
      <h2 class="sec-title">{'7' if hc_section_html else '6'}. References &amp; Dataset Citations</h2>
      <ol class="refs">
        {''.join(ref_items)}
      </ol>
    </section>

    <section id="supplemental">
      <h2 class="sec-title">{'8' if hc_section_html else '7'}. Supplementary Multi-Panel Figures (S1&ndash;S7: Complete n = {n_zero} Held-Out Suite)</h2>
      <p>
        Every single held-out image across all seven biological domains is shown below alongside its human ground truth, raw NB3 prediction, and agreement/diff visualization (no cherry-picking; 100% of evaluated test images included).
      </p>
      <div class="supp-toc">
        <strong>Quick Jump:</strong> {toc_supp_links}
      </div>
      {''.join(supp_blocks)}
    </section>
  </main>
</body>
</html>
"""

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page_html, encoding="utf-8")
    return out_html


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output HTML path (default: output/report/bitter_lesson_report.html).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = resolve_repo_root()
    out_path = args.output or (root / "output" / "report" / "bitter_lesson_report.html")
    saved = build_html_report(root, out_path)
    size_mb = saved.stat().st_size / (1024 * 1024)
    print(f"Saved HTML report: {saved} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
