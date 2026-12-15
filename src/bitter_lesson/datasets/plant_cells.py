"""StomataQuant Epidermal Pavement Cells & Stomata (Zenodo 18934358) adapter."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..metrics import decode_vivid_instances, hungarian_f1_sweep, instance_overlap_matrices, pearson_corr, render_vivid_instances
from ..openrouter_client import OpenRouterImageClient, encode_image_data_uri
from ..registry import DatasetSpec
from .base import DatasetAdapter, baselines_to_dict, load_manifest, resolve_rel_path, save_manifest, select_lowest_and_median, write_csv, write_sanity_sheet
from .remote_zip import open_remote_zip


def _parse_polygons(txt: str) -> list[tuple[int, np.ndarray]]:
    polys: list[tuple[int, np.ndarray]] = []
    for line in txt.splitlines():
        toks = line.strip().split()
        if len(toks) < 7:
            continue
        cid = int(float(toks[0]))
        pts = np.array([float(v) for v in toks[1:]], dtype=np.float64).reshape(-1, 2)
        polys.append((cid, pts))
    return polys


def _sample_diverse_indices(stems: list[str], k: int) -> list[int]:
    by_grp: dict[str, list[int]] = {}
    for i, st in enumerate(stems):
        grp = st.split("_")[0].split("-")[0].split(".")[0]
        by_grp.setdefault(grp, []).append(i)
    groups = list(by_grp.keys())
    picked: list[int] = []
    cursor = 0
    while len(picked) < k and len(picked) < len(stems):
        lst = by_grp[groups[cursor % len(groups)]]
        pos = (cursor // len(groups)) * max(1, len(lst) // 3)
        if pos < len(lst) and lst[pos] not in picked:
            picked.append(lst[pos])
        else:
            for alt in lst:
                if alt not in picked:
                    picked.append(alt)
                    break
        cursor += 1
    return sorted(picked[:k])


def _collect_pairs(zf: Any, lbl_pfx: str, img_pfx: str) -> list[tuple[str, str, str]]:
    ns = zf.namelist()
    lbls = sorted([n for n in ns if n.startswith(lbl_pfx) and n.endswith(".txt") and "__MACOSX" not in n and not Path(n).name.startswith("._")])
    imgs = {Path(n).stem: n for n in ns if n.startswith(img_pfx) and not n.endswith("/") and "__MACOSX" not in n and not Path(n).name.startswith("._")}
    return [(Path(l).stem, imgs[Path(l).stem], l) for l in lbls if Path(l).stem in imgs]


def _crop_cell_fov(img_bgr: np.ndarray, polys: list[tuple[int, np.ndarray]], target_cells: int = 55) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    H, W = img_bgr.shape[:2]
    n_total = len(polys)
    min_hw = min(H, W)
    side = round(min_hw * math.sqrt(target_cells / float(n_total))) if n_total > 85 else min_hw
    if n_total > 85:
        side = max(min(min_hw, 380), min(min_hw, side))
    x0, y0 = (W - side) // 2, (H - side) // 2
    inst_nat = np.zeros((side, side), dtype=np.uint16)
    ordered = sorted(enumerate(polys, start=1), key=lambda x: -x[1][0])
    next_id = 1
    id_type: dict[int, int] = {}
    for _orig, (cid, pts_norm) in ordered:
        px = np.round(np.column_stack([pts_norm[:, 0] * W - x0, pts_norm[:, 1] * H - y0])).astype(np.int32)
        if px[:, 0].max() < 0 or px[:, 0].min() >= side or px[:, 1].max() < 0 or px[:, 1].min() >= side:
            continue
        cv2.fillPoly(inst_nat, [px], color=next_id)
        id_type[next_id] = cid
        next_id += 1

    img_512 = cv2.resize(img_bgr[y0 : y0 + side, x0 : x0 + side], (512, 512), interpolation=cv2.INTER_AREA if side > 512 else cv2.INTER_CUBIC)
    inst_raw = cv2.resize(inst_nat, (512, 512), interpolation=cv2.INTER_NEAREST)
    uv, uc = np.unique(inst_raw, return_counts=True)
    valid = [int(v) for v, c in zip(uv, uc) if v > 0 and c >= 120]
    inst_512 = np.zeros((512, 512), dtype=np.uint16)
    n_stom = n_pave = 0
    for k, old_id in enumerate(valid, start=1):
        inst_512[inst_raw == old_id] = k
        if id_type.get(old_id, 1) == 0:
            n_stom += 1
        else:
            n_pave += 1
    return img_512, inst_512, {
        "native_w": int(W), "native_h": int(H), "crop_side": int(side),
        "gt_cell_count": len(valid), "gt_stomata_count": n_stom, "gt_pavement_count": n_pave,
        "gt_fg_pct": round(float((inst_512 > 0).mean() * 100.0), 2),
    }


def _eval_cells(pred_inst: np.ndarray, gt_inst: np.ndarray) -> dict[str, Any]:
    pred_fg, gt_fg = pred_inst > 0, gt_inst > 0
    inter = int((pred_fg & gt_fg).sum())
    fbd = (2.0 * inter / (int(pred_fg.sum()) + int(gt_fg.sum()))) if (pred_fg.sum() + gt_fg.sum()) else 0.0
    ov = instance_overlap_matrices(pred_inst, gt_inst)
    iou_mat = ov["iou_mat"]
    n_p, n_g = iou_mat.shape
    f1_by_t = hungarian_f1_sweep(iou_mat)
    gt_areas = [int((gt_inst == i).sum()) for i in np.unique(gt_inst) if i > 0]
    pr_areas = [int((pred_inst == i).sum()) for i in np.unique(pred_inst) if i > 0]
    dic = n_p - n_g
    return {
        "fbd": round(fbd, 4),
        "sbd": round(ov["sbd"], 4),
        "f1_050": round(f1_by_t["0.50"], 4),
        "f1_070": round(f1_by_t["0.70"], 4),
        "f1_050_090": round(float(np.mean(list(f1_by_t.values()))), 4),
        "gt_cell_count": int(n_g),
        "pred_cell_count": int(n_p),
        "dic": int(dic),
        "abs_dic": int(abs(dic)),
        "count_mape_pct": round((abs(dic) / n_g * 100.0) if n_g else 0.0, 2),
        "gt_mean_cell_area_px": round(float(np.mean(gt_areas)) if gt_areas else 0.0, 1),
        "pred_mean_cell_area_px": round(float(np.mean(pr_areas)) if pr_areas else 0.0, 1),
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_images": len(rows)}
    for k in ["fbd", "sbd", "f1_050", "f1_070", "f1_050_090", "dic", "abs_dic", "count_mape_pct"]:
        vals = np.array([r["metrics"][k] for r in rows], dtype=np.float64)
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_sd"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
    rc = pearson_corr(np.array([r["metrics"]["gt_cell_count"] for r in rows], dtype=np.float64), np.array([r["metrics"]["pred_cell_count"] for r in rows], dtype=np.float64))
    ra = pearson_corr(np.array([r["metrics"]["gt_mean_cell_area_px"] for r in rows], dtype=np.float64), np.array([r["metrics"]["pred_mean_cell_area_px"] for r in rows], dtype=np.float64))
    out["count_pearson_r"], out["count_r2"] = rc["pearson_r"], rc["r2"]
    out["mean_cell_area_r"], out["mean_cell_area_r2"] = ra["pearson_r"], ra["r2"]
    out["total_cost_usd"] = round(float(sum(r["telemetry"]["cost_usd"] for r in rows)), 4)
    return out


class PlantCellsAdapter(DatasetAdapter):
    def download_raw(
        self,
        spec: DatasetSpec,
        raw_dir: Path,
        dry_run: bool = False,
        force: bool = False,
        populus_source_dir: Path | None = None,
    ) -> dict[str, Any]:
        if dry_run:
            return {"status": "dry_run", "raw_dir": str(raw_dir), "urls": spec.source_urls}

        (raw_dir / "images").mkdir(parents=True, exist_ok=True)
        (raw_dir / "labels").mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []

        with open_remote_zip(spec.source_urls["s2"]) as zf_s2, open_remote_zip(spec.source_urls["s1_3"]) as zf_s13:
            test_pairs = _collect_pairs(zf_s2, "Test_stomata_and_pavement_cells_segmentation_model/groundtruth_labels/", "Test_stomata_and_pavement_cells_segmentation_model/imgs/")
            test_idxs = _sample_diverse_indices([p[0] for p in test_pairs], 10)
            train_pairs = _collect_pairs(zf_s13, "labels/train/", "images/train/")
            ex_idxs = _sample_diverse_indices([p[0] for p in train_pairs], 6)
            ex_picks = [ex_idxs[1], ex_idxs[-2]] if len(ex_idxs) >= 4 else ex_idxs[:2]

            jobs = [("test", i + 1, zf_s2, test_pairs[idx]) for i, idx in enumerate(test_idxs)] + [
                ("exemplar", i + 1, zf_s13, train_pairs[idx]) for i, idx in enumerate(ex_picks)
            ]
            for role, idx_num, zf_cur, (orig_stem, i_e, l_e) in jobs:
                stem = f"cell_{idx_num:02d}" if role == "test" else f"ex_{idx_num:02d}"
                img_ext = Path(i_e).suffix or ".png"
                ip = raw_dir / "images" / f"{stem}{img_ext}"
                lp = raw_dir / "labels" / f"{stem}.txt"
                if force or not (ip.is_file() and lp.is_file()):
                    ip.write_bytes(zf_cur.read(i_e))
                    lp.write_bytes(zf_cur.read(l_e))
                entries.append({"stem": stem, "orig_stem": orig_stem, "role": role, "raw_img": f"images/{ip.name}", "raw_lbl": f"labels/{lp.name}"})

        (raw_dir / "raw_manifest.json").write_text(json.dumps({"entries": entries}, indent=2) + "\n", encoding="utf-8")
        return {"status": "ok", "raw_dir": str(raw_dir), "n_entries": len(entries)}

    def prepare_inputs(
        self,
        spec: DatasetSpec,
        raw_dir: Path,
        prep_dir: Path,
        figures_dir: Path,
        dry_run: bool = False,
        skip_sanity_sheet: bool = False,
    ) -> dict[str, Any]:
        if dry_run:
            return {"status": "dry_run", "prep_dir": str(prep_dir)}

        raw_man = json.loads((raw_dir / "raw_manifest.json").read_text(encoding="utf-8"))
        for sub in ("images", "masks_inst", "masks_vis"):
            (prep_dir / sub).mkdir(parents=True, exist_ok=True)

        records: list[dict[str, Any]] = []
        for ent in raw_man["entries"]:
            stem = ent["stem"]
            img_bgr = cv2.imread(str(raw_dir / ent["raw_img"]), cv2.IMREAD_COLOR)
            polys = _parse_polygons((raw_dir / ent["raw_lbl"]).read_text(encoding="utf-8", errors="replace"))
            img_512, inst_512, info = _crop_cell_fov(img_bgr, polys, target_cells=55)
            vis_512 = render_vivid_instances(inst_512, draw_black_borders=True)
            cv2.imwrite(str(prep_dir / "images" / f"{stem}.png"), img_512)
            cv2.imwrite(str(prep_dir / "masks_inst" / f"{stem}.png"), inst_512.astype(np.uint16))
            cv2.imwrite(str(prep_dir / "masks_vis" / f"{stem}.png"), vis_512)
            records.append({
                "stem": stem, "role": ent["role"], "orig_stem": ent["orig_stem"],
                "width": 512, "height": 512, **info,
                "image_path": f"images/{stem}.png",
                "mask_inst_path": f"masks_inst/{stem}.png",
                "mask_vis_path": f"masks_vis/{stem}.png",
            })

        manifest = {
            "dataset": spec.title,
            "test_stems": [r["stem"] for r in records if r["role"] == "test"],
            "exemplar_stems": [r["stem"] for r in records if r["role"] == "exemplar"],
            "records": records,
        }
        save_manifest(prep_dir, manifest)
        sanity_path = figures_dir / "sanity_sheet.png"
        if not skip_sanity_sheet:
            write_sanity_sheet(
                records,
                prep_dir,
                sanity_path,
                "Epidermal Plant Cells & Stomata Sanity Sheet (StomataQuant S2/S1-3, Zenodo 18934358)\n"
                "512x512 FOV Crops (~25-90 cells/frame) | Vivid Graph-Colored Instances + 2px Black Cell-Wall Seams",
                lambda rec, tag: (
                    f"{tag} {rec['stem']} ({rec['crop_side']}px -> 512)",
                    f"GT Cells={rec['gt_cell_count']} (Stom={rec['gt_stomata_count']}) | FG={rec['gt_fg_pct']:.1f}%",
                ),
            )
        return {"status": "ok", "prep_dir": str(prep_dir), "n_records": len(records)}

    def run_benchmark(
        self,
        spec: DatasetSpec,
        prep_dir: Path,
        out_dir: Path,
        client: OpenRouterImageClient | None,
        model_id: str,
        arms: set[str],
        force: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        manifest = load_manifest(prep_dir)
        rec_by_stem = {r["stem"]: r for r in manifest["records"]}
        test_stems, ex_stems = manifest["test_stems"], manifest["exemplar_stems"]
        if dry_run:
            return {"status": "dry_run", "n_test": len(test_stems), "arms": sorted(arms)}

        assert client is not None
        snap_before = client.fetch_key_usage_snapshot()
        all_rows, zero_rows = [], []
        dec_kw = dict(val_min=52, sat_min=24, val_hi=130, min_blob_ref=120, close_k=9, min_seed_ref=100, seed_floor=30, edt_radius_ref=10.0, post_min_area=30, out_dtype=np.uint16)

        for idx, stem in enumerate(test_stems):
            rec = rec_by_stem[stem]
            img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
            gt_inst = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_inst_path"])), cv2.IMREAD_UNCHANGED)
            out_bgr, telem = client.generate_segmentation_image(
                [{"type": "text", "text": spec.prompts["zero_shot"]}, {"type": "image_url", "image_url": {"url": encode_image_data_uri(img_bgr, is_mask=False)}}],
                cache_path=out_dir / "zero_shot" / f"{stem}_raw.jpg",
                model_id=model_id,
                aspect_ratio=spec.aspect_ratio,
                image_size=spec.image_size,
                force=force,
            )
            pred_inst, qc = decode_vivid_instances(out_bgr, 512, **dec_kw)
            qc["n_decoded_cells"] = qc["n_decoded_instances"]
            (out_dir / "zero_shot").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / "zero_shot" / f"{stem}_inst.png"), pred_inst.astype(np.uint16))
            cv2.imwrite(str(out_dir / "zero_shot" / f"{stem}_vis.png"), render_vivid_instances(pred_inst, draw_black_borders=True))
            metrics = _eval_cells(pred_inst, gt_inst)
            row = {"arm": "zero_shot", "stem": stem, "orig_stem": rec["orig_stem"], "telemetry": telem, "qc": qc, "metrics": metrics}
            zero_rows.append(row)
            if "zero_shot" in arms:
                all_rows.append(row)
            if idx == 1 and any(r["metrics"]["fbd"] < 0.70 or r["metrics"]["pred_cell_count"] < 10 for r in zero_rows):
                raise RuntimeError("Early QC failed on plant_cells")

        two_targets = select_lowest_and_median(zero_rows, "f1_050_090")
        two_rows = []
        if "two_shot" in arms:
            (out_dir / "two_shot").mkdir(parents=True, exist_ok=True)
            ex_pairs = []
            for es in ex_stems:
                er = rec_by_stem[es]
                ex_pairs.append((
                    es, er["gt_cell_count"],
                    encode_image_data_uri(cv2.imread(str(resolve_rel_path(prep_dir, er["image_path"]))), is_mask=False),
                    encode_image_data_uri(cv2.imread(str(resolve_rel_path(prep_dir, er["mask_vis_path"]))), is_mask=True),
                ))
            for base_r in two_targets:
                stem = base_r["stem"]
                rec = rec_by_stem[stem]
                img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
                gt_inst = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_inst_path"])), cv2.IMREAD_UNCHANGED)
                content: list[dict[str, Any]] = [{"type": "text", "text": spec.prompts["two_shot_prefix"]}]
                for ei, (es, ecnt, eu, ev) in enumerate(ex_pairs, 1):
                    content.append({"type": "text", "text": f"Example {ei} epidermal micrograph ({es}, {ecnt} cells):"})
                    content.append({"type": "image_url", "image_url": {"url": eu}})
                    content.append({"type": "text", "text": f"Example {ei} GT vivid cell instance map ({ecnt} cells, 2px black walls):"})
                    content.append({"type": "image_url", "image_url": {"url": ev}})
                content.append({"type": "text", "text": f"Now segment THIS epidermal micrograph ({stem}):"})
                content.append({"type": "image_url", "image_url": {"url": encode_image_data_uri(img_bgr, is_mask=False)}})

                out_bgr, telem = client.generate_segmentation_image(
                    content,
                    cache_path=out_dir / "two_shot" / f"{stem}_raw.jpg",
                    model_id=model_id,
                    aspect_ratio=spec.aspect_ratio,
                    image_size=spec.image_size,
                    force=force,
                )
                pred_inst, qc = decode_vivid_instances(out_bgr, 512, **dec_kw)
                qc["n_decoded_cells"] = qc["n_decoded_instances"]
                cv2.imwrite(str(out_dir / "two_shot" / f"{stem}_inst.png"), pred_inst.astype(np.uint16))
                cv2.imwrite(str(out_dir / "two_shot" / f"{stem}_vis.png"), render_vivid_instances(pred_inst, draw_black_borders=True))
                metrics = _eval_cells(pred_inst, gt_inst)
                row = {"arm": "two_shot", "stem": stem, "orig_stem": rec["orig_stem"], "exemplars": ex_stems, "telemetry": telem, "qc": qc, "metrics": metrics}
                two_rows.append(row)
                all_rows.append(row)

        sub0 = [r for r in zero_rows if r["stem"] in {t["stem"] for t in two_targets}]
        snap_after = client.fetch_key_usage_snapshot()
        summary: dict[str, Any] = {
            "model_id": model_id,
            "dataset": spec.title,
            "published_baselines": baselines_to_dict(spec),
            "key_snapshot_before": snap_before,
            "key_snapshot_after": snap_after,
            "aggregate_zero_shot_all10": _summarize(zero_rows),
            "aggregate_zero_shot_subset3": _summarize(sub0),
            "aggregate_two_shot_subset3": _summarize(two_rows) if two_rows else {},
            "two_shot_targets": [t["stem"] for t in two_targets],
            "runs": all_rows,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        csv_rows = [
            {
                "arm": r["arm"], "stem": r["stem"], "orig_stem": r["orig_stem"],
                "cost_usd": round(r["telemetry"]["cost_usd"], 4), "latency_s": round(r["telemetry"]["latency_s"], 2),
                "fg_flatness_pct": r["qc"]["fg_flatness_pct"], "fbd": r["metrics"]["fbd"], "sbd": r["metrics"]["sbd"],
                "f1_050": r["metrics"]["f1_050"], "f1_070": r["metrics"]["f1_070"], "f1_050_090": r["metrics"]["f1_050_090"],
                "gt_cells": r["metrics"]["gt_cell_count"], "pred_cells": r["metrics"]["pred_cell_count"],
                "dic": r["metrics"]["dic"], "abs_dic": r["metrics"]["abs_dic"],
                "count_mape_pct": r["metrics"]["count_mape_pct"],
                "gt_mean_area": r["metrics"]["gt_mean_cell_area_px"], "pred_mean_area": r["metrics"]["pred_mean_cell_area_px"],
            }
            for r in all_rows
        ]
        write_csv(out_dir / "metrics_table.csv", list(csv_rows[0].keys()), csv_rows)
        return summary
