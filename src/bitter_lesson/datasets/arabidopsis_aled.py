"""Aberystwyth Leaf Evaluation Dataset (ALED, PSI_Tray032) adapter."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..metrics import decode_vivid_instances, instance_overlap_matrices, pearson_corr, render_vivid_instances, shift_diagnostic
from ..openrouter_client import OpenRouterImageClient, encode_image_data_uri
from ..registry import DatasetSpec
from .base import DatasetAdapter, baselines_to_dict, load_manifest, resolve_rel_path, save_manifest, select_lowest_and_median, write_csv, write_sanity_sheet
from .remote_zip import open_remote_zip

TEST_SPECS = [
    ("2015-12-14--12-54-51", 21, 1, "PSI_Tray032"),
    ("2015-12-18--14-08-19", 25, 1, "PSI_Tray032"),
    ("2015-12-21--14-11-41", 28, 1, "PSI_Tray032"),
    ("2015-12-24--14-11-42", 31, 2, "PSI_Tray032"),
    ("2015-12-27--14-09-25", 34, 1, "PSI_Tray032"),
    ("2015-12-30--14-03-50", 37, 2, "PSI_Tray032"),
    ("2016-01-02--14-10-55", 40, 1, "PSI_Tray032"),
    ("2016-01-05--14-08-11", 43, 1, "PSI_Tray032"),
]
EXEMPLAR_TARGET_DATES = [
    ("2015-12-24", 31, "PSI_Tray031"),
    ("2016-01-01", 39, "PSI_Tray031"),
]


def _extract_clean_plants(img_bgr: np.ndarray, gt_bgra: np.ndarray, n_pick: int, pick_offset: int, min_leaf_px: int = 10) -> list[dict[str, Any]]:
    gt_rgb = gt_bgra[:, :, :3]
    H, W = gt_rgb.shape[:2]
    fg = (gt_rgb.sum(axis=2) > 0).astype(np.uint8)
    fg_d = cv2.dilate(fg, np.ones((11, 11), np.uint8))
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_d, connectivity=8)

    candidates = []
    for cid in range(1, num):
        x, y, w, h, area = [int(v) for v in stats[cid]]
        if area < 300:
            continue
        side_raw = max(w, h)
        margin = max(44, round(0.24 * side_raw))
        side = min(min(W, H), side_raw + 2 * margin)
        cx, cy = x + w // 2, y + h // 2
        x0 = max(0, min(W - side, cx - side // 2))
        y0 = max(0, min(H - side, cy - side // 2))
        x1, y1 = x0 + side, y0 + side
        in_border = (x < 35) or (y < 35) or (x + w > W - 35) or (y + h > H - 35)
        crop_lbl = lbl[y0:y1, x0:x1]
        crop_fg = fg[y0:y1, x0:x1] > 0
        other_px = int(((crop_lbl > 0) & (crop_lbl != cid) & crop_fg).sum())
        candidates.append({"cid": cid, "x": x, "y": y, "crop": (x0, y0, x1, y1), "side": side, "in_border": in_border, "other_px": other_px})

    clean = [c for c in candidates if c["other_px"] == 0 and not c["in_border"]] or [c for c in candidates if c["other_px"] == 0] or sorted(candidates, key=lambda c: (c["other_px"], c["in_border"]))
    clean.sort(key=lambda c: (c["y"] // 320, c["x"]))
    chosen: list[dict[str, Any]] = []
    step = max(1, len(clean) // max(1, n_pick + 2))
    idx_cursor = (pick_offset * 3) % len(clean)
    tried = set()
    while len(chosen) < n_pick and len(tried) < len(clean):
        cand = clean[idx_cursor % len(clean)]
        idx_cursor += step + 1
        if cand["cid"] in tried:
            continue
        tried.add(cand["cid"])
        x0, y0, x1, y1 = cand["crop"]
        sub_gt = gt_rgb[y0:y1, x0:x1]
        sub_fg = (lbl[y0:y1, x0:x1] == cand["cid"]) & (sub_gt.sum(axis=2) > 0)
        packed_full = np.where(sub_fg, (sub_gt[:, :, 0].astype(np.int32) << 16) | (sub_gt[:, :, 1].astype(np.int32) << 8) | sub_gt[:, :, 2].astype(np.int32), -1)
        uvals, ucnts = np.unique(packed_full[sub_fg], return_counts=True)
        valid_cols = sorted([(int(v), int(c)) for v, c in zip(uvals, ucnts) if c >= min_leaf_px], key=lambda t: (-t[1], t[0]))
        if len(valid_cols) < 3:
            continue

        inst_nat = np.zeros(sub_gt.shape[:2], dtype=np.uint8)
        for lid, (pval, _) in enumerate(valid_cols, start=1):
            inst_nat[packed_full == pval] = lid

        img_512 = cv2.resize(img_bgr[y0:y1, x0:x1], (512, 512), interpolation=cv2.INTER_CUBIC if cand["side"] < 512 else cv2.INTER_AREA)
        inst_raw_512 = cv2.resize(inst_nat, (512, 512), interpolation=cv2.INTER_NEAREST)
        uv, uc = np.unique(inst_raw_512, return_counts=True)
        kept = [int(v) for v, c in zip(uv, uc) if v > 0 and c >= 20]
        inst_512 = np.zeros((512, 512), dtype=np.uint8)
        for k, ov in enumerate(kept, start=1):
            inst_512[inst_raw_512 == ov] = k
        vis_512 = render_vivid_instances(inst_512, draw_black_borders=True)
        chosen.append({
            "img_512": img_512,
            "inst_512": inst_512,
            "vis_512": vis_512,
            "crop_box_xyxy": [x0, y0, x1, y1],
            "native_side": cand["side"],
            "other_plant_px_in_crop": cand["other_px"],
            "gt_leaf_count": len(kept),
            "gt_fg_pct": round(float((inst_512 > 0).mean() * 100.0), 2),
            "min_leaf_area_512": int(min((inst_512 == k).sum() for k in range(1, len(kept) + 1))),
        })
    return chosen


def _parse_text_leaf_count(text: str | None) -> int | None:
    if not text:
        return None
    m = re.search(r"LEAF_COUNT\s*:\s*(\d+)", text, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    m2 = re.search(r"\b(\d+)\b", text)
    return int(m2.group(1)) if m2 else None


def _eval_plant(pred_inst: np.ndarray, gt_inst: np.ndarray, text_count: int | None) -> dict[str, Any]:
    pred_fg = pred_inst > 0
    gt_fg = gt_inst > 0
    inter = int((pred_fg & gt_fg).sum())
    p_sum, g_sum = int(pred_fg.sum()), int(gt_fg.sum())
    union = int((pred_fg | gt_fg).sum())

    ov = instance_overlap_matrices(pred_inst, gt_inst)
    gt_cnt = int(len([v for v in np.unique(gt_inst) if v > 0]))
    pred_cnt = int(len([v for v in np.unique(pred_inst) if v > 0]))
    dic = pred_cnt - gt_cnt
    sh = shift_diagnostic(pred_fg, gt_fg, max_shift=8, step=2)

    return {
        "fbd": round((2.0 * inter / (p_sum + g_sum)) if (p_sum + g_sum) else 0.0, 4),
        "fg_iou": round((inter / union) if union else 0.0, 4),
        "fg_precision": round((inter / p_sum) if p_sum else 0.0, 4),
        "fg_recall": round((inter / g_sum) if g_sum else 0.0, 4),
        "bd_pred_gt": round(ov["bd_pg"], 4),
        "bd_gt_pred": round(ov["bd_gp"], 4),
        "sbd": round(ov["sbd"], 4),
        "gt_leaf_count": gt_cnt,
        "pred_leaf_count": pred_cnt,
        "text_leaf_count": text_count,
        "dic": int(dic),
        "abs_dic": int(abs(dic)),
        "gt_fg_pct": round(float(gt_fg.mean() * 100.0), 2),
        "pred_fg_pct": round(float(pred_fg.mean() * 100.0), 2),
        "shift": {"best_shift_dx_px": sh["best_shift_dx_px"], "best_shift_dy_px": sh["best_shift_dy_px"], "fg_iou_gain": sh["iou_gain"]},
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    out: dict[str, Any] = {"n_plants": len(rows)}
    for k in ["fbd", "fg_iou", "fg_precision", "fg_recall", "bd_pred_gt", "bd_gt_pred", "sbd", "dic", "abs_dic"]:
        vals = np.array([r["metrics"][k] for r in rows], dtype=np.float64)
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_sd"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)

    gc = np.array([r["metrics"]["gt_leaf_count"] for r in rows], dtype=np.float64)
    pc = np.array([r["metrics"]["pred_leaf_count"] for r in rows], dtype=np.float64)
    out["exact_count_pct"] = round(float(np.mean(gc == pc) * 100.0), 1)
    out["within_1_leaf_pct"] = round(float(np.mean(np.abs(pc - gc) <= 1.0) * 100.0), 1)
    out["count_rmse"] = round(float(np.sqrt(np.mean((pc - gc) ** 2))), 3)
    corr = pearson_corr(gc, pc)
    out["count_pearson_r"] = corr["pearson_r"] if len(rows) >= 2 else None
    out["count_r2"] = corr["r2"] if len(rows) >= 2 else None
    out["total_cost_usd"] = round(float(sum(r["telemetry"]["cost_usd"] for r in rows)), 4)
    return out


class ArabidopsisAledAdapter(DatasetAdapter):
    def download_raw(
        self,
        spec: DatasetSpec,
        raw_dir: Path,
        dry_run: bool = False,
        force: bool = False,
        populus_source_dir: Path | None = None,
    ) -> dict[str, Any]:
        if dry_run:
            return {"status": "dry_run", "raw_dir": str(raw_dir), "url": spec.source_urls["primary"]}

        frames_dir = raw_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []
        with open_remote_zip(spec.source_urls["primary"]) as zf:
            names = zf.namelist()
            t31_gts = sorted([n for n in names if "PSI_Tray031/tv/gt/" in n and n.endswith(".png")])
            for spec_i, (stamp, das, n_pick, tray) in enumerate(TEST_SPECS):
                gt_e = f"images_and_annotations/{tray}/tv/gt/{tray}_{stamp}_top_gt.png"
                im_e = f"images_and_annotations/{tray}/tv/{tray}_{stamp}_top.png"
                ip = frames_dir / f"{tray}_{stamp}_top.png"
                gp = frames_dir / f"{tray}_{stamp}_top_gt.png"
                if force or not (ip.is_file() and gp.is_file()):
                    ip.write_bytes(zf.read(im_e))
                    gp.write_bytes(zf.read(gt_e))
                entries.append({"role": "test", "tray": tray, "stamp": stamp, "das": das, "n_pick": n_pick, "pick_offset": spec_i, "raw_img": f"frames/{ip.name}", "raw_gt": f"frames/{gp.name}"})

            for ei, (date_pfx, das, tray) in enumerate(EXEMPLAR_TARGET_DATES, 1):
                matches = [n for n in t31_gts if f"{tray}_{date_pfx}" in n] or [t31_gts[-5]]
                gt_e = matches[-1]
                im_e = gt_e.replace("/gt/", "/").replace("_gt.png", ".png")
                stamp = gt_e.split(f"{tray}_")[-1].replace("_top_gt.png", "")
                ip = frames_dir / f"{tray}_{stamp}_top.png"
                gp = frames_dir / f"{tray}_{stamp}_top_gt.png"
                if force or not (ip.is_file() and gp.is_file()):
                    ip.write_bytes(zf.read(im_e))
                    gp.write_bytes(zf.read(gt_e))
                entries.append({"role": "exemplar", "ex_index": ei, "tray": tray, "stamp": stamp, "das": das, "n_pick": 1, "pick_offset": ei * 2 + 1, "raw_img": f"frames/{ip.name}", "raw_gt": f"frames/{gp.name}"})

        (raw_dir / "raw_manifest.json").write_text(json.dumps({"entries": entries}, indent=2) + "\n", encoding="utf-8")
        return {"status": "ok", "raw_dir": str(raw_dir), "n_frames": len(entries)}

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
        plant_idx = 0
        for ent in raw_man["entries"]:
            img_bgr = cv2.imread(str(raw_dir / ent["raw_img"]), cv2.IMREAD_COLOR)
            gt_bgra = cv2.imread(str(raw_dir / ent["raw_gt"]), cv2.IMREAD_UNCHANGED)
            picked = _extract_clean_plants(img_bgr, gt_bgra, n_pick=ent["n_pick"], pick_offset=ent["pick_offset"])
            for p in picked:
                if ent["role"] == "test":
                    plant_idx += 1
                    stem = f"aled_{plant_idx:02d}_d{ent['das']:02d}"
                else:
                    stem = f"exemplar_{ent['ex_index']:02d}_d{ent['das']:02d}"
                cv2.imwrite(str(prep_dir / "images" / f"{stem}.png"), p["img_512"])
                cv2.imwrite(str(prep_dir / "masks_inst" / f"{stem}.png"), p["inst_512"])
                cv2.imwrite(str(prep_dir / "masks_vis" / f"{stem}.png"), p["vis_512"])
                records.append({
                    "stem": stem,
                    "role": ent["role"],
                    "tray": ent["tray"],
                    "stamp": ent["stamp"],
                    "das": int(ent["das"]),
                    "crop_box_xyxy": p["crop_box_xyxy"],
                    "native_side": p["native_side"],
                    "other_plant_px_in_crop": p["other_plant_px_in_crop"],
                    "gt_leaf_count": p["gt_leaf_count"],
                    "gt_fg_pct": p["gt_fg_pct"],
                    "min_leaf_area_512": p["min_leaf_area_512"],
                    "image_path": f"images/{stem}.png",
                    "mask_inst_path": f"masks_inst/{stem}.png",
                    "mask_vis_path": f"masks_vis/{stem}.png",
                })

        manifest = {
            "dataset": spec.title,
            "doi": spec.citation.get("dataset_doi"),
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
                "Aberystwyth Leaf Evaluation Dataset (ALED) Sanity Sheet — 10 Test Rosettes + 2 Exemplars\n"
                "Vivid Graph-Colored GT Leaf Instances with 2px Black Inter-Leaf Seams",
                lambda rec, tag: (
                    f"{tag} {rec['stem']} ({rec['das']} DAS)",
                    f"GT Leaves={rec['gt_leaf_count']} | FG={rec['gt_fg_pct']:.1f}%",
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

        dec_kw = dict(val_min=55, sat_min=28, val_hi=140, min_blob_ref=250, close_k=11, min_seed_ref=220, seed_floor=55, edt_radius_ref=16.0, post_min_area=0, out_dtype=np.uint8)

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
            qc["n_decoded_leaves"] = qc["n_decoded_instances"]
            (out_dir / "zero_shot").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / "zero_shot" / f"{stem}_inst.png"), pred_inst)
            metrics = _eval_plant(pred_inst, gt_inst, _parse_text_leaf_count(telem.get("assistant_text")))
            row = {"arm": "zero_shot", "stem": stem, "das": rec["das"], "telemetry": telem, "qc": qc, "metrics": metrics}
            zero_rows.append(row)
            if "zero_shot" in arms:
                all_rows.append(row)
            if idx == 1 and any(r["metrics"]["fbd"] < 0.80 or r["metrics"]["pred_leaf_count"] < 2 for r in zero_rows):
                raise RuntimeError("Early QC failed on arabidopsis_aled")

        two_targets = select_lowest_and_median(zero_rows, "sbd")
        two_rows = []
        if "two_shot" in arms:
            (out_dir / "two_shot").mkdir(parents=True, exist_ok=True)
            ex_pairs = []
            for es in ex_stems:
                er = rec_by_stem[es]
                ex_pairs.append((
                    es,
                    er["gt_leaf_count"],
                    encode_image_data_uri(cv2.imread(str(resolve_rel_path(prep_dir, er["image_path"]))), is_mask=False),
                    encode_image_data_uri(cv2.imread(str(resolve_rel_path(prep_dir, er["mask_vis_path"]))), is_mask=True),
                ))
            for base_r in two_targets:
                stem = base_r["stem"]
                rec = rec_by_stem[stem]
                img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
                gt_inst = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_inst_path"])), cv2.IMREAD_UNCHANGED)
                content: list[dict[str, Any]] = [{"type": "text", "text": spec.prompts["two_shot_prefix"]}]
                for ei, (es, el, eu, ev) in enumerate(ex_pairs, 1):
                    content.append({"type": "text", "text": f"Example {ei} raw rosette ({es}, {el} leaves):"})
                    content.append({"type": "image_url", "image_url": {"url": eu}})
                    content.append({"type": "text", "text": f"Example {ei} GT vivid instance map ({el} leaves, 2px black seams):"})
                    content.append({"type": "image_url", "image_url": {"url": ev}})
                content.append({"type": "text", "text": f"Now segment THIS target Arabidopsis rosette ({stem}):"})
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
                qc["n_decoded_leaves"] = qc["n_decoded_instances"]
                cv2.imwrite(str(out_dir / "two_shot" / f"{stem}_inst.png"), pred_inst)
                metrics = _eval_plant(pred_inst, gt_inst, _parse_text_leaf_count(telem.get("assistant_text")))
                row = {"arm": "two_shot", "stem": stem, "das": rec["das"], "exemplars": ex_stems, "telemetry": telem, "qc": qc, "metrics": metrics}
                two_rows.append(row)
                all_rows.append(row)

        sub_zero = [r for r in zero_rows if r["stem"] in {t["stem"] for t in two_targets}]
        mid_zero = [r for r in zero_rows if 31 <= r["das"] <= 37]
        snap_after = client.fetch_key_usage_snapshot()
        summary = {
            "model_id": model_id,
            "dataset": spec.title,
            "published_baselines": baselines_to_dict(spec),
            "key_snapshot_before": snap_before,
            "key_snapshot_after": snap_after,
            "aggregate_zero_shot_all10": _summarize(zero_rows),
            "aggregate_zero_shot_31_37das": _summarize(mid_zero),
            "aggregate_zero_shot_subset3": _summarize(sub_zero),
            "aggregate_two_shot_subset3": _summarize(two_rows) if two_rows else {},
            "two_shot_targets": [t["stem"] for t in two_targets],
            "runs": all_rows,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        csv_rows = [
            {
                "arm": r["arm"], "stem": r["stem"], "das": r["das"],
                "cost_usd": round(r["telemetry"]["cost_usd"], 4), "latency_s": round(r["telemetry"]["latency_s"], 2),
                "fg_flatness_pct": r["qc"]["fg_flatness_pct"], "fbd": r["metrics"]["fbd"], "fg_iou": r["metrics"]["fg_iou"],
                "sbd": r["metrics"]["sbd"], "bd_pred_gt": r["metrics"]["bd_pred_gt"], "bd_gt_pred": r["metrics"]["bd_gt_pred"],
                "gt_leaf_count": r["metrics"]["gt_leaf_count"], "pred_leaf_count": r["metrics"]["pred_leaf_count"],
                "text_leaf_count": r["metrics"]["text_leaf_count"], "dic": r["metrics"]["dic"], "abs_dic": r["metrics"]["abs_dic"],
                "shift_dx": r["metrics"]["shift"]["best_shift_dx_px"], "shift_dy": r["metrics"]["shift"]["best_shift_dy_px"],
            }
            for r in all_rows
        ]
        write_csv(out_dir / "metrics_table.csv", list(csv_rows[0].keys()), csv_rows)
        return summary
