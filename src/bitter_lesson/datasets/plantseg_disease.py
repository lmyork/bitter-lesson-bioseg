"""PlantSeg in-the-wild plant disease lesion adapter (Zenodo 17719108)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..metrics import binary_stats, boundary_f1, decode_nearest_palette, pad_to_aspect, pearson_corr, shift_diagnostic, unpad_roi
from ..openrouter_client import OpenRouterImageClient, encode_image_data_uri
from ..registry import DatasetSpec
from .base import DatasetAdapter, baselines_to_dict, load_manifest, palette_bgr_from_spec, resolve_rel_path, save_manifest, select_lowest_and_median, write_csv, write_sanity_sheet
from .remote_zip import open_remote_zip


def _choose_aspect_ratio(w: int, h: int) -> str:
    ar = w / float(h)
    choices = [("1:1", 1.0), ("4:3", 4 / 3), ("3:4", 3 / 4), ("3:2", 3 / 2), ("2:3", 2 / 3)]
    return min(choices, key=lambda c: abs(ar - c[1]))[0]


def _eval_lesion(pred: np.ndarray, gt: np.ndarray) -> tuple[dict[str, Any], tuple[int, int, int]]:
    iou, f1, prec, rec, counts = binary_stats(pred, gt)
    return {
        "lesion_iou": round(iou, 4),
        "lesion_f1": round(f1, 4),
        "lesion_precision": round(prec, 4),
        "lesion_recall": round(rec, 4),
        "lesion_bf5": round(boundary_f1(pred, gt, 5), 4),
        "gt_lesion_pct": round(float(gt.mean() * 100.0), 2),
        "pred_lesion_pct": round(float(pred.mean() * 100.0), 2),
        "shift": shift_diagnostic(pred, gt, max_shift=8, step=2),
    }, counts


def _aggregate(rows: list[dict[str, Any]], counts: list[tuple[int, int, int]]) -> dict[str, Any]:
    tp = sum(c[0] for c in counts)
    fp = sum(c[1] for c in counts)
    fn = sum(c[2] for c in counts)
    pooled = {
        "lesion_iou": round(tp / (tp + fp + fn), 4) if (tp + fp + fn) else 0.0,
        "lesion_f1": round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0,
        "lesion_precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "lesion_recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
    }
    macro = {k: round(float(np.mean([r["metrics"][k] for r in rows])), 4) for k in ["lesion_iou", "lesion_f1", "lesion_precision", "lesion_recall", "lesion_bf5"]}
    ga = np.array([r["metrics"]["gt_lesion_pct"] for r in rows], dtype=np.float64)
    pa = np.array([r["metrics"]["pred_lesion_pct"] for r in rows], dtype=np.float64)
    sc = pearson_corr(ga, pa)
    return {
        "n_images": len(rows),
        "pooled": pooled,
        "macro_mean": macro,
        "severity_correlation": {"pearson_r": sc["pearson_r"], "r2": sc["r2"], "mae_pp": round(float(np.mean(np.abs(pa - ga))), 2)},
        "mean_palette_qc_60": round(float(np.mean([r["qc"]["palette_qc_pct_60"] for r in rows])), 2),
        "total_cost_usd": round(float(sum(r["telemetry"]["cost_usd"] for r in rows)), 4),
    }


class PlantSegDiseaseAdapter(DatasetAdapter):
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

        (raw_dir / "images").mkdir(parents=True, exist_ok=True)
        (raw_dir / "annotations").mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []

        with open_remote_zip(spec.source_urls["primary"]) as zf:
            name_set = set(zf.namelist())
            meta_txt = zf.read("plantseg/Metadata.csv").decode("utf-8-sig", errors="replace")
            (raw_dir / "Metadata.csv").write_text(meta_txt, encoding="utf-8")
            rows = list(csv.DictReader(io.StringIO(meta_txt)))

            def parse_cands(split_name: str, folder: str, min_dim: int, lo_r: float, hi_r: float) -> list[dict[str, Any]]:
                out = []
                for r in rows:
                    if r["Split"].strip() != split_name:
                        continue
                    try:
                        rw, rh = [int(x) for x in r["Resolution"].lower().split("x")]
                        mr = float(r["Mask ratio"])
                    except Exception:
                        continue
                    if min(rw, rh) < min_dim or not (lo_r <= mr <= hi_r):
                        continue
                    ip = f"plantseg/images/{folder}/{r['Name'].strip()}"
                    mp = f"plantseg/annotations/{folder}/{r['Label file'].strip()}"
                    if ip in name_set and mp in name_set:
                        out.append({"plant": r["Plant"].strip(), "disease": r["Disease"].strip(), "w": rw, "h": rh, "mask_ratio": mr, "img_entry": ip, "mask_entry": mp, "orig_name": r["Name"].strip()})
                return out

            test_cands = parse_cands("Test", "test", 420, 0.05, 0.45)
            if len({(c["plant"], c["disease"]) for c in test_cands}) < 10:
                test_cands = parse_cands("Test", "test", 300, 0.04, 0.48)
            by_plant: dict[str, list[dict[str, Any]]] = {}
            for c in test_cands:
                by_plant.setdefault(c["plant"], []).append(c)
            plants_sorted = sorted(by_plant.keys())
            sel_test: list[dict[str, Any]] = []
            seen_pd: set[tuple[str, str]] = set()
            p_idx = 0
            while len(sel_test) < 10 and p_idx < len(plants_sorted) * 4:
                pl = plants_sorted[p_idx % len(plants_sorted)]
                cands_sorted = sorted(by_plant[pl], key=lambda x: (abs(x["mask_ratio"] - 0.16), abs(max(x["w"] / x["h"], x["h"] / x["w"]) - 1.25)))
                for cand in cands_sorted:
                    key = (cand["plant"], cand["disease"])
                    if key not in seen_pd:
                        seen_pd.add(key)
                        sel_test.append(cand)
                        break
                p_idx += 1

            train_cands = parse_cands("Training", "train", 420, 0.06, 0.35)
            ex_spot = next(c for c in train_cands if any(k in c["disease"].lower() for k in ("spot", "scab", "rot")))
            ex_rust = next(c for c in train_cands if c["plant"] != ex_spot["plant"] and any(k in c["disease"].lower() for k in ("rust", "blight", "mildew")))

            jobs = [("test", i + 1, c) for i, c in enumerate(sel_test)] + [("exemplar", 1, ex_spot), ("exemplar", 2, ex_rust)]
            for role, idx_num, c in jobs:
                safe_pl = "".join(ch for ch in c["plant"].lower() if ch.isalnum())[:8]
                stem = f"{'ex' if role == 'exemplar' else 'pseg'}_{idx_num:02d}_{safe_pl}"
                i_ext = Path(c["img_entry"]).suffix or ".jpg"
                m_ext = Path(c["mask_entry"]).suffix or ".png"
                ip = raw_dir / "images" / f"{stem}{i_ext}"
                mp = raw_dir / "annotations" / f"{stem}{m_ext}"
                if force or not (ip.is_file() and mp.is_file()):
                    ip.write_bytes(zf.read(c["img_entry"]))
                    mp.write_bytes(zf.read(c["mask_entry"]))
                entries.append({"stem": stem, "role": role, "plant": c["plant"], "disease": c["disease"], "orig_name": c["orig_name"], "raw_img": f"images/{ip.name}", "raw_mask": f"annotations/{mp.name}"})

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
        for sub in ("images", "masks_bin", "masks_vis"):
            (prep_dir / sub).mkdir(parents=True, exist_ok=True)

        records: list[dict[str, Any]] = []
        for ent in raw_man["entries"]:
            stem = ent["stem"]
            img_bgr = cv2.imread(str(raw_dir / ent["raw_img"]), cv2.IMREAD_COLOR)
            m_arr = cv2.imread(str(raw_dir / ent["raw_mask"]), cv2.IMREAD_UNCHANGED)
            if m_arr.ndim == 3:
                m_arr = m_arr.max(axis=2)
            mask_bin = (m_arr > 0).astype(np.uint8) * 255
            if img_bgr.shape[:2] != mask_bin.shape[:2]:
                mask_bin = cv2.resize(mask_bin, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            h, w = img_bgr.shape[:2]
            if max(h, w) > 1200:
                sc = 1200.0 / float(max(h, w))
                w, h = max(1, round(w * sc)), max(1, round(h * sc))
                img_bgr = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA)
                mask_bin = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)

            vis_bgr = np.zeros_like(img_bgr)
            vis_bgr[mask_bin > 0] = (0, 0, 255)
            cv2.imwrite(str(prep_dir / "images" / f"{stem}.png"), img_bgr)
            cv2.imwrite(str(prep_dir / "masks_bin" / f"{stem}.png"), mask_bin)
            cv2.imwrite(str(prep_dir / "masks_vis" / f"{stem}.png"), vis_bgr)
            records.append({
                "stem": stem, "role": ent["role"], "plant": ent["plant"], "disease": ent["disease"],
                "orig_name": ent["orig_name"], "width": int(w), "height": int(h),
                "aspect_ratio": _choose_aspect_ratio(w, h),
                "gt_lesion_pct": round(float((mask_bin > 0).mean() * 100.0), 2),
                "image_path": f"images/{stem}.png",
                "mask_bin_path": f"masks_bin/{stem}.png",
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
                "PlantSeg Wild Disease Lesion Sanity Sheet (Scientific Data 2024, Zenodo 17719108)\n"
                "10 Diverse Crop-Disease Testing Photos + 2 Disjoint Training Exemplars (#FF0000 = Diseased Lesion)",
                lambda rec, tag: (
                    f"{tag} {rec['plant']} - {rec['disease'][:20]} ({rec['aspect_ratio']})",
                    f"GT Lesion={rec['gt_lesion_pct']:.1f}% ({rec['width']}x{rec['height']})",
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
        palette_bgr = palette_bgr_from_spec(spec)
        if dry_run:
            return {"status": "dry_run", "n_test": len(test_stems), "arms": sorted(arms)}

        assert client is not None
        snap_before = client.fetch_key_usage_snapshot()
        all_rows, zero_rows, zero_cnts = [], [], []

        for idx, stem in enumerate(test_stems):
            rec = rec_by_stem[stem]
            img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
            gt_bin = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_bin_path"])), cv2.IMREAD_UNCHANGED) > 128
            ar = rec["aspect_ratio"]
            padded, pinfo = pad_to_aspect(img_bgr, ar, (0, 0, 0))
            out_bgr, telem = client.generate_segmentation_image(
                [{"type": "text", "text": spec.prompts["zero_shot"]}, {"type": "image_url", "image_url": {"url": encode_image_data_uri(padded, is_mask=False)}}],
                cache_path=out_dir / "zero_shot" / f"{stem}_raw.jpg",
                model_id=model_id,
                aspect_ratio=ar,
                image_size=spec.image_size,
                force=force,
            )
            roi_bgr = unpad_roi(out_bgr, pinfo)
            cls_res, qc = decode_nearest_palette(roi_bgr, palette_bgr, target_hw=(pinfo["h"], pinfo["w"]))
            pred_bin = cls_res > 0
            (out_dir / "zero_shot").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / "zero_shot" / f"{stem}_bin.png"), pred_bin.astype(np.uint8) * 255)
            metrics, cnts = _eval_lesion(pred_bin, gt_bin)
            row = {"arm": "zero_shot", "stem": stem, "plant": rec["plant"], "disease": rec["disease"], "aspect_ratio": ar, "telemetry": telem, "qc": qc, "metrics": metrics}
            zero_rows.append(row)
            zero_cnts.append(cnts)
            if "zero_shot" in arms:
                all_rows.append(row)
            if idx == 1 and any(r["qc"]["palette_qc_pct_60"] < 80.0 or r["metrics"]["lesion_iou"] < 0.15 for r in zero_rows):
                raise RuntimeError("Early QC failed on plantseg_disease")

        two_targets = select_lowest_and_median(zero_rows, "lesion_iou")
        two_rows, two_cnts = [], []
        if "two_shot" in arms:
            (out_dir / "two_shot").mkdir(parents=True, exist_ok=True)
            ex_pairs = []
            for es in ex_stems:
                er = rec_by_stem[es]
                ex_im, _ = pad_to_aspect(cv2.imread(str(resolve_rel_path(prep_dir, er["image_path"]))), er["aspect_ratio"], (0, 0, 0))
                ex_vi, _ = pad_to_aspect(cv2.imread(str(resolve_rel_path(prep_dir, er["mask_vis_path"]))), er["aspect_ratio"], (0, 0, 0))
                ex_pairs.append((es, er["plant"], er["disease"], encode_image_data_uri(ex_im, is_mask=False), encode_image_data_uri(ex_vi, is_mask=True)))
            for base_r in two_targets:
                stem = base_r["stem"]
                rec = rec_by_stem[stem]
                img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
                gt_bin = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_bin_path"])), cv2.IMREAD_UNCHANGED) > 128
                ar = rec["aspect_ratio"]
                padded, pinfo = pad_to_aspect(img_bgr, ar, (0, 0, 0))
                content: list[dict[str, Any]] = [{"type": "text", "text": spec.prompts["two_shot_prefix"]}]
                for ei, (es, epl, edi, eu, ev) in enumerate(ex_pairs, 1):
                    content.append({"type": "text", "text": f"Example {ei} {epl} ({edi}) photo:"})
                    content.append({"type": "image_url", "image_url": {"url": eu}})
                    content.append({"type": "text", "text": f"Example {ei} GT lesion mask (#FF0000 diseased lesion):"})
                    content.append({"type": "image_url", "image_url": {"url": ev}})
                content.append({"type": "text", "text": f"Now segment THIS {rec['plant']} ({rec['disease']}) photo ({stem}):"})
                content.append({"type": "image_url", "image_url": {"url": encode_image_data_uri(padded, is_mask=False)}})

                out_bgr, telem = client.generate_segmentation_image(
                    content,
                    cache_path=out_dir / "two_shot" / f"{stem}_raw.jpg",
                    model_id=model_id,
                    aspect_ratio=ar,
                    image_size=spec.image_size,
                    force=force,
                )
                cls_res, qc = decode_nearest_palette(unpad_roi(out_bgr, pinfo), palette_bgr, target_hw=(pinfo["h"], pinfo["w"]))
                pred_bin = cls_res > 0
                cv2.imwrite(str(out_dir / "two_shot" / f"{stem}_bin.png"), pred_bin.astype(np.uint8) * 255)
                metrics, cnts = _eval_lesion(pred_bin, gt_bin)
                row = {"arm": "two_shot", "stem": stem, "plant": rec["plant"], "disease": rec["disease"], "aspect_ratio": ar, "exemplars": ex_stems, "telemetry": telem, "qc": qc, "metrics": metrics}
                two_rows.append(row)
                two_cnts.append(cnts)
                all_rows.append(row)

        sub0_idx = [zero_rows.index(t) for t in two_targets]
        snap_after = client.fetch_key_usage_snapshot()
        summary = {
            "model_id": model_id,
            "dataset": spec.title,
            "published_baselines_115cls": baselines_to_dict(spec),
            "key_snapshot_before": snap_before,
            "key_snapshot_after": snap_after,
            "aggregate_zero_shot_all10": _aggregate(zero_rows, zero_cnts),
            "aggregate_zero_shot_subset3": _aggregate([zero_rows[i] for i in sub0_idx], [zero_cnts[i] for i in sub0_idx]),
            "aggregate_two_shot_subset3": _aggregate(two_rows, two_cnts) if two_rows else {},
            "two_shot_targets": [t["stem"] for t in two_targets],
            "runs": all_rows,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        csv_rows = [
            {
                "arm": r["arm"], "stem": r["stem"], "plant": r["plant"], "disease": r["disease"],
                "aspect_ratio": r["aspect_ratio"], "palette_qc_60": r["qc"]["palette_qc_pct_60"],
                "cost_usd": round(r["telemetry"]["cost_usd"], 4), "latency_s": round(r["telemetry"]["latency_s"], 2),
                "lesion_iou": r["metrics"]["lesion_iou"], "lesion_f1": r["metrics"]["lesion_f1"],
                "lesion_precision": r["metrics"]["lesion_precision"], "lesion_recall": r["metrics"]["lesion_recall"],
                "lesion_bf5": r["metrics"]["lesion_bf5"], "gt_lesion_pct": r["metrics"]["gt_lesion_pct"],
                "pred_lesion_pct": r["metrics"]["pred_lesion_pct"],
                "shift_dx": r["metrics"]["shift"]["best_shift_dx_px"], "shift_dy": r["metrics"]["shift"]["best_shift_dy_px"],
            }
            for r in all_rows
        ]
        write_csv(out_dir / "metrics_table.csv", list(csv_rows[0].keys()), csv_rows)
        return summary
