"""PRMI Minirhizotron Soil Roots adapter (Zenodo 5974905 / Dryad 2v6wwpzp4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..metrics import binary_stats, boundary_f1, decode_nearest_palette, pearson_corr, shift_diagnostic
from ..openrouter_client import OpenRouterImageClient, encode_image_data_uri
from ..registry import DatasetSpec
from .base import DatasetAdapter, baselines_to_dict, load_manifest, palette_bgr_from_spec, resolve_rel_path, save_manifest, select_lowest_and_median, write_csv, write_sanity_sheet
from .remote_zip import open_remote_zip

TEST_QUOTAS = [
    ("Switchgrass_720x510_DPI300", 2),
    ("Cotton_736x552_DPI150", 2),
    ("Peanut_736x552_DPI150", 2),
    ("Sunflower_640x480_DPI120", 2),
    ("Sesame_736x552_DPI150", 1),
    ("Papaya_736x552_DPI150", 1),
]
EXEMPLAR_QUOTAS = [
    ("Switchgrass_720x510_DPI300", 1),
    ("Peanut_736x552_DPI150", 1),
]


def _to_binary_mask(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3:
        arr = arr[:, :, :3].max(axis=2)
    return (arr > 128).astype(np.uint8) * 255


def _eval_root(pred: np.ndarray, gt: np.ndarray) -> tuple[dict[str, Any], tuple[int, int, int]]:
    iou, f1, prec, rec, counts = binary_stats(pred, gt)
    return {
        "root_iou": round(iou, 4),
        "root_f1": round(f1, 4),
        "root_precision": round(prec, 4),
        "root_recall": round(rec, 4),
        "root_bf5": round(boundary_f1(pred, gt, 5), 4),
        "gt_root_pct": round(float(gt.mean() * 100.0), 3),
        "pred_root_pct": round(float(pred.mean() * 100.0), 3),
        "shift": shift_diagnostic(pred, gt, max_shift=8, step=2),
    }, counts


def _aggregate(rows: list[dict[str, Any]], counts: list[tuple[int, int, int]]) -> dict[str, Any]:
    tp = sum(c[0] for c in counts)
    fp = sum(c[1] for c in counts)
    fn = sum(c[2] for c in counts)
    pooled = {
        "root_iou": round(tp / (tp + fp + fn), 4) if (tp + fp + fn) else 0.0,
        "root_f1": round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0,
        "root_precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "root_recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
    }
    macro = {k: round(float(np.mean([r["metrics"][k] for r in rows])), 4) for k in ["root_iou", "root_f1", "root_precision", "root_recall", "root_bf5"]}
    rc = pearson_corr(np.array([r["metrics"]["gt_root_pct"] for r in rows], dtype=np.float64), np.array([r["metrics"]["pred_root_pct"] for r in rows], dtype=np.float64))
    by_sp = {}
    for sp in sorted({r["species"] for r in rows}):
        sub = [r for r in rows if r["species"] == sp]
        by_sp[sp] = {"n": len(sub), "mean_root_iou": round(float(np.mean([r["metrics"]["root_iou"] for r in sub])), 4), "mean_root_f1": round(float(np.mean([r["metrics"]["root_f1"] for r in sub])), 4)}
    return {
        "n_images": len(rows),
        "pooled": pooled,
        "macro_mean": macro,
        "by_species": by_sp,
        "root_area_correlation": rc,
        "mean_palette_qc_60": round(float(np.mean([r["qc"]["palette_qc_pct_60"] for r in rows])), 2),
        "total_cost_usd": round(float(sum(r["telemetry"]["cost_usd"] for r in rows)), 4),
    }


class RootsPrmiAdapter(DatasetAdapter):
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
        (raw_dir / "masks").mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []

        with open_remote_zip(spec.source_urls["primary"]) as zf:
            names = zf.namelist()
            for split, quotas, role, min_p, max_p in (
                ("test", TEST_QUOTAS, "test", 1.2, 35.0),
                ("train", EXEMPLAR_QUOTAS, "exemplar", 2.0, 35.0),
            ):
                for sub, n_want in quotas:
                    m_pfx = f"PRMI_official/{split}/masks_pixel_gt/{sub}/"
                    i_pfx = f"PRMI_official/{split}/images/{sub}/"
                    meta_e = f"PRMI_official/{split}/labels_image_gt/{sub}_{split}.json"
                    img_by_stem = {Path(p).stem: p for p in names if p.startswith(i_pfx) and not p.endswith("/")}
                    m_by_name = {Path(p).name: p for p in names if p.startswith(m_pfx) and p.lower().endswith(".png")}
                    if meta_e in names:
                        meta_rows = json.loads(zf.read(meta_e).decode("utf-8"))
                        masks = sorted([m_by_name[r["binary_mask"]] for r in meta_rows if r.get("has_root") == 1 and r.get("binary_mask") in m_by_name])
                    else:
                        masks = sorted(m_by_name.values())
                    step = max(1, len(masks) // 35)
                    start = max(0, len(masks) // 12)
                    cands = list(range(start, len(masks), step)) + list(range(0, len(masks), max(1, step // 2)))
                    seen, picked, species = set(), 0, sub.split("_")[0]
                    for idx in cands:
                        if picked >= n_want:
                            break
                        if idx in seen:
                            continue
                        seen.add(idx)
                        me = masks[idx]
                        ms = Path(me).stem
                        ie = img_by_stem.get(ms[3:] if ms.startswith("GT_") else ms) or img_by_stem.get(ms)
                        if not ie:
                            continue
                        m_bytes = zf.read(me)
                        m_arr = cv2.imdecode(np.frombuffer(m_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
                        if m_arr is None:
                            continue
                        pct = float((_to_binary_mask(m_arr) > 0).mean() * 100.0)
                        if not (min_p <= pct <= max_p):
                            continue
                        picked += 1
                        idx_num = len([e for e in entries if e["role"] == role]) + 1
                        stem = f"{'ex' if role == 'exemplar' else 'prmi'}_{idx_num:02d}_{species.lower()}"
                        ip = raw_dir / "images" / f"{stem}{Path(ie).suffix or '.jpg'}"
                        mp = raw_dir / "masks" / f"{stem}.png"
                        if force or not (ip.is_file() and mp.is_file()):
                            ip.write_bytes(zf.read(ie))
                            mp.write_bytes(m_bytes)
                        entries.append({"stem": stem, "role": role, "split": split, "subcollection": sub, "species": species, "source_image": ie, "raw_img": f"images/{ip.name}", "raw_mask": f"masks/{mp.name}"})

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
            mask_bin = _to_binary_mask(m_arr)
            if img_bgr.shape[:2] != mask_bin.shape[:2]:
                mask_bin = cv2.resize(mask_bin, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            vis_bgr = np.zeros_like(img_bgr)
            vis_bgr[mask_bin > 0] = (0, 255, 0)
            cv2.imwrite(str(prep_dir / "images" / f"{stem}.png"), img_bgr)
            cv2.imwrite(str(prep_dir / "masks_bin" / f"{stem}.png"), mask_bin)
            cv2.imwrite(str(prep_dir / "masks_vis" / f"{stem}.png"), vis_bgr)
            records.append({
                "stem": stem, "role": ent["role"], "split": ent["split"], "subcollection": ent["subcollection"],
                "species": ent["species"], "source_image": ent["source_image"],
                "width": int(img_bgr.shape[1]), "height": int(img_bgr.shape[0]),
                "gt_root_pct": round(float((mask_bin > 0).mean() * 100.0), 2),
                "image_path": f"images/{stem}.png",
                "mask_bin_path": f"masks_bin/{stem}.png",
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
                "PRMI Minirhizotron Sanity Sheet — 10 Test Images (6 Species) + 2 Disjoint Train Exemplars\n"
                "GT Palette: #000000 Soil/Tube Background | #00FF00 Plant Roots",
                lambda rec, tag: (
                    f"{tag} {rec['species']} ({rec['width']}x{rec['height']})",
                    f"GT Root={rec['gt_root_pct']:.2f}% ({rec['stem']})",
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
            ar = "3:4" if img_bgr.shape[0] > img_bgr.shape[1] else "4:3"
            out_bgr, telem = client.generate_segmentation_image(
                [{"type": "text", "text": spec.prompts["zero_shot"]}, {"type": "image_url", "image_url": {"url": encode_image_data_uri(img_bgr, is_mask=False)}}],
                cache_path=out_dir / "zero_shot" / f"{stem}_raw.jpg",
                model_id=model_id,
                aspect_ratio=ar,
                image_size=spec.image_size,
                force=force,
            )
            cls_res, qc = decode_nearest_palette(out_bgr, palette_bgr, target_hw=img_bgr.shape[:2])
            pred_bin = cls_res > 0
            (out_dir / "zero_shot").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / "zero_shot" / f"{stem}_bin.png"), pred_bin.astype(np.uint8) * 255)
            metrics, cnts = _eval_root(pred_bin, gt_bin)
            row = {"arm": "zero_shot", "stem": stem, "species": rec["species"], "subcollection": rec["subcollection"], "telemetry": telem, "qc": qc, "metrics": metrics}
            zero_rows.append(row)
            zero_cnts.append(cnts)
            if "zero_shot" in arms:
                all_rows.append(row)
            if idx == 1 and any(r["qc"]["palette_qc_pct_60"] < 80.0 or r["metrics"]["root_iou"] < 0.08 for r in zero_rows):
                raise RuntimeError("Early QC failed on roots_prmi")

        two_targets = select_lowest_and_median(zero_rows, "root_iou")
        two_rows, two_cnts = [], []
        if "two_shot" in arms:
            (out_dir / "two_shot").mkdir(parents=True, exist_ok=True)
            ex_pairs = []
            for es in ex_stems:
                er = rec_by_stem[es]
                ex_pairs.append((
                    es, er["species"],
                    encode_image_data_uri(cv2.imread(str(resolve_rel_path(prep_dir, er["image_path"]))), is_mask=False),
                    encode_image_data_uri(cv2.imread(str(resolve_rel_path(prep_dir, er["mask_vis_path"]))), is_mask=True),
                ))
            for base_r in two_targets:
                stem = base_r["stem"]
                rec = rec_by_stem[stem]
                img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
                gt_bin = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_bin_path"])), cv2.IMREAD_UNCHANGED) > 128
                ar = "3:4" if img_bgr.shape[0] > img_bgr.shape[1] else "4:3"
                content: list[dict[str, Any]] = [{"type": "text", "text": spec.prompts["two_shot_prefix"]}]
                for ei, (es, esp, eu, ev) in enumerate(ex_pairs, 1):
                    content.append({"type": "text", "text": f"Example {ei} {esp} minirhizotron image ({es}):"})
                    content.append({"type": "image_url", "image_url": {"url": eu}})
                    content.append({"type": "text", "text": f"Example {ei} GT root mask (#00FF00 roots):"})
                    content.append({"type": "image_url", "image_url": {"url": ev}})
                content.append({"type": "text", "text": f"Now segment all roots in THIS {rec['species']} minirhizotron image ({stem}):"})
                content.append({"type": "image_url", "image_url": {"url": encode_image_data_uri(img_bgr, is_mask=False)}})

                out_bgr, telem = client.generate_segmentation_image(
                    content,
                    cache_path=out_dir / "two_shot" / f"{stem}_raw.jpg",
                    model_id=model_id,
                    aspect_ratio=ar,
                    image_size=spec.image_size,
                    force=force,
                )
                cls_res, qc = decode_nearest_palette(out_bgr, palette_bgr, target_hw=img_bgr.shape[:2])
                pred_bin = cls_res > 0
                cv2.imwrite(str(out_dir / "two_shot" / f"{stem}_bin.png"), pred_bin.astype(np.uint8) * 255)
                metrics, cnts = _eval_root(pred_bin, gt_bin)
                row = {"arm": "two_shot", "stem": stem, "species": rec["species"], "subcollection": rec["subcollection"], "exemplars": ex_stems, "telemetry": telem, "qc": qc, "metrics": metrics}
                two_rows.append(row)
                two_cnts.append(cnts)
                all_rows.append(row)

        sub0_idx = [zero_rows.index(t) for t in two_targets]
        snap_after = client.fetch_key_usage_snapshot()
        summary = {
            "model_id": model_id,
            "dataset": spec.title,
            "published_baselines": baselines_to_dict(spec),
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
                "arm": r["arm"], "stem": r["stem"], "species": r["species"], "subcollection": r["subcollection"],
                "palette_qc_60": r["qc"]["palette_qc_pct_60"], "cost_usd": round(r["telemetry"]["cost_usd"], 4),
                "latency_s": round(r["telemetry"]["latency_s"], 2),
                "root_iou": r["metrics"]["root_iou"], "root_f1": r["metrics"]["root_f1"],
                "root_precision": r["metrics"]["root_precision"], "root_recall": r["metrics"]["root_recall"],
                "root_bf5": r["metrics"]["root_bf5"], "gt_root_pct": r["metrics"]["gt_root_pct"],
                "pred_root_pct": r["metrics"]["pred_root_pct"],
                "shift_dx": r["metrics"]["shift"]["best_shift_dx_px"], "shift_dy": r["metrics"]["shift"]["best_shift_dy_px"],
            }
            for r in all_rows
        ]
        write_csv(out_dir / "metrics_table.csv", list(csv_rows[0].keys()), csv_rows)
        return summary
