"""Global Wheat Full Semantic Organ Segmentation (GWFSS v1.0) adapter."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..metrics import boundary_f1, compute_confusion_matrix, decode_nearest_palette, pearson_corr, shift_diagnostic
from ..openrouter_client import OpenRouterImageClient, encode_image_data_uri
from ..registry import DatasetSpec
from .base import DatasetAdapter, baselines_to_dict, load_manifest, palette_bgr_from_spec, resolve_rel_path, save_manifest, select_lowest_and_median, write_csv, write_sanity_sheet

CLASS_NAMES = ["background", "head", "stem", "leaf"]
GWFSS_RAW_PALETTE_BGR = np.array(
    [
        [0, 0, 0],
        [132, 255, 50],
        [255, 132, 50],
        [50, 255, 214],
    ],
    dtype=np.int32,
)


def _fetch_hf_json(url: str) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bitter-lesson-plant-seg/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as err:
            last_err = err
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching HF metadata at {url}: {last_err}")


def _download_url_bytes(url: str) -> bytes:
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bitter-lesson-plant-seg/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except Exception as err:
            last_err = err
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def _eval_image(pred_cls: np.ndarray, gt_cls: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    cm = compute_confusion_matrix(pred_cls, gt_cls, 4)
    ious: dict[str, float] = {}
    accs: dict[str, float] = {}
    for cid, cname in enumerate(CLASS_NAMES):
        tp = int(cm[cid, cid])
        fp = int(cm[:, cid].sum() - tp)
        fn = int(cm[cid, :].sum() - tp)
        ious[cname] = (tp / (tp + fp + fn)) if (tp + fp + fn) else 0.0
        accs[cname] = (tp / (tp + fn)) if (tp + fn) else 0.0

    pred_head = pred_cls == 1
    gt_head = gt_cls == 1
    h_tp = int(cm[1, 1])
    h_p = int(pred_head.sum())
    h_g = int(gt_head.sum())
    sh = shift_diagnostic(pred_head, gt_head, max_shift=8, step=2)

    return {
        "bg_iou": round(ious["background"], 4),
        "head_iou": round(ious["head"], 4),
        "stem_iou": round(ious["stem"], 4),
        "leaf_iou": round(ious["leaf"], 4),
        "miou": round(float(np.mean(list(ious.values()))), 4),
        "bg_acc": round(accs["background"], 4),
        "head_acc": round(accs["head"], 4),
        "stem_acc": round(accs["stem"], 4),
        "leaf_acc": round(accs["leaf"], 4),
        "macc": round(float(np.mean(list(accs.values()))), 4),
        "head_dice": round((2.0 * h_tp / (h_p + h_g)) if (h_p + h_g) else 0.0, 4),
        "head_precision": round((h_tp / h_p) if h_p else 0.0, 4),
        "head_recall": round((h_tp / h_g) if h_g else 0.0, 4),
        "head_boundary_f1_5px": round(boundary_f1(pred_head, gt_head, radius=5), 4),
        "head_area_gt_pct": round(float(gt_head.mean() * 100.0), 3),
        "head_area_pred_pct": round(float(pred_head.mean() * 100.0), 3),
        "pixel_acc": round(float(np.trace(cm) / cm.sum()), 4),
        "shift": {"best_shift_dx_px": sh["best_shift_dx_px"], "best_shift_dy_px": sh["best_shift_dy_px"], "head_iou_gain": sh["iou_gain"]},
    }, cm


def _aggregate(rows: list[dict[str, Any]], cms: list[np.ndarray]) -> dict[str, Any]:
    total_cm = np.sum(cms, axis=0)
    pooled_iou: dict[str, float] = {}
    pooled_acc: dict[str, float] = {}
    for cid, cname in enumerate(CLASS_NAMES):
        tp = int(total_cm[cid, cid])
        fp = int(total_cm[:, cid].sum() - tp)
        fn = int(total_cm[cid, :].sum() - tp)
        pooled_iou[f"{cname}_iou"] = round(tp / (tp + fp + fn), 4) if (tp + fp + fn) else 0.0
        pooled_acc[f"{cname}_acc"] = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
    pooled_iou["miou"] = round(float(np.mean([pooled_iou[f"{c}_iou"] for c in CLASS_NAMES])), 4)
    pooled_acc["macc"] = round(float(np.mean([pooled_acc[f"{c}_acc"] for c in CLASS_NAMES])), 4)

    gt_a = np.array([r["metrics"]["head_area_gt_pct"] for r in rows], dtype=np.float64)
    pr_a = np.array([r["metrics"]["head_area_pred_pct"] for r in rows], dtype=np.float64)
    hc = pearson_corr(gt_a, pr_a)

    macro = {
        k: round(float(np.mean([r["metrics"][k] for r in rows])), 4)
        for k in ["bg_iou", "head_iou", "stem_iou", "leaf_iou", "miou", "macc", "head_dice", "head_precision", "head_recall", "head_boundary_f1_5px", "pixel_acc"]
    }
    return {
        "n_images": len(rows),
        "pooled": {**pooled_iou, **pooled_acc, "confusion_matrix": total_cm.tolist()},
        "macro_mean": macro,
        "head_area_correlation": {"pearson_r": hc["pearson_r"], "r2": hc["r2"], "mae_percentage_points": hc["mae_pp"]},
        "mean_palette_qc_pct_60": round(float(np.mean([r["qc"]["palette_qc_pct_60"] for r in rows])), 2),
        "total_cost_usd": round(float(sum(r["telemetry"]["cost_usd"] for r in rows)), 4),
    }


class WheatGwfssAdapter(DatasetAdapter):
    def download_raw(
        self,
        spec: DatasetSpec,
        raw_dir: Path,
        dry_run: bool = False,
        force: bool = False,
        populus_source_dir: Path | None = None,
    ) -> dict[str, Any]:
        test_offs = [int(x) for x in spec.sampling["test_offsets"].split(",")]
        ex_offs = [int(x) for x in spec.sampling["exemplar_offsets"].split(",")]
        if dry_run:
            return {"status": "dry_run", "raw_dir": str(raw_dir), "test_offsets": test_offs, "exemplar_offsets": ex_offs}

        (raw_dir / "images").mkdir(parents=True, exist_ok=True)
        (raw_dir / "masks").mkdir(parents=True, exist_ok=True)
        base_url = spec.source_urls["primary"]
        entries: list[dict[str, Any]] = []
        for role, offs in (("test", test_offs), ("exemplar", ex_offs)):
            for off in offs:
                stem = f"gwfss_{off:04d}"
                img_p = raw_dir / "images" / f"{stem}.png"
                msk_p = raw_dir / "masks" / f"{stem}.png"
                if force or not (img_p.is_file() and msk_p.is_file()):
                    payload = _fetch_hf_json(
                        f"{base_url}?dataset=GlobalWheat%2FGWFSS_v1.0&config=default&split=labelled&offset={off}&length=1"
                    )
                    row = (payload.get("rows") or [{}])[0].get("row")
                    if not row:
                        raise RuntimeError(f"Empty HF row for GWFSS offset={off}")
                    img_p.write_bytes(_download_url_bytes(row["image"]["src"]))
                    msk_p.write_bytes(_download_url_bytes(row["mask"]["src"]))
                entries.append({"stem": stem, "offset": off, "role": role, "raw_image": f"images/{stem}.png", "raw_mask": f"masks/{stem}.png"})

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
        for sub in ("images", "masks_cls", "masks_vis"):
            (prep_dir / sub).mkdir(parents=True, exist_ok=True)

        vis_palette = palette_bgr_from_spec(spec).astype(np.uint8)
        records: list[dict[str, Any]] = []
        for ent in raw_man["entries"]:
            stem = ent["stem"]
            img_bgr = cv2.imread(str(raw_dir / ent["raw_image"]), cv2.IMREAD_COLOR)
            mask_bgr = cv2.imread(str(raw_dir / ent["raw_mask"]), cv2.IMREAD_COLOR)
            if img_bgr is None or mask_bgr is None:
                raise RuntimeError(f"Failed decoding raw GWFSS files for {stem}")

            diff = mask_bgr[:, :, None, :].astype(np.int32) - GWFSS_RAW_PALETTE_BGR[None, None, :, :]
            dist2 = np.sum(diff * diff, axis=3)
            cls_map = np.argmin(dist2, axis=2).astype(np.uint8)
            gt_qc40 = float(np.mean(np.sqrt(np.min(dist2, axis=2)) < 40.0) * 100.0)
            vis_bgr = vis_palette[cls_map]

            cv2.imwrite(str(prep_dir / "images" / f"{stem}.png"), img_bgr)
            cv2.imwrite(str(prep_dir / "masks_cls" / f"{stem}.png"), cls_map)
            cv2.imwrite(str(prep_dir / "masks_vis" / f"{stem}.png"), vis_bgr)

            pcts = {cname: round(float((cls_map == cid).mean() * 100.0), 2) for cid, cname in enumerate(CLASS_NAMES)}
            records.append({
                "offset": int(ent["offset"]),
                "stem": stem,
                "role": ent["role"],
                "width": int(img_bgr.shape[1]),
                "height": int(img_bgr.shape[0]),
                "gt_mask_palette_qc_40": round(gt_qc40, 2),
                "class_pcts": pcts,
                "image_path": f"images/{stem}.png",
                "mask_cls_path": f"masks_cls/{stem}.png",
                "mask_vis_path": f"masks_vis/{stem}.png",
            })

        manifest = {
            "dataset": spec.title,
            "split": "labelled",
            "test_offsets": [r["offset"] for r in records if r["role"] == "test"],
            "exemplar_offsets": [r["offset"] for r in records if r["role"] == "exemplar"],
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
                "GWFSS v1.0 Sanity Sheet — 10 Test Wheat Canopies + 2 Disjoint Exemplars\n"
                "GT Mask Palette: Black=#000000 BG | Yellow=#FFFF00 Head | Blue=#0000FF Stem | Green=#00FF00 Leaf",
                lambda rec, tag: (
                    f"{tag} {rec['stem']} ({rec['width']}x{rec['height']})",
                    f"Head={rec['class_pcts']['head']:.1f}% Stem={rec['class_pcts']['stem']:.1f}% Leaf={rec['class_pcts']['leaf']:.1f}%",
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
        test_stems = manifest.get("test_stems") or [f"gwfss_{o:04d}" for o in manifest["test_offsets"]]
        ex_stems = manifest.get("exemplar_stems") or [f"gwfss_{o:04d}" for o in manifest["exemplar_offsets"]]
        palette_bgr = palette_bgr_from_spec(spec)
        if dry_run:
            return {"status": "dry_run", "n_test": len(test_stems), "arms": sorted(arms)}

        assert client is not None
        snap_before = client.fetch_key_usage_snapshot()
        all_rows, zero_rows, zero_cms = [], [], []

        for idx, stem in enumerate(test_stems):
            rec = rec_by_stem[stem]
            img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
            gt_cls = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_cls_path"])), cv2.IMREAD_UNCHANGED)
            out_bgr, telem = client.generate_segmentation_image(
                [{"type": "text", "text": spec.prompts["zero_shot"]}, {"type": "image_url", "image_url": {"url": encode_image_data_uri(img_bgr, is_mask=False)}}],
                cache_path=out_dir / "zero_shot" / f"{stem}_raw.jpg",
                model_id=model_id,
                aspect_ratio=spec.aspect_ratio,
                image_size=spec.image_size,
                force=force,
            )
            pred_cls, qc = decode_nearest_palette(out_bgr, palette_bgr, target_hw=img_bgr.shape[:2], include_qc90=True)
            (out_dir / "zero_shot").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / "zero_shot" / f"{stem}_cls.png"), pred_cls)
            cv2.imwrite(str(out_dir / "zero_shot" / f"{stem}_vis.png"), palette_bgr.astype(np.uint8)[pred_cls])

            metrics, cm = _eval_image(pred_cls, gt_cls)
            row = {"arm": "zero_shot", "offset": rec["offset"], "stem": stem, "telemetry": telem, "qc": qc, "metrics": metrics}
            zero_rows.append(row)
            zero_cms.append(cm)
            if "zero_shot" in arms:
                all_rows.append(row)
            if idx == 1 and any(r["qc"]["palette_qc_pct_60"] < 80.0 for r in zero_rows):
                raise RuntimeError("Early QC failed on wheat_gwfss")

        two_targets = select_lowest_and_median(zero_rows, "head_iou")
        two_rows, two_cms = [], []
        if "two_shot" in arms:
            (out_dir / "two_shot").mkdir(parents=True, exist_ok=True)
            ex_pairs = []
            for es in ex_stems:
                er = rec_by_stem[es]
                ex_pairs.append((
                    es,
                    encode_image_data_uri(cv2.imread(str(resolve_rel_path(prep_dir, er["image_path"]))), is_mask=False),
                    encode_image_data_uri(cv2.imread(str(resolve_rel_path(prep_dir, er["mask_vis_path"]))), is_mask=True),
                ))
            for base_r in two_targets:
                stem = base_r["stem"]
                rec = rec_by_stem[stem]
                img_bgr = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
                gt_cls = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_cls_path"])), cv2.IMREAD_UNCHANGED)
                content: list[dict[str, Any]] = [{"type": "text", "text": spec.prompts["two_shot_prefix"]}]
                for ei, (es, eu, ev) in enumerate(ex_pairs, 1):
                    content.append({"type": "text", "text": f"Example {ei} raw wheat canopy ({es}):"})
                    content.append({"type": "image_url", "image_url": {"url": eu}})
                    content.append({"type": "text", "text": f"Example {ei} ground-truth 4-class label map:"})
                    content.append({"type": "image_url", "image_url": {"url": ev}})
                content.append({"type": "text", "text": f"Now segment THIS wheat canopy ({stem}) using the exact same 4 colors:"})
                content.append({"type": "image_url", "image_url": {"url": encode_image_data_uri(img_bgr, is_mask=False)}})

                out_bgr, telem = client.generate_segmentation_image(
                    content,
                    cache_path=out_dir / "two_shot" / f"{stem}_raw.jpg",
                    model_id=model_id,
                    aspect_ratio=spec.aspect_ratio,
                    image_size=spec.image_size,
                    force=force,
                )
                pred_cls, qc = decode_nearest_palette(out_bgr, palette_bgr, target_hw=img_bgr.shape[:2], include_qc90=True)
                cv2.imwrite(str(out_dir / "two_shot" / f"{stem}_cls.png"), pred_cls)
                cv2.imwrite(str(out_dir / "two_shot" / f"{stem}_vis.png"), palette_bgr.astype(np.uint8)[pred_cls])
                metrics, cm = _eval_image(pred_cls, gt_cls)
                row = {"arm": "two_shot", "offset": rec["offset"], "stem": stem, "exemplars": ex_stems, "telemetry": telem, "qc": qc, "metrics": metrics}
                two_rows.append(row)
                two_cms.append(cm)
                all_rows.append(row)

        paired_idx = [zero_rows.index(t) for t in two_targets]
        snap_after = client.fetch_key_usage_snapshot()
        summary: dict[str, Any] = {
            "model_id": model_id,
            "dataset": spec.title,
            "published_baselines": baselines_to_dict(spec),
            "key_snapshot_before": snap_before,
            "key_snapshot_after": snap_after,
            "aggregate_zero_shot_all10": _aggregate(zero_rows, zero_cms),
            "two_shot_targets": [t["stem"] for t in two_targets],
            "runs": all_rows,
        }
        if two_rows:
            summary["aggregate_zero_shot_subset3"] = _aggregate([zero_rows[i] for i in paired_idx], [zero_cms[i] for i in paired_idx])
            summary["aggregate_two_shot_subset3"] = _aggregate(two_rows, two_cms)

        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        csv_rows = [
            {
                "arm": r["arm"],
                "offset": r["offset"],
                "stem": r["stem"],
                "palette_qc_60": r["qc"]["palette_qc_pct_60"],
                "mean_rgb_residual": r["qc"]["mean_rgb_residual"],
                "cost_usd": round(r["telemetry"]["cost_usd"], 4),
                "latency_s": round(r["telemetry"]["latency_s"], 2),
                "bg_iou": r["metrics"]["bg_iou"],
                "head_iou": r["metrics"]["head_iou"],
                "stem_iou": r["metrics"]["stem_iou"],
                "leaf_iou": r["metrics"]["leaf_iou"],
                "miou": r["metrics"]["miou"],
                "macc": r["metrics"]["macc"],
                "pixel_acc": r["metrics"]["pixel_acc"],
                "head_dice": r["metrics"]["head_dice"],
                "head_precision": r["metrics"]["head_precision"],
                "head_recall": r["metrics"]["head_recall"],
                "head_boundary_f1_5px": r["metrics"]["head_boundary_f1_5px"],
                "head_area_gt_pct": r["metrics"]["head_area_gt_pct"],
                "head_area_pred_pct": r["metrics"]["head_area_pred_pct"],
                "shift_dx": r["metrics"]["shift"]["best_shift_dx_px"],
                "shift_dy": r["metrics"]["shift"]["best_shift_dy_px"],
            }
            for r in all_rows
        ]
        write_csv(out_dir / "metrics_table.csv", list(csv_rows[0].keys()), csv_rows)
        return summary
