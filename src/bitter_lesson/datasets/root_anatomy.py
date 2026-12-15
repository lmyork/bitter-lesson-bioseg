"""Root Cross-Section Anatomy 9-class histology adapter (Plant Phenomics 2025, Zenodo 17726414)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..metrics import compute_confusion_matrix, decode_nearest_palette, pearson_corr, shift_diagnostic
from ..openrouter_client import OpenRouterImageClient, encode_image_data_uri
from ..registry import DatasetSpec
from .base import DatasetAdapter, baselines_to_dict, load_manifest, palette_bgr_from_spec, resolve_rel_path, save_manifest, select_lowest_and_median, write_csv, write_sanity_sheet
from .remote_zip import open_remote_zip

CLASS_NAMES = [
    "background", "cortex", "metaxylem", "stele tissue", "aerenchyma",
    "vascular bundle", "sclerenchyma", "epidermis", "endodermis",
]


def _inspect_list(zf: Any, list_entry: str, species: str, max_check: int) -> list[dict[str, Any]]:
    stems = [l.strip().replace(".png", "").replace(".npy", "") for l in zf.read(list_entry).decode().splitlines() if l.strip()]
    if len(stems) > max_check:
        idxs = np.linspace(0, len(stems) - 1, max_check, dtype=int)
        stems = [stems[int(i)] for i in idxs]
    rows = []
    for st in stems:
        arr = np.load(io.BytesIO(zf.read(f"plant_data/multiclass/masks/{st}.npy"))).astype(np.uint8)
        if not np.any(arr > 0):
            continue
        pcts = {CLASS_NAMES[c]: round(float((arr == c).mean() * 100.0), 2) for c in range(9)}
        rows.append({"orig_id": st, "species": species, "aerenchyma_pct": pcts["aerenchyma"], "n_classes": sum(1 for c in range(1, 9) if pcts[CLASS_NAMES[c]] > 0.01), "pcts": pcts})
    return rows


def _pick_balanced(cands: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    aer = [c for c in cands if c["aerenchyma_pct"] >= 0.30]
    if len(aer) >= k:
        idxs = np.linspace(0, len(aer) - 1, k, dtype=int)
        return [aer[int(i)] for i in idxs]
    rem = sorted([c for c in cands if c not in aer], key=lambda c: (-c["aerenchyma_pct"], -c["n_classes"], int(c["orig_id"]) if c["orig_id"].isdigit() else 0))
    return sorted(aer + rem[: max(0, k - len(aer))], key=lambda c: int(c["orig_id"]) if c["orig_id"].isdigit() else 0)[:k]


def _crop_and_resize_square(img_bgr: np.ndarray, mask: np.ndarray, target_size: int = 1024) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    ys, xs = np.where(mask > 0)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    rw, rh = x1 - x0, y1 - y0
    side = max(rw, rh) + 2 * max(32, round(0.08 * max(rw, rh)))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    sx0, sy0 = cx - side // 2, cy - side // 2
    sx1, sy1 = sx0 + side, sy0 + side
    H, W = img_bgr.shape[:2]
    pl, pt, pr, pb = max(0, -sx0), max(0, -sy0), max(0, sx1 - W), max(0, sy1 - H)
    crop_img = img_bgr[max(0, sy0) : min(H, sy1), max(0, sx0) : min(W, sx1)]
    crop_msk = mask[max(0, sy0) : min(H, sy1), max(0, sx0) : min(W, sx1)]
    if pl or pt or pr or pb:
        crop_img = cv2.copyMakeBorder(crop_img, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        crop_msk = cv2.copyMakeBorder(crop_msk, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)
    interp = cv2.INTER_AREA if crop_img.shape[0] > target_size else cv2.INTER_CUBIC
    return cv2.resize(crop_img, (target_size, target_size), interpolation=interp), cv2.resize(crop_msk, (target_size, target_size), interpolation=cv2.INTER_NEAREST), {"orig_w": W, "orig_h": H, "crop_side": int(side)}


def _bin_iou_dice(p: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    inter = int((p & g).sum())
    ps, gs = int(p.sum()), int(g.sum())
    u = ps + gs - inter
    return ((inter / u) if u else 0.0), ((2 * inter / (ps + gs)) if (ps + gs) else 0.0)


def _eval_anatomy(pred: np.ndarray, gt: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    cm = compute_confusion_matrix(pred, gt, 9)
    ious, dices = [], []
    per_cls = {}
    for cid, cname in enumerate(CLASS_NAMES):
        tp = int(cm[cid, cid])
        fp = int(cm[:, cid].sum() - tp)
        fn = int(cm[cid, :].sum() - tp)
        den_i, den_d = tp + fp + fn, 2 * tp + fp + fn
        if den_i > 0:
            iv, dv = tp / den_i, (2 * tp) / den_d
            ious.append(iv)
            dices.append(dv)
            per_cls[cname] = {"iou": round(iv, 4), "dice": round(dv, 4)}
        else:
            per_cls[cname] = {"iou": None, "dice": None}

    root_iou, root_dice = _bin_iou_dice(pred > 0, gt > 0)
    k15 = np.ones((15, 15), np.uint8)
    closed_root_iou, closed_root_dice = _bin_iou_dice(
        cv2.morphologyEx((pred > 0).astype(np.uint8), cv2.MORPH_CLOSE, k15) > 0,
        cv2.morphologyEx((gt > 0).astype(np.uint8), cv2.MORPH_CLOSE, k15) > 0,
    )
    lum = gt > 0
    lumen_8cls_acc = float(np.mean(pred[lum] == gt[lum])) if np.any(lum) else 0.0
    lum_ious = []
    for cid in range(1, 9):
        pg, gg = pred[lum] == cid, gt[lum] == cid
        den = int((pg | gg).sum())
        if den > 0 and int(gg.sum()) > 0:
            lum_ious.append(int((pg & gg).sum()) / den)
    lumen_8cls_miou = float(np.mean(lum_ious)) if lum_ious else 0.0

    p_stele, g_stele = np.isin(pred, [2, 3, 5]), np.isin(gt, [2, 3, 5])
    stele_iou, stele_dice = _bin_iou_dice(p_stele, g_stele)
    p_root_px, g_root_px = max(1, int((pred > 0).sum())), max(1, int((gt > 0).sum()))
    p_ctx_z, g_ctx_z = max(1, int(((pred == 1) | (pred == 4)).sum())), max(1, int(((gt == 1) | (gt == 4)).sum()))

    return {
        "miou_9cls": round(float(np.mean(ious)), 4),
        "mdice_9cls": round(float(np.mean(dices)), 4),
        "root_iou": round(root_iou, 4),
        "root_dice": round(root_dice, 4),
        "closed_root_iou": round(closed_root_iou, 4),
        "closed_root_dice": round(closed_root_dice, 4),
        "lumen_8cls_acc": round(lumen_8cls_acc, 4),
        "lumen_8cls_miou": round(lumen_8cls_miou, 4),
        "full_stele_iou": round(stele_iou, 4),
        "full_stele_dice": round(stele_dice, 4),
        "per_class": per_cls,
        "traits": {
            "gt_stele_frac_of_root_pct": round(float(g_stele.sum() / g_root_px * 100.0), 2),
            "pred_stele_frac_of_root_pct": round(float(p_stele.sum() / p_root_px * 100.0), 2),
            "gt_aer_frac_of_cortex_pct": round(float((gt == 4).sum() / g_ctx_z * 100.0), 2),
            "pred_aer_frac_of_cortex_pct": round(float((pred == 4).sum() / p_ctx_z * 100.0), 2),
            "gt_mx_pct": round(float((gt == 2).mean() * 100.0), 3),
            "pred_mx_pct": round(float((pred == 2).mean() * 100.0), 3),
        },
        "shift": shift_diagnostic(pred > 0, gt > 0, max_shift=8, downsample_hw=(512, 512)),
    }, cm


def _aggregate(rows: list[dict[str, Any]], cms: list[np.ndarray]) -> dict[str, Any]:
    total_cm = np.sum(cms, axis=0)
    pooled_cls, p_ious, p_dices = {}, [], []
    for cid, cname in enumerate(CLASS_NAMES):
        tp = int(total_cm[cid, cid])
        fp = int(total_cm[:, cid].sum() - tp)
        fn = int(total_cm[cid, :].sum() - tp)
        den_i, den_d = tp + fp + fn, 2 * tp + fp + fn
        iv = round(tp / den_i, 4) if den_i else None
        dv = round(2 * tp / den_d, 4) if den_d else None
        pooled_cls[cname] = {"iou": iv, "dice": dv}
        if iv is not None and dv is not None:
            p_ious.append(iv)
            p_dices.append(dv)

    by_species = {}
    for sp in sorted({r["species"] for r in rows}):
        sub = [r for r in rows if r["species"] == sp]
        by_species[sp] = {
            "n": len(sub),
            "miou_9cls_mean": round(float(np.mean([r["metrics"]["miou_9cls"] for r in sub])), 4),
            "mdice_9cls_mean": round(float(np.mean([r["metrics"]["mdice_9cls"] for r in sub])), 4),
            "root_iou_mean": round(float(np.mean([r["metrics"]["root_iou"] for r in sub])), 4),
            "closed_root_iou_mean": round(float(np.mean([r["metrics"]["closed_root_iou"] for r in sub])), 4),
            "lumen_8cls_acc_mean": round(float(np.mean([r["metrics"]["lumen_8cls_acc"] for r in sub])), 4),
            "full_stele_iou_mean": round(float(np.mean([r["metrics"]["full_stele_iou"] for r in sub])), 4),
        }

    def corr_pair(gk: str, pk: str) -> dict[str, Any]:
        return pearson_corr(
            np.array([r["metrics"]["traits"][gk] for r in rows], dtype=np.float64),
            np.array([r["metrics"]["traits"][pk] for r in rows], dtype=np.float64),
        )

    return {
        "n_images": len(rows),
        "macro_mean": {
            k: round(float(np.mean([r["metrics"][k] for r in rows])), 4)
            for k in ["miou_9cls", "mdice_9cls", "root_iou", "root_dice", "closed_root_iou", "closed_root_dice", "lumen_8cls_acc", "lumen_8cls_miou", "full_stele_iou", "full_stele_dice"]
        },
        "pooled": {"miou_9cls": round(float(np.mean(p_ious)), 4), "mdice_9cls": round(float(np.mean(p_dices)), 4), "per_class": pooled_cls},
        "by_species": by_species,
        "trait_correlations": {
            "stele_frac_of_root": corr_pair("gt_stele_frac_of_root_pct", "pred_stele_frac_of_root_pct"),
            "aerenchyma_frac_of_cortex": corr_pair("gt_aer_frac_of_cortex_pct", "pred_aer_frac_of_cortex_pct"),
            "metaxylem_area_pct": corr_pair("gt_mx_pct", "pred_mx_pct"),
        },
        "mean_palette_qc_60": round(float(np.mean([r["qc"]["palette_qc_pct_60"] for r in rows])), 2),
        "total_cost_usd": round(float(sum(r["telemetry"]["cost_usd"] for r in rows)), 4),
    }


class RootAnatomyAdapter(DatasetAdapter):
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
        (raw_dir / "masks_npy").mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []
        with open_remote_zip(spec.source_urls["primary"]) as zf:
            sel_test = _pick_balanced(_inspect_list(zf, "plant_data/test_millet.txt", "PearlMillet", 8), 5) + _pick_balanced(_inspect_list(zf, "plant_data/test_sorghum.txt", "Sorghum", 8), 5)
            tr_m = _inspect_list(zf, "plant_data/train_millet.txt", "PearlMillet", 4)
            tr_s = _inspect_list(zf, "plant_data/train_sorghum.txt", "Sorghum", 4)
            ex_m = max(tr_m, key=lambda c: (c["aerenchyma_pct"] > 0.4, c["n_classes"], c["pcts"]["metaxylem"]))
            ex_s = max(tr_s, key=lambda c: (c["aerenchyma_pct"] > 0.2, c["n_classes"], c["pcts"]["metaxylem"]))

            todo = [("test", i + 1, item) for i, item in enumerate(sel_test)] + [("exemplar", 1, ex_m), ("exemplar", 2, ex_s)]
            for role, idx_num, item in todo:
                oid = item["orig_id"]
                sp_short = "millet" if "Millet" in item["species"] else "sorghum"
                prefix = "ex" if role == "exemplar" else "root"
                stem = f"{prefix}_{idx_num:02d}_{sp_short}_{oid}"
                ip = raw_dir / "images" / f"{stem}.png"
                mp = raw_dir / "masks_npy" / f"{stem}.npy"
                if force or not (ip.is_file() and mp.is_file()):
                    ip.write_bytes(zf.read(f"plant_data/multiclass/images/{oid}.png"))
                    mp.write_bytes(zf.read(f"plant_data/multiclass/masks/{oid}.npy"))
                entries.append({"stem": stem, "role": role, "species": item["species"], "orig_id": oid, "raw_img": f"images/{ip.name}", "raw_npy": f"masks_npy/{mp.name}"})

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
        pal_u8 = palette_bgr_from_spec(spec).astype(np.uint8)
        records: list[dict[str, Any]] = []

        for ent in raw_man["entries"]:
            stem = ent["stem"]
            img_bgr = cv2.imread(str(raw_dir / ent["raw_img"]), cv2.IMREAD_COLOR)
            msk = np.load(str(raw_dir / ent["raw_npy"])).astype(np.uint8)
            img_sq, msk_sq, cinfo = _crop_and_resize_square(img_bgr, msk, 1024)
            vis_sq = pal_u8[msk_sq]
            cv2.imwrite(str(prep_dir / "images" / f"{stem}.png"), img_sq)
            cv2.imwrite(str(prep_dir / "masks_cls" / f"{stem}.png"), msk_sq)
            cv2.imwrite(str(prep_dir / "masks_vis" / f"{stem}.png"), vis_sq)
            pcts = {CLASS_NAMES[c]: round(float((msk_sq == c).mean() * 100.0), 2) for c in range(9)}
            records.append({
                "stem": stem, "role": ent["role"], "species": ent["species"], "orig_id": ent["orig_id"],
                "width": 1024, "height": 1024, "crop_info": cinfo, "class_pcts": pcts,
                "image_path": f"images/{stem}.png",
                "mask_cls_path": f"masks_cls/{stem}.png",
                "mask_vis_path": f"masks_vis/{stem}.png",
            })

        manifest = {
            "dataset": spec.title,
            "class_names": CLASS_NAMES,
            "palette_hex": [c.hex_color for c in spec.palette],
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
                "Root Cross-Section Anatomy Sanity Sheet (Plant Phenomics 2025, Zenodo 17726414)\n"
                "5 Pearl Millet + 5 Sorghum Test Sections & 2 Disjoint Train Exemplars (9 Classes)",
                lambda rec, tag: (
                    f"{tag} {rec['species']} (id={rec['orig_id']}, 1024px)",
                    f"Ctx={rec['class_pcts']['cortex']:.1f}% Stele={rec['class_pcts']['stele tissue']:.1f}% Aer={rec['class_pcts']['aerenchyma']:.1f}%",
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
            pred_cls, qc = decode_nearest_palette(out_bgr, palette_bgr, target_hw=(1024, 1024))
            (out_dir / "zero_shot").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / "zero_shot" / f"{stem}_cls.png"), pred_cls)
            cv2.imwrite(str(out_dir / "zero_shot" / f"{stem}_vis.png"), palette_bgr.astype(np.uint8)[pred_cls])
            metrics, cm = _eval_anatomy(pred_cls, gt_cls)
            row = {"arm": "zero_shot", "stem": stem, "species": rec["species"], "telemetry": telem, "qc": qc, "metrics": metrics}
            zero_rows.append(row)
            zero_cms.append(cm)
            if "zero_shot" in arms:
                all_rows.append(row)
            if idx == 1 and any(r["qc"]["palette_qc_pct_60"] < 80.0 or r["metrics"]["closed_root_iou"] < 0.80 or r["metrics"]["root_iou"] < 0.45 for r in zero_rows):
                raise RuntimeError("Early QC failed on root_anatomy")

        two_targets = select_lowest_and_median(zero_rows, "miou_9cls")
        two_rows, two_cms = [], []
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
                gt_cls = cv2.imread(str(resolve_rel_path(prep_dir, rec["mask_cls_path"])), cv2.IMREAD_UNCHANGED)
                content: list[dict[str, Any]] = [{"type": "text", "text": spec.prompts["two_shot_prefix"]}]
                for ei, (es, esp, eu, ev) in enumerate(ex_pairs, 1):
                    content.append({"type": "text", "text": f"Example {ei} {esp} cross-section ({es}):"})
                    content.append({"type": "image_url", "image_url": {"url": eu}})
                    content.append({"type": "text", "text": f"Example {ei} GT 9-class histology mask:"})
                    content.append({"type": "image_url", "image_url": {"url": ev}})
                content.append({"type": "text", "text": f"Now segment THIS {rec['species']} cross-section ({stem}) using the exact 9 colors:"})
                content.append({"type": "image_url", "image_url": {"url": encode_image_data_uri(img_bgr, is_mask=False)}})

                out_bgr, telem = client.generate_segmentation_image(
                    content,
                    cache_path=out_dir / "two_shot" / f"{stem}_raw.jpg",
                    model_id=model_id,
                    aspect_ratio=spec.aspect_ratio,
                    image_size=spec.image_size,
                    force=force,
                )
                pred_cls, qc = decode_nearest_palette(out_bgr, palette_bgr, target_hw=(1024, 1024))
                cv2.imwrite(str(out_dir / "two_shot" / f"{stem}_cls.png"), pred_cls)
                cv2.imwrite(str(out_dir / "two_shot" / f"{stem}_vis.png"), palette_bgr.astype(np.uint8)[pred_cls])
                metrics, cm = _eval_anatomy(pred_cls, gt_cls)
                row = {"arm": "two_shot", "stem": stem, "species": rec["species"], "exemplars": ex_stems, "telemetry": telem, "qc": qc, "metrics": metrics}
                two_rows.append(row)
                two_cms.append(cm)
                all_rows.append(row)

        sub0_idx = [zero_rows.index(t) for t in two_targets]
        snap_after = client.fetch_key_usage_snapshot()
        summary = {
            "model_id": model_id,
            "dataset": spec.title,
            "published_baselines": baselines_to_dict(spec),
            "key_snapshot_before": snap_before,
            "key_snapshot_after": snap_after,
            "aggregate_zero_shot_all10": _aggregate(zero_rows, zero_cms),
            "aggregate_zero_shot_subset3": _aggregate([zero_rows[i] for i in sub0_idx], [zero_cms[i] for i in sub0_idx]),
            "aggregate_two_shot_subset3": _aggregate(two_rows, two_cms) if two_rows else {},
            "two_shot_targets": [t["stem"] for t in two_targets],
            "runs": all_rows,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        csv_rows = [
            {
                "arm": r["arm"], "stem": r["stem"], "species": r["species"], "palette_qc_60": r["qc"]["palette_qc_pct_60"],
                "cost_usd": round(r["telemetry"]["cost_usd"], 4), "latency_s": round(r["telemetry"]["latency_s"], 2),
                "miou_9cls": r["metrics"]["miou_9cls"], "mdice_9cls": r["metrics"]["mdice_9cls"],
                "root_iou": r["metrics"]["root_iou"], "closed_root_iou": r["metrics"]["closed_root_iou"],
                "lumen_8cls_acc": r["metrics"]["lumen_8cls_acc"], "lumen_8cls_miou": r["metrics"]["lumen_8cls_miou"],
                "full_stele_iou": r["metrics"]["full_stele_iou"],
                "cortex_iou": r["metrics"]["per_class"]["cortex"]["iou"], "metaxylem_iou": r["metrics"]["per_class"]["metaxylem"]["iou"],
                "stele_tissue_iou": r["metrics"]["per_class"]["stele tissue"]["iou"], "aerenchyma_iou": r["metrics"]["per_class"]["aerenchyma"]["iou"],
                "vascular_iou": r["metrics"]["per_class"]["vascular bundle"]["iou"], "sclerenchyma_iou": r["metrics"]["per_class"]["sclerenchyma"]["iou"],
                "epidermis_iou": r["metrics"]["per_class"]["epidermis"]["iou"], "endodermis_iou": r["metrics"]["per_class"]["endodermis"]["iou"],
            }
            for r in all_rows
        ]
        write_csv(out_dir / "metrics_table.csv", list(csv_rows[0].keys()), csv_rows)
        return summary
