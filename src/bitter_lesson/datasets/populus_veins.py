"""Populus trichocarpa leaf venation & blade adapter (Lagergren & York 2023)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..metrics import boundary_f1, decode_nearest_palette, pad_to_aspect, shift_diagnostic, unpad_roi
from ..openrouter_client import OpenRouterImageClient, encode_image_data_uri
from ..registry import DatasetSpec
from .base import DatasetAdapter, baselines_to_dict, load_manifest, palette_bgr_from_spec, resolve_rel_path, save_manifest, write_csv, write_sanity_sheet

STEMS_ALL = [
    "C_1_14_18_bot",
    "C_1_8_1_bot",
    "C_1_21_27_bot",
    "C_1_29_24_bot",
    "C_1_4_19_bot",
    "C_1_7_2_bot",
    "C_1_8_12_bot",
    "C_2_26_51_bot",
]
VAL_STEMS = ["C_1_14_18_bot", "C_1_8_1_bot"]
EXEMPLAR_STEMS = ["C_1_21_27_bot", "C_1_4_19_bot"]
TILED_STEM = "C_1_14_18_bot"


def detect_leaf_roi(img_bgr: np.ndarray, pad: int = 80) -> tuple[int, int, int, int]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    sat = np.max(img_bgr, axis=2).astype(np.int16) - np.min(img_bgr, axis=2).astype(np.int16)
    fg = ((gray < 210) | (sat > 22)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    H, W = img_bgr.shape[:2]
    keep = np.zeros_like(fg)
    for idx in range(1, num):
        if stats[idx, cv2.CC_STAT_AREA] > 25000:
            keep[lbl == idx] = 1
    ys, xs = np.where(keep > 0)
    return (
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(W, int(xs.max()) + pad + 1),
        min(H, int(ys.max()) + pad + 1),
    )


def _load_bin(path: Path) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(f"Failed loading binary mask at {path}")
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr > 128


def _eval_fullres(
    full_cls: np.ndarray,
    gt_vein_path: Path,
    leaf_ref_path: Path,
) -> dict[str, Any]:
    gt_vein = _load_bin(gt_vein_path)
    leaf_ref = _load_bin(leaf_ref_path)
    pred_vein = full_cls == 2
    pred_leaf = full_cls >= 1

    inter = int((pred_vein & gt_vein).sum())
    union = int((pred_vein | gt_vein).sum())
    p_sum = int(pred_vein.sum())
    g_sum = int(gt_vein.sum())

    leaf_ref_pet = leaf_ref | gt_vein
    leaf_i = int((pred_leaf & leaf_ref).sum())
    leaf_u = int((pred_leaf | leaf_ref).sum())
    leaf_pi = int((pred_leaf & leaf_ref_pet).sum())
    leaf_pu = int((pred_leaf | leaf_ref_pet).sum())

    cc_pred = int(cv2.connectedComponents(pred_vein.astype(np.uint8), connectivity=8)[0] - 1)
    cc_gt = int(cv2.connectedComponents(gt_vein.astype(np.uint8), connectivity=8)[0] - 1)
    pred_dens = float(p_sum) / float(max(1, int((pred_leaf | pred_vein).sum()))) * 100.0
    gt_dens = float(g_sum) / float(max(1, int((leaf_ref | gt_vein).sum()))) * 100.0

    ys, xs = np.where(leaf_ref | gt_vein)
    y0, y1 = max(0, int(ys.min()) - 40), min(gt_vein.shape[0], int(ys.max()) + 40)
    x0, x1 = max(0, int(xs.min()) - 40), min(gt_vein.shape[1], int(xs.max()) + 40)
    sh = shift_diagnostic(pred_vein[y0:y1, x0:x1], gt_vein[y0:y1, x0:x1], max_shift=8, downsample_hw=((x1 - x0) // 2, (y1 - y0) // 2))

    return {
        "vein_iou": inter / union if union else 0.0,
        "vein_dice": (2.0 * inter / (p_sum + g_sum)) if (p_sum + g_sum) else 0.0,
        "vein_precision": inter / p_sum if p_sum else 0.0,
        "vein_recall": inter / g_sum if g_sum else 0.0,
        "vein_bf3": boundary_f1(pred_vein, gt_vein, 3),
        "vein_bf5": boundary_f1(pred_vein, gt_vein, 5),
        "vein_cc_pred": cc_pred,
        "vein_cc_gt": cc_gt,
        "vein_density_pred_pct": pred_dens,
        "vein_density_gt_pct": gt_dens,
        "leaf_iou_vs_tracer": leaf_i / leaf_u if leaf_u else 0.0,
        "leaf_iou_with_petiole": leaf_pi / leaf_pu if leaf_pu else 0.0,
        "pred_vein_px": p_sum,
        "gt_vein_px": g_sum,
        "shift": {"best_shift_dx_px": sh["best_shift_dx_px"], "best_shift_dy_px": sh["best_shift_dy_px"], "iou_gain_2x": sh["iou_gain"]},
    }


def _decode_unpad(out_bgr: np.ndarray, pad_info: dict[str, int], palette_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    roi_out = unpad_roi(out_bgr, pad_info)
    return decode_nearest_palette(roi_out, palette_bgr, target_hw=(pad_info["h"], pad_info["w"]), include_qc90=True)


class PopulusVeinsAdapter(DatasetAdapter):
    def download_raw(
        self,
        spec: DatasetSpec,
        raw_dir: Path,
        dry_run: bool = False,
        force: bool = False,
        populus_source_dir: Path | None = None,
    ) -> dict[str, Any]:
        req_subdirs = ("images", "vein_masks", "leaf_preds")
        if dry_run:
            present = all((raw_dir / sd).is_dir() for sd in req_subdirs)
            return {
                "status": "dry_run",
                "raw_dir": str(raw_dir),
                "already_present": present,
                "portal_url": spec.source_urls.get("primary"),
                "n_stems": len(STEMS_ALL),
            }

        raw_dir.mkdir(parents=True, exist_ok=True)
        if populus_source_dir is not None:
            src_root = populus_source_dir.expanduser().resolve()
            if not all((src_root / sd).is_dir() for sd in req_subdirs):
                raise FileNotFoundError(
                    f"--populus-source-dir {src_root} must contain subdirectories {req_subdirs}"
                )
            for sub in ("images", "vein_masks", "leaf_preds", "leaf_masks", "vein_bce_preds", "vein_fl_preds"):
                sdir = src_root / sub
                if sdir.is_dir():
                    ddir = raw_dir / sub
                    ddir.mkdir(parents=True, exist_ok=True)
                    for f in sdir.iterdir():
                        if f.is_file() and (force or not (ddir / f.name).exists()):
                            shutil.copy2(f, ddir / f.name)

        missing = []
        for st in STEMS_ALL:
            if not (raw_dir / "images" / f"{st}.jpeg").is_file():
                missing.append(f"images/{st}.jpeg")
            if not (raw_dir / "vein_masks" / f"{st}.png").is_file():
                missing.append(f"vein_masks/{st}.png")
            if not (raw_dir / "leaf_preds" / f"{st}.png").is_file():
                missing.append(f"leaf_preds/{st}.png")

        if missing:
            raise FileNotFoundError(
                f"Populus dataset requires manual download from ORNL Constellation ({spec.source_urls.get('primary')}) "
                f"and extraction via --populus-source-dir <path>. Missing files in {raw_dir}: {missing[:4]}"
            )

        raw_manifest = {
            "dataset": spec.title,
            "doi": spec.citation.get("dataset_doi"),
            "stems": STEMS_ALL,
            "val_stems": VAL_STEMS,
            "exemplar_stems": EXEMPLAR_STEMS,
        }
        (raw_dir / "raw_manifest.json").write_text(json.dumps(raw_manifest, indent=2) + "\n", encoding="utf-8")
        return {"status": "ok", "raw_dir": str(raw_dir), "n_stems": len(STEMS_ALL)}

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
            return {"status": "dry_run", "prep_dir": str(prep_dir), "stems": STEMS_ALL}

        for sub in ("images", "vein_masks", "leaf_preds", "masks_vis"):
            (prep_dir / sub).mkdir(parents=True, exist_ok=True)

        records: list[dict[str, Any]] = []
        for st in STEMS_ALL:
            for sub, ext in (("images", ".jpeg"), ("vein_masks", ".png"), ("leaf_preds", ".png")):
                src = raw_dir / sub / f"{st}{ext}"
                dst = prep_dir / sub / f"{st}{ext}"
                if not src.is_file() and dst.is_file():
                    continue
                if not src.is_file():
                    raise FileNotFoundError(f"Missing {src}; run scripts/01_download_datasets.py --dataset populus_veins first.")
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)

            im_p = prep_dir / "images" / f"{st}.jpeg"
            vm_p = prep_dir / "vein_masks" / f"{st}.png"
            lp_p = prep_dir / "leaf_preds" / f"{st}.png"
            im = cv2.imread(str(im_p), cv2.IMREAD_COLOR)
            H, W = im.shape[:2]
            roi = list(detect_leaf_roi(im))
            lp = _load_bin(lp_p)
            vm = _load_bin(vm_p)
            vis_bgr = np.zeros((H, W, 3), dtype=np.uint8)
            vis_bgr[lp] = (0, 255, 0)
            vis_bgr[vm] = (0, 0, 255)
            vis_p = prep_dir / "masks_vis" / f"{st}.png"
            cv2.imwrite(str(vis_p), vis_bgr)

            x0, y0, x1, y1 = roi
            roi_vis = cv2.resize(vis_bgr[y0:y1, x0:x1], (600, round(600 * (y1 - y0) / max(1, (x1 - x0)))))
            roi_im = cv2.resize(im[y0:y1, x0:x1], (roi_vis.shape[1], roi_vis.shape[0]))
            preview_dir = prep_dir / "preview_rois"
            preview_dir.mkdir(exist_ok=True)
            cv2.imwrite(str(preview_dir / f"{st}_img.jpg"), roi_im)
            cv2.imwrite(str(preview_dir / f"{st}_vis.png"), roi_vis)

            records.append(
                {
                    "stem": st,
                    "role": "test",
                    "split": "VAL" if st in VAL_STEMS else "TRAIN",
                    "is_exemplar_for_2shot": st in EXEMPLAR_STEMS,
                    "width": int(W),
                    "height": int(H),
                    "roi_xyxy": roi,
                    "gt_vein_pct_of_leaf": round(float(vm.sum()) / float(max(1, (lp | vm).sum())) * 100.0, 2),
                    "image_path": f"images/{st}.jpeg",
                    "vein_mask_path": f"vein_masks/{st}.png",
                    "leaf_pred_path": f"leaf_preds/{st}.png",
                    "mask_vis_path": f"masks_vis/{st}.png",
                    "preview_img_path": f"preview_rois/{st}_img.jpg",
                    "preview_vis_path": f"preview_rois/{st}_vis.png",
                }
            )

        manifest = {
            "dataset": spec.title,
            "doi": spec.citation.get("dataset_doi"),
            "test_stems": STEMS_ALL,
            "val_stems": VAL_STEMS,
            "exemplar_stems": EXEMPLAR_STEMS,
            "tiled_test_stem": TILED_STEM,
            "records": records,
        }
        save_manifest(prep_dir, manifest)

        sanity_path = figures_dir / "sanity_sheet.png"
        if not skip_sanity_sheet:
            write_sanity_sheet(
                records,
                prep_dir,
                sanity_path,
                "Populus trichocarpa Leaf Venation Sanity Sheet (8 GT Scans, ROI Cropped)\n"
                "GT Palette: #000000 Background | #00FF00 Lamina | #FF0000 Leaf Veins",
                lambda rec, tag: (
                    f"{rec['stem']} ({rec['split']})",
                    f"Vein={rec['gt_vein_pct_of_leaf']:.2f}% of leaf",
                ),
                img_key="preview_img_path",
                vis_key="preview_vis_path",
            )
        return {"status": "ok", "prep_dir": str(prep_dir), "n_records": len(records), "sanity_sheet": str(sanity_path)}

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
        palette_bgr = palette_bgr_from_spec(spec)
        if dry_run:
            return {"status": "dry_run", "n_test": len(STEMS_ALL), "arms": sorted(arms)}

        assert client is not None
        snap_before = client.fetch_key_usage_snapshot()
        runs: list[dict[str, Any]] = []

        if "zero_shot" in arms:
            (out_dir / "zero_shot").mkdir(parents=True, exist_ok=True)
            for idx, stem in enumerate(STEMS_ALL):
                rec = rec_by_stem[stem]
                im_p = resolve_rel_path(prep_dir, rec["image_path"])
                vm_p = resolve_rel_path(prep_dir, rec["vein_mask_path"])
                lp_p = resolve_rel_path(prep_dir, rec["leaf_pred_path"])
                im = cv2.imread(str(im_p), cv2.IMREAD_COLOR)
                H, W = im.shape[:2]
                x0, y0, x1, y1 = rec["roi_xyxy"]
                crop = im[y0:y1, x0:x1]
                padded, pinfo = pad_to_aspect(crop, spec.aspect_ratio, (255, 255, 255))
                uri = encode_image_data_uri(padded, is_mask=False, max_dim=2400)

                raw_out_p = out_dir / "zero_shot" / f"{stem}_raw.jpg"
                out_bgr, telem = client.generate_segmentation_image(
                    [{"type": "text", "text": spec.prompts["zero_shot"]}, {"type": "image_url", "image_url": {"url": uri}}],
                    cache_path=raw_out_p,
                    model_id=model_id,
                    aspect_ratio=spec.aspect_ratio,
                    image_size=spec.image_size,
                    force=force,
                )
                cls_roi, qc = _decode_unpad(out_bgr, pinfo, palette_bgr)
                full_cls = np.zeros((H, W), dtype=np.uint8)
                full_cls[y0:y1, x0:x1] = cls_roi
                cv2.imwrite(str(out_dir / "zero_shot" / f"{stem}_vein.png"), ((full_cls == 2).astype(np.uint8) * 255))
                cv2.imwrite(str(out_dir / "zero_shot" / f"{stem}_cls.png"), palette_bgr[full_cls].astype(np.uint8))

                metrics = _eval_fullres(full_cls, vm_p, lp_p)
                runs.append({"arm": "zero_shot", "stem": stem, "split": rec["split"], "roi": [x0, y0, x1, y1], "telemetry": telem, "qc": qc, "metrics": metrics})
                if idx == 1 and float(np.mean([r["qc"]["palette_qc_pct_60"] for r in runs])) < 80.0:
                    raise RuntimeError("Early QC failed on Populus zero_shot")

        if "two_shot" in arms:
            (out_dir / "two_shot").mkdir(parents=True, exist_ok=True)
            ex_uris: list[tuple[str, str, str]] = []
            for estem in EXEMPLAR_STEMS:
                erec = rec_by_stem[estem]
                ex_im = cv2.imread(str(resolve_rel_path(prep_dir, erec["image_path"])), cv2.IMREAD_COLOR)
                ex0, ey0, ex1, ey1 = erec["roi_xyxy"]
                elp = _load_bin(resolve_rel_path(prep_dir, erec["leaf_pred_path"]))
                evm = _load_bin(resolve_rel_path(prep_dir, erec["vein_mask_path"]))
                gt_bgr = np.zeros_like(ex_im)
                gt_bgr[elp] = (0, 255, 0)
                gt_bgr[evm] = (0, 0, 255)
                raw_pad, _ = pad_to_aspect(ex_im[ey0:ey1, ex0:ex1], spec.aspect_ratio, (255, 255, 255))
                gt_pad, _ = pad_to_aspect(gt_bgr[ey0:ey1, ex0:ex1], spec.aspect_ratio, (0, 0, 0))
                ex_uris.append((
                    estem,
                    encode_image_data_uri(raw_pad, is_mask=False, max_dim=1400),
                    encode_image_data_uri(gt_pad, is_mask=True, max_dim=1400),
                ))

            for stem in VAL_STEMS:
                rec = rec_by_stem[stem]
                im = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
                H, W = im.shape[:2]
                x0, y0, x1, y1 = rec["roi_xyxy"]
                padded, pinfo = pad_to_aspect(im[y0:y1, x0:x1], spec.aspect_ratio, (255, 255, 255))
                q_uri = encode_image_data_uri(padded, is_mask=False, max_dim=1800)

                content: list[dict[str, Any]] = [
                    {"type": "text", "text": spec.prompts["two_shot_prefix"]},
                    {"type": "text", "text": f"Example 1 raw leaf ({ex_uris[0][0]}):"},
                    {"type": "image_url", "image_url": {"url": ex_uris[0][1]}},
                    {"type": "text", "text": "Example 1 ground-truth 3-class segmentation map:"},
                    {"type": "image_url", "image_url": {"url": ex_uris[0][2]}},
                    {"type": "text", "text": f"Example 2 raw leaf ({ex_uris[1][0]}):"},
                    {"type": "image_url", "image_url": {"url": ex_uris[1][1]}},
                    {"type": "text", "text": "Example 2 ground-truth 3-class segmentation map:"},
                    {"type": "image_url", "image_url": {"url": ex_uris[1][2]}},
                    {"type": "text", "text": "Now segment THIS target leaf using the exact same 3 colors and vein precision:"},
                    {"type": "image_url", "image_url": {"url": q_uri}},
                ]
                out_bgr, telem = client.generate_segmentation_image(
                    content,
                    cache_path=out_dir / "two_shot" / f"{stem}_raw.jpg",
                    model_id=model_id,
                    aspect_ratio=spec.aspect_ratio,
                    image_size=spec.image_size,
                    force=force,
                )
                cls_roi, qc = _decode_unpad(out_bgr, pinfo, palette_bgr)
                full_cls = np.zeros((H, W), dtype=np.uint8)
                full_cls[y0:y1, x0:x1] = cls_roi
                cv2.imwrite(str(out_dir / "two_shot" / f"{stem}_vein.png"), ((full_cls == 2).astype(np.uint8) * 255))
                cv2.imwrite(str(out_dir / "two_shot" / f"{stem}_cls.png"), palette_bgr[full_cls].astype(np.uint8))

                metrics = _eval_fullres(
                    full_cls,
                    resolve_rel_path(prep_dir, rec["vein_mask_path"]),
                    resolve_rel_path(prep_dir, rec["leaf_pred_path"]),
                )
                runs.append({"arm": "two_shot", "stem": stem, "split": "VAL", "exemplars": EXEMPLAR_STEMS, "roi": [x0, y0, x1, y1], "telemetry": telem, "qc": qc, "metrics": metrics})

        if "tiled" in arms:
            (out_dir / "tiled_2x2").mkdir(parents=True, exist_ok=True)
            rec = rec_by_stem[TILED_STEM]
            im = cv2.imread(str(resolve_rel_path(prep_dir, rec["image_path"])), cv2.IMREAD_COLOR)
            H, W = im.shape[:2]
            x0, y0, x1, y1 = rec["roi_xyxy"]
            mx, my = x0 + (x1 - x0) // 2, y0 + (y1 - y0) // 2
            ov = 128
            quads = [
                ("tl", x0, y0, min(W, mx + ov), min(H, my + ov)),
                ("tr", max(0, mx - ov), y0, x1, min(H, my + ov)),
                ("bl", x0, max(0, my - ov), min(W, mx + ov), y1),
                ("br", max(0, mx - ov), max(0, my - ov), x1, y1),
            ]
            assign_boxes = [(x0, y0, mx, my), (mx, y0, x1, my), (x0, my, mx, y1), (mx, my, x1, y1)]
            full_cls = np.zeros((H, W), dtype=np.uint8)
            tile_telems, qcs = [], []
            for (qname, qx0, qy0, qx1, qy1), (ax0, ay0, ax1, ay1) in zip(quads, assign_boxes):
                padded, pinfo = pad_to_aspect(im[qy0:qy1, qx0:qx1], spec.tiled_aspect_ratio or "1:1", (255, 255, 255))
                uri = encode_image_data_uri(padded, is_mask=False, max_dim=2400)
                out_bgr, telem = client.generate_segmentation_image(
                    [{"type": "text", "text": spec.prompts["tiled"]}, {"type": "image_url", "image_url": {"url": uri}}],
                    cache_path=out_dir / "tiled_2x2" / f"{TILED_STEM}_tile_{qname}_raw.jpg",
                    model_id=model_id,
                    aspect_ratio=spec.tiled_aspect_ratio or "1:1",
                    image_size=spec.tiled_image_size or "2K",
                    force=force,
                )
                cls_roi, qc = _decode_unpad(out_bgr, pinfo, palette_bgr)
                full_cls[ay0:ay1, ax0:ax1] = cls_roi[ay0 - qy0 : ay1 - qy0, ax0 - qx0 : ax1 - qx0]
                telem = dict(telem, tile=qname)
                tile_telems.append(telem)
                qcs.append(qc["palette_qc_pct_60"])

            cv2.imwrite(str(out_dir / "tiled_2x2" / f"{TILED_STEM}_vein.png"), ((full_cls == 2).astype(np.uint8) * 255))
            cv2.imwrite(str(out_dir / "tiled_2x2" / f"{TILED_STEM}_cls.png"), palette_bgr[full_cls].astype(np.uint8))
            t_metrics = _eval_fullres(
                full_cls,
                resolve_rel_path(prep_dir, rec["vein_mask_path"]),
                resolve_rel_path(prep_dir, rec["leaf_pred_path"]),
            )
            runs.append({
                "arm": "tiled_2x2",
                "stem": TILED_STEM,
                "split": "VAL",
                "roi": [x0, y0, x1, y1],
                "palette_qc_pct_60_mean": float(np.mean(qcs)),
                "total_cost_usd": float(sum(t["cost_usd"] for t in tile_telems)),
                "total_latency_s": float(sum(t["latency_s"] for t in tile_telems)),
                "tiles": tile_telems,
                "metrics": t_metrics,
            })

        snap_after = client.fetch_key_usage_snapshot()
        zero_rows = [r for r in runs if r["arm"] == "zero_shot"]
        two_rows = [r for r in runs if r["arm"] == "two_shot"]
        agg0: dict[str, Any] = {}
        if zero_rows:
            agg0 = {
                "n_images": len(zero_rows),
                "macro_mean": {
                    "vein_iou": round(float(np.mean([r["metrics"]["vein_iou"] for r in zero_rows])), 4),
                    "vein_dice": round(float(np.mean([r["metrics"]["vein_dice"] for r in zero_rows])), 4),
                    "vein_precision": round(float(np.mean([r["metrics"]["vein_precision"] for r in zero_rows])), 4),
                    "vein_recall": round(float(np.mean([r["metrics"]["vein_recall"] for r in zero_rows])), 4),
                    "vein_bf5": round(float(np.mean([r["metrics"]["vein_bf5"] for r in zero_rows])), 4),
                    "leaf_iou_with_petiole": round(float(np.mean([r["metrics"]["leaf_iou_with_petiole"] for r in zero_rows])), 4),
                },
                "mean_palette_qc_60": round(float(np.mean([r["qc"]["palette_qc_pct_60"] for r in zero_rows])), 2),
                "total_cost_usd": round(float(sum(r["telemetry"]["cost_usd"] for r in zero_rows)), 4),
            }

        summary = {
            "model_id": model_id,
            "dataset": spec.title,
            "published_baselines": baselines_to_dict(spec),
            "key_snapshot_before": snap_before,
            "key_snapshot_after": snap_after,
            "aggregate_zero_shot_all": agg0,
            "runs": runs,
        }
        if two_rows:
            sub0 = [r for r in zero_rows if r["stem"] in {t["stem"] for t in two_rows}]
            summary["aggregate_zero_shot_subset_val"] = {
                "n_images": len(sub0),
                "vein_iou_mean": round(float(np.mean([r["metrics"]["vein_iou"] for r in sub0])), 4),
            }
            summary["aggregate_two_shot_subset_val"] = {
                "n_images": len(two_rows),
                "vein_iou_mean": round(float(np.mean([r["metrics"]["vein_iou"] for r in two_rows])), 4),
                "total_cost_usd": round(float(sum(r["telemetry"]["cost_usd"] for r in two_rows)), 4),
            }

        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        csv_rows = []
        for r in runs:
            m = r["metrics"]
            qc_val = r.get("qc", {}).get("palette_qc_pct_60", r.get("palette_qc_pct_60_mean", 0.0))
            cost_val = r.get("telemetry", {}).get("cost_usd", r.get("total_cost_usd", 0.0))
            lat_val = r.get("telemetry", {}).get("latency_s", r.get("total_latency_s", 0.0))
            csv_rows.append({
                "arm": r["arm"],
                "stem": r["stem"],
                "split": r["split"],
                "palette_qc_60": round(float(qc_val), 2),
                "cost_usd": round(float(cost_val), 4),
                "latency_s": round(float(lat_val), 2),
                "vein_iou": round(m["vein_iou"], 4),
                "vein_dice": round(m["vein_dice"], 4),
                "vein_precision": round(m["vein_precision"], 4),
                "vein_recall": round(m["vein_recall"], 4),
                "vein_bf3": round(m["vein_bf3"], 4),
                "vein_bf5": round(m["vein_bf5"], 4),
                "vein_cc_pred": m["vein_cc_pred"],
                "vein_cc_gt": m["vein_cc_gt"],
                "vein_density_pred_pct": round(m["vein_density_pred_pct"], 3),
                "vein_density_gt_pct": round(m["vein_density_gt_pct"], 3),
                "leaf_iou_vs_tracer": round(m["leaf_iou_vs_tracer"], 4),
                "leaf_iou_with_petiole": round(m["leaf_iou_with_petiole"], 4),
            })
        fields = list(csv_rows[0].keys()) if csv_rows else ["arm", "stem"]
        write_csv(out_dir / "metrics_table.csv", fields, csv_rows)
        return summary
