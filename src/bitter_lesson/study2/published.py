"""Published scores of the models built for each source dataset, beside the anchor model's (CHANGELOG 66).

Descriptive context. Published values are as stated in the cited papers, on the papers' own test images and
aggregation; ours are the anchor model's Experiment 1 means over ten images, computed in the nearest matching
metric. For leaf veins and fungal colonies the dataset authors also released their model's masks, so those are
scored here on the same ten images with the benchmark scorer (`released_masks`; no model is run)."""

from __future__ import annotations

import pandas as pd

from . import config as C

# study -> (metric shown, our column, higher is better, published low, published high, model, citation key, source, note)
# low/high are the range over the splits or species the paper reports; None = no usable stated score.
PUBLISHED = {
    "wheat": ("mIoU", "miou", True, 0.606, 0.737, "SegFormer-B1", "wheat", "Table 5, region / random split", ""),
    "rosettes": ("SBD", "sbd", True, 0.58, 0.68, "Edge CNN", "bell2019", "Table 3, days 37 / 31", ""),
    "cells": ("F1 at IoU 0.5", "f1_050", True, None, None, "YOLOv11", "stomata", "",
              "no matching score stated for pavement cells"),
    "lesions": ("IoU", "iou", True, None, None, "SegNeXt", "disease", "",
                "paper scores 115 disease classes (mIoU 0.445), a different task"),
    "anatomy": ("mIoU", "miou", True, 0.592, 0.613, "Two-stage U-Net", "anatomy", "Table 4, sorghum / millet", ""),
    "prmi": ("IoU", "iou", True, 0.3449, 0.3449, "U-Net", "prmi", "Table 3, mean of 8 collections", ""),
    "veins": ("F-score", "f1", True, 0.945, 0.945, "CNN ensemble", "leafveincnn", "abstract; 727 leaves", ""),
    "colonies": ("count sMAPE", "smape", False, 0.0381, 0.0486, "Cascade R-CNN", "agar",
                 "Tables 4-5, lower / higher resolution", ""),
    "scs": ("IoU", "iou", True, 0.909, 0.909, "SAM 3, zero-shot", "sam3crops", "abstract, best prompt",
            "a general model, not trained on this dataset"),
    "fungal": ("IoU", "iou", True, None, None, "U-Net", "fungaldata", "",
               "no score stated; released masks scored on our images"),
}
MASKS = C.OUT / "analysis" / "published_masks.csv"


def ours(model: str = "nb3") -> dict[str, float]:
    d = pd.read_csv(C.OUT / "scores" / "exp1.csv", dtype={"image_id": str}, low_memory=False)
    d = d[(d["model"] == model) & (d["draw"] == 1)].copy()
    n, r = pd.to_numeric(d["n_pred"], errors="coerce"), pd.to_numeric(d["n_ref"], errors="coerce")
    d["smape"] = ((n - r).abs() / (n + r)).where(n + r > 0, 0.0)      # AGAR paper, eq. 3
    return {k: float(pd.to_numeric(d.loc[d["study"] == k, v[1]], errors="coerce").mean()) for k, v in PUBLISHED.items()}


def released_masks() -> pd.DataFrame:
    """IoU of the authors' released masks on the ten benchmark images (veins at probability 0.5)."""
    import cv2
    import numpy as np
    from .pool import load_prepared
    from .prepare import Mapping
    from .scoring import score
    from .selector import load_selection
    from .studies import get
    sel = load_selection()["studies"]
    o = pd.read_csv(C.OUT / "scores" / "exp1.csv", dtype={"image_id": str}, low_memory=False)
    o = o[(o["model"] == "nb3") & (o["draw"] == 1)]
    rows = []
    for st in ("veins", "fungal"):
        a = get(st)
        cs = {c.image_id: c for c in a.candidates()}
        for q in sel[st]["sequence"][:10]:
            c = cs[q["image_id"]]
            rec, ref, _ = load_prepared(st, c.image_id)
            if st == "veins":
                z = a.zips[c.src["site"]]
                p = z.image(c.src["cnn"], cv2.IMREAD_GRAYSCALE)
                ys, xs = np.where(z.image(c.src["roi"], cv2.IMREAD_GRAYSCALE) > 0)
                lab = (p[ys.min():ys.max() + 1, xs.min():xs.max() + 1] >= 127.5) & ref["roi"].astype(bool)
            else:
                p = a.zip.image(f"predicted_masks/{c.image_id}.png", cv2.IMREAD_UNCHANGED)
                lab = (p if p.ndim == 2 else p[..., :3].max(-1)) == 0        # black = colony, as in the reference
            s = score(st, C.STUDY[st].task, {"labels": lab.astype(np.uint8)}, ref, Mapping.from_dict(rec["mapping"]))
            mine = o.loc[(o["study"] == st) & (o["image_id"] == c.image_id), "iou"]
            rows.append({"study": st, "image_id": c.image_id, "released_iou": s["iou"], "nb3_iou": float(mine.iloc[0])})
    d = pd.DataFrame(rows)
    d.to_csv(MASKS, index=False)
    return d


def comparison() -> list[dict]:
    """One row per study: our value, the published range, and which is better (None if not comparable)."""
    us = ours()
    m = pd.read_csv(MASKS).groupby("study")[["released_iou", "nb3_iou"]].mean() if MASKS.is_file() else None
    out = []
    for k, (metric, _, up, lo, hi, model, cite, src, note) in PUBLISHED.items():
        same = m is not None and k == "fungal"
        if same:
            lo = hi = float(m.loc[k, "released_iou"])
        x = us[k]
        verdict = None if lo is None else ("published" if (x < lo if up else x > hi) else
                                           "ours" if (x > hi if up else x < lo) else "within")
        out.append({"study": k, "metric": metric, "ours": x, "lo": lo, "hi": hi, "model": model, "cite": cite,
                    "source": src, "note": note, "same_images": same, "better": verdict, "higher_better": up})
    return out
