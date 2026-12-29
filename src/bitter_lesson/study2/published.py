"""Published scores of the models built for each source dataset, beside the anchor model's (CHANGELOG 66).

Descriptive context. Published values are as stated in the cited papers, on the papers' own test images and
aggregation; ours are the anchor model's Experiment 1 means over ten images, computed in the nearest matching
metric. For leaf veins and fungal colonies the dataset authors also released their model's masks, so those are
scored here on the same ten images with the benchmark scorer (`released_masks`; no model is run).

Our means carry a 95% t interval over the ten images (CHANGELOG 87). It covers the draw of images only. A
published score counts as clearly different when its whole range lies outside that interval; the published
score's own uncertainty is mostly not stated, so it is not in the comparison."""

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
    "veins": ("F2", "f2", True, 0.945, 0.945, "CNN ensemble", "leafveincnn", "Results, Fig. 6a; 727 leaves",
              "recall-weighted F, threshold tuned against the reference"),
    "colonies": ("count sMAPE", "smape", False, 0.0381, 0.0486, "Cascade R-CNN", "agar",
                 "Tables 4-5, lower / higher resolution", ""),
    "scs": ("IoU", "iou", True, 0.909, 0.909, "SAM 3, zero-shot", "sam3crops", "abstract, best prompt",
            "a general model, not trained on this dataset"),
    "fungal": ("IoU", "iou", True, None, None, "U-Net", "fungaldata", "",
               "no score stated; released masks scored on our images"),
}
# Spread stated in the papers, shown as printed: SBD standard deviations over plants (Bell & Dee, Table 3, days 37 /
# 31); the vein abstract gives "94.5% +/- 6%" without saying what the 6% is. The others state none that we found.
STATED_SPREAD = {"rosettes": "SD 0.10, 0.09", "veins": r"$\pm$ 0.06$^{c}$"}
MASKS = C.OUT / "analysis" / "published_masks.csv"
ANATOMY = C.OUT / "analysis" / "published_anatomy.csv"


def t_interval(x) -> tuple[float, float, float]:
    """Mean and 95% t interval over images."""
    import numpy as np
    from scipy import stats
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def ours(model: str = "nb3") -> dict[str, tuple[float, float, float]]:
    d = pd.read_csv(C.OUT / "scores" / "exp1.csv", dtype={"image_id": str}, low_memory=False)
    d = d[(d["model"] == model) & (d["draw"] == 1)].copy()
    n, r = pd.to_numeric(d["n_pred"], errors="coerce"), pd.to_numeric(d["n_ref"], errors="coerce")
    d["smape"] = ((n - r).abs() / (n + r)).where(n + r > 0, 0.0)      # AGAR paper, eq. 3
    # F-beta with beta = 2, the vein paper's metric, from the stored F1 and areas: TP = F1 (P + G) / 2
    v = d["study"] == "veins"
    f1, p, g = (pd.to_numeric(d.loc[v, c], errors="coerce") for c in ("f1", "pred_pct", "ref_pct"))
    d.loc[v, "f2"] = 5 * (f1 * (p + g) / 2) / (4 * g + p)
    return {k: t_interval(pd.to_numeric(d.loc[d["study"] == k, v[1]], errors="coerce")) for k, v in PUBLISHED.items()}


def weakest_veins(n: int = 2, model: str = "nb3") -> pd.DataFrame:
    """Precision and recall of the model's n lowest-scoring vein maps, from the stored F1 and areas."""
    d = pd.read_csv(C.OUT / "scores" / "exp1.csv", dtype={"image_id": str}, low_memory=False)
    d = d[(d["model"] == model) & (d["draw"] == 1) & (d["study"] == "veins")].nsmallest(n, "iou")
    tp = d["f1"] * (d["pred_pct"] + d["ref_pct"]) / 2
    return pd.DataFrame({"image_id": d["image_id"], "precision": tp / d["pred_pct"], "recall": tp / d["ref_pct"]})


# Lesion references that outline the whole leaf blade where the visible symptom is small spots (both are rusts; the
# dataset paper describes rust as small, dense clusters). Found by eye after the results were seen (CHANGELOG 88).
WHOLE_LEAF = ("wheat_leaf_rust_Google_0058.jpg", "bean_rust_8.jpg")


def lesion_reference_check(model: str = "nb3") -> dict:
    from scipy import stats
    d = pd.read_csv(C.OUT / "scores" / "exp1.csv", dtype={"image_id": str}, low_memory=False)
    d = d[(d["model"] == model) & (d["draw"] == 1) & (d["study"] == "lesions")]
    w = d["image_id"].isin(WHOLE_LEAF)
    if int(w.sum()) != len(WHOLE_LEAF):
        raise ValueError("whole-leaf lesion images not found")
    return {"iou_max": float(d.loc[w, "iou"].max()), "ref_min": float(d.loc[w, "ref_pct"].min()),
            "pred_max": float(d.loc[w, "pred_pct"].max()),
            "rho_without": float(stats.spearmanr(d.loc[~w, "pred_pct"], d.loc[~w, "ref_pct"]).statistic)}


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
            mine = o.loc[(o["study"] == st) & (o["image_id"] == c.image_id)].iloc[0]
            rows.append({"study": st, "image_id": c.image_id, "released_iou": s["iou"], "nb3_iou": float(mine["iou"]),
                         "released_tol_f1": s["tol_f1"], "nb3_tol_f1": float(mine["tol_f1"])})
    d = pd.DataFrame(rows)
    d.to_csv(MASKS, index=False)
    return d


def anatomy_model(maps) -> pd.DataFrame:
    """mIoU of the root anatomy authors' trained model on the ten benchmark images (CHANGELOG 99). `maps` holds its
    class maps from reproduce/root_anatomy_model.sh: full/ (whole photographs) and crop/ (the crops the generators saw)."""
    from pathlib import Path

    import cv2
    from .pool import load_prepared
    from .prepare import Mapping
    from .scoring import score
    from .selector import load_selection
    o = pd.read_csv(C.OUT / "scores" / "exp1.csv", dtype={"image_id": str}, low_memory=False)
    o = o[(o["model"] == "nb3") & (o["draw"] == 1) & (o["study"] == "anatomy")].set_index("image_id")
    rows = []
    for q in load_selection()["studies"]["anatomy"]["sequence"][:10]:
        i = q["image_id"]
        rec, ref, _ = load_prepared("anatomy", i)
        x0, y0, x1, y1 = (int(v) for v in rec["crop"]["box"])
        r = {"study": "anatomy", "image_id": i}
        for k in ("full", "crop"):
            p = cv2.imread(str(Path(maps) / k / i), cv2.IMREAD_GRAYSCALE)
            p = p[y0:y1, x0:x1] if k == "full" else p
            if p.shape != ref["labels"].shape:
                raise ValueError(f"{i}: map {p.shape} against reference {ref['labels'].shape}")
            r[f"released_miou_{k}"] = score("anatomy", "semantic", {"labels": p}, ref, Mapping.from_dict(rec["mapping"]))["miou"]
        rows.append({**r, "nb3_miou": float(o.loc[i, "miou"])})
    d = pd.DataFrame(rows)
    d.to_csv(ANATOMY, index=False)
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
        x, ci_lo, ci_hi = us[k]
        verdict = None if lo is None else ("published" if (x < lo if up else x > hi) else
                                           "ours" if (x > hi if up else x < lo) else "within")
        clear = None if lo is None else bool(hi < ci_lo or lo > ci_hi)
        out.append({"study": k, "metric": metric, "ours": x, "ours_lo": ci_lo, "ours_hi": ci_hi, "clear": clear, "lo": lo, "hi": hi, "model": model, "cite": cite,
                    "source": src, "note": note, "same_images": same, "better": verdict, "higher_better": up})
    return out
