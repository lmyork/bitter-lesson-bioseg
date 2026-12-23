"""Confirmatory families and their sensitivity analyses, from the score tables (design §7-9).

Family A (Holm): H1 breadth (max-t), H2 emergence.         first draws, invalid = 0
Family B (Holm): H3a thick_p10, H3b bhatt (meta-analysis). co-primary sensitivity on tolerant F1
Family C (Holm): H4 zoom (2x > 1x), H5' noise (noise < parent).
Secondary and descriptive (§8.3, §9): JPEG re-score, aspect-compliant-only, second-draw repeatability, route and
cross-provider differences, seed reproducibility, stretch arm, §9.4 illustrative summary.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import config as C
from ..models import BY_TAG, PAIRS_T0_T1, T1, T1_NO_GROK
from . import stats as S


def primary(df: pd.DataFrame) -> pd.Series:
    return df.apply(lambda r: r.get(C.STUDY[r["study"]].primary), axis=1).astype(float)


def target_score(df: pd.DataFrame) -> pd.Series:
    """H4/H5' score: target IoU for single-target studies (wheat: head IoU); 9-class mIoU for anatomy."""
    return df.apply(lambda r: r["miou"] if r["study"] == "anatomy" else r.get("target_iou"), axis=1).astype(float)


def tolerant_score(df: pd.DataFrame) -> pd.Series:
    return df.apply(lambda r: r.get("head_tol_f1") if r["study"] == "wheat" else r.get("tol_f1"), axis=1).astype(float)


def load(experiment: str) -> pd.DataFrame:
    p = C.OUT / "scores" / f"{experiment}.csv"
    return pd.read_csv(p) if p.is_file() else pd.DataFrame()


def family_a(e1: pd.DataFrame, e2: pd.DataFrame, n_boot: int = C.N_BOOT, cluster_col: str | None = None,
             drop_labs: tuple = (), valid_only: bool = False, gated: bool = False, zero: set = frozenset(),
             h1_too: bool = True) -> dict:
    """gated=True: the pre-registered sensitivity analysis of CHANGELOG 55, outputs the validity rule does not call
    a label map score 0 (the v1.1 design before the change). zero: (model, study, image) keys whose first call
    returned an error and was retried; they score 0 here (CHANGELOG 61)."""
    a = e1[e1["draw"] == 1].copy()
    a["y"] = primary(a)
    if zero:
        a.loc[[k in zero for k in zip(a["model"], a["study"], a["image_id"].astype(str))], "y"] = 0.0
    if gated:
        a.loc[~a["valid"].astype(bool), "y"] = 0.0
    if valid_only:
        a = a[a["valid"].astype(bool)]
    models = [m for m in T1 if BY_TAG[m].lab not in drop_labs]
    h1 = S.h1_maxt(a[a["model"].isin(models)], models, n_boot=n_boot, cluster_col=cluster_col) if h1_too else None
    t0ids = set(zip(e2["study"], e2["image_id"]))
    b2 = e2.assign(y=primary(e2))
    if gated:
        b2.loc[~b2["valid"].astype(bool), "y"] = 0.0
    b = pd.concat([a[[k in t0ids for k in zip(a["study"], a["image_id"])]], b2])
    if valid_only:
        b = b[b["valid"].astype(bool)]
    h2 = S.h2_emergence(b, PAIRS_T0_T1, n_boot=n_boot, drop_labs=drop_labs, cluster_col=cluster_col)
    if h1 is None:
        return {"H2": h2}
    hol = S.holm({"H1": h1["p"], "H2": h2["p"]})
    return {"H1": {k: v for k, v in h1.items() if k != "table"}, "H1_table": h1["table"], "H2": h2, "holm": hol}


def image_level(e1: pd.DataFrame, score: str = "primary") -> pd.DataFrame:
    a = e1[(e1["draw"] == 1) & (e1["model"].isin(T1))].copy()
    a["y"] = primary(a) if score == "primary" else tolerant_score(a)
    a = a[[C.STUDY[s].in_h3 for s in a["study"]]]
    g = a.groupby(["study", "image_id"]).agg(y_mean=("y", "mean"), thick_p10=("thick_p10", "first"),
                                             bhatt=("bhatt", "first"), n_models=("model", "nunique"),
                                             **{k: (k, "first") for k in ("fg_pct", "perim_per_area") if k in a}
                                             ).reset_index()
    return g.dropna(subset=["y_mean"])


def family_b(e1: pd.DataFrame) -> dict:
    out = {}
    img = image_level(e1)
    out["H3a"] = S.h3(img, "thick_p10")
    out["H3b"] = S.h3(img, "bhatt")
    out["holm"] = S.holm({"H3a": out["H3a"]["p_one_sided"], "H3b": out["H3b"]["p_one_sided"]})
    tol = image_level(e1, "tolerant")
    out["tolerant_f1"] = {"H3a": S.h3(tol, "thick_p10"), "H3b": S.h3(tol, "bhatt")}
    if "fg_pct" in img and img["fg_pct"].notna().any():
        out["partial_fg_pct"] = {"H3a": S.h3(img, "thick_p10", covariate="fg_pct"),
                                 "H3b": S.h3(img, "bhatt", covariate="fg_pct")}
    if "perim_per_area" in img and img["perim_per_area"].notna().any():
        # descriptive third predictor; more boundary per area = harder, so the expected sign is negative
        out["perim_per_area"] = S.h3(img, "perim_per_area")
    per_model = {}
    a = e1[(e1["draw"] == 1)].copy()
    a["y"] = primary(a)
    for m, g in a.groupby("model"):
        gi = g.rename(columns={"y": "y_mean"})
        gi = gi[[C.STUDY[s].in_h3 for s in gi["study"]]]
        per_model[m] = {"H3a": S.h3(gi, "thick_p10")["rho"], "H3b": S.h3(gi, "bhatt")["rho"]}
    out["per_model"] = per_model
    return out


def retried_errors() -> set:
    """(model, study, image) of Experiment 1 calls that returned a non-transport error (4xx) and were retried. A call
    whose output is no longer in the benchmark (the registered anatomy prompt, CHANGELOG 73) is left out."""
    from ..release import parse_label
    f, out = C.RUNS / "retries.jsonl", set()
    for r in map(json.loads, f.read_text().splitlines()) if f.is_file() else ():
        exp, study, iid, _ = parse_label(r["label"])
        kept = (C.RUNS / "calls" / r["model"] / r["cache_key"][:2] / f"{r['cache_key']}.json").is_file()
        if kept and exp == "exp1" and "HTTP 4" in r["previous_error"]:
            out.add((r["model"], study, iid))
    return out


def family_a_many(e1: pd.DataFrame, e2: pd.DataFrame, n_boot: int, jobs: dict[str, dict]) -> dict:
    """family_a once per named set of options, in parallel. Every call seeds its own generators, so the results
    do not depend on the number of workers."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=max(1, min(len(jobs), (os.cpu_count() or 2) - 2))) as ex:
        fut = {k: ex.submit(family_a, e1, e2, n_boot, **kw) for k, kw in jobs.items()}
        return {k: f.result() for k, f in fut.items()}


def paired_diffs(treated: pd.DataFrame, control: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = treated[treated["model"].isin(models)].assign(y=target_score(treated[treated["model"].isin(models)]))
    c = control[control["model"].isin(models)].assign(y=target_score(control[control["model"].isin(models)]))
    k = ["study", "image_id", "model"]
    m = t[k + ["y"]].merge(c[k + ["y"]], on=k, suffixes=("_t", "_c"))
    m["d"] = m["y_t"] - m["y_c"]
    per_parent = m.groupby(["study", "image_id"])["d"].mean().reset_index()
    long = pd.concat([m.assign(y=m["y_t"], treated=1), m.assign(y=m["y_c"], treated=0)])
    long = long.rename(columns={"image_id": "parent"})[["study", "parent", "model", "treated", "y"]]
    return per_parent, long


def attained_parents(sep: pd.DataFrame) -> set:
    """Separation parents whose noise dose was attained: realised bhatt within NOISE_TOL of the target and at most
    NOISE_CLIP_MAX_PCT of pixels clipped (read from the prepared arm's record, written before any call)."""
    from ..pool import item_dir
    ok = set()
    for k in set(zip(sep["study"], sep["image_id"])):
        p = item_dir(k[0], k[1], "noise") / "item.json"
        if not p.is_file():
            continue
        r = json.loads(p.read_text())
        if r.get("within_tol") and float(r.get("clipped_pct") or 0) <= C.NOISE_CLIP_MAX_PCT:
            ok.add(k)
    return ok


def family_c(zoom: pd.DataFrame, sep: pd.DataFrame, e1: pd.DataFrame, n_boot: int = C.N_BOOT) -> dict:
    out = {}
    if len(zoom):
        # §9.1: a parent whose crop holds no target pixel is excluded from H4 (the crop rule sees only the image);
        # it is still scored and reported (CHANGELOG 47)
        if "ref_target_px" in zoom:
            no_t = set(zip(*zoom.loc[zoom["ref_target_px"] == 0, ["study", "image_id"]].T.values)) \
                if (zoom["ref_target_px"] == 0).any() else set()
            out["H4_excluded_no_target"] = sorted(f"{a}/{b}" for a, b in no_t)
            zoom = zoom[[k not in no_t for k in zip(zoom["study"], zoom["image_id"])]]
        d, long = paired_diffs(zoom[zoom["arm"] == "zoom2x"], zoom[zoom["arm"] == "zoom1x"], T1_NO_GROK)
        out["H4"] = S.paired_effect(d, n_boot=n_boot, alternative="greater")
        out["H4_mixed"] = S.mixed_model(long)
    if len(sep):
        d, long = paired_diffs(sep, e1[(e1["draw"] == 1) & (e1["arm"] == "base")], T1_NO_GROK)
        out["H5p"] = S.paired_effect(d, n_boot=n_boot, alternative="less")
        out["H5p_mixed"] = S.mixed_model(long)
    if len(sep):  # §9.2 dose-attainment rule: primary keeps every parent; sensitivity drops missed doses
        ok = attained_parents(sep)
        out["H5p_dose_attained"] = {"n_parents": int(sep[["study", "image_id"]].drop_duplicates().shape[0]),
                                    "n_attained": len(ok)}
        s2 = sep[[k in ok for k in zip(sep["study"], sep["image_id"])]]
        if len(s2) and len(ok) < out["H5p_dose_attained"]["n_parents"]:
            d, _ = paired_diffs(s2, e1[(e1["draw"] == 1) & (e1["arm"] == "base")], T1_NO_GROK)
            out["H5p_dose_attained"]["effect"] = S.paired_effect(d, n_boot=n_boot, alternative="less")
    ps = {k: out[k]["p"] for k in ("H4", "H5p") if k in out}
    if ps:
        out["holm"] = S.holm(ps)
    return out


def descriptive(e1: pd.DataFrame, e2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for df in (e1, e2):
        if not len(df):
            continue
        d = df[df["draw"] == 1].copy()
        d["y"] = primary(d)
        for (m, s), g in d.groupby(["model", "study"]):
            est, lo, hi = S.cluster_ci(g.assign(study=s))
            rows.append({"model": m, "study": s, "n": len(g), "mean": est, "lo": lo, "hi": hi,
                         "invalid_pct": 100 * (1 - g["valid"].astype(bool).mean()),
                         "trait_mean": g[C.STUDY[s].trait].astype(float).mean() if C.STUDY[s].trait in g else np.nan})
    return pd.DataFrame(rows)


def index(e1: pd.DataFrame) -> pd.DataFrame:
    """Raw-score index per model (sensitivity to the §7.4 overall skill): mean over studies of the study mean
    primary score."""
    d = e1[e1["draw"] == 1].copy()
    d["y"] = primary(d)
    rows = []
    for m, g in d.groupby("model"):
        est, lo, hi = S.cluster_ci(g)
        rows.append({"model": m, "index": est, "lo": lo, "hi": hi})
    return pd.DataFrame(rows).sort_values("index", ascending=False)


def run_all(n_boot: int = C.N_BOOT, out_dir=None) -> dict:
    out_dir = out_dir or (C.OUT / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    e1, e2, z, sp = load("exp1"), load("exp2"), load("zoom"), load("separation")
    res: dict = {}
    if len(e1) and len(e2):
        A = family_a(e1, e2, n_boot)
        A["H1_table"].to_csv(out_dir / "h1_lower_bounds.csv", index=False)
        res["family_A"] = {k: v for k, v in A.items() if k != "H1_table"}
        jobs = {"without_OpenAI": {"drop_labs": ("OpenAI",)}, "without_ByteDance": {"drop_labs": ("ByteDance",)},
                "valid_only": {"valid_only": True}, "gated": {"gated": True},
                "cluster_bootstrap": {"cluster_col": "cluster"}}
        if retried_errors():
            jobs["retried_zero"] = {"zero": retried_errors()}
        res["family_A_sensitivity"] = {k: strip(v) for k, v in family_a_many(e1, e2, n_boot, jobs).items()}
    if len(e1):
        B = family_b(e1)
        res["family_B"] = jsonable(B)
        descriptive(e1, e2).to_csv(out_dir / "model_by_study.csv", index=False)
        index(e1).to_csv(out_dir / "index.csv", index=False)
        from ..benchmark import load_anchors
        from . import scorecard as SC
        anc = load_anchors()
        if len(anc):  # benchmark scorecard (§7.4, descriptive); needs `anchors <experiment>` first
            e1r = pd.concat([e1, load("refs")], ignore_index=True)  # references join the scorecard only (§7.5)
            res["scorecard"] = jsonable(SC.run(e1r, e2, anc, out_dir, n_boot=min(n_boot, 2000)))
    if len(z) or len(sp):
        res["family_C"] = family_c(z, sp, e1, n_boot)
    res["secondary"] = jsonable(secondary(e1, e2, n_boot))
    (out_dir / "results.json").write_text(json.dumps(jsonable(res), indent=1))
    return res


KEY = ["study", "image_id", "arm", "model", "draw"]


def _with_y(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["y"] = primary(d)
    return d


def _summ(x: pd.Series) -> dict:
    x = pd.to_numeric(x, errors="coerce").dropna()
    return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else None,
            "mean_abs": float(x.abs().mean()) if len(x) else None}


def jpeg_sensitivity(e1: pd.DataFrame) -> dict:
    """Primary score after re-encoding every PNG output as JPEG q90, minus the score of the PNG itself (§8.3):
    how much the scores depend on lossless delivery."""
    j = load("exp1_jpeg")
    if not (len(j) and len(e1)):
        return {}
    m = _with_y(e1).merge(_with_y(j), on=KEY, suffixes=("", "_jpeg"))
    m["d"] = m["y_jpeg"] - m["y"]
    return {"all": _summ(m["d"]), "by_model": {k: _summ(g["d"]) for k, g in m.groupby("model")}}


def repeatability(e1: pd.DataFrame) -> dict:
    """Second draws (a new seed, same image, prompt and settings) against the first draw: the run-to-run spread
    of one model on one image. Not drift: both draws come from the same benchmark window."""
    d2 = load("draws2")
    if not (len(d2) and len(e1)):
        return {}
    k = ["study", "image_id", "arm", "model"]
    m = _with_y(e1[e1["draw"] == 1]).merge(_with_y(d2), on=k, suffixes=("_1", "_2"))
    m["d"] = m["y_2"] - m["y_1"]
    both = m[["y_1", "y_2"]].dropna()
    return {"all": _summ(m["d"]), "by_model": {t: _summ(g["d"]) for t, g in m.groupby("model")},
            "pearson_r": float(both["y_1"].corr(both["y_2"])) if len(both) > 2 else None,
            "valid_agreement": float((m["valid_1"].astype(bool) == m["valid_2"].astype(bool)).mean())}


def route_differences() -> dict:
    """Pilot (§4.3): the same model through the other provider on the development images. Reports the format,
    success and score difference per pair; the route choice itself used only capabilities and the gates."""
    pf, cp = load("preflight"), load("crossprov")
    if not (len(pf) and len(cp)):
        return {}
    from ..models import ROUTE_TWIN
    pf, cp = _with_y(pf), _with_y(cp)
    out = {}
    for tag, twin in ROUTE_TWIN.items():
        a, b = pf[pf["model"] == tag], cp[cp["model"] == twin]
        if not (len(a) and len(b)):
            continue
        m = a.merge(b, on=["study", "image_id", "arm"], suffixes=("", "_twin"))
        out[tag] = {"twin": twin, "n": int(len(m)),
                    "png_share": float((a["returned_format"] == "png").mean()),
                    "png_share_twin": float((b["returned_format"] == "png").mean()),
                    "valid_share": float(a["valid"].astype(bool).mean()),
                    "valid_share_twin": float(b["valid"].astype(bool).mean()),
                    "score_diff_twin_minus_chosen": _summ(m["y_twin"] - m["y"])}
    return out


def seed_reproducibility() -> dict:
    """Pilot (§4.4 item 4): the same seed twice (draw 1001 repeats draw 1's seed) and a new seed (draw 2), on one
    development image per seeded model. Identical bytes or identical scores mean the seed fixes the output."""
    sc, pf = load("seedcheck"), load("preflight")
    if not (len(sc) and len(pf)):
        return {}
    sc, pf = _with_y(sc), _with_y(pf)
    out = {}
    for t, g in sc.groupby("model"):
        base = pf[(pf["model"] == t) & pf["image_id"].isin(g["image_id"]) & (pf["draw"] == 1)]
        if not len(base):
            continue
        b = base.iloc[0]
        rep, new = g[g["draw"] == 1001], g[g["draw"] == 2]
        same = lambda r: bool(r["output_sha256"] == b["output_sha256"]) if "output_sha256" in r and \
            isinstance(r["output_sha256"], str) else None  # noqa: E731
        out[t] = {"same_seed_identical_bytes": same(rep.iloc[0]) if len(rep) else None,
                  "same_seed_score_diff": float(rep["y"].iloc[0] - b["y"]) if len(rep) else None,
                  "new_seed_score_diff": float(new["y"].iloc[0] - b["y"]) if len(new) else None}
    return out


def stretch_summary(e1: pd.DataFrame) -> dict:
    """Stretch arm (descriptive only, if run): score on the stretched canvas minus the parent's first draw."""
    st = load("stretch")
    if not (len(st) and len(e1)):
        return {}
    k = ["study", "image_id", "model"]
    m = _with_y(st).merge(_with_y(e1[(e1["draw"] == 1) & (e1["arm"] == "base")]), on=k, suffixes=("", "_parent"))
    return {"all": _summ(m["y"] - m["y_parent"]),
            "by_model": {t: _summ(g["y"] - g["y_parent"]) for t, g in m.groupby("model")}}


def illustrative_summary() -> dict:
    """§9.4: per variant and model, the colony-type agreement and the merge-back gap (variant score merged to
    the dataset classes minus the standard prompt's score on the same image). Descriptive."""
    il = load("illustrative")
    if not len(il):
        return {}
    out = {}
    for (v, t), g in il[il["variant"] != "standard"].groupby(["variant", "model"]):
        # the validity rule is calibrated on the benchmark palettes only, so it is not applied to finer palettes;
        # a missing value must stay missing (NaN casts to True)
        out[f"{v}/{t}"] = {"n": int(len(g)),
                           "type_agreement": _summ(g["type_agreement"]) if "type_agreement" in g else None,
                           "merge_back_gap": _summ(g["merge_back_gap"]) if "merge_back_gap" in g else None}
    return out


def secondary(e1: pd.DataFrame, e2: pd.DataFrame, n_boot: int) -> dict:
    out = {"jpeg_rescore": jpeg_sensitivity(e1), "repeatability": repeatability(e1),
           "route_differences": route_differences(), "seed_reproducibility": seed_reproducibility(),
           "stretch": stretch_summary(e1), "illustrative": illustrative_summary()}
    if len(e1) and len(e2):  # H2 leave-one-lab-out (each T0 lab dropped in turn)
        out["H2_leave_one_lab_out"] = {lab: v["H2"] for lab, v in family_a_many(
            e1, e2, n_boot, {lab: {"drop_labs": (lab,), "h1_too": False} for lab in PAIRS_T0_T1}).items()}
    if len(e1) and len(e2) and "out_aspect_mismatch" in e1:
        ok = lambda d: d[~d["out_aspect_mismatch"].fillna(False).astype(bool)]  # noqa: E731
        out["aspect_compliant_only"] = strip(family_a(ok(e1), ok(e2), n_boot))
    return out


def strip(a: dict) -> dict:
    return {"H1": a["H1"], "H2": a["H2"], "holm": a["holm"]}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o
