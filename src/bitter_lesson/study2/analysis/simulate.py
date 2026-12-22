"""Simulations required before the freeze (design §7, §8.3, §9.3, §14.1 item 6):
  simulated outputs run through the whole analysis;
  H1 size (type I error of the max-t rule at the margin, with the real sample structure);
  H3 inflation of |rho| from balancing on the predictors (real pools, real selector);
  Experiment 3b power with between-study heterogeneity."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd

from .. import config as C
from ..models import PAIRS_T0_T1, T0, T1, T1_NO_GROK
from . import stats as S


def structure(sel: dict | None = None, n_units: int = C.N_STAGE1) -> dict[str, list[tuple[str, str, str]]]:
    """study -> [(image_id, unit, cluster)] from the frozen selection, or a synthetic stand-in."""
    if sel:
        return {k: [(r["image_id"], r["unit"], r["cluster"]) for r in s["sequence"][:n_units]] for k, s in sel["studies"].items()}
    return {s.key: [(f"{s.key}_{i}", f"{s.key}_u{i}", f"{s.key}_c{i % 3}") for i in range(n_units)] for s in C.STUDIES}


def sim_exp1(rng: np.random.Generator, struct: dict, model_means: dict[str, dict[str, float]],
             sd_unit: float = 0.12, sd_noise: float = 0.10, models=T1, experiment="exp1",
             x_effect: float = 0.0) -> pd.DataFrame:
    rows = []
    for s, items in struct.items():
        prim = C.STUDY[s].primary
        for img, unit, cl in items:
            thick, bhatt = rng.lognormal(1.5, 0.6), rng.lognormal(0.0, 0.8)
            fg, ppa = float(np.clip(rng.normal(20, 10), 0.5, 90)), float(2 / thick)
            u = rng.normal(0, sd_unit) + x_effect * (np.log(thick) - 1.5) / 0.6
            for m in models:
                y = float(np.clip(model_means[m][s] + u + rng.normal(0, sd_noise), 0, 1))
                rows.append({"experiment": experiment, "study": s, "image_id": img, "unit": unit, "cluster": cl,
                             "arm": "base", "model": m, "draw": 1, "valid": True, prim: y, "target_iou": y,
                             "miou": y, "tol_f1": min(1, y + 0.1), "head_tol_f1": min(1, y + 0.1),
                             "thick_p10": thick, "bhatt": bhatt, "fg_pct": fg, "perim_per_area": ppa})
    return pd.DataFrame(rows)


def default_means(rng, level=0.55, spread=0.15) -> dict:
    return {m: {s.key: float(np.clip(level + rng.normal(0, spread), 0.05, 0.95)) for s in C.STUDIES} for m in T1 + T0}


def h1_size(n_sim: int = 200, n_boot: int = 400, seed: int = 1, sel: dict | None = None) -> dict:
    """Size of H1 under one null configuration: every non-anchor model sits exactly at the margin (Delta = 0) in every
    study. This is not shown to be the least favourable null; a configuration with one model clearly qualifying and
    the others just short of five studies may reject more often."""
    rng = np.random.default_rng(seed)
    st = structure(sel)
    rej = 0
    for k in range(n_sim):
        nb = {s.key: float(rng.uniform(0.4, 0.9)) for s in C.STUDIES}
        means = {m: {s: (nb[s] if m == "nb3" else C.H1_MARGIN * nb[s]) for s in nb} for m in T1}
        df = sim_exp1(rng, st, means)
        df["y"] = df.apply(lambda r: r[C.STUDY[r["study"]].primary], axis=1)
        r = S.h1_maxt(df, T1, n_boot=n_boot, seed=seed + k)
        rej += r["holds"]
    return {"n_sim": n_sim, "rejection_rate": rej / n_sim, "nominal_upper": 1 - C.H1_LOWER_LEVEL}


def h3_inflation(pool_rows_by_study: dict[str, list[dict]], rho_pool: float = 0.3, n_sim: int = 50, seed: int = 2) -> pd.DataFrame:
    """Simulate image scores with a fixed pool-level Spearman correlation to each predictor, draw the stage-1
    sample with the real selector (different seeds), and compare the sample rho with the pool rho."""
    from .. import selector as SEL
    rng = np.random.default_rng(seed)
    out = []
    for study, rows in pool_rows_by_study.items():
        if not C.STUDY[study].in_h3 or len(rows) < 12:
            continue
        for pred in ("thick_p10", "bhatt"):
            x = np.array([r["features"][pred] for r in rows], float)
            rx = (pd.Series(x).rank().to_numpy() - 0.5) / len(x)
            from scipy import stats as st
            zx = st.norm.ppf(rx)
            for k in range(n_sim):
                y = rho_pool * zx + np.sqrt(1 - rho_pool ** 2) * rng.standard_normal(len(x))
                pool_rho = st.spearmanr(x, y).statistic
                d = SEL.draw(study, rows, seed=C.SEED_BASE + C.STUDY[study].number + 7919 * (k + 1))
                ids = {r["image_id"] for r in d["sequence"][:C.N_STAGE1]}
                idx = [i for i, r in enumerate(rows) if r["candidate"]["image_id"] in ids]
                srho = st.spearmanr(x[idx], y[idx]).statistic if len(idx) > 3 else np.nan
                out.append({"study": study, "predictor": pred, "sim": k, "pool_rho": pool_rho, "sample_rho": srho})
    df = pd.DataFrame(out)
    out = df.groupby(["study", "predictor"]).agg(pool_rho=("pool_rho", "mean"),
                                                  sample_rho=("sample_rho", "mean")).reset_index()
    out["inflation"] = out["sample_rho"] - out["pool_rho"]  # balanced-draw inflation of |rho| (CHANGELOG 43)
    return out


def power_3b(d: float = 0.65, tau_study: float = 0.3, n_studies: int = 7, parents: int = 3, n_models: int = 9,
             sd_model: float = 0.5, n_sim: int = 300, n_boot: int = 400, seed: int = 3) -> dict:
    """Power of the one-sided cluster-bootstrap test (alpha 0.025) for a standardised effect d (per-parent
    model-averaged difference / its SD), with between-study SD tau_study (same units)."""
    rng = np.random.default_rng(seed)
    hits = 0
    for k in range(n_sim):
        rows = []
        for s in range(n_studies):
            mu_s = d + rng.normal(0, tau_study)
            for p in range(parents):
                di = mu_s + rng.normal(0, 1) + rng.normal(0, sd_model, n_models).mean()
                rows.append({"study": f"s{s}", "image_id": f"p{p}", "d": di})
        r = S.paired_effect(pd.DataFrame(rows), n_boot=n_boot, seed=seed + k)
        hits += r["p"] <= 0.025
    return {"d": d, "tau_study": tau_study, "n_parents": n_studies * parents, "power": hits / n_sim}


def simulated_outputs(sel: dict | None = None, seed: int = 4) -> dict[str, pd.DataFrame]:
    """Full simulated score tables (exp1, exp2, zoom, separation) with modest true effects, used to run
    run_all() end to end before the freeze."""
    rng = np.random.default_rng(seed)
    st1 = structure(sel)
    means = default_means(rng)
    e1 = sim_exp1(rng, st1, means, x_effect=0.05)
    st0 = {k: v[:C.N_T0] for k, v in st1.items()}
    t0means = {m: {s: v * 0.5 for s, v in means[m].items()} for m in T0}
    e2 = sim_exp1(rng, st0, {**means, **t0means}, models=T0, experiment="exp2")
    zr, sr = [], []
    for s in C.STUDIES:
        if s.zoom:
            for img, unit, cl in st1[s.key][:3]:
                for m in T1_NO_GROK:
                    base = means[m][s.key]
                    for arm, eff in (("zoom1x", 0.0), ("zoom2x", 0.06)):
                        y = float(np.clip(base + eff + rng.normal(0, 0.08), 0, 1))
                        zr.append({"experiment": "zoom", "study": s.key, "image_id": img, "unit": unit, "arm": arm,
                                   "model": m, "draw": 1, "valid": True, "target_iou": y, "miou": y})
        if s.separation:
            for img, unit, cl in st1[s.key][:3]:
                for m in T1_NO_GROK:
                    ctrl = e1[(e1.study == s.key) & (e1.image_id == img) & (e1.model == m)]
                    y0 = float(ctrl["target_iou"].iloc[0]) if len(ctrl) else means[m][s.key]
                    sr.append({"experiment": "separation", "study": s.key, "image_id": img, "unit": unit,
                               "arm": "noise", "model": m, "draw": 1, "valid": True,
                               "target_iou": float(np.clip(y0 - 0.08 + rng.normal(0, 0.05), 0, 1)), "miou": np.nan})
    crng = np.random.default_rng(seed + 100)  # separate stream: the score tables above are unchanged
    e1, e2 = sim_components(e1, crng), sim_components(e2, crng)
    return {"exp1": e1, "exp2": e2, "zoom": pd.DataFrame(zr), "separation": pd.DataFrame(sr),
            "anchors": sim_anchors(pd.concat([e1, e2]), crng)}


def sim_components(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Plausible scorecard inputs (§7.4) for simulated rows: format flags, palette coverage and purity,
    foreground, shift-corrected and count scores. Model quality offsets are fixed per model."""
    d = df.copy()
    off = {m: rng.normal(0, 0.05) for m in d["model"].unique()}
    n = len(d)
    q = d["model"].map(off).to_numpy()
    prim = d.apply(lambda r: r[C.STUDY[r["study"]].primary], axis=1).to_numpy(float)
    d["invalid_type"] = None
    d["vf_palette_fit"] = np.clip(0.97 + q / 2 + rng.normal(0, 0.02, n), 0, 1)
    d["vf_palette_pure"] = np.clip(0.85 + q * 2 + rng.normal(0, 0.05, n), 0, 1)
    d["out_aspect_mismatch"] = rng.random(n) < np.clip(0.03 - q / 2, 0, 1)
    d["out_pad_black_pct"] = np.where(rng.random(n) < 0.6, np.clip(95 + q * 60 + rng.normal(0, 5, n), 0, 100), np.nan)
    d["fg_iou"] = np.clip(prim + 0.1 + rng.normal(0, 0.03, n), 0, 1)
    d["fg_miou"] = np.clip(prim + 0.15 + rng.normal(0, 0.03, n), 0, 1)
    d["shift_grid_px"] = np.round(np.abs(rng.normal(0, 1.5 + np.clip(-q * 40, -1, 3), n)))
    shift = np.clip(prim + np.abs(rng.normal(0, 0.03 - np.clip(q, -0.02, 0.02), n)), 0, 1)
    for col in ("shift_miou", "shift_iou", "shift_det_f1", "shift_sbd", "shift_f1_050"):
        d[col] = shift
    nref = rng.integers(5, 60, n)
    d["n_ref"] = nref
    d["count_error"] = np.round(nref * rng.normal(-0.05 - q, 0.15, n)).astype(int)
    d["count_abs_error"] = np.abs(d["count_error"])
    return d


def sim_anchors(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    imgs = df.drop_duplicates(["study", "image_id"])[["study", "image_id"]].reset_index(drop=True)
    k = len(imgs)
    return imgs.assign(arm="base", primary_floor=rng.uniform(0, 0.15, k), primary_ceil=rng.uniform(0.9, 1.0, k),
                       fg_floor=rng.uniform(0, 0.3, k), fg_ceil=rng.uniform(0.95, 1.0, k),
                       pure_ceil=rng.uniform(0.97, 1.0, k), coded_ceil=1.0,
                       count_ceil=np.where(imgs["study"].isin(["rosettes", "cells", "colonies"]),
                                           rng.uniform(0.9, 1.0, k), np.nan), ceil_valid=True)
