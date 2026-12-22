"""Statistical machinery for the confirmatory tests (design §7-9).

Bootstrap resampling is always of units within studies (cluster bootstrap), keeping every model and
time point of a resampled unit together, so all comparisons stay paired."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .. import config as CFG


def holm(pvals: dict[str, float], alpha: float = CFG.ALPHA_FAMILY) -> dict[str, dict]:
    order = sorted(pvals, key=lambda k: pvals[k])
    m = len(order)
    out, still = {}, True
    for i, k in enumerate(order):
        adj = min(1.0, max(pvals[k] * (m - i), max([out[o]["p_holm"] for o in order[:i]], default=0.0)))
        thr = alpha / (m - i)
        rej = still and pvals[k] <= thr
        still = still and rej
        out[k] = {"p": pvals[k], "p_holm": adj, "threshold": thr, "reject": bool(rej)}
    return out


def unit_bootstrap_indices(df: pd.DataFrame, n_boot: int, seed: int, cluster_col: str | None = None):
    """Yield, per replicate, a dict study -> array of resampled unit labels. Units are resampled with
    replacement within each study; with cluster_col, whole clusters are resampled (coarser sensitivity)."""
    rng = np.random.default_rng(seed)
    if cluster_col is None:
        units = {s: np.array(sorted(g["unit"].unique())) for s, g in df.groupby("study")}
        for _ in range(n_boot):
            yield {s: rng.choice(u, len(u), replace=True) for s, u in units.items()}
        return
    cl = {s: {c: np.array(sorted(gc["unit"].unique())) for c, gc in g.groupby(cluster_col)} for s, g in df.groupby("study")}
    for _ in range(n_boot):
        out = {}
        for s, d in cl.items():
            keys = sorted(d)
            pick = rng.choice(len(keys), len(keys), replace=True)
            out[s] = np.concatenate([d[keys[i]] for i in pick])
        yield out


def _wide(df: pd.DataFrame, value: str, cols: str) -> dict[str, pd.DataFrame]:
    """study -> DataFrame indexed by unit with one column per `cols` value."""
    return {s: g.pivot_table(index="unit", columns=cols, values=value, aggfunc="first")
            for s, g in df.groupby("study")}


# ------------------------------------------------------------------ H1
def h1_maxt(df: pd.DataFrame, models: list[str], anchor: str = "nb3", margin: float = CFG.H1_MARGIN,
            n_boot: int = CFG.N_BOOT, seed: int = CFG.SEED_BOOT, level: float = CFG.H1_LOWER_LEVEL,
            min_models: int = CFG.H1_MIN_MODELS, min_studies: int = CFG.H1_MIN_STUDIES,
            cluster_col: str | None = None) -> dict:
    """Simultaneous one-sided lower bounds for all Delta_ms = mean(y_m) - margin x mean(y_anchor) (max-t,
    cluster bootstrap). H1 holds if >= min_models models have a lower bound > 0 on >= min_studies studies.
    p_H1 = bootstrap probability that the max-t null statistic reaches the observed H1 statistic
    T = (min_models-th largest over models of the min_studies-th largest t_ms over studies)."""
    W = _wide(df, "y", "model")
    studies = sorted(W)
    others = [m for m in models if m != anchor]

    def deltas(sub: dict[str, pd.DataFrame]) -> np.ndarray:
        D = np.full((len(others), len(studies)), np.nan)
        for j, s in enumerate(studies):
            w = sub[s]
            for i, m in enumerate(others):
                if m in w and anchor in w:
                    D[i, j] = w[m].mean() - margin * w[anchor].mean()
        return D

    D0 = deltas(W)
    reps = []
    for idx in unit_bootstrap_indices(df, n_boot, seed, cluster_col):
        reps.append(deltas({s: W[s].loc[idx[s]] for s in studies}))
    R = np.stack(reps)
    se = np.nanstd(R, axis=0, ddof=1)
    se = np.where(se > 0, se, np.nan)
    with np.errstate(all="ignore"):
        tmax = np.nanmax(np.where(np.isfinite(se), (R - D0) / se, -np.inf), axis=(1, 2))
    tmax = tmax[np.isfinite(tmax)]
    if not len(tmax) or not np.isfinite(se).any():
        # degenerate panel (no bootstrap variation, e.g. every score 0): no test is possible; H1 does not hold
        return {"holds": False, "p": float("nan"), "critical_value": float("nan"), "statistic_T": float("nan"),
                "models_meeting": [], "n_studies_positive": dict.fromkeys(others, 0), "degenerate": True,
                "table": pd.DataFrame()}
    c = float(np.quantile(tmax, level))
    lb = D0 - c * se
    t = D0 / se
    n_pos = (lb > 0).sum(1)
    holds = int((n_pos >= min_studies).sum()) >= min_models
    t_sorted = -np.sort(-np.nan_to_num(t, nan=-np.inf), axis=1)
    per_model = t_sorted[:, min_studies - 1] if t_sorted.shape[1] >= min_studies else np.full(len(others), -np.inf)
    T = float(np.sort(per_model)[::-1][min_models - 1]) if len(per_model) >= min_models else -np.inf
    p = float((1 + (tmax >= T).sum()) / (len(tmax) + 1)) if np.isfinite(T) else 1.0
    table = pd.DataFrame([{"model": m, "study": s, "delta": D0[i, j], "se": se[i, j], "lower": lb[i, j],
                           "mean_model": W[s][m].mean() if m in W[s] else np.nan,
                           "mean_anchor": W[s][anchor].mean() if anchor in W[s] else np.nan}
                          for i, m in enumerate(others) for j, s in enumerate(studies)])
    return {"holds": bool(holds), "p": p, "critical_value": c, "statistic_T": T,
            "models_meeting": [m for i, m in enumerate(others) if n_pos[i] >= min_studies],
            "n_studies_positive": dict(zip(others, n_pos.tolist())), "table": table}


# ------------------------------------------------------------------ H2
def h2_emergence(df: pd.DataFrame, pairs: dict[str, tuple[str, str]], n_boot: int = CFG.N_BOOT,
                 seed: int = CFG.SEED_BOOT + 2, drop_labs: tuple = (), cluster_col: str | None = None) -> dict:
    """Mean paired difference T1 - T0, equal weights for labs and studies; one-sided cluster bootstrap."""
    W = _wide(df, "y", "model")
    studies = sorted(W)
    labs = [l for l in pairs if l not in drop_labs]

    def stat(sub):
        lab_means = []   # studies averaged within each lab first, so a lab with gaps keeps its full weight
        for l in labs:
            t0, t1 = pairs[l]
            vals = []
            for s in studies:
                w = sub[s]
                if t0 in w and t1 in w:
                    d = (w[t1] - w[t0]).dropna()  # sensitivity subsets (valid / aspect-compliant) leave gaps
                    if len(d):
                        vals.append(d.mean())
            if vals:
                lab_means.append(np.mean(vals))
        return float(np.mean(lab_means)) if lab_means else np.nan

    D = stat(W)
    reps = np.array([stat({s: W[s].loc[idx[s]] for s in studies}) for idx in unit_bootstrap_indices(df, n_boot, seed, cluster_col)])
    reps = reps[np.isfinite(reps)]
    p = float((1 + ((reps - D) >= D).sum()) / (len(reps) + 1)) if np.isfinite(D) and len(reps) else 1.0
    by_lab, levels, n_pairs, n_cells = {}, {}, {}, {}
    for l in labs:
        t0, t1 = pairs[l]
        # only images where both models have a score, and only studies with at least one such image
        both = [w for w in (W[s][[t0, t1]].dropna() for s in studies if t0 in W[s] and t1 in W[s]) if len(w)]
        n_pairs[l], n_cells[l] = int(sum(len(w) for w in both)), len(both)
        by_lab[l] = float(np.mean([(w[t1] - w[t0]).mean() for w in both])) if both else np.nan
        # equal-weight study means of each model on the paired (positions 1-5) images, for Figure 3
        levels[l] = {t: float(np.mean([w[m].mean() for w in both])) if both else np.nan
                     for t, m in (("t0", t0), ("t1", t1))}
    ci = [float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))] if len(reps) else [np.nan, np.nan]
    return {"estimate": D, "ci95": ci, "p": p, "by_lab": by_lab, "levels": levels, "n_pairs": n_pairs,
            "n_lab_studies": n_cells, "n_boot_finite": int(len(reps))}


# ------------------------------------------------------------------ H3 meta-analysis
def spearman_z(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None, int, str]:
    """Fisher z of Spearman rho with variance 1.06/(n-3); fixed rules for ties, constants and |rho| = 1."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 4:
        return None, None, n, "fewer than 4 images"
    if np.ptp(y) == 0 or np.ptp(x) == 0:
        return None, None, n, "constant predictor or score"
    rho = stats.spearmanr(x, y).statistic  # average ranks for ties
    note = ""
    if abs(rho) > CFG.RHO_CLIP:
        rho, note = math.copysign(CFG.RHO_CLIP, rho), "clipped"
    return float(np.arctanh(rho)), 1.06 / (n - 3), n, note


def reml_tau2(z: np.ndarray, v: np.ndarray) -> float:
    def nll(t2):
        w = 1 / (v + t2)
        mu = (w * z).sum() / w.sum()
        return 0.5 * (np.log(v + t2).sum() + np.log(w.sum()) + (w * (z - mu) ** 2).sum())
    r = optimize.minimize_scalar(nll, bounds=(0, max(1.0, 10 * np.var(z))), method="bounded")
    return float(max(0.0, r.x))


def partial_spearman_z(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float | None, float | None, int, str]:
    """Spearman rho of x and y controlling for w: Pearson correlation of the residuals of rank(x) and rank(y)
    after linear regression on rank(w). Fisher z with variance 1.06/(n-4) (one covariate)."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
    x, y, w = x[ok], y[ok], w[ok]
    n = len(x)
    if n < 5:
        return None, None, n, "fewer than 5 images"
    if np.ptp(y) == 0 or np.ptp(x) == 0:
        return None, None, n, "constant predictor or score"
    rx, ry, rw = (stats.rankdata(a) for a in (x, y, w))
    W = np.column_stack([np.ones(n), rw])
    res = [a - W @ np.linalg.lstsq(W, a, rcond=None)[0] for a in (rx, ry)]
    if min(np.std(r) for r in res) == 0:
        return None, None, n, "predictor or score explained by the covariate"
    rho = float(np.corrcoef(*res)[0, 1])
    note = ""
    if abs(rho) > CFG.RHO_CLIP:
        rho, note = math.copysign(CFG.RHO_CLIP, rho), "clipped"
    return float(np.arctanh(rho)), 1.06 / (n - 4), n, note


def meta(z: np.ndarray, v: np.ndarray, one_sided: str = "greater") -> dict:
    """Random-effects meta-analysis: REML tau^2, Hartung-Knapp-Sidik-Jonkman SE truncated so it is never
    smaller than the REML (Wald) SE; t with k-1 df."""
    k = len(z)
    t2 = reml_tau2(z, v)
    w = 1 / (v + t2)
    mu = float((w * z).sum() / w.sum())
    se_reml = float(np.sqrt(1 / w.sum()))
    q = float((w * (z - mu) ** 2).sum() / (k - 1)) if k > 1 else 1.0
    se_hk = float(np.sqrt(q / w.sum()))
    se = max(se_hk, se_reml)
    tcrit = stats.t.ppf(0.975, k - 1)
    tstat = mu / se
    p = float(stats.t.sf(tstat, k - 1)) if one_sided == "greater" else float(stats.t.cdf(tstat, k - 1))
    wf = 1 / v
    Q = float((wf * (z - (wf * z).sum() / wf.sum()) ** 2).sum())
    I2 = max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0
    pi = (mu - tcrit * np.sqrt(se ** 2 + t2), mu + tcrit * np.sqrt(se ** 2 + t2)) if k > 2 else (np.nan, np.nan)
    return {"k": k, "z": mu, "rho": float(np.tanh(mu)), "se": se, "se_reml": se_reml, "se_hksj": se_hk,
            "ci_rho": [float(np.tanh(mu - tcrit * se)), float(np.tanh(mu + tcrit * se))], "p_one_sided": p,
            "tau2": t2, "I2": I2, "Q": Q, "pi_rho": [float(np.tanh(pi[0])), float(np.tanh(pi[1]))]}


def h3(images: pd.DataFrame, predictor: str, score_col: str = "y_mean", covariate: str | None = None) -> dict:
    """images: one row per (study, image) with predictor and the model-averaged score. With covariate, the
    per-study statistic is the partial Spearman rho controlling for it (design §8, also reported)."""
    rows = []
    for s, g in images.groupby("study"):
        x, y = g[predictor].to_numpy(float), g[score_col].to_numpy(float)
        z, v, n, note = (spearman_z(x, y) if covariate is None
                         else partial_spearman_z(x, y, g[covariate].to_numpy(float)))
        rows.append({"study": s, "n": n, "z": z, "v": v, "rho": float(np.tanh(z)) if z is not None else None, "note": note})
    tab = pd.DataFrame(rows)
    use = tab.dropna(subset=["z"])
    res = meta(use["z"].to_numpy(), use["v"].to_numpy())
    loo = {}
    for s in use["study"]:
        u = use[use["study"] != s]
        if len(u) >= 3:
            loo[s] = meta(u["z"].to_numpy(), u["v"].to_numpy())["rho"]
    return {**res, "studies": tab, "leave_one_out_rho": loo}


# ------------------------------------------------------------------ Experiment 3b
def paired_effect(diffs: pd.DataFrame, n_boot: int = CFG.N_BOOT, seed: int = CFG.SEED_BOOT + 4,
                  alternative: str = "greater") -> dict:
    """diffs: one row per (study, parent) with the model-averaged paired difference 'd'.
    Estimate = mean over studies of the within-study mean; one-sided cluster bootstrap over parents."""
    by = {s: g["d"].to_numpy(float) for s, g in diffs.groupby("study")}
    est = float(np.mean([v.mean() for v in by.values()]))
    rng = np.random.default_rng(seed)
    reps = np.array([np.mean([rng.choice(v, len(v), replace=True).mean() for v in by.values()]) for _ in range(n_boot)])
    if alternative == "greater":
        p = float((1 + ((reps - est) >= est).sum()) / (n_boot + 1))
    else:
        p = float((1 + ((reps - est) <= est).sum()) / (n_boot + 1))
    return {"estimate": est, "ci95": [float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))], "p": p,
            "per_study": {s: float(v.mean()) for s, v in by.items()}, "n_parents": int(sum(len(v) for v in by.values()))}


def mixed_model(long: pd.DataFrame) -> dict:
    """Secondary: score ~ treated + (1 + treated | study) + (1 + treated | model) + (1 | parent), REML.
    statsmodels has no Satterthwaite df; the test uses t with (number of studies - 1) df (pre-registered
    substitute, see prereg/CHANGELOG.md)."""
    import warnings
    import statsmodels.formula.api as smf
    d = long.reset_index(drop=True).copy()
    d["treated"] = d["treated"].astype(float)
    d["y"] = d["y"].astype(float)
    d["g"] = 1
    vc = {"study": "0 + C(study)", "study_t": "0 + C(study):treated", "model": "0 + C(model)",
          "model_t": "0 + C(model):treated", "parent": "0 + C(parent)"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md = smf.mixedlm("y ~ treated", d, groups="g", vc_formula=vc, re_formula="0")
        # The standard error can depend on where the optimiser stops, so fit with several and keep the converged
        # fit with the highest likelihood; every fit is reported (CHANGELOG 63).
        fits = {}
        for m in ("bfgs", "lbfgs", "powell", "cg"):
            try:
                fits[m] = md.fit(reml=True, method=m)
            except Exception:  # noqa: BLE001
                continue
    if not fits:
        return {"converged": False, "p_two_sided": None, "fits": {}}
    k = d["study"].nunique()
    pval = lambda f: float(2 * stats.t.sf(abs(f.params["treated"] / f.bse["treated"]), k - 1))  # noqa: E731
    ok = {m: f for m, f in fits.items() if f.converged and np.isfinite(f.bse["treated"])} or fits
    best = max(ok, key=lambda m: ok[m].llf)
    fit = fits[best]
    b, se = float(fit.params["treated"]), float(fit.bse["treated"])
    return {"estimate": b, "se": se, "df": k - 1, "p_two_sided": pval(fit), "optimizer": best,
            "variance_components": {n: float(v) for n, v in zip(fit.model.exog_vc.names, fit.vcomp)},
            "converged": bool(fit.converged),
            "fits": {m: {"converged": bool(f.converged), "llf": float(f.llf), "se": float(f.bse["treated"]),
                         "p_two_sided": pval(f)} for m, f in fits.items()}}


def cluster_ci(values: pd.DataFrame, n_boot: int = 2000, seed: int = CFG.SEED_BOOT + 6) -> tuple[float, float, float]:
    """Mean over studies of within-study means, with a cluster-bootstrap 95 % interval (units within studies)."""
    by = {s: g["y"].to_numpy(float) for s, g in values.groupby("study")}
    est = float(np.mean([v.mean() for v in by.values()]))
    rng = np.random.default_rng(seed)
    reps = [np.mean([rng.choice(v, len(v)).mean() for v in by.values()]) for _ in range(n_boot)]
    return est, float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))
