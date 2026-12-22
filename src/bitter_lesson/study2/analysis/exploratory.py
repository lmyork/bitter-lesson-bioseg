"""Exploratory analyses added after the results were seen (CHANGELOG 69). None is registered; none changes a
registered score, test or verdict. They answer questions the registered tests leave open:

progress        skill against release month for every model with a known month, on the paired images
                (positions 1-5), with an image-bootstrap interval for the slope
paired_changes  current minus earliest model per lab and study (primary score, as in H2)
gains           where the gain from earliest to current landed: the registered easy and hard studies
variance        how much of the score is the study, the image and the model (balanced sums of squares, exp1)
best_of_two     a second draw per image and keeping the better one; picking the best current model per image
breadth         studies where each model reached the H1 margin on average, against those its simultaneous lower
                bound established
h1_monte_carlo  the registered H1 bootstrap repeated with other seeds (Monte Carlo error of a borderline bound)
signflip        exact parent-level sign-flip tests for H4 and H5' (sensitivity to the parent bootstrap)

Everything reads the score tables and output/study2/outputs.csv; nothing calls a model."""

from __future__ import annotations

import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import config as C
from ..models import BY_TAG, PAIRS_T0_T1, T1, T1_NO_GROK, release_month
from . import hypotheses as H
from . import stats as S
from .figures import GRID, INK, INK2, SERIES, STUDY_LABEL, _style

SEED = 20261222


def _outputs() -> pd.DataFrame:
    p = C.OUT / "outputs.csv"
    return pd.read_csv(p, dtype={"image_id": str}, low_memory=False) if p.is_file() else pd.DataFrame()


def _first(o: pd.DataFrame, exps) -> pd.DataFrame:
    d = o[o["experiment"].isin(exps) & (o["arm"] == "base") & (o["draw"] == 1)].copy()
    d["skill"] = pd.to_numeric(d["skill"], errors="coerce")
    d["y"] = pd.to_numeric(d["primary_score"], errors="coerce").fillna(0.0)  # refusals and errors score 0
    return d


def _ordinal(ym: str) -> float:
    return 12 * int(ym[:4]) + int(ym[5:7]) - 1


# ------------------------------------------------------------------ progress
def progress(o: pd.DataFrame, n_boot: int = 2000) -> dict:
    d = _first(o, ["exp1", "exp2", "refs"])
    paired = set(d.loc[d["experiment"] == "exp2", "item_uid"])
    d = d[d["item_uid"].isin(paired)]
    tags = sorted(t for t in d["model"].unique() if t in BY_TAG and release_month(t))
    W = d[d["model"].isin(tags)].pivot_table(index=["study", "item_uid"], columns="model", values="skill")[tags]
    x = np.array([_ordinal(release_month(t)) for t in tags]) / 12.0

    def fit(means: np.ndarray) -> tuple[float, float]:
        b = np.polyfit(x, means, 1)
        return float(b[0]), float(np.corrcoef(x, means)[0, 1])

    est, r = fit(W.mean().to_numpy())
    rng = np.random.default_rng(SEED)
    groups = [g.to_numpy() for _, g in W.groupby(level="study")]
    reps = []
    for _ in range(n_boot):
        rs = np.vstack([g[rng.integers(0, len(g), len(g))] for g in groups])
        reps.append(fit(np.nanmean(rs, axis=0))[0])
    return {"slope_per_year": est, "ci95": [float(np.quantile(reps, .025)), float(np.quantile(reps, .975))],
            "pearson_r": r, "n_models": len(tags), "n_images": int(len(W)),
            "models": {t: {"month": release_month(t), "skill": float(W[t].mean()), "gen": BY_TAG[t].gen,
                           "lab": BY_TAG[t].lab} for t in tags}}


# ------------------------------------------------------------------ earliest -> current
def paired_changes(o: pd.DataFrame) -> pd.DataFrame:
    d = _first(o, ["exp1", "exp2"])
    paired = set(d.loc[d["experiment"] == "exp2", "item_uid"])
    d = d[d["item_uid"].isin(paired)]
    rows = []
    for lab, (t0, t1) in PAIRS_T0_T1.items():
        a = d[d["model"] == t0].set_index("item_uid")
        b = d[d["model"] == t1].set_index("item_uid")
        j = a[["study", "y"]].join(b[["y"]], rsuffix="_1", how="inner")
        for s, g in j.groupby("study"):
            rows.append({"lab": lab, "study": s, "t0": float(g["y"].mean()), "t1": float(g["y_1"].mean()),
                         "change": float((g["y_1"] - g["y"]).mean()), "n": int(len(g))})
    return pd.DataFrame(rows)


def gains(pc: pd.DataFrame) -> dict:
    by = pc.groupby("study")["change"].mean()
    mbs = pd.read_csv(C.OUT / "analysis" / "model_by_study.csv")
    m = mbs[mbs["model"].isin(T1)].groupby("study")["mean"].mean().sort_values()   # as StudiesEasy / StudiesHard
    easy, hard = list(m.index[::-1][:3]), list(m.index[:3])
    rho = float(pd.Series(by).corr(m.reindex(by.index), method="spearman"))
    return {"per_study": by.to_dict(), "easy": easy, "hard": hard, "easy_mean": float(by[easy].mean()),
            "hard_mean": float(by[hard].mean()), "max_study": by.idxmax(), "max": float(by.max()),
            "min_study": by.idxmin(), "min": float(by.min()), "spearman_gain_vs_level": rho}


# ------------------------------------------------------------------ variance
def variance(o: pd.DataFrame) -> dict:
    """Balanced exp1 panel (10 current models x 10 images x 10 studies), skill. Shares of the total sum of squares:
    study, image within study, model, model x study, and the remainder (model x image within study)."""
    d = _first(o, ["exp1"])
    d = d[d["model"].isin(T1)]
    y, gm = d["skill"], d["skill"].mean()
    ss = lambda v: float(((v - gm) ** 2).sum())  # noqa: E731
    st = d.groupby("study")["skill"].transform("mean")
    im = d.groupby("item_uid")["skill"].transform("mean")
    mo = d.groupby("model")["skill"].transform("mean")
    ms = d.groupby(["model", "study"])["skill"].transform("mean")
    tot = ss(y)
    out = {"study": ss(st) / tot, "image_within_study": float(((im - st) ** 2).sum()) / tot,
           "model": ss(mo) / tot, "model_x_study": float(((ms - mo - st + gm) ** 2).sum()) / tot}
    out["remainder"] = 1 - sum(out.values())
    P = d.pivot_table(index=["study", "item_uid"], columns="model", values="skill")
    Pc = P.sub(P.groupby(level="study").transform("mean"))
    c = Pc.corr().to_numpy()
    out["cross_model_image_r"] = float(c[np.triu_indices_from(c, 1)].mean())
    return out


# ------------------------------------------------------------------ more draws, more models
def best_of_two(o: pd.DataFrame) -> dict:
    d1 = _first(o, ["exp1"])
    d2 = o[o["experiment"] == "draws2"].copy()
    d2["skill2"] = pd.to_numeric(d2["skill"], errors="coerce")
    m = d2[["item_uid", "model", "skill2"]].merge(d1[["item_uid", "model", "skill"]], on=["item_uid", "model"])
    P = d1[d1["model"].isin(T1)].pivot_table(index="item_uid", columns="model", values="skill")
    nb3 = m[m["model"] == "nb3"]
    return {"n": int(len(m)), "n_models": int(m["model"].nunique()), "first": float(m["skill"].mean()),
            "second": float(m["skill2"].mean()), "best": float(np.maximum(m["skill"], m["skill2"]).mean()),
            "nb3_first": float(nb3["skill"].mean()), "nb3_best": float(np.maximum(nb3["skill"], nb3["skill2"]).mean()),
            "best_single_model": float(P.mean().max()), "best_model_per_image": float(P.max(axis=1).mean())}


def breadth() -> dict:
    t = pd.read_csv(C.OUT / "analysis" / "h1_lower_bounds.csv")
    g = t.groupby("model")
    return {m: {"point": int((v["delta"] > 0).sum()), "shown": int((v["lower"] > 0).sum())} for m, v in g}


# ------------------------------------------------------------------ H1 Monte Carlo error
def _h1_fast(W: dict[str, pd.DataFrame], studies, others, anchor, n_boot, seed, level, margin):
    """The registered max-t computation (stats.h1_maxt) with the same random draws, vectorised: each replicate's
    resampled means come from a count matrix, so many seeds can be run."""
    rng = np.random.default_rng(seed)
    units = {s: np.array(sorted(W[s].index)) for s in studies}
    counts = {s: np.zeros((n_boot, len(units[s]))) for s in studies}
    for b in range(n_boot):
        for s in studies:
            pick = rng.choice(units[s], len(units[s]), replace=True)
            counts[s][b] = np.bincount(np.searchsorted(units[s], pick), minlength=len(units[s]))
    D0 = np.full((len(others), len(studies)), np.nan)
    R = np.full((n_boot, len(others), len(studies)), np.nan)
    for j, s in enumerate(studies):
        w = W[s].loc[units[s]]
        n = len(units[s])
        a = w[anchor].to_numpy(float)
        for i, m in enumerate(others):
            if m not in w:
                continue
            v = w[m].to_numpy(float)
            D0[i, j] = v.mean() - margin * a.mean()
            R[:, i, j] = counts[s] @ (v - margin * a) / n
    se = np.nanstd(R, axis=0, ddof=1)
    se = np.where(se > 0, se, np.nan)
    with np.errstate(all="ignore"):
        tmax = np.nanmax(np.where(np.isfinite(se), (R - D0) / se, -np.inf), axis=(1, 2))
    c = float(np.quantile(tmax[np.isfinite(tmax)], level))
    return ((D0 - c * se) > 0).sum(1)


def h1_monte_carlo(n_seeds: int = 100) -> dict:
    e1 = H.load("exp1")
    a = e1[e1["draw"] == 1].copy()
    a["y"] = H.primary(a)
    a = a[a["model"].isin(T1)]
    W = S._wide(a, "y", "model")
    studies = sorted(W)
    others = [m for m in T1 if m != "nb3"]
    args = (W, studies, others, "nb3", C.N_BOOT)
    registered = _h1_fast(*args, C.SEED_BOOT, C.H1_LOWER_LEVEL, C.H1_MARGIN)
    runs = np.array([_h1_fast(*args, SEED + k, C.H1_LOWER_LEVEL, C.H1_MARGIN) for k in range(n_seeds)])
    holds = ((runs >= C.H1_MIN_STUDIES).sum(1) >= C.H1_MIN_MODELS)
    meet = {m: float((runs[:, i] >= C.H1_MIN_STUDIES).mean()) for i, m in enumerate(others)}
    return {"n_seeds": n_seeds, "n_boot": C.N_BOOT, "registered_seed_n_pos": dict(zip(others, registered.tolist())),
            "share_seeds_h1_holds": float(holds.mean()), "share_seeds_model_meets": meet}


# ------------------------------------------------------------------ H4 / H5' parent sign-flip
def _signflip(per_parent: pd.DataFrame, alternative: str) -> dict:
    """Exact sign-flip test over parents, keeping the registered statistic (mean over studies of the within-study
    mean). Assumes each parent's model-averaged difference is symmetric about 0 under the null."""
    by = [g["d"].to_numpy(float) for _, g in per_parent.groupby("study")]
    w = np.concatenate([np.full(len(v), 1.0 / (len(by) * len(v))) for v in by])
    d = np.concatenate(by)
    obs = float((w * d).sum())
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
    null = signs @ (w * d)
    p = float(((null >= obs - 1e-12) if alternative == "greater" else (null <= obs + 1e-12)).mean())
    return {"estimate": obs, "p_one_sided": p, "n_parents": int(len(d))}


def signflip() -> dict:
    z, sp, e1 = H.load("zoom"), H.load("separation"), H.load("exp1")
    out = {}
    if len(z):
        if "ref_target_px" in z:
            no_t = set(zip(z.loc[z["ref_target_px"] == 0, "study"], z.loc[z["ref_target_px"] == 0, "image_id"]))
            z = z[[k not in no_t for k in zip(z["study"], z["image_id"])]]
        d, _ = H.paired_diffs(z[z["arm"] == "zoom2x"], z[z["arm"] == "zoom1x"], T1_NO_GROK)
        out["H4"] = _signflip(d, "greater")
    if len(sp):
        d, _ = H.paired_diffs(sp, e1[(e1["draw"] == 1) & (e1["arm"] == "base")], T1_NO_GROK)
        out["H5p"] = _signflip(d, "less")
    if len(out) == 2:
        out["holm"] = S.holm({k: out[k]["p_one_sided"] for k in ("H4", "H5p")})
    return out


# ------------------------------------------------------------------ JPEG check on PNG outputs only
def jpeg_png_only(o: pd.DataFrame) -> dict:
    """The registered JPEG re-score pools outputs that were JPEG already (re-encoding them changes nothing);
    this keeps only outputs returned as PNG."""
    j, e1 = H.load("exp1_jpeg"), H.load("exp1")
    if not (len(j) and len(e1)):
        return {}
    m = H._with_y(e1).merge(H._with_y(j), on=H.KEY, suffixes=("", "_jpeg"))
    if "returned_format" not in m:
        f = o[o["experiment"] == "exp1"][["model", "study", "image_id", "returned_format"]]
        m = m.astype({"image_id": str}).merge(f.astype({"image_id": str}), on=["model", "study", "image_id"])
    d = (m["y_jpeg"] - m["y"])[m["returned_format"] == "png"]
    return {"n": int(len(d)), "mean": float(d.mean()), "mean_abs": float(d.abs().mean()),
            "max_abs": float(d.abs().max())}


# ------------------------------------------------------------------ figures
LAB_COLOUR = {lab: SERIES[i % len(SERIES)] for i, lab in enumerate(PAIRS_T0_T1)}
# label placement where points crowd (points per tag: dx, dy in points, alignment)
LABEL_OFFSET = {"gpt26s": (-6, 7, "right"), "seedream55": (-6, -6, "right"), "kontext": (0, 10, "center"),
                "kontext_dev": (-4, -11, "center"), "qwen1": (7, -5, "left"), "nb1": (6, 0, "left"),
                "seedream4": (6, 3, "left"), "nb3": (-6, 5, "right"), "flux31": (-6, 6, "right")}


def fig_progress(pr: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    ms = pr["models"]
    x = lambda t: _ordinal(ms[t]["month"]) / 12.0  # noqa: E731
    for lab, (t0, t1) in PAIRS_T0_T1.items():
        if t0 in ms and t1 in ms:
            ax.plot([x(t0), x(t1)], [ms[t0]["skill"], ms[t1]["skill"]], color=LAB_COLOUR[lab], lw=1.4, alpha=.8)
    for t, v in ms.items():
        col = LAB_COLOUR.get(v["lab"], INK2)
        mk = {"T0": "o", "T1": "o", "R": "s"}.get(v["gen"], "o")
        ax.scatter(x(t), v["skill"], s=34, marker=mk, color=col if v["gen"] != "T0" else "white",
                   edgecolor=col, lw=1.5, zorder=3)
        dx, dy, ha = LABEL_OFFSET.get(t, (5, 2, "left"))
        ax.annotate(BY_TAG[t].name, (x(t), v["skill"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.2,
                    color=INK, ha=ha, va="center")
    xs = np.array([x(t) for t in ms])
    b = np.polyfit(xs, [v["skill"] for v in ms.values()], 1)
    gx = np.linspace(xs.min() - .05, xs.max() + .05, 2)
    ax.plot(gx, np.polyval(b, gx), color=INK2, lw=1, ls="--", zorder=1)
    yrs = range(int(np.floor(xs.min())), int(np.ceil(xs.max())) + 1)
    ticks = [y + q / 12 for y in yrs for q in (0, 6) if xs.min() - .1 <= y + q / 12 <= xs.max() + .1]
    ax.set_xticks(ticks, [f"{int(t)}-{'01' if abs(t % 1) < 1e-6 else '07'}" for t in ticks])
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("overall skill (paired images)", color=INK)
    ax.set_xlabel("release month", color=INK)
    ax.set_title(f"+{pr['slope_per_year']:.2f} skill per year (95% CI {pr['ci95'][0]:.2f} to {pr['ci95'][1]:.2f}), "
                 f"r = {pr['pearson_r']:.2f}", fontsize=8, color=INK, loc="left")
    _style(ax)
    ax.grid(axis="x", color=GRID, lw=0.4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_paired(pc: pd.DataFrame, gn: dict, path) -> None:
    order = sorted(gn["per_study"], key=gn["per_study"].get, reverse=True)
    M = pc.pivot(index="lab", columns="study", values="change").reindex(columns=order).reindex(list(PAIRS_T0_T1))
    lim = float(np.nanmax(np.abs(M.to_numpy())))
    fig, ax = plt.subplots(figsize=(7.0, 2.5), dpi=200)
    im = ax.imshow(M.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for (i, j), v in np.ndenumerate(M.to_numpy()):
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if abs(v) > .6 * lim else INK)
    ax.set_xticks(range(len(order)), [STUDY_LABEL[s] for s in order], rotation=30, ha="right", fontsize=7)
    ax.set_yticks(range(len(M.index)), M.index, fontsize=7)
    for s in gn["hard"]:
        ax.get_xticklabels()[order.index(s)].set_fontweight("bold")
    cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.01)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("current - earliest", fontsize=7)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(out_dir=None, n_seeds: int = 100) -> dict:
    out_dir = out_dir or (C.OUT / "analysis")
    o = _outputs()
    if not len(o):
        return {}
    pc = paired_changes(o)
    res = {"progress": progress(o), "paired_changes": pc.to_dict(orient="records"),
           "n_improved": int((pc["change"] > 0).sum()), "n_pairs": int(len(pc)),
           "declined": [f"{r.lab}/{r.study}" for r in pc.itertuples() if r.change <= 0],
           "gains": gains(pc), "variance": variance(o), "best_of_two": best_of_two(o), "breadth": breadth(),
           "h1_monte_carlo": h1_monte_carlo(n_seeds), "signflip": signflip(), "jpeg_png_only": jpeg_png_only(o)}
    (out_dir / "exploratory.json").write_text(json.dumps(H.jsonable(res), indent=1))
    figs = C.OUT / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig_progress(res["progress"], figs / "fig0_progress.png")
    fig_paired(pc, res["gains"], figs / "fig3b_paired_change.png")
    return res
