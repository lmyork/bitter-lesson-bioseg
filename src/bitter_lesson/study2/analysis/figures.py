"""Paper figures 2, 3, 5, 6 (design §11) from the analysis outputs. Static print figures: values carry
direct labels or a legend, colour is never the only identity cue, one y-axis per panel."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .. import config as C
from ..models import BY_TAG, PAIRS_T0_T1, T1

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"])
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
STUDY_LABEL = {s.key: s.title.split(" (")[0] for s in C.STUDIES}

# Figures are drawn at the size they are printed (inches), so a font size here is the size on the page.
TEXT_W, COL_W = 7.06, 3.42           # text width and column width of the preprint
MIN_PT = 7.0                         # smallest text allowed in any figure; save() refuses anything smaller
STYLE = {"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5,
         "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
         "axes.titlelocation": "left"}
plt.rcParams.update(STYLE)


def save(fig, path, dpi: int = 300) -> None:
    """Write a figure after checking that it fits the page at full size and that no text prints below MIN_PT."""
    from matplotlib.text import Text
    if fig.get_figwidth() > TEXT_W + 0.01:
        raise ValueError(f"{path}: {fig.get_figwidth():.2f} in wide; it would be shrunk to fit the page")
    small = {x.get_text(): x.get_fontsize() for x in fig.findobj(Text)
             if x.get_visible() and x.get_text().strip() and x.get_fontsize() < MIN_PT}
    if small:
        raise ValueError(f"{path}: text below {MIN_PT} pt: {small}")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def heatmap(mbs: pd.DataFrame, path, ceiling: pd.Series | None = None, floor: pd.Series | None = None):
    """Figure 2: current model x study mean primary score as decoded (sequential blue), each cell printing the
    mean and its 95% interval; the last rows, set apart, give the perfect answer read back from the output grid
    and the best constant answer (the per-image ceiling and floor of the skill scale, averaged)."""
    d = mbs[mbs["model"].isin(T1)].pivot(index="model", columns="study", values="mean")
    order = d.mean(1).sort_values(ascending=False).index
    cols = [s.key for s in C.STUDIES if s.key in d.columns]
    d = d.loc[order, cols]
    lo = mbs[mbs["model"].isin(T1)].pivot(index="model", columns="study", values="lo").reindex(index=order, columns=cols)
    hi = mbs[mbs["model"].isin(T1)].pivot(index="model", columns="study", values="hi").reindex(index=order, columns=cols)
    rows = [BY_TAG[m].name for m in d.index]
    mat = d.to_numpy(float)
    if ceiling is not None:
        mat = np.vstack([mat, ceiling.reindex(cols).to_numpy(float)])
        rows.append("Perfect answer (ceiling)")
    if floor is not None:
        mat = np.vstack([mat, floor.reindex(cols).to_numpy(float)])
        rows.append("Constant answer (floor)")
    fig, ax = plt.subplots(figsize=(TEXT_W, 0.36 * len(rows) + 1.05))
    ax.imshow(mat, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isfinite(v):
                continue
            col = "white" if v > 0.6 else INK
            if i < d.shape[0]:
                ax.text(j, i - 0.19, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color=col)
                ax.text(j, i + 0.24, f"{lo.iat[i, j]:.2f}\u2013{hi.iat[i, j]:.2f}".replace("0.", "."), ha="center",
                        va="center", fontsize=7, color=col)
            else:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color=col, style="italic")
    if ceiling is not None:
        ax.axhline(d.shape[0] - 0.5, color="white", lw=3)
    ax.set_xticks(range(len(cols)), [STUDY_LABEL[s] for s in cols], rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_title("Mean primary score per study, with its 95% interval below", color=INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    save(fig, path)


def _dodge(vals: list[float], gap: float) -> list[float]:
    """Label y positions: the values, pushed apart to at least gap, keeping their order and mean offset small."""
    order = np.argsort(vals)
    pos = np.array(vals, float)[order]
    for _ in range(50):
        moved = False
        for i in range(1, len(pos)):
            d = pos[i] - pos[i - 1]
            if d < gap:
                shift = (gap - d) / 2
                pos[i - 1] -= shift
                pos[i] += shift
                moved = True
        if not moved:
            break
    out = np.empty(len(pos))
    out[order] = pos
    return out.tolist()


def emergence(levels: dict, path, ylabel: str = "mean primary score over studies"):
    """Figure 3: per lab, equal-weight mean over studies of T0 and T1 on the same positions 1-5 images (from the
    H2 result, so the figure shows exactly the paired data that H2 tests; slope chart, direct labels)."""
    fig, ax = plt.subplots(figsize=(COL_W, 3.1))
    labs = [l for l in PAIRS_T0_T1 if l in levels]
    a = [levels[l]["t0"] for l in labs]
    b = [levels[l]["t1"] for l in labs]
    ya, yb = _dodge(a, 0.05), _dodge(b, 0.05)
    for i, lab in enumerate(labs):
        c = SERIES[list(PAIRS_T0_T1).index(lab)]  # colour follows the lab, never its rank
        ax.plot([0, 1], [a[i], b[i]], color=c, lw=1.8, marker="o", ms=7, mec="white", mew=1.5, zorder=3)
        ax.text(1.06, yb[i], f"{lab}  {b[i]:.2f}", va="center", color=INK)
        ax.text(-0.06, ya[i], f"{a[i]:.2f}", va="center", ha="right", color=INK2)
    ax.set_xticks([0, 1], ["earliest model", "current model"])
    ax.set_xlim(-0.35, 2.1)
    ax.set_ylim(0, 1)
    ax.set_ylabel(ylabel, color=INK)
    _style(ax)
    fig.tight_layout()
    save(fig, path)


def forest(h3: dict, title: str, path):
    """Figure 5: per-study Spearman rho with the pooled estimate and its interval."""
    tab = pd.DataFrame(h3["studies"]).dropna(subset=["z"])
    fig, ax = plt.subplots(figsize=(COL_W, 0.23 * len(tab) + 0.95))
    for i, r in enumerate(tab.itertuples()):
        se = np.sqrt(r.v)
        lo, hi = np.tanh(r.z - 1.96 * se), np.tanh(r.z + 1.96 * se)
        ax.plot([lo, hi], [i, i], color=INK2, lw=1.2)
        ax.plot(r.rho, i, "s", color=SERIES[0], ms=5)
    y = len(tab) + 0.6
    ax.plot(h3["ci_rho"], [y, y], color=INK, lw=2)
    ax.plot(h3["rho"], y, "D", color=INK, ms=6)
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(list(range(len(tab))) + [y], [STUDY_LABEL[s] for s in tab["study"]] + ["pooled"])
    ax.set_xlim(-1, 1)
    ax.set_xlabel("rank correlation with score (Spearman)", color=INK)
    ax.set_title(title, color=INK)
    _style(ax)
    ax.grid(axis="x", color=GRID, lw=0.6)
    fig.tight_layout()
    save(fig, path)


def paired(effects: dict[str, dict], path):
    """Figure 6: per-study model-averaged paired differences for H4 and H5', with the overall estimate."""
    keys = [k for k in ("H4", "H5p") if k in effects]
    fig, axes = plt.subplots(len(keys), 1, figsize=(COL_W, 2.55 * len(keys)), squeeze=False)
    names = {"H4": "Zoom (H4): drawn at 2x minus 1x", "H5p": "Added noise (H5\u2032): noisy minus original"}
    for ax, k in zip(axes[:, 0], keys):
        e = effects[k]
        ps = e["per_study"]
        studies = list(ps)
        ax.plot([ps[s] for s in studies], range(len(studies)), "o", color=SERIES[1 if k == "H5p" else 0], ms=7,
                mec="white", mew=1.5)
        y = len(studies) + 0.6
        ax.plot(e["ci95"], [y, y], color=INK, lw=2)
        ax.plot(e["estimate"], y, "D", color=INK, ms=7)
        ax.axvline(0, color=INK2, lw=0.8, ls=":")
        ax.set_yticks(list(range(len(studies))) + [y], [STUDY_LABEL[s] for s in studies] + ["all studies"])
        ax.set_xlabel("difference in target score", color=INK)
        ax.set_title(names[k], color=INK)
        _style(ax)
        ax.grid(axis="x", color=GRID, lw=0.6)
    fig.tight_layout()
    save(fig, path)


def scorecard_fig(card: pd.DataFrame, path):
    """Benchmark scorecard (§7.4): one panel per headline score in two rows, models in the same order (by overall
    skill), dot = estimate, bar = 95 % cluster-bootstrap interval, value printed beside each dot."""
    from .scorecard import LABELS, SCORES
    keys = [k for k in SCORES if k in card]
    card = card.sort_values(["rank", "overall"] if "rank" in card else "overall",
                            ascending=[False, True] if "rank" in card else True)
    n, nc = len(card), 4
    nr = int(np.ceil(len(keys) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(TEXT_W, nr * (0.165 * n + 0.62)), sharey=True, squeeze=False)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    for ax, k in zip(axes.flat, keys):
        y = np.arange(n)
        ax.hlines(y, card[f"{k}_lo"], card[f"{k}_hi"], color=INK2, lw=1.4)
        ax.plot(card[k], y, "o", color=SERIES[0] if k == "overall" else INK, ms=4, mew=0, zorder=3)
        for yi, v in zip(y, card[k]):
            if np.isfinite(v):
                ax.text(1.05, yi, f"{v:.2f}", va="center", fontsize=7.5, color=INK, transform=ax.get_yaxis_transform())
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        if "tier" in card:  # models in one tier are not separated by the benchmark (rank intervals overlap)
            tiers = card["tier"].to_numpy()
            for b in np.where(tiers[1:] != tiers[:-1])[0]:
                ax.axhline(b + 0.5, color=INK2, lw=0.6, ls="--")
        st = int(card[f"{k}_studies"].max()) if f"{k}_studies" in card else 0
        ax.set_title(f"{LABELS[k]} ({st})", color=INK)
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.6)
    axes[0][0].set_yticks(np.arange(n), card["name"])
    axes[0][0].set_ylim(-0.6, n - 0.4)
    fig.tight_layout(w_pad=1.6, h_pad=1.2)
    save(fig, path)


# label placement in value_fig where points crowd (points: dx, dy, alignment)
VALUE_OFFSET = {"hy35": (4, 18, "right"), "minimax3": (0, 17, "left"), "gpt26s": (7, -6, "left"), "klein": (3, -13, "left"),
                "nb3": (7, 3, "left"), "muse2": (7, 7, "left")}


def value_fig(card: pd.DataFrame, path):
    """Score per cost (§7.4): overall skill (95 % interval) against cost per image on a log axis; filled dots
    current generation, open dots earliest generation; the cost-skill frontier as a step line; every model
    labelled directly."""
    c = card.dropna(subset=["cost_per_image", "overall"]).sort_values("cost_per_image")
    fig, ax = plt.subplots(figsize=(TEXT_W, 3.7))
    f = c[c["on_frontier"]].sort_values("cost_per_image")
    if len(f) > 1:
        ax.step(f["cost_per_image"], f["overall"], where="post", color=SERIES[0], lw=1.2, alpha=0.6, zorder=1,
                label="cost-skill frontier")
    for r in c.itertuples():
        t0 = getattr(r, "gen", "") == "T0"
        mk = "s" if getattr(r, "gen", "") == "R" else "o"
        if hasattr(r, "overall_lo") and np.isfinite(r.overall_lo):
            ax.vlines(r.cost_per_image, r.overall_lo, r.overall_hi, color=INK2, lw=1)
        ax.plot(r.cost_per_image, r.overall, mk, ms=6.5, mew=1.5, zorder=3,
                mfc="white" if t0 else SERIES[0], mec=SERIES[0])
    for r in c.itertuples():
        dx, dy, ha = VALUE_OFFSET.get(r.model if hasattr(r, "model") else r.Index, (6, 0, "left"))
        ax.annotate(r.name, (r.cost_per_image, r.overall), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center", fontsize=7.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("cost per image (USD, log scale)", color=INK)
    ax.set_ylabel("overall skill", color=INK)
    ax.set_ylim(0, 0.8)
    ax.set_xlim(c["cost_per_image"].min() / 1.5, c["cost_per_image"].max() * 2.2)
    ax.plot([], [], "o", mfc=SERIES[0], mec=SERIES[0], label="current generation")
    if (c.get("gen", pd.Series(dtype=str)) == "T0").any():
        ax.plot([], [], "o", mfc="white", mec=SERIES[0], label="earliest generation")
    if (c.get("gen", pd.Series(dtype=str)) == "R").any():
        ax.plot([], [], "s", mfc=SERIES[0], mec=SERIES[0], label="open-weight reference")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Overall skill against cost per image", color=INK)
    _style(ax)
    fig.tight_layout()
    save(fig, path)


def all_figures(analysis_dir=None, fig_dir=None):
    analysis_dir = analysis_dir or (C.OUT / "analysis")
    fig_dir = fig_dir or (C.OUT / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    mbs = pd.read_csv(analysis_dir / "model_by_study.csv") if (analysis_dir / "model_by_study.csv").is_file() else None
    res = json.loads((analysis_dir / "results.json").read_text())
    if mbs is not None:
        ceiling = floor = None
        anc = analysis_dir.parent / "anchors" / "exp1.csv"
        if anc.is_file():
            a = pd.read_csv(anc)
            a = a[a["arm"].fillna("base") == "base"] if "arm" in a else a
            ceiling = a.groupby("study")["primary_ceil"].mean()
            floor = a.groupby("study")["primary_floor"].mean()
        heatmap(mbs, fig_dir / "fig2_heatmap.png", ceiling, floor)
    if "family_A" in res and "levels" in res["family_A"].get("H2", {}):
        emergence(res["family_A"]["H2"]["levels"], fig_dir / "fig3_emergence.png")
    if "family_B" in res:
        forest(res["family_B"]["H3a"], "H3a: width of the thinnest structures", fig_dir / "fig5a_forest_thick.png")
        forest(res["family_B"]["H3b"], "H3b: colour separation", fig_dir / "fig5b_forest_bhatt.png")
    if "family_C" in res:
        paired(res["family_C"], fig_dir / "fig6_zoom_separation.png")
    if (analysis_dir / "scorecard.csv").is_file():
        card = pd.read_csv(analysis_dir / "scorecard.csv")
        scorecard_fig(card, fig_dir / "bench_scorecard.png")
        if "cost_per_image" in card:
            value_fig(card, fig_dir / "bench_value.png")
    if (analysis_dir / "generations.csv").is_file():
        g = pd.read_csv(analysis_dir / "generations.csv")
        g = g[g["score"] == "overall"]
        if len(g):
            emergence({r.lab: {"t0": r.t0_mean, "t1": r.t1_mean} for r in g.itertuples()},
                      fig_dir / "bench_generations.png", ylabel="overall skill")
    from .gallery import all_gallery
    if fig_dir == C.OUT / "figures" and "simulated" not in fig_dir.parts:  # image figures: real outputs only
        all_gallery(fig_dir)
    return sorted(p.name for p in fig_dir.glob("*.png"))
