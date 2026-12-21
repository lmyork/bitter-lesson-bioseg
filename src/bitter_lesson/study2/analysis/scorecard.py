"""Benchmark scorecard (design §7.4). Descriptive, not confirmatory: H1-H5' are unchanged.

Seven headline numbers per model, each an equal-weight mean over the studies where it is defined
(the mean of each study's mean over first-draw images), with a 95 % cluster-bootstrap interval:

  overall     skill on the primary score: (score - floor) / (ceiling - floor), clipped to [0, 1]
  format      share of outputs fully compliant: an image came back; it is a label map (not the photo or
              another scene); the requested aspect ratio; the grey padding painted black (if any). Each
              check is also reported on its own (format_<check>)
  coded       share of the content pixels coded in an allowed colour (within RGB 60)
  pure        share of the content pixels in an exact allowed colour (within RGB 16), over the ceiling
  foreground  skill on the mean of foreground and background IoU (not colonies)
  alignment   share of outputs not misaligned; misaligned = the best translation is more than 3 output px of
              the 1024 grid *and* recovers at least 0.05 skill (on poor maps the best shift is often large but
              meaningless). Valid outputs with something to align (shift-corrected skill >= 0.2) only
  counting    skill on count accuracy, 1 - |count error| / reference count (rosettes, cells, colonies)

Floors and ceilings depend on the image only, never on the models tested (benchmark.py), so the scale stays
fixed when models are added. floor = the best constant answer (every pixel one class) scored by the same
code; ceiling = the perfect answer painted on the standard 1024 grid, PNG, read back and scored by the same
code. 0 = no better than a constant answer; 1 = as good as a perfect answer on the 1024 grid. Every output
with an image is scored as decoded; refusals score 0 and get skill 0 (CHANGELOG 55).

Score per cost: cost per image (ledger), overall skill per dollar per image, and the cost-skill frontier.

Model differences are paired (same images): pairwise differences and win rates, bootstrap rank intervals,
and tiers (models whose rank intervals overlap the tier leader's share its tier). Improvement over time: per lab, T1 - T0 on the paired positions 1-5 images, and the share of
the remaining gap closed, (T1 - T0) / (1 - T0)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .. import config as C
from ..models import BY_TAG, PAIRS_T0_T1

SCORES = ("overall", "format", "coded", "pure", "foreground", "alignment", "counting")
LABELS = {"overall": "Overall skill", "format": "Follows the format", "coded": "Codes every pixel",
          "pure": "Pure colours", "foreground": "Finds the foreground", "alignment": "Stays aligned",
          "counting": "Counts objects"}
ANCHOR_COLS = ("primary_floor", "primary_ceil", "fg_floor", "fg_ceil", "pure_ceil", "coded_ceil", "count_ceil")
SHIFT_COL = {"semantic": "shift_miou", "binary": "shift_iou", "thin": "shift_iou", "colony": "shift_det_f1"}


# ------------------------------------------------------------------ per-output raw components
def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return df[name].astype(float) if name in df else pd.Series(np.nan, index=df.index)


def _bool(df: pd.DataFrame, name: str, default=False) -> pd.Series:
    if name not in df:
        return pd.Series(default, index=df.index)
    s = df[name]
    return s.map(lambda v: str(v).lower() in ("true", "1", "1.0") if not isinstance(v, (bool, np.bool_)) else bool(v))


def raw_components(df: pd.DataFrame) -> pd.DataFrame:
    """Per output row: primary, fg, coded, pure, format, align_loss, count_acc (unnormalised)."""
    task = df["study"].map(lambda s: C.STUDY[s].task)
    prim = df.apply(lambda r: r.get(C.STUDY[r["study"]].primary), axis=1).astype(float)
    itype = df["invalid_type"] if "invalid_type" in df else pd.Series(None, index=df.index)
    itype = itype.where(itype.notna(), None).map(lambda v: None if v in (None, "", "nan") else v)
    refusal = itype == "refusal"
    valid = _bool(df, "valid", True)
    out = pd.DataFrame(index=df.index)
    out["primary"] = prim

    out["fg"] = _col(df, "fg_miou").where(task != "colony", np.nan)

    # invalid outputs (including empty maps) score 0: an all-black invalid map must not look fully coded
    out["coded"] = _col(df, "vf_palette_fit").where(valid, 0.0).fillna(0.0)
    out["pure"] = _col(df, "vf_palette_pure").where(valid, 0.0).fillna(0.0)

    checks = pd.DataFrame(index=df.index)
    checks["returned"] = (~refusal).astype(float)
    checks["valid_map"] = valid.astype(float)  # a valid, non-empty label map (§6.2)
    checks["aspect"] = (~_bool(df, "out_aspect_mismatch")).astype(float).where(~refusal, 0.0)
    pad = _col(df, "out_pad_black_pct")
    checks["padding"] = (pad >= C.PAD_BLACK_MIN_PCT).astype(float).where(pad.notna(), np.nan).where(~refusal, 0.0)
    out["format"] = checks.min(axis=1, skipna=True)   # 1 only if every applicable check passes
    for k in checks:
        out[f"format_{k}"] = checks[k]

    sh = pd.Series(np.nan, index=df.index)
    for t, col in SHIFT_COL.items():
        sh = sh.where(task != t, _col(df, col))
    for s, col in (("rosettes", "shift_sbd"), ("cells", "shift_f1_050")):
        sh = sh.where(df["study"] != s, _col(df, col))
    out["align_loss"] = (sh - prim).clip(lower=0).where(valid, np.nan)
    out["shift_score"] = sh.where(valid, np.nan)
    out["shift_px"] = _col(df, "shift_grid_px").where(valid, np.nan)

    err = pd.Series(np.nan, index=df.index)
    err = err.where(task != "instance", _col(df, "count_error").abs())
    err = err.where(task != "colony", _col(df, "count_abs_error"))
    nref = _col(df, "n_ref")
    acc = (1 - err / nref).clip(lower=0).where(nref > 0, np.nan)
    counted = task.isin(["instance", "colony"])
    # counting is read from the decoded output like the primary score (CHANGELOG 55); no output counts as 0
    out["count_acc"] = acc.where(~refusal, 0.0).fillna(0.0).where(counted, np.nan)
    return out


# ------------------------------------------------------------------ normalisation
def skill(x, floor, ceil, clip: bool = True):
    x, floor, ceil = (np.asarray(v, float) for v in (x, floor, ceil))
    rng = ceil - floor
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(rng >= C.SKILL_MIN_RANGE, (x - floor) / rng, np.nan)
    return np.clip(s, 0, 1) if clip else s


def add_scores(df: pd.DataFrame, anchors: pd.DataFrame, clip: bool = True) -> pd.DataFrame:
    """df = score rows; anchors = one row per (study, image_id) with ANCHOR_COLS (benchmark.build_anchors)."""
    a = anchors
    if "arm" in a:
        a = a[a["arm"].fillna("base") == "base"]
    a = a[["study", "image_id", *ANCHOR_COLS]].drop_duplicates(["study", "image_id"])
    d = df.copy()
    d["image_id"] = d["image_id"].astype(str)
    a = a.assign(image_id=a["image_id"].astype(str))
    d = d.merge(a, on=["study", "image_id"], how="left")
    r = raw_components(d)
    d = pd.concat([d, r.add_prefix("raw_")], axis=1)
    d["overall"] = skill(r["primary"], d["primary_floor"], d["primary_ceil"], clip)
    d["foreground"] = skill(r["fg"], d["fg_floor"], d["fg_ceil"], clip)
    d["format"] = r["format"]
    d["coded"] = np.clip(r["coded"] / d["coded_ceil"], 0, 1) if clip else r["coded"] / d["coded_ceil"]
    d["pure"] = skill(r["pure"], 0.0, d["pure_ceil"], clip)
    shifted_skill = skill(r["shift_score"], d["primary_floor"], d["primary_ceil"])
    has = (shifted_skill >= C.ALIGN_MIN_SKILL) & r["shift_px"].notna()
    gain = shifted_skill - skill(r["primary"], d["primary_floor"], d["primary_ceil"])
    misaligned = (r["shift_px"] > C.TOL_OUT_PX) & (gain >= C.ALIGN_MIN_GAIN)
    d["alignment"] = (~misaligned).astype(float).where(has, np.nan)
    d["counting"] = skill(r["count_acc"], 0.0, d["count_ceil"], clip)
    for k in r.columns:
        if k.startswith("format_"):
            d[k] = r[k]
    return d


def first_draws(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["draw"] == 1] if "draw" in df else df
    if "arm" in d:
        d = d[d["arm"].fillna("base") == "base"]
    return d


# ------------------------------------------------------------------ bootstrap over images within studies
def _boot_means(by: dict[str, np.ndarray], n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """by: study -> (n_images x k) array (NaN = undefined). Returns the equal-weight estimate (k,) and
    bootstrap replicates (n_boot x k): images resampled within each study, the same rows for every column."""
    rng = np.random.default_rng(seed)
    k = next(iter(by.values())).shape[1]
    est_parts, rep_parts = [], []
    for v in by.values():
        with np.errstate(all="ignore"), _quiet():
            est_parts.append(np.nanmean(v, 0))
            idx = rng.integers(0, len(v), (n_boot, len(v)))
            rep_parts.append(np.nanmean(v[idx], 1))
    with _quiet():
        est = np.nanmean(np.vstack(est_parts), 0)
        reps = np.nanmean(np.stack(rep_parts), 0)
    return est.reshape(k), reps


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def _wide(d: pd.DataFrame, score: str, models: list[str]) -> dict[str, np.ndarray]:
    by = {}
    for s, g in d.groupby("study"):
        w = g.pivot_table(index="image_id", columns="model", values=score, aggfunc="mean").reindex(columns=models)
        if w.notna().any().any():
            by[s] = w.to_numpy(float)
    return by


def scorecard(d: pd.DataFrame, models: list[str] | None = None, n_boot: int = 2000,
              seed: int = C.SEED_BOOT + 20) -> pd.DataFrame:
    """One row per model: each score's estimate, 95 % interval and the number of studies it covers."""
    d = first_draws(d)
    models = models or sorted(d["model"].unique())
    out = pd.DataFrame({"model": models})
    for sc in SCORES:
        if sc not in d:
            continue
        by = _wide(d, sc, models)
        if not by:
            continue
        est, reps = _boot_means(by, n_boot, seed)
        with _quiet():
            lo, hi = np.nanquantile(reps, 0.025, 0), np.nanquantile(reps, 0.975, 0)
        out[sc], out[f"{sc}_lo"], out[f"{sc}_hi"] = est, lo, hi
        out[f"{sc}_studies"] = [sum(np.isfinite(v[:, j]).any() for v in by.values()) for j in range(len(models))]
    # alignment is judged only where the shift-corrected skill reaches ALIGN_MIN_SKILL: report how many outputs
    # were judged and the share of valid outputs that is, so a failing model's alignment is read in context
    if "alignment" in d:
        g = d.groupby("model")
        out["alignment_n"] = out["model"].map(g["alignment"].count()).fillna(0).astype(int)
        out["alignment_judged_share"] = out["model"].map(g["alignment"].count() / g.size())
    for c, lab in (("overall", "below_floor"),):
        if f"raw_primary" in d and "primary_floor" in d:
            below = (d["raw_primary"] < d["primary_floor"]).groupby(d["model"]).mean()
            out[f"share_{lab}"] = out["model"].map(below)
    out["name"] = out["model"].map(lambda m: BY_TAG[m].name if m in BY_TAG else m)
    out["gen"] = out["model"].map(lambda m: BY_TAG[m].gen if m in BY_TAG else "")
    return out.sort_values("overall", ascending=False, na_position="last").reset_index(drop=True)


def rank_intervals(d: pd.DataFrame, score: str = "overall", models: list[str] | None = None,
                   n_boot: int = 2000, seed: int = C.SEED_BOOT + 21) -> pd.DataFrame:
    """Bootstrap 95 % interval of each model's rank (1 = best), images resampled jointly for all models.
    Models whose intervals overlap are not separated by this benchmark."""
    d = first_draws(d)
    models = models or sorted(d["model"].unique())
    est, reps = _boot_means(_wide(d, score, models), n_boot, seed)
    ranks = (-reps).argsort(1).argsort(1) + 1
    r0 = (-est).argsort().argsort() + 1
    out = pd.DataFrame({"model": models, score: est, "rank": r0,
                        "rank_lo": np.floor(np.quantile(ranks, 0.025, 0)).astype(int),
                        "rank_hi": np.ceil(np.quantile(ranks, 0.975, 0)).astype(int)}).sort_values("rank").reset_index(drop=True)
    return add_tiers(out)


def add_tiers(ranks: pd.DataFrame) -> pd.DataFrame:
    """Tiers from rank intervals: the best remaining model leads a tier, and every remaining model whose rank
    interval reaches the leader's upper rank joins it. Models in one tier are not separated by the benchmark."""
    r = ranks.sort_values("rank").reset_index(drop=True)
    tier = np.zeros(len(r), int)
    t = 0
    for i in range(len(r)):
        if tier[i]:
            continue
        t += 1
        hi = r.loc[i, "rank_hi"]
        for j in range(i, len(r)):
            if not tier[j] and r.loc[j, "rank_lo"] <= hi:
                tier[j] = t
    return r.assign(tier=tier)


def pairwise(d: pd.DataFrame, score: str = "overall", models: list[str] | None = None, n_boot: int = 2000,
             seed: int = C.SEED_BOOT + 22) -> pd.DataFrame:
    """Every model pair on the same images: mean paired difference (a - b, equal weight over studies) with a
    95 % interval, and the win rate of a over b (ties count half)."""
    d = first_draws(d)
    models = models or sorted(d["model"].unique())
    pairs = list(itertools.combinations(models, 2))
    if not pairs:
        return pd.DataFrame()
    wide = _wide(d, score, models)
    ix = {m: i for i, m in enumerate(models)}
    diff = {s: np.stack([v[:, ix[a]] - v[:, ix[b]] for a, b in pairs], 1) for s, v in wide.items()}
    win = {s: np.stack([np.where(np.isnan(v[:, ix[a]]) | np.isnan(v[:, ix[b]]), np.nan,
                                 (v[:, ix[a]] > v[:, ix[b]]) + 0.5 * (v[:, ix[a]] == v[:, ix[b]]))
                        for a, b in pairs], 1) for s, v in wide.items()}
    est, reps = _boot_means(diff, n_boot, seed)
    west, _ = _boot_means(win, 1, seed)
    with _quiet():
        lo, hi = np.nanquantile(reps, 0.025, 0), np.nanquantile(reps, 0.975, 0)
    return pd.DataFrame({"a": [p[0] for p in pairs], "b": [p[1] for p in pairs], "diff": est, "lo": lo, "hi": hi,
                         "separated": (lo > 0) | (hi < 0), "win_rate_a": west})


def generations(e1s: pd.DataFrame, e2s: pd.DataFrame, n_boot: int = 2000, seed: int = C.SEED_BOOT + 23) -> pd.DataFrame:
    """Per lab and score: T0 and T1 on the same positions 1-5 images, the paired difference with a 95 %
    interval, and the share of the remaining gap closed, (T1 - T0) / (1 - T0)."""
    a, b = first_draws(e1s), first_draws(e2s)
    rows = []
    for lab, (t0, t1) in PAIRS_T0_T1.items():
        x0 = b[b["model"] == t0]
        x1 = a[(a["model"] == t1) & a.set_index(["study", "image_id"]).index.isin(
            x0.set_index(["study", "image_id"]).index)]
        if not len(x0) or not len(x1):
            continue
        for sc in SCORES:
            if sc not in x0 or sc not in x1:
                continue
            m = x1[["study", "image_id", sc]].merge(x0[["study", "image_id", sc]], on=["study", "image_id"],
                                                    suffixes=("_1", "_0")).dropna()
            if not len(m):
                continue
            by = {s: g[[f"{sc}_0", f"{sc}_1"]].to_numpy(float) for s, g in m.groupby("study")}
            byd = {s: (v[:, 1] - v[:, 0])[:, None] for s, v in by.items()}
            lv, _ = _boot_means(by, 1, seed)
            de, reps = _boot_means(byd, n_boot, seed)
            gap = (lv[1] - lv[0]) / (1 - lv[0]) if lv[0] < 1 else np.nan
            rows.append({"lab": lab, "t0": t0, "t1": t1, "score": sc, "t0_mean": lv[0], "t1_mean": lv[1],
                         "diff": de[0], "lo": float(np.quantile(reps[:, 0], 0.025)),
                         "hi": float(np.quantile(reps[:, 0], 0.975)), "gap_closed": gap, "n_studies": len(by)})
    return pd.DataFrame(rows)


def costs(d: pd.DataFrame) -> pd.DataFrame:
    """Cost per image per model: the mean cost of the first-draw calls as settled in the ledger (provider-reported
    where given, else the price list), retries included; the price list where no call cost is recorded."""
    d = first_draws(d)
    rows = []
    for m, g in d.groupby("model"):
        c = pd.to_numeric(g["cost_usd"], errors="coerce") if "cost_usd" in g else pd.Series(dtype=float)
        listed = BY_TAG[m].price if m in BY_TAG else np.nan
        rows.append({"model": m, "cost_per_image": float(c.mean()) if c.notna().any() else listed,
                     "cost_source": "ledger" if c.notna().any() else "price_list", "list_price": listed})
    return pd.DataFrame(rows)


def value(card: pd.DataFrame, cost: pd.DataFrame) -> pd.DataFrame:
    """Score per cost: overall skill per dollar spent per image, and the cost-skill frontier (no other model is
    at least as cheap and more skilful, or cheaper and at least as skilful). Point estimates; read the frontier
    together with the tiers, since models in one tier are not separated on skill."""
    c = card.drop(columns=[k for k in ("cost_per_image", "cost_source", "list_price") if k in card]).merge(
        cost, on="model", how="left")
    c["skill_per_dollar"] = c["overall"] / c["cost_per_image"]
    x, y = c["cost_per_image"].to_numpy(float), c["overall"].to_numpy(float)
    c["on_frontier"] = [bool(np.isfinite(x[i]) and np.isfinite(y[i]) and not any(
        (x[j] <= x[i] and y[j] > y[i]) or (x[j] < x[i] and y[j] >= y[i]) for j in range(len(c)) if j != i))
        for i in range(len(c))]
    return c


def coverage(d: pd.DataFrame) -> pd.DataFrame:
    """Images per study with an undefined skill (ceiling - floor < SKILL_MIN_RANGE) or clipped above 1."""
    d = first_draws(d)
    imgs = d.drop_duplicates(["study", "image_id"])
    rng = imgs["primary_ceil"] - imgs["primary_floor"]
    return pd.DataFrame({"study": imgs["study"], "undefined": rng < C.SKILL_MIN_RANGE}).groupby("study").agg(
        images=("undefined", "size"), undefined=("undefined", "sum")).reset_index()


def run(e1: pd.DataFrame, e2: pd.DataFrame, anchors: pd.DataFrame, out_dir, n_boot: int = 2000) -> dict:
    """Write scorecard.csv, ranks.csv, pairwise.csv, generations.csv, bench_scores.csv to out_dir."""
    e1s = add_scores(e1, anchors)
    e1s.to_csv(out_dir / "bench_scores.csv", index=False)
    ranks = rank_intervals(e1s, n_boot=n_boot)
    ranks.to_csv(out_dir / "ranks.csv", index=False)
    card = scorecard(e1s, n_boot=n_boot).merge(ranks[["model", "rank", "rank_lo", "rank_hi", "tier"]], on="model",
                                                how="left")
    card = value(card, costs(e1s))
    card.to_csv(out_dir / "scorecard.csv", index=False)
    pw = pairwise(e1s, n_boot=n_boot)
    pw.to_csv(out_dir / "pairwise.csv", index=False)
    res = {"scorecard": card, "ranks": ranks, "coverage": coverage(e1s)}
    unclipped = add_scores(e1, anchors, clip=False)
    res["share_above_ceiling"] = float((first_draws(unclipped)["overall"] > 1).mean())
    if len(e2):
        g = generations(e1s, add_scores(e2, anchors), n_boot=n_boot)
        g.to_csv(out_dir / "generations.csv", index=False)
        res["generations"] = g
    return res
