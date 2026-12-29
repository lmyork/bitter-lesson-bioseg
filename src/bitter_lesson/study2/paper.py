"""Preprint build (design §11, §16): writes manuscript-study2/numbers.tex (every number quoted in the text, as
LaTeX macros) and every table_*.tex from the analysis outputs, copies the figures, and runs the paper's build.sh, which
makes main.pdf, supplement.pdf and preprint.pdf (both in one file), if tectonic and uv are installed. The text never contains a hand-typed result,
so rebuilding after the real run updates every number. With simulated=True the numbers come from the simulated
outputs and the PDF carries a SIMULATED watermark line."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from . import config as C

MS = C.ROOT / "manuscript-study2"    # the LaTeX source, where present; it is not part of the public repository
PENDING = r"\textbf{[pending]}"


def _tex(s) -> str:
    return re.sub(r"([&%$#_{}])", r"\\\1", str(s)).replace("§", r"\S")


def _minus(s: str) -> str:
    """A true minus sign, in text or math."""
    return s.replace("-", r"\ensuremath{-}")


def _n(x, d=2) -> str:
    try:
        if x is None or pd.isna(x):
            return PENDING
        return _minus(f"{float(x) + 0.0:.{d}f}".replace("-0." + "0" * d, "0." + "0" * d))
    except (TypeError, ValueError):
        return PENDING


def _p(x) -> str:
    """A p-value as a full math expression. Bootstrap and permutation p-values have a resolution of
    1/(B+1) (B = 10,000), so anything below 0.001 is reported as an inequality, never as p = 0.000."""
    try:
        if x is None or pd.isna(x):
            return PENDING
        x = float(x)
    except (TypeError, ValueError):
        return PENDING
    return r"$p < 0.001$" if x < 0.001 else f"$p = {x:.3f}$"


def _verdict(holm: dict, key: str) -> str:
    h = (holm or {}).get(key) or {}
    return PENDING if not h else ("held" if h.get("reject") else "did not hold")


def _study(s: str) -> str:
    t = C.STUDY[s].title.split(" (")[0]
    return _tex(t[0].lower() + t[1:])


def _names(tags) -> str:
    from .models import BY_TAG
    names = [BY_TAG[t].name if t in BY_TAG else str(t) for t in tags]
    if not names:
        return "none"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def numbers(res: dict, card: pd.DataFrame, simulated: bool) -> dict[str, str]:
    from .models import BY_TAG, T0, T1
    A, B, Cc = res.get("family_A", {}), res.get("family_B", {}), res.get("family_C", {})
    h1, h2 = A.get("H1", {}), A.get("H2", {})
    n = {"Simulated": "1" if simulated else "0", "NStudies": str(len(C.STUDIES)), "NTone": str(len(T1)),
         "NTzero": str(len(T0)), "NModels": str(len([m for m in BY_TAG.values() if m.gen in ("T1", "T0", "R")]))}
    n["NLabs"] = str(len({BY_TAG[t].lab for t in T1}))
    n["NRefs"] = str(len([m for m in BY_TAG.values() if m.gen == "R"]))
    n["NLabsTzero"] = str(len({BY_TAG[t].lab for t in T0}))
    n["HoneVerdict"] = PENDING if not h1 else ("held" if h1.get("holds") else "did not hold")
    rej = bool(((A.get("holm") or {}).get("H2") or {}).get("reject"))
    n["HtwoVerdict"] = PENDING if not h2 else ("held" if rej and (h2.get("estimate") or 0) > 0 else "did not hold")
    try:
        d = (C.OUT / "simulated" if simulated else C.OUT) / "anchors"
        anc = pd.read_csv(d / "exp1.csv") if (d / "exp1.csv").is_file() else pd.DataFrame()  # benchmark images only
        if len(anc) and "primary_floor" in anc:
            f = anc.groupby("study")["primary_floor"].mean()
            n["FloorMaxRaw"], n["FloorMaxStudy"] = _n(f.max()), _study(f.idxmax())
    except Exception:  # noqa: BLE001
        pass
    try:  # held-out by-eye agreement of the validity rule (CHANGELOG 53)
        ea = json.loads((C.OUT / "calibration" / "eye_agreement.json").read_text())
        n["EyeAgreement"], n["EyeN"] = f"{100 * ea['agreement']:.0f}\\%", str(ea["n"])
    except Exception:  # noqa: BLE001
        n["EyeAgreement"] = n["EyeN"] = PENDING
    n.setdefault("FloorMaxRaw", PENDING)
    n.setdefault("FloorMaxStudy", PENDING)
    n["HoneP"] = _p(h1.get("p"))
    n["HoneModels"] = _tex(_names(h1.get("models_meeting", []))) if h1 else PENDING
    met = h1.get("models_meeting", [])
    n["HoneCount"] = PENDING if not h1 else ("no model" if not met else f"one model ({_tex(_names(met))})"
                                             if len(met) == 1 else f"{len(met)} models ({_tex(_names(met))})")
    n["HoneLevel"] = f"{100 * C.H1_LOWER_LEVEL:g}\\%"
    ci = h2.get("ci95") or [None, None]
    n.update(HtwoEst=_n(h2.get("estimate")), HtwoLo=_n(ci[0]), HtwoHi=_n(ci[1]), HtwoP=_p(h2.get("p")))
    hv = ((res.get("family_A_sensitivity") or {}).get("valid_only") or {}).get("H2") or {}
    cv = hv.get("ci95") or [None, None]
    n.update(HtwoValidEst=_n(hv.get("estimate")), HtwoValidLo=_n(cv[0]), HtwoValidHi=_n(cv[1]),
             HtwoValidPairs=str(sum((hv.get("n_pairs") or {}).values()) or PENDING),
             HtwoPairs=str(sum((h2.get("n_pairs") or {}).values()) or PENDING))
    for key, tag in (("H3a", "Hthreea"), ("H3b", "Hthreeb")):
        h = B.get(key, {})
        c = h.get("ci_rho") or [None, None]
        n.update({f"{tag}Rho": _n(h.get("rho")), f"{tag}Lo": _n(c[0]), f"{tag}Hi": _n(c[1]),
                  f"{tag}P": _p(h.get("p_one_sided")), f"{tag}Itwo": _n(h.get("I2"), 0), f"{tag}K": str(h.get("k", PENDING))})
    for key, tag in (("H3a", "HthreeaTol"), ("H3b", "HthreebTol")):   # registered sensitivity on tolerant F1
        h = (B.get("tolerant_f1") or {}).get(key) or {}
        c = h.get("ci_rho") or [None, None]
        n.update({f"{tag}Rho": _n(h.get("rho")), f"{tag}Lo": _n(c[0]), f"{tag}Hi": _n(c[1]),
                  f"{tag}K": str(h.get("k", PENDING))})
    rh = [s.get("rho") for s in (B.get("H3b") or {}).get("studies", []) if s.get("rho") is not None]
    n["HthreebNPos"] = str(sum(r > 0 for r in rh)) if rh else PENDING
    n["HthreebHolmP"] = _p(((B.get("holm") or {}).get("H3b") or {}).get("p_holm"))
    for key, tag in (("H4", "Hfour"), ("H5p", "Hfivep")):
        h = Cc.get(key, {})
        ps = h.get("per_study") or {}
        n[f"{tag}N"], n[f"{tag}NStudies"] = str(h.get("n_parents", PENDING)), str(len(ps) or PENDING)
        if ps:
            hi, lo = max(ps, key=ps.get), min(ps, key=ps.get)
            rest = [v for s, v in ps.items() if s != hi]
            n.update({f"{tag}MaxStudy": _study(hi), f"{tag}Max": _minus(f"{ps[hi]:+.2f}"), f"{tag}MinStudy": _study(lo),
                      f"{tag}Min": _minus(f"{ps[lo]:+.2f}"), f"{tag}Rest": _n(sum(rest) / len(rest)),
                      f"{tag}NDown": str(sum(v < 0 for v in ps.values()))})
        c = h.get("ci95") or [None, None]
        n.update({f"{tag}Est": _n(h.get("estimate")), f"{tag}Lo": _n(c[0]), f"{tag}Hi": _n(c[1]),
                  f"{tag}P": _p(h.get("p"))})
    if len(card):
        c = card.sort_values("rank") if "rank" in card else card.sort_values("overall", ascending=False)
        top = c.iloc[0]
        n.update(TopModel=_tex(BY_TAG[top.model].name if top.model in BY_TAG else top.model),
                 TopSkill=_n(top.overall), TopSkillLo=_n(top.get("overall_lo")), TopSkillHi=_n(top.get("overall_hi")))
        t1 = c[c["tier"] == 1]["model"].tolist() if "tier" in c else []
        n.update(NTierOne=str(len(t1)), TierOneModels=_tex(_names(t1)))
        if "on_frontier" in c:
            fr = c[c["on_frontier"].fillna(False).astype(bool)].sort_values("cost_per_image")["model"].tolist()
            n["FrontierModels"] = _tex(_names(fr))
            v = c.dropna(subset=["skill_per_dollar"]).sort_values("skill_per_dollar", ascending=False)
            if len(v):
                n.update(BestValueModel=_tex(BY_TAG[v.iloc[0].model].name if v.iloc[0].model in BY_TAG else
                                             v.iloc[0].model), BestValuePerDollar=_n(v.iloc[0].skill_per_dollar, 0))
        for k in ("format", "alignment", "foreground"):
            if k in c:
                n[f"Best{k.capitalize()}"] = _n(c[k].max())
        n["NFormatOne"] = str(int((c["format"] >= 0.995).sum())) if "format" in c else PENDING
    n.update(_results_text(res, h1, B, Cc))
    n.update(_exploratory_text(res, simulated))
    n.update(_software_text())
    n.update(_colour_text())
    try:
        from .providers import Ledger
        store, led = C.OUT / "analysis" / "spent.json", Ledger().totals()
        if led["n_calls"]:                  # the ledger stays with the author; its total is released
            store.write_text(json.dumps({"total_usd": round(led["total"], 2)}) + "\n")
        n["SpentUSD"] = _n(json.loads(store.read_text())["total_usd"], 2) if not simulated else PENDING
    except Exception:  # noqa: BLE001
        n["SpentUSD"] = PENDING
    return n


def _software_text() -> dict[str, str]:
    """Package versions from the environment lock, and the calls by provider and date from the published call table."""
    lock = dict(re.findall(r"^([\w-]+)==(\S+)$", (C.CODE_ROOT / "reproduce" / "requirements-lock.txt").read_text(), re.M))
    n = {f"Ver{k}": _tex(lock[p]) for k, p in (("Numpy", "numpy"), ("Scipy", "scipy"), ("Pandas", "pandas"),
         ("Statsmodels", "statsmodels"), ("Matplotlib", "matplotlib"), ("Opencv", "opencv-python-headless"),
         ("Pillow", "pillow"))}
    c = pd.read_csv(C.CODE_ROOT / "results" / "study2" / "calls.csv", usecols=["provider", "t_start"])
    a, b = (pd.to_datetime(c["t_start"], utc=True).agg(f) for f in ("min", "max"))
    dates = f"{a.day}--{b.day} {b:%B %Y}" if (a.year, a.month) == (b.year, b.month) else f"{a.day} {a:%B %Y} to {b.day} {b:%B %Y}"
    return {**n, "NCalls": f"{len(c):,}", "NCallsFal": f"{(c['provider'] == 'fal').sum():,}",
            "NCallsOpenrouter": f"{(c['provider'] == 'openrouter').sum():,}", "CallDates": dates}


def _colour_text() -> dict[str, str]:
    """How well the current models used colour as a label: exact colours by size of the palette, and objects drawn
    against objects in the reference. Descriptive, chosen after the results were seen (CHANGELOG 98)."""
    s, a = (pd.read_csv(C.OUT / d / "exp1.csv", low_memory=False) for d in ("scores", "anchors"))
    pure = 100 * s.groupby("study")["vf_palette_pure"].mean()
    two = pure[[x.key for x in C.STUDIES if x.task not in ("semantic", "instance")]]
    n = {"PureTwoLo": f"{two.min():.0f}", "PureTwoHi": f"{two.max():.0f}", "PureWheat": f"{pure['wheat']:.0f}",
         "PureAnatomy": f"{pure['anatomy']:.0f}"}
    for k, tag in (("rosettes", "Leaf"), ("cells", "Cell")):
        g = s[s["study"] == k]
        n.update({f"{tag}Outputs": str(len(g)), f"{tag}Fewer": str((g["n_pred"] < g["n_ref"]).sum()),
                  f"{tag}More": str((g["n_pred"] > g["n_ref"]).sum()), f"{tag}Ceiling": _n(a.loc[a["study"] == k, "primary_ceil"].mean())})
    return n


def _results_text(res: dict, h1: dict, B: dict, Cc: dict) -> dict[str, str]:
    """Macros for the results prose: H1's closest model, the per-study profile, the verdicts of H3-H5' and
    what the earliest models returned instead of a label map."""
    from .models import BY_TAG, T0, T1
    n: dict[str, str] = {}
    pos = h1.get("n_studies_positive") or {}
    if pos:
        best = max(pos.values())
        top = sorted(t for t, v in pos.items() if v == best)
        n.update(HoneBestModels=_tex(_names(top)), HoneBestN=str(best))
    n["HthreeaVerdict"] = _verdict(B.get("holm"), "H3a")
    n["HthreebVerdict"] = _verdict(B.get("holm"), "H3b")
    n["HfourVerdict"] = _verdict(Cc.get("holm"), "H4")
    n["HfivepVerdict"] = _verdict(Cc.get("holm"), "H5p")
    for key, tag in (("H4_mixed", "HfourMixedP"), ("H5p_mixed", "HfivepMixedP")):
        mm = Cc.get(key) or {}
        n[tag] = _p(mm.get("p_two_sided"))
        pv = [f["p_two_sided"] for f in (mm.get("fits") or {}).values() if f.get("converged")]
        n[tag + "Lo"], n[tag + "Hi"] = (_n(min(pv)), _n(max(pv))) if pv else (PENDING, PENDING)
    try:
        # on the skill scale: raw scores cannot be compared across studies (CHANGELOG 71)
        bs = pd.read_csv(C.OUT / "analysis" / "bench_scores.csv", usecols=["study", "model", "overall"])
        mbs = bs[bs["model"].isin(T1)].groupby(["model", "study"], as_index=False)["overall"].mean()
        m = mbs.groupby("study")["overall"].mean().sort_values()
        fmt = lambda ss: _names_plain([f"{_study(k)} ({m[k]:.2f})" for k in ss])
        n["StudiesEasy"] = fmt(list(m.index[::-1][:3]))
        n["StudiesHard"] = fmt(list(m.index[:3]))
        n["StudiesUsable"] = fmt(list(m.index[::-1][:5]))
        n["StudyHardest"], n["HardestSkill"] = _study(m.index[0]), f"{m.iloc[0]:.2f}"
        n["AnatomySkill"] = f"{m['anatomy']:.2f}"
        bm = mbs.groupby("study")["overall"].max()[list(m.index[::-1][:5])]
        n.update(EasyBestLo=f"{bm.min():.2f}", EasyBestHi=f"{bm.max():.2f}")
    except Exception:  # noqa: BLE001
        n.update(StudiesEasy=PENDING, StudiesHard=PENDING, EasyBestLo=PENDING, EasyBestHi=PENDING, StudiesUsable=PENDING,
                 StudyHardest=PENDING, HardestSkill=PENDING, AnatomySkill=PENDING)
    try:  # what the earliest models returned (Experiment 2, base arm), from the per-output tracking file
        o = pd.read_csv(C.OUT / "outputs.csv", low_memory=False, usecols=["experiment", "model", "arm",
                                                                         "output_type"])
        o = o[o["arm"].fillna("base") == "base"]
        t0 = o[(o["experiment"] == "exp2") & o["model"].isin(T0)]
        t1 = o[(o["experiment"] == "exp1") & o["model"].isin(T1)]
        same = {BY_TAG[t].lab for t in T0}
        t1p = o[(o["experiment"] == "exp1") & o["model"].isin([t for t in T1 if BY_TAG[t].lab in same])]
        sh = t0["output_type"].value_counts(normalize=True)
        n.update(TzeroMapPct=f"{100 * sh.get('map', 0):.0f}", TzeroPhotoPct=f"{100 * sh.get('photo', 0):.0f}",
                 TzeroInventedPct=f"{100 * sh.get('invented', 0):.0f}",
                 ToneMapPct=f"{100 * (t1['output_type'] == 'map').mean():.0f}",
                 TonePairMapPct=f"{100 * (t1p['output_type'] == 'map').mean():.0f}")
        per = t0.groupby("model")["output_type"].agg(lambda x: (x == "photo").sum())
        tot = t0.groupby("model").size()
        w = per.idxmax()
        n.update(TzeroPhotoWorst=_tex(BY_TAG[w].name), TzeroPhotoWorstN=str(int(per[w])),
                 TzeroN=str(int(tot[w])))
        allmap = [t for t in tot.index if (t0[t0["model"] == t]["output_type"] == "map").all()]
        n["TzeroAllMap"] = _tex(_names(allmap)) if allmap else "none"
    except Exception:  # noqa: BLE001
        for k in ("TzeroMapPct", "TzeroPhotoPct", "TzeroInventedPct", "ToneMapPct", "TonePairMapPct", "TzeroPhotoWorst",
                  "TzeroPhotoWorstN", "TzeroN", "TzeroAllMap"):
            n[k] = PENDING
    sec = res.get("secondary") or {}
    cs = C.OUT / "scores" / "illustrative_chosen.csv"
    cs = pd.read_csv(cs) if cs.is_file() else pd.DataFrame(columns=["variant"])
    tom, sts = cs[cs["variant"] == "organ_lesions"], cs[(cs["variant"] == "standard")]
    n["TomatoMerged"] = _n(tom["merged_iou"].iloc[0]).lstrip("+") if len(tom) else PENDING
    n["TomatoFruitOnly"] = _n(tom["fruit_only_iou"].iloc[0]).lstrip("+") if len(tom) else PENDING
    n["TomatoStandard"] = _n(sts.loc[sts["study"] == "lesions", "iou"].iloc[0]).lstrip("+") if len(tom) else PENDING
    gaps = release_gaps().values()
    n.update(ReleasesFirst=_release_range(0), ReleasesNow=_release_range(1))
    n["GapMin"], n["GapMax"] = str(min(gaps)), str(max(gaps))
    from .published import ANATOMY, MASKS, comparison, lesion_reference_check, t_interval, weakest_veins
    if MASKS.is_file():
        cmp_, d = {r["study"]: r for r in comparison()}, pd.read_csv(MASKS)
        words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
        tr = [r["better"] if r["clear"] else "unclear" for k, r in cmp_.items() if k != "scs" and r["better"]]  # SAM 3 was not trained on SCS
        n["PubUnclear"] = words[tr.count("unclear")]
        name = lambda v: _names_plain([_study(k) for k, r in cmp_.items()  # noqa: E731
                                if k != "scs" and r["better"] and (r["better"] if r["clear"] else "unclear") == v])
        n["PubBehindNames"], n["PubAheadNames"], n["PubUnclearNames"] = name("published"), name("ours"), name("unclear")
        n["PubSamLo"], n["PubSamHi"] = _n(cmp_["scs"]["ours_lo"]), _n(cmp_["scs"]["ours_hi"])
        n["PubBehind"], n["PubAhead"], n["PubN"] = (words[x] for x in (tr.count("published"), tr.count("ours"), len(tr)))
        n["PubSamTheirs"], n["PubSamOurs"] = _n(cmp_["scs"]["hi"]), _n(cmp_["scs"]["ours"])
        for k, nm in (("veins", "Vein"), ("fungal", "Fungal")):
            g = d[d["study"] == k]
            n[f"Rel{nm}Theirs"], n[f"Rel{nm}Ours"] = _n(g["released_iou"].mean()), _n(g["nb3_iou"].mean())
            dm = t_interval(g["released_iou"] - g["nb3_iou"])
            n[f"Rel{nm}Diff"], n[f"Rel{nm}DiffLo"], n[f"Rel{nm}DiffHi"] = (_n(v) for v in dm)
            n[f"Rel{nm}TolTheirs"], n[f"Rel{nm}TolOurs"] = _n(g["released_tol_f1"].mean()), _n(g["nb3_tol_f1"].mean())
            n[f"Rel{nm}Wins"] = str(int((g["released_iou"] > g["nb3_iou"]).sum()))
        if ANATOMY.is_file():
            g = pd.read_csv(ANATOMY)
            n["RelAnatTheirs"], n["RelAnatOurs"] = _n(g["released_miou_full"].mean()), _n(g["nb3_miou"].mean())
            n["RelAnatDiff"], n["RelAnatDiffLo"], n["RelAnatDiffHi"] = (
                _n(v) for v in t_interval(g["released_miou_full"] - g["nb3_miou"]))
            n["RelAnatWins"], n["RelAnatCrop"] = str(int((g["released_miou_full"] > g["nb3_miou"]).sum())), _n(g["released_miou_crop"].mean())
        wv, lc = weakest_veins(), lesion_reference_check()
        n["WeakVeinPrec"] = str(int(100 * wv["precision"].min()))
        n["WeakVeinRecLo"], n["WeakVeinRecHi"] = f"{100 * wv['recall'].min():.0f}", f"{100 * wv['recall'].max():.0f}"
        n["LeafRefIou"], n["LeafRefRho"] = _n(lc["iou_max"]), _n(lc["rho_without"])
        n["LeafRefPct"], n["LeafPredPct"] = str(int(lc["ref_min"])), f"{lc['pred_max']:.0f}"
    rd = [v["score_diff_twin_minus_chosen"] for v in (sec.get("route_differences") or {}).values()]
    rn = sum(v["n"] for v in rd)
    n["RouteAbs"] = _n(sum(v["n"] * v["mean_abs"] for v in rd) / rn) if rn else PENDING
    n["NRoutes"] = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][len(rd)] if rd else PENDING
    for key, tag in (("H3a", "PartFga"), ("H3b", "PartFgb")):
        h = (B.get("partial_fg_pct") or {}).get(key) or {}
        c = h.get("ci_rho") or [None, None]
        n.update({f"{tag}Rho": _n(h.get("rho")), f"{tag}Lo": _n(c[0]), f"{tag}Hi": _n(c[1])})
    p2 = {k: min(1.0, 2 * B[k]["p_one_sided"]) for k in ("H3a", "H3b") if (B.get(k) or {}).get("p_one_sided") is not None}
    if len(p2) == 2:
        from .analysis.stats import holm
        n["HthreebTwoSided"] = _p(holm(p2)["H3b"]["p_holm"])
    else:
        n["HthreebTwoSided"] = PENDING
    bl = ((res.get("family_A") or {}).get("H2") or {}).get("by_lab") or {}
    n["HtwoLabLo"], n["HtwoLabHi"] = (_n(min(bl.values())), _n(max(bl.values()))) if bl else (PENDING, PENDING)
    n["HtwoImages"] = str(max((((res.get("family_A") or {}).get("H2") or {}).get("n_pairs") or {0: 0}).values()) or PENDING)
    n.update(_replaced_text(res))
    n.update(_preliminary_text())
    n.update(_thin_text())
    n["RepeatAbs"] = _n(((sec.get("repeatability") or {}).get("all") or {}).get("mean_abs"))
    sd = [v.get("same_seed_identical_bytes") for v in (sec.get("seed_reproducibility") or {}).values()]
    n["SeedN"] = str(len(sd)) if sd and not any(sd) else PENDING
    osf = C.ROOT / "prereg" / "OSF.txt"
    n["OSFURL"] = "\\url{" + osf.read_text().strip() + "}" if osf.is_file() else PENDING
    return n


def _replaced_text(res: dict) -> dict[str, str]:
    """Macros on the root anatomy results of the registered prompt (replaced.py, CHANGELOG 73)."""
    keys = ("AnatOld AnatNew AnatGain AnatGainLo AnatGainHi AnatNUp AnatOldSkill AnatNewSkill AnatTzeroOld AnatTzeroNew "
            "AnatNArchived AnatWallPct AnatNMoreNb").split()
    n = dict.fromkeys(keys, PENDING)
    f = C.OUT / "analysis" / "anatomy_prompt.json"
    if not f.is_file():
        return n
    x = json.loads(f.read_text())
    al = {r["experiment"]: r for r in x["rows"] if r["model"] == "all"}
    a, z = al["exp1"], al["exp2"]
    up = sum(r["change"] > 0 for r in x["rows"] if r["experiment"] == "exp1" and r["model"] != "all")
    n.update(AnatOld=_n(a["old"]), AnatNew=_n(a["new"]), AnatGain=_n(a["change"]), AnatGainLo=_n(a["lo"]), AnatGainHi=_n(a["hi"]),
             AnatNUp=str(up), AnatOldSkill=_n(a["old_skill"]), AnatNewSkill=_n(a["new_skill"]), AnatTzeroOld=_n(z["old"]),
             AnatTzeroNew=_n(z["new"]), AnatNArchived=str(x["n_archived"]),
             AnatWallPct=f"{100 * x['wall_share']:.0f}")
    e1 = {r["model"]: r["change"] for r in x["rows"] if r["experiment"] == "exp1" and r["model"] != "all"}
    n["AnatNMoreNb"] = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][
        sum(round(v, 2) > round(e1["nb3"], 2) for m, v in e1.items() if m != "nb3")]   # as printed in the table
    return n


PRELIM = C.ROOT / "results" / "preliminary"


def _preliminary() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(PRELIM / "images.csv")
    return d[d["arm"] == "zero_shot"], pd.read_csv(PRELIM / "traits.csv"), pd.read_csv(PRELIM / "trait_summary.csv")


def _preliminary_text() -> dict[str, str]:
    """Macros on the preliminary study (supplementary note; CHANGELOG 77)."""
    d, tr, ts = _preliminary()
    t = ts.set_index(["domain", "trait"])
    cells = tr[(tr["domain"] == "plant_cells") & (tr["trait"] == "count")]
    f = tr.loc[(tr["domain"] == "plant_cells") & (tr["trait"] == "foreground_pct"), "reference"] / 100
    veins = t.loc[("populus_veins", "components")]
    return {"PrelimN": str(len(d)), "PrelimLeafMAE": _n(t.loc[("arabidopsis_aled", "count"), "mae"], 1),
            "PrelimCellPred": f"{cells['prediction'].sum():.0f}", "PrelimCellRef": f"{cells['reference'].sum():.0f}",
            "PrelimVeinPred": f"{veins['pred']:.0f}", "PrelimVeinRef": f"{veins['ref']:.0f}",
            "PrelimCellDice": _n(d.loc[d["dataset_id"] == "plant_cells", "secondary_boundary_or_fg"].mean()),
            "PrelimCellAll": _n((2 * f / (1 + f)).mean())}


def preliminary_table() -> str:
    """Supplement: score and one measurement per data set of the preliminary study."""
    d, _, ts = _preliminary()
    t = ts.set_index(["domain", "trait"])
    rows = [("arabidopsis_aled", r"\textit{Arabidopsis} rosettes", "SBD", "count", "leaves", 1),
            ("wheat_gwfss", "Wheat heads", "IoU", "foreground_pct", r"head area (\%)", 1),
            ("plant_cells", "Epidermal cells", "SBD", "count", "cells", 1),
            ("plantseg_disease", "Disease lesions", "IoU", "foreground_pct", r"lesion area (\%)", 1),
            ("root_anatomy", "Root anatomy", "mIoU", "stele_pct", r"stele share (\%)", 1),
            ("roots_prmi", "Soil roots", "IoU", "foreground_pct", r"root area (\%)", 1),
            ("populus_veins", r"\textit{Populus} leaf veins", "IoU", "components", "separate vein pieces", 0)]
    L = [r"\begin{tabular}{@{}lrlllrr@{}}", r"\toprule",
         r"Data set & Images & Metric & Mean score (range) & Measurement & Reference & Model" + r"\\", r"\midrule"]
    for k, nm, met, trait, what, dec in rows:
        s, m = d.loc[d["dataset_id"] == k, "primary_score"], t.loc[(k, trait)]
        L.append(f"{nm} & {len(s)} & {met} & {_n(s.mean())} ({_n(s.min())}--{_n(s.max())}) & {what} & "
                 f"{_n(m['ref'], dec)} & {_n(m['pred'], dec)}" + r"\\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n"


THIN = ("veins", "prmi")


def _thin() -> tuple[pd.DataFrame, dict]:
    """IoU and tolerant F1 (3 px on the 1024 grid) on the two thin-structure studies: means over the ten images per
    model, and the same two scores for a map painted entirely as target (CHANGELOG 82)."""
    import numpy as np

    from .models import T1, REFS
    from .pool import item_dir, load_prepared
    from .scoring import iou, tolerant_f1
    d = pd.concat([pd.read_csv(C.OUT / "scores" / f, dtype={"image_id": str}, low_memory=False)
                   for f in ("exp1.csv", "refs.csv")])
    d = d[d["study"].isin(THIN) & (d["arm"] == "base") & (d["draw"] == 1) & d["model"].isin(list(T1) + list(REFS))]
    if not (d.groupby(["model", "study"])["image_id"].nunique() == 10).all():
        raise ValueError("thin-structure table: every model needs ten images per study")
    store = C.OUT / "analysis" / "thin_all_target.csv"
    if not all((item_dir(s, i) / "input.png").is_file() for s in THIN for i in d.loc[d["study"] == s, "image_id"].unique()):
        f = pd.read_csv(store).set_index("study")      # tables only
        return d.groupby(["model", "study"])[["iou", "tol_f1"]].mean().unstack("study"), \
            {s: tuple(f.loc[s, ["iou", "tol_f1"]]) for s in THIN}
    flat = {}
    for s in THIN:
        v = []
        for iid, tol in d[d["study"] == s].groupby("image_id")["tol_ref_px"].first().items():
            ref = load_prepared(s, iid, "base")[1]
            g = np.asarray(ref["labels"]) > 0
            roi = np.asarray(ref["roi"]) > 0 if "roi" in ref else np.ones_like(g)
            v.append((iou(roi, g & roi), tolerant_f1(roi, g & roi, int(tol))))
        flat[s] = tuple(np.mean(v, axis=0))
    pd.DataFrame([{"study": s, "iou": a, "tol_f1": b} for s, (a, b) in flat.items()]).to_csv(store, index=False)
    return d.groupby(["model", "study"])[["iou", "tol_f1"]].mean().unstack("study"), flat


def thin_table() -> str:
    """Supplement: does the choice of IoU for thin structures decide the ranking?"""
    from .models import BY_TAG, T1
    m, flat = _thin()
    cols = [(k, s) for s in THIN for k in ("iou", "tol_f1")]
    line = lambda nm, v: nm + " & " + " & ".join(_n(x) for x in v) + r"\\"  # noqa: E731
    L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"& \multicolumn{2}{c}{Leaf veins} & \multicolumn{2}{c}{Soil roots}\\",
         r"Model & IoU & Tolerant F1 & IoU & Tolerant F1\\", r"\midrule"]
    m = m.sort_values(("iou", "veins"), ascending=False)
    for cur in (True, False):
        L += [line(_tex(BY_TAG[k].name), [m.loc[k, c] for c in cols]) for k in m.index if (k in T1) == cur]
        L.append(r"\midrule")
    L.append(line("Everything painted as target", [*flat["veins"], *flat["prmi"]]))
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def _thin_text() -> dict[str, str]:
    """Macros on the thin-structure scores (CHANGELOG 82)."""
    from .models import T1
    m, _ = _thin()
    m = m[m.index.isin(list(T1))]
    rho = {s: m[("iou", s)].corr(m[("tol_f1", s)], method="spearman") for s in THIN}
    return {"ThinRhoVeins": _n(rho["veins"]), "ThinRhoRoots": _n(rho["prmi"])}


def anatomy_prompt_table() -> str:
    """Supplement: root anatomy with the registered and the corrected prompt, per model."""
    from .models import BY_TAG, MODELS
    f = C.OUT / "analysis" / "anatomy_prompt.json"
    if not f.is_file():
        return r"\textit{Pending.}" + "\n"
    x = {(r["experiment"], r["model"]): r for r in json.loads(f.read_text())["rows"]}
    line = lambda nm, r: (f"{nm} & {_n(r['old'])} & {_n(r['new'])} & {_n(r['change'])} & {_n(r['lo'])} to {_n(r['hi'])}" + r"\\")  # noqa: E731
    L = [r"\begin{tabular}{@{}lrrrl@{}}", r"\toprule", r"Model & Registered & Corrected & Change & 95\% CI" + r"\\"]
    for e, title in (("exp1", "Current models, ten images"), ("exp2", "Earliest models, five images"),
                     ("refs", "Open-weight references, ten images")):
        L += [r"\midrule", r"\multicolumn{5}{@{}l}{\textit{" + title + "}}" + r"\\"]
        L += [line(_tex(BY_TAG[m.tag].name), x[(e, m.tag)]) for m in MODELS if (e, m.tag) in x]
        L.append(line("Mean", x[(e, "all")]))
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def before_after_table(res: dict, card: pd.DataFrame) -> str:
    """Supplement: the main results with the root anatomy outputs of the registered and the corrected prompt."""
    from .models import BY_TAG
    f = C.PREREG / "registered_prompt_results.json"
    if not f.is_file() or not res or not len(card):
        return r"\textit{Pending.}" + "\n"
    b, A, B, K = json.loads(f.read_text()), res["family_A"], res["family_B"], res["family_C"]
    v = lambda ok: "held" if ok else "did not hold"  # noqa: E731
    iv = lambda e, c: f"{_n(e)} ({_n(c[0])} to {_n(c[1])})"  # noqa: E731
    h1 = lambda h: f"{v(h['holds'])}; best {max(h['n_studies_positive'].values())} of {len(C.STUDIES)} studies"  # noqa: E731
    rows = [("H1, breadth", h1(b["H1"]), h1(A["H1"])),
            ("H2, current minus earliest", iv(b["H2"]["estimate"], b["H2"]["ci95"]) + f", {v(b['holm_A']['H2']['reject'])}",
             iv(A["H2"]["estimate"], A["H2"]["ci95"]) + f", {v(A['holm']['H2']['reject'])}")]
    for k, nm in (("H3a", "H3a, target fineness ($\\rho$)"), ("H3b", "H3b, colour separation ($\\rho$)")):
        rows.append((nm, iv(b[k]["rho"], b[k]["ci_rho"]) + f", {v(b['holm_B'][k]['reject'])}",
                     iv(B[k]["rho"], B[k]["ci_rho"]) + f", {v(B['holm'][k]['reject'])}"))
    for k, nm in (("H4", "H4, zoom"), ("H5p", "H5$'$, noise")):
        rows.append((nm, iv(b[k]["estimate"], b[k]["ci95"]) + f", {v(b['holm_C'][k]['reject'])}",
                     iv(K[k]["estimate"], K[k]["ci95"]) + f", {v(K['holm'][k]['reject'])}"))
    new = dict(zip(card["model"], card["overall"]))
    top = lambda d: ", ".join(f"{_tex(BY_TAG[m].name)} {_n(d[m])}" for m in sorted((m for m in d if m in BY_TAG), key=d.get, reverse=True)[:3])  # noqa: E731
    rows.append(("Highest overall skill", top(b["overall_skill"]), top(new)))
    return "\n".join([r"\begin{tabular}{@{}lp{0.36\linewidth}p{0.36\linewidth}@{}}", r"\toprule",
                      r"Result & Registered prompt & Corrected prompt" + r"\\", r"\midrule",
                      *[" & ".join(r) + r"\\" for r in rows], r"\bottomrule", r"\end{tabular}"]) + "\n"


EXPLORATORY_KEYS = ("ProgYear ProgLo ProgHi ProgR ProgNModels ProgNImages NImproved NPairsLS Declined ProgOlsLo ProgOlsHi "
                    "ProgLabLo ProgLabHi ProgLooLo ProgLooHi HtwoSkill GainMax GainMaxStudy GainMin GainMinStudy GainTop GainBottom GainStartRho GainStartP "
                    "ProgClLo ProgClHi ProgNLabs GainMaxCI GainMinCI VeinBelow VeinN VeinTol MPLo MPHi ColonyStart NImprovedSkill BelowFloor BelowFloorN BelowFloorLo BelowFloorHi AboveCeil PhotoUnchanged "
                    "SeedSame SeedNear SeedNearMax InflLo InflHi InflMean BoTNImages VarRest VarStudy VarImage VarStudyImage VarModel "
                    "VarModelStudy CrossR BoTN BoTNModels BoTFirst BoTBest BoTNbFirst BoTNbBest BestSingle BestPerImage "
                    "BreadthTop BreadthTopN BreadthTopShown MCSeeds MCModel MCModelPct MCHoldPct SignFourP SignFiveP "
                    "SignFourHolmP SignFiveHolmP JpegPngN JpegPngMeanAbs DoseAttained DoseN "
                    "TraitN TraitHighN TraitHighMin TraitHeadBias TraitHeadRef TraitCellBias TraitCellRef TraitLesionRho TraitVeinRho "
                    "TraitLesionMed TraitVeinMed TraitColonyMed TraitColonyMin TraitColonyMax UnclipN UnclipOrder UnclipDrop "
                    "HtwoRegEst HtwoRegLo HtwoRegHi HtwoFrom HtwoTo").split()


def _exploratory_text(res: dict, simulated: bool) -> dict[str, str]:
    """Macros of the exploratory analyses (analysis/exploratory.py, CHANGELOG 69)."""
    from .models import BY_TAG
    n = dict.fromkeys(EXPLORATORY_KEYS, PENDING)
    f = C.OUT / "analysis" / "exploratory.json"
    if simulated or not f.is_file():
        return n
    x = json.loads(f.read_text())
    pct = lambda v: f"{100 * v:.0f}"  # noqa: E731
    pr = x["progress"]
    n.update(ProgYear=_n(pr["slope_per_year"]), ProgLo=_n(pr["ci95"][0]), ProgHi=_n(pr["ci95"][1]),
             ProgR=_n(pr["pearson_r"]), ProgNModels=str(pr["n_models"]), ProgNImages=str(pr["n_images"]),
             NImproved=str(x["n_improved"]), NPairsLS=str(x["n_pairs"]))
    dec = [d.split("/") for d in x["declined"]]
    n["Declined"] = _names_plain([f"{_tex(lab)} on {_study(s)}" for lab, s in dec]) if dec else "none"
    g = x["gains"]
    gci = x["gain_ci"]
    rng = lambda k: f"{_n(gci[k][0])} to {_n(gci[k][1])}"  # noqa: E731
    lst = lambda ks: _names_plain([f"{_study(k)} ({_n(g['per_study'][k])}, {rng(k)})" for k in ks])  # noqa: E731
    u = x["usable"]
    n.update(ProgClLo=_n(pr["ci95_labs"][0]), ProgClHi=_n(pr["ci95_labs"][1]), ProgNLabs=str(pr["n_labs"]),
             GainMaxCI=rng(g["top"][0]), GainMinCI=rng(g["bottom"][0]), VeinBelow=str(u["vein_below_floor"]),
             VeinN=str(u["vein_n"]), VeinTol=_n(u["vein_tol_f1_nb3"]), MPLo=_n(u["mp_min"], 1), MPHi=_n(u["mp_max"], 1))
    n.update(ProgOlsLo=_n(pr["ci95_models"][0]), ProgOlsHi=_n(pr["ci95_models"][1]),
             ProgLabLo=_n(min(pr["lab_rate"].values())), ProgLabHi=_n(max(pr["lab_rate"].values())),
             ProgLooLo=_n(pr["leave_one_lab_out"][0]), ProgLooHi=_n(pr["leave_one_lab_out"][1]),
             HtwoSkill=_n(g["mean_skill_change"]), GainTop=lst(g["top"]), GainBottom=lst(g["bottom"]),
             GainStartRho=_n(g["spearman_gain_vs_start"]), GainStartP=_p(g["p_gain_vs_start"]),
             GainMax=_n(max(g["per_study"].values())), GainMaxStudy=_study(g["top"][0]),
             GainMin=_n(min(g["per_study"].values())), GainMinStudy=_study(g["bottom"][0]),
             ColonyStart=_n(g["start"]["colonies"]), NImprovedSkill=str(g["n_improved_skill"]))
    fc = x["floor_ceiling"]
    n.update(BelowFloor=str(fc["below_floor"]), BelowFloorN=f"{fc['n']:,}", BelowFloorLo=pct(fc["below_floor_min"]),
             BelowFloorHi=pct(fc["below_floor_max"]), AboveCeil="none" if not fc["above_ceiling"] else str(fc["above_ceiling"]),
             PhotoUnchanged=_n(fc.get("unchanged_photo_skill")))
    sp = {t: v["same_seed"] for t, v in x["seed_pixels"].items() if v.get("same_seed") is not None}
    near = {t: v for t, v in sp.items() if 0 < v < 0.5 * (x["seed_pixels"][t].get("new_seed") or 0) and v < 5}
    n.update(SeedSame=_tex(_names(sorted(t for t, v in sp.items() if v == 0))), SeedNear=_tex(_names(sorted(near))),
             SeedNearMax=_n(max(near.values()), 1) if near else PENDING)
    sim = C.OUT / "checks" / "simulations.json"
    if sim.is_file():
        inf = [r["inflation"] for r in json.loads(sim.read_text()).get("h3_inflation", [])]
        if inf:
            n.update(InflLo=_n(min(inf)), InflHi=_n(max(inf)), InflMean=_n(sum(inf) / len(inf)))
    v = x["variance"]
    n.update(VarStudy=pct(v["study"]), VarImage=pct(v["image_within_study"]),
             VarStudyImage=pct(v["study"] + v["image_within_study"]), VarModel=pct(v["model"]),
             VarModelStudy=pct(v["model_x_study"]), VarRest=pct(v["remainder"]), CrossR=_n(v["cross_model_image_r"]))
    b = x["best_of_two"]
    n.update(BoTN=str(b["n"]), BoTNImages=str(b["n_images"]), BoTNModels=str(b["n_models"]), BoTFirst=_n(b["first"]), BoTBest=_n(b["best"]),
             BoTNbFirst=_n(b["nb3_first"]), BoTNbBest=_n(b["nb3_best"]), BestSingle=_n(b["best_single_model"]),
             BestPerImage=_n(b["best_model_per_image"]))
    br = x["breadth"]
    top = max(v["point"] for v in br.values())
    tops = sorted(m for m, v in br.items() if v["point"] == top)
    shown = sorted(br[m]["shown"] for m in tops)
    n.update(BreadthTop=_tex(_names(tops)), BreadthTopN=str(top),
             BreadthTopShown=f"{shown[0]}" if shown[0] == shown[-1] else f"{shown[0]}--{shown[-1]}")
    mc = x["h1_monte_carlo"]
    meet = mc["share_seeds_model_meets"]
    mm = max(meet, key=meet.get)
    n.update(MCSeeds=str(mc["n_seeds"]), MCModel=_tex(BY_TAG[mm].name), MCModelPct=pct(meet[mm]),
             MCHoldPct=pct(mc["share_seeds_h1_holds"]))
    sf = x["signflip"]
    n.update(SignFourP=_p(sf["H4"]["p_one_sided"]), SignFiveP=_p(sf["H5p"]["p_one_sided"]),
             SignFourHolmP=_p(sf["holm"]["H4"]["p_holm"]), SignFiveHolmP=_p(sf["holm"]["H5p"]["p_holm"]))
    j = x.get("jpeg_png_only") or {}
    if j:
        n.update(JpegPngN=str(j["n"]), JpegPngMeanAbs=_n(j["mean_abs"], 3))
    n.update(_trait_text(x))
    reg = json.loads((C.PREREG / "registered_prompt_results.json").read_text())["H2"]
    n.update(HtwoRegEst=_n(reg["estimate"]), HtwoRegLo=_n(reg["ci95"][0]), HtwoRegHi=_n(reg["ci95"][1]))
    level = lambda k: _n(sum(p[k] for p in x["paired_changes"]) / len(x["paired_changes"]))  # noqa: E731
    n.update(HtwoFrom=level("t0"), HtwoTo=level("t1"))       # mean score of the earliest and the current models
    da = (res.get("family_C") or {}).get("H5p_dose_attained") or {}
    if da:
        n.update(DoseAttained=str(da["n_attained"]), DoseN=str(da["n_parents"]))
    return n


TRAIT_HIGH = 0.7      # "kept most of the order" in the text


def _trait_text(x: dict) -> dict[str, str]:
    """Macros on trait recovery and unclipped skill (CHANGELOG 84)."""
    words = ("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
    t, u = x["traits"], x["unclipped"]
    nb = {s: v["models"]["nb3"] for s, v in t.items()}
    high = [v["rho"] for v in nb.values() if v["rho"] >= TRAIT_HIGH]
    return {"TraitN": words[len(t)], "TraitHighN": words[len(high)], "TraitHighMin": _n(min(high)),
            "TraitHeadBias": _n(nb["wheat"]["bias"], 1), "TraitHeadRef": _n(nb["wheat"]["ref_mean"], 1),
            "TraitCellBias": _n(nb["cells"]["bias"], 1), "TraitCellRef": _n(nb["cells"]["ref_mean"], 1),
            "TraitLesionRho": _n(nb["lesions"]["rho"]), "TraitVeinRho": _n(nb["veins"]["rho"]),
            "TraitLesionMed": _n(t["lesions"]["median_rho"]), "TraitVeinMed": _n(t["veins"]["median_rho"]),
            "TraitColonyMed": _n(t["colonies"]["median_rho"]), "TraitColonyMin": _n(t["colonies"]["min_rho"]),
            "TraitColonyMax": _n(t["colonies"]["max_rho"]), "UnclipN": str(u["n_models"]),
            "UnclipOrder": "did not change" if u["same_order"] else "changed", "UnclipDrop": _n(u["max_drop_current"])}


def traits_table() -> str:
    """Trait recovery (exploratory): Nano Banana 3 against the reference, and the spread over the current models."""
    f = C.OUT / "analysis" / "exploratory.json"
    t = json.loads(f.read_text()).get("traits") if f.is_file() else None
    if not t:
        return r"\textit{Pending.}" + "\n"
    L = [r"\begin{tabular}{@{}llrrrrlrl@{}}", r"\toprule",
         r"& & & \multicolumn{4}{c}{Nano Banana 3} & \multicolumn{2}{c}{$\rho$, current models}\\",
         r"\cmidrule(lr){4-7}\cmidrule(l){8-9}",
         r"Study & Trait & Reference & Mean & Bias & Abs. error & $\rho$ (95\% CI) & Median & Range\\", r"\midrule"]
    for s, v in sorted(t.items(), key=lambda kv: -kv[1]["models"]["nb3"]["rho"]):
        a = v["models"]["nb3"]
        bias = _minus(f"{a['bias']:+.1f}")
        L.append(f"{_tex(C.STUDY[s].title.split(' (')[0])} & {_tex(v['trait'])} & {_n(a['ref_mean'], 1)} & {_n(a['model_mean'], 1)} & "
                 f"{bias} & {_n(a['mae'], 1)} & {_n(a['rho'])} ({_n(a['rho_lo'])} to {_n(a['rho_hi'])}) & "
                 f"{_n(v['median_rho'])} & {_n(v['min_rho'])} to {_n(v['max_rho'])}" + r"\\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def _names_plain(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def scorecard_table(card: pd.DataFrame) -> str:
    from .models import BY_TAG
    if not len(card):
        return r"\textit{Pending.}" + "\n"
    c = card.sort_values(["tier", "rank"]) if "tier" in card else card
    cols = ["overall", "format", "coded", "pure", "foreground", "alignment", "counting"]
    lines = [r"\begin{tabular}{@{}rlllrrrrrrrrrr@{}}", r"\toprule",
             r"Tier & Rank (95\% int.) & Model & Gen. & Overall & 95\% CI & Format & Coded & Pure & Fg. & Aligned & $n$ & "
             r"Count & \$/img\\", r"\midrule"]
    for r in c.itertuples():
        nm = _tex(BY_TAG[r.model].name if r.model in BY_TAG else r.model)
        rk = f"{_n(getattr(r, 'rank', None), 0)} ({_n(getattr(r, 'rank_lo', None), 0)}--{_n(getattr(r, 'rank_hi', None), 0)})"
        lines.append(f"{_n(getattr(r, 'tier', None), 0)} & {rk} & {nm} & {getattr(r, 'gen', '')} & {_n(r.overall)} & "
                     f"{_n(getattr(r, 'overall_lo', None))}--{_n(getattr(r, 'overall_hi', None))} & "
                     + " & ".join(_n(getattr(r, k, None)) + (f" & {int(getattr(r, 'alignment_n', 0) or 0)}"
                                                             if k == "alignment" else "") for k in cols[1:])
                     + f" & {_n(getattr(r, 'cost_per_image', None), 3)}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def secondary_table(res: dict) -> str:
    """Sensitivity of the confirmatory results and the secondary checks."""
    rows = []
    sens = dict(res.get("family_A_sensitivity") or {})
    if (res.get("secondary") or {}).get("aspect_compliant_only"):
        sens["aspect_compliant_only"] = res["secondary"]["aspect_compliant_only"]
    names = {"without_OpenAI": "Without OpenAI", "without_ByteDance": "Without ByteDance",
             "valid_only": "Valid outputs only", "cluster_bootstrap": "Cluster bootstrap",
             "aspect_compliant_only": "Aspect-compliant outputs only",
             "gated": "Rule-rejected outputs scored 0", "retried_zero": "Retried model error scored 0"}
    for lab, v in ((res.get("secondary") or {}).get("H2_leave_one_lab_out") or {}).items():
        if f"without_{lab}" not in sens:       # H1 does not use the earliest models; only H2 is repeated
            names[f"without_{lab}"] = f"Without {_tex(lab)}"
            sens[f"without_{lab}"] = {"H1": None, "H2": v}
    sens = dict(sorted(sens.items(), key=lambda kv: not kv[0].startswith("without_")))
    EOL = r"\\"
    for k, v in sens.items():
        h1, h2 = v.get("H1"), v.get("H2", {})
        ci = h2.get("ci95") or [None, None]
        rows.append(f"{names.get(k, _tex(k))} & {'--' if h1 is None else 'held' if h1.get('holds') else 'not met'} & "
                    f"{_n(h2.get('estimate'))} ({_n(ci[0])}--{_n(ci[1])}){EOL}")
    sec = res.get("secondary") or {}
    extra = []
    mc = r"\multicolumn{2}{l}"
    xf = C.OUT / "analysis" / "exploratory.json"
    jp = (json.loads(xf.read_text()).get("jpeg_png_only") or {}) if xf.is_file() else {}
    if jp.get("n"):     # PNG outputs only: outputs returned as JPEG cannot change when re-encoded (CHANGELOG 69)
        extra.append(f"JPEG q90 re-score of PNG outputs, mean (mean abs.) change & {mc}{{{_n(jp['mean'], 3)} "
                     f"({_n(jp['mean_abs'], 3)}; n = {jp['n']})}}{EOL}")
    rows_sec = [("stretch", "Stretch arm, mean change")]
    if not jp.get("n"):
        rows_sec.insert(0, ("jpeg_rescore", "JPEG q90 re-score, mean change"))
    for k, lab in rows_sec:
        a = (sec.get(k) or {}).get("all") or {}
        if a.get("n"):
            extra.append(f"{lab} & {mc}{{{_n(a.get('mean'), 3)} (n = {a['n']})}}{EOL}")
    rp = sec.get("repeatability") or {}
    if (rp.get("all") or {}).get("n"):
        extra.append(f"Second draw, mean absolute change in primary score & {mc}{{{_n(rp['all'].get('mean_abs'), 3)} "
                     f"($r$ = {_n(rp.get('pearson_r'))}, n = {rp['all']['n']})}}{EOL}")
    if not rows and not extra:
        return r"\textit{Pending.}" + "\n"
    head = [r"\begin{tabular}{@{}p{0.47\linewidth}ll@{}}", r"\toprule", r"Analysis & H1 & H2 (95\% CI)" + EOL,
            r"\midrule"]
    return "\n".join(head + rows + ([r"\midrule"] + extra if extra else []) + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def _pct_n(x) -> str:
    """A share as a percentage, with its count of matched colonies where there is one."""
    if isinstance(x, tuple):
        v, k = x
        return f"{100 * v:.0f}\\%" + (f" (of {k})" if k is not None else "")
    return f"{100 * x:.0f}\\%"


def illustrative_table(res: dict) -> str:
    """Finer labels, §9.4, per variant and model: merge-back gap and colony-type agreement (descriptive)."""
    il = (res.get("secondary") or {}).get("illustrative") or {}
    if not il:
        return r"\textit{Pending.}" + "\n"
    from .models import BY_TAG
    EOL = r"\\"
    label = {"colony_types": "Colony types", "colony_types_oneshot": "Colony types, one example",
             "fungal_zones": "Fungal zones", "lesion_tissue": "Lesion tissue types",
             "prmi_root_orders": "Root orders", "wheat_awns": "Wheat awns"}
    from .illustrative import panels
    meas: dict = {}
    for p in panels():
        if p["measures"] and p["measures"][0]["value"] is not None:
            meas.setdefault(p["variant"], (p["measures"][0]["name"], []))[1].append(p["measures"][0]["value"])
        elif p["type_agreement"] is not None and pd.notna(p["type_agreement"]):
            # the colour-to-species assignment is chosen per plate, so this is separation into the two types among
            # matched colonies, not identification of the species
            n_m = p.get("n_typed_matches")
            meas.setdefault(p["variant"], ("matched colonies separated by type", []))[1].append(
                (p["type_agreement"], int(n_m) if n_m is not None and pd.notna(n_m) else None))
    lines = [r"\begin{tabular}{@{}lrl@{}}", r"\toprule", r"Finer labels & Gap & New measurement (image 1, image 2)" + EOL,
             r"\midrule", r"\multicolumn{3}{@{}l}{\textit{Fixed in advance (two images each)}}" + EOL]
    for k, v in sorted(il.items()):
        var, t = k.split("/", 1)
        g = v.get("merge_back_gap") or {}
        nm = label.get(var, _tex(var)) + ("" if t == "nb3" else f" ({_tex(BY_TAG[t].name if t in BY_TAG else t)})")
        lines.append(f"{nm} & {_n(g.get('mean'))} & "
                     + (f"{meas[var][0]}: " + ", ".join(_pct_n(x) for x in meas[var][1])
                        if t == "nb3" and var in meas else "--") + EOL)
    names = {"organ_lesions": "Tomato, disease by organ", "prmi_root_orders": "Peanut root orders"}
    ch = panels("chosen")
    if ch:
        lines += [r"\midrule", r"\multicolumn{3}{@{}l}{\textit{Picked by hand (one image each)}}" + EOL]
    for p in ch:
        nm = names.get(p["variant"]) or (r"\textit{F. graminearum} zones" if "_FG_" in p["image_id"]
                                         else r"\textit{L. elongata} zones")
        lines.append(f"{nm} & {_n(p['gap'])} & " + "; ".join(
            f"{x['name']}: {100 * x['value']:.0f}\\%" for x in p["measures"] if x["value"] is not None) + EOL)
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def published_table() -> str:
    """Table: the anchor model beside the published score of the model built for each dataset (descriptive)."""
    from .published import STATED_SPREAD, comparison
    EOL = r"\\"
    f = lambda r, v: "--" if v is None else (f"{100 * v:.1f}\\%" if r["metric"].startswith("count") else f"{v:.3f}" if v == 0.945 else f"{v:.2f}")  # noqa: E731
    rows = []
    for r in comparison():
        pub = "--" if r["lo"] is None else f(r, r["lo"]) + ("" if f(r, r["lo"]) == f(r, r["hi"]) else "--" + f(r, r["hi"]))
        mark = r"$^{a}$" if r["same_images"] else r"$^{b}$" if r["study"] == "scs" else ""
        met = "$F_2$" if r["metric"] == "F2" else _tex(r["metric"])
        rows.append(f"{_tex(C.STUDY[r['study']].title.split(' (')[0])} & {met} & {f(r, r['ours'])} & {f(r, r['ours_lo'])}--{f(r, r['ours_hi'])} & {pub}{mark} & {STATED_SPREAD.get(r['study'], '--')} & "
                    f"{_tex(r['model'])} \\citep{{{r['cite']}}}" + EOL)
    return "\n".join([r"\begin{tabular}{@{}lllllll@{}}", r"\toprule",
                      r"Study & Metric & Nano Banana 3 & 95\% CI & Published & Stated spread & Published model" + EOL, r"\midrule", *rows,
                      r"\bottomrule", r"\end{tabular}"]) + "\n"


# Release months of the current models of the five labs with an earliest model (public announcements, checked
# 2026-12-21; the registered model list gives the year only).
from .models import RELEASED  # noqa: E402  (release months, CHANGELOG 67)


def release_gaps() -> dict[str, int]:
    """Months from the earliest to the current model of each lab, by calendar month."""
    from .models import BY_TAG, PAIRS_T0_T1
    ym = lambda s: 12 * int(s[:4]) + int(s[5:7])  # noqa: E731
    return {lab: ym(RELEASED[b]) - ym(BY_TAG[a].release) for lab, (a, b) in PAIRS_T0_T1.items()}


def _release_range(k: int) -> str:
    """First and last release month of the paired models: k = 0 the earliest models, 1 the current ones."""
    from .models import PAIRS_T0_T1, release_month
    a, b = (pd.Timestamp(m) for m in (f(release_month(p[k]) for p in PAIRS_T0_T1.values()) for f in (min, max)))
    return f"{a:%B}{'' if a.year == b.year else f' {a.year}'} to {b:%B %Y}"


def models_table() -> str:
    from .models import MODELS, BY_TAG
    lines = [r"\begin{tabular}{@{}lllllr@{}}", r"\toprule", r"Lab & Model & Gen. & Released & Route (endpoint) & \$/call\\",
             r"\midrule"]
    for m0 in MODELS:
        if m0.gen not in ("T1", "T0", "R"):
            continue
        m = BY_TAG[m0.tag]
        lines.append(f"{_tex(m.lab)} & {_tex(m.name)} & {m.gen} & {RELEASED.get(m0.tag, m.release)} & {m.provider} (\\texttt{{{_tex(m.endpoint)}}}) & "
                     f"{m.price:.3f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def deviations_table() -> str:
    """Post-freeze CHANGELOG entries. Entries are numbered; the freeze entry number is read from
    prereg/MANIFEST.json (changelog_entries at freeze) when it exists."""
    log = (C.ROOT / "prereg" / "CHANGELOG.md").read_text()
    entries = re.findall(r"^(\d+)\. \*\*(.+?)\*\*", log, re.M)
    man = C.ROOT / "prereg" / "MANIFEST.json"
    at_freeze = json.loads(man.read_text()).get("changelog_entries") if man.is_file() else None
    post = [(i, t) for i, t in entries if at_freeze is not None and int(i) > int(at_freeze)]
    if not post:
        return "No deviations from the registered design" + (" (not yet frozen)." if at_freeze is None else ".") + "\n"
    rows = "\n".join(f"{i} & {_tex(t)}\\\\" for i, t in post)
    return "\\begin{tabular}{@{}rp{0.85\\linewidth}@{}}\\toprule Entry & Change\\\\\\midrule\n" + rows + \
        "\n\\bottomrule\\end{tabular}\n"


def build(simulated: bool = False) -> str:
    base = C.OUT / "simulated" if simulated else C.OUT
    ana, figs = base / "analysis", base / "figures"
    res = json.loads((ana / "results.json").read_text()) if (ana / "results.json").is_file() else {}
    card = pd.read_csv(ana / "scorecard.csv") if (ana / "scorecard.csv").is_file() else pd.DataFrame()
    here = (MS / "main.tex").is_file()
    dst = MS if here else base / "paper"
    dst.mkdir(parents=True, exist_ok=True)
    nums = numbers(res, card, simulated)
    (dst / "numbers.tex").write_text("% generated by bitter_lesson.study2.paper; do not edit\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in nums.items()))
    (dst / "table_scorecard.tex").write_text(scorecard_table(card))
    (dst / "table_models.tex").write_text(models_table())
    (dst / "table_deviations.tex").write_text(deviations_table())
    (dst / "table_secondary.tex").write_text(secondary_table(res))
    (dst / "table_anatomy_prompt.tex").write_text(anatomy_prompt_table())
    (dst / "table_thin.tex").write_text(thin_table())
    (dst / "table_traits.tex").write_text(traits_table())
    (dst / "table_preliminary.tex").write_text(preliminary_table())
    (dst / "table_before_after.tex").write_text(before_after_table({} if simulated else res, card))
    if not simulated:
        (dst / "table_published.tex").write_text(published_table())
    (dst / "table_illustrative.tex").write_text(illustrative_table(res))
    if not here:                             # numbers and tables only: the paper itself is not in the repository
        return str(dst)
    if not simulated:                        # the copy that is released and checked by scripts/reproduce.py
        (base / "paper").mkdir(parents=True, exist_ok=True)
        for p in [MS / "numbers.tex", *MS.glob("table_*.tex")]:
            shutil.copy(p, base / "paper" / p.name)
    fd = MS / "figures"
    fd.mkdir(exist_ok=True)
    for p in figs.glob("*.png") if figs.is_dir() else []:
        shutil.copy(p, fd / p.name)
    from .analysis.paper_figures import preliminary
    if preliminary(fd / "figS2_preliminary.png") is False and not (fd / "figS2_preliminary.png").is_file():
        raise FileNotFoundError("images of the preliminary study")
    if not shutil.which("tectonic"):
        return str(MS / "numbers.tex")
    if simulated:                            # never leave a simulated PDF where the real one goes
        cmd, pdf = ["tectonic", "main.tex"], "main.pdf"
    else:
        cmd, pdf = ["sh", "build.sh"], "preprint.pdf"
    r = subprocess.run(cmd, cwd=MS, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("the paper did not compile:\n" + (r.stdout + r.stderr)[-3000:])
    if simulated:
        (MS / "main.pdf").replace(MS / "main-simulated.pdf")
        pdf = "main-simulated.pdf"
    return str(MS / pdf)
