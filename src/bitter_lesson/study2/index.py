"""One row per model output: the benchmark's tracking file (CHANGELOG 54).

    output/study2/outputs.csv     (and release/v1/outputs.csv, with release paths)

Each row joins everything known about one call: what was asked (experiment, study, image, arm, draw, prompt and
input hashes), who answered (model, provider, endpoint, settings, seed, version), what came back (format, size,
SHA-256, the raw file in the run store), what it cost, how the validity rule classed it, and how it scored (primary
metric, the score as decoded, the floor and ceiling of that image, and skill). Built from the run store and the
score tables only, so `make rescore` rebuilds it. Ids are URL- and file-safe:

  item_uid    <study>-<first 10 hex of SHA-256 of the image id>, e.g. wheat-1c95521cd8
  output_uid  <experiment>__<item_uid>__<arm>__<model>__d<draw>, unique per output

Rows whose call failed (refusal, error) are kept, with no output file and score 0. A call retried after the
freeze (CHANGELOG 61) has retried = True and keeps the first attempt's error and archived record in retry_*.

Describing each output (descriptive only; scores never depend on them, CHANGELOG 55-56):
  output_type       map | photo (returned, painted on or tinted) | invented | empty | refusal (validity rule, §6.2)
  vf_palette_pure   share of pixels that are exactly a requested colour (within RGB 16): purity; shaded maps low
  vf_palette_fit    share within RGB 60 of a requested colour: how much of the image is coded at all
  vf_tex_share      share of the output, away from its own colour edges, with photo-like texture
  vf_detail_corr    correlation of that fine texture with the input's (the photo's own detail left behind)
  vf_input_corr     grey-level correlation with the input (the layout kept; sign flips for dark-on-light maps)
  vf_flat           share of pixels with no step to their neighbours; vf_n_colours_95 colour bins covering 95 %
  eye_*             the author's blind judgement where the output was in the by-eye check (map / not_map, error
                    type, note, round)"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from . import config as C

KEYS = ["experiment", "model", "study", "image_id", "arm", "draw"]


def item_uid(study: str, image_id: str) -> str:
    return f"{study}-{hashlib.sha256(str(image_id).encode()).hexdigest()[:10]}"


def _parse(label: str) -> tuple[str, str, str, str]:
    from .release import parse_label
    return parse_label(label)


def calls_table() -> pd.DataFrame:
    from .retries import log as retry_log
    retried = retry_log()
    rows = []
    for rp in sorted((C.RUNS / "calls").glob("*/*/*.json")):
        rec = json.loads(rp.read_text())
        exp, study, iid, arm = _parse(rec.get("label", ""))
        ret = rec.get("returned") or {}
        out = rp.with_suffix(".out")
        rows.append({
            "experiment": exp, "model": rec.get("model"), "study": study, "image_id": iid, "arm": arm or "base",
            "draw": int(rec.get("draw", 1)), "provider": rec.get("provider"),
            "routed_provider": rec.get("routed_provider"), "endpoint": rec.get("endpoint"),
            "model_version": rec.get("version"), "seed": rec.get("seed"), "returned_seed": rec.get("returned_seed"),
            "settings": json.dumps(rec.get("settings"), sort_keys=True), "dropped": json.dumps(rec.get("dropped")),
            "aspect": rec.get("aspect"), "prompt_sha256": rec.get("prompt_sha256"),
            "input_sha256": rec.get("input_sha256"), "ok": rec.get("ok"), "error": rec.get("error"),
            "n_attempts": len(rec.get("attempts") or []) + 1, "t_start": rec.get("t_start"),
            "latency_s": rec.get("latency_s"), "cost_usd": rec.get("cost_usd"), "cost_source": rec.get("cost_source"),
            "returned_format": ret.get("format"), "returned_w": ret.get("width"), "returned_h": ret.get("height"),
            "returned_alpha": ret.get("alpha"), "output_bytes": ret.get("bytes"), "output_sha256": ret.get("sha256"),
            "output_file": str(out.relative_to(C.ROOT)) if out.is_file() else "",
            "call_record": str(rp.relative_to(C.ROOT)), "cache_key": rec.get("cache_key"),
            # a retry after the freeze (CHANGELOG 61): the first attempt's error and record, and why it was retried
            "retried": rec.get("cache_key") in retried,
            "retry_previous_error": (retried.get(rec.get("cache_key")) or {}).get("previous_error"),
            "retry_previous_record": (retried.get(rec.get("cache_key")) or {}).get("previous_record"),
            "retry_reason": (retried.get(rec.get("cache_key")) or {}).get("reason")})
    return pd.DataFrame(rows)


def scores_table() -> pd.DataFrame:
    parts = []
    for p in sorted((C.OUT / "scores").glob("*.csv")):
        if p.stem.endswith("_jpeg") or p.stem.startswith("illustrative"):   # §9.4 has its own per-variant table
            continue
        d = pd.read_csv(p, dtype={"image_id": str}, low_memory=False)
        if "experiment" not in d:
            d["experiment"] = p.stem
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=KEYS)


def eye_labels() -> pd.DataFrame:
    """The author's blind by-eye judgements of pilot outputs (development and test rounds), where they exist."""
    cal, pre = C.OUT / "calibration", C.ROOT / "prereg"
    parts = []
    for key, lab, rnd in (("eye_check_dev_key.csv", "eye_check_dev.csv", "dev"),
                          ("eye_check_key.csv", "eye_check.csv", "test")):
        if (cal / key).is_file() and (pre / lab).is_file():
            k = pd.read_csv(cal / key, dtype={"image_id": str})[["eye_id", "model", "study", "image_id", "arm", "draw"]]
            j = pd.read_csv(pre / lab, dtype=str).fillna("")
            j = j.rename(columns={"judgement": "eye_judgement", "error_type": "eye_error_type", "note": "eye_note"})
            parts.append(k.merge(j, on="eye_id").assign(eye_round=rnd))
    cols = ["model", "study", "image_id", "arm", "draw", "eye_id", "eye_round", "eye_judgement", "eye_error_type",
            "eye_note"]
    if not parts:
        return pd.DataFrame(columns=cols)
    d = pd.concat(parts, ignore_index=True)
    d["arm"] = d["arm"].fillna("base")
    d["draw"] = d["draw"].astype(int)
    return d[[c for c in cols if c in d]].drop_duplicates(["model", "study", "image_id", "arm", "draw"])


def build(out_csv=None) -> pd.DataFrame:
    calls = calls_table()
    if calls.empty:
        return calls
    sc = scores_table()
    if not sc.empty:
        sc["draw"] = sc["draw"].astype(int)
        sc["arm"] = sc["arm"].fillna("base")
        sc = sc.copy()
        sc["primary_metric"] = sc["study"].map(lambda s: C.STUDY[s].primary)
        prim = sc["primary_metric"].values
        sc["primary_score"] = [r.get(m) for r, m in zip(sc.to_dict("records"), prim)]
        # the score the decoded output would get with no validity rule (invalid rows keep it under raw_*)
        sc["primary_decoded"] = [r.get(f"raw_{m}") if not r.get("valid") and pd.notna(r.get(f"raw_{m}"))
                                 else r.get(m) for r, m in zip(sc.to_dict("records"), prim)]
        keep = KEYS + ["primary_metric", "primary_score", "primary_decoded", "valid", "invalid_type",
                       "ref_target_px", "pos", "unit", "cluster", "stratum", "out_aspect_mismatch",
                       "out_pad_grey_pct"] + [c for c in sc.columns if c.startswith("vf_")]
        sc = sc[[c for c in keep if c in sc.columns]].drop_duplicates(KEYS).copy()
        df = calls.merge(sc, on=KEYS, how="left")
    else:
        df = calls
    from .benchmark import load_anchors
    an = load_anchors()
    if not an.empty and "primary_score" in df:
        df = df.merge(an[["study", "image_id", "arm", "primary_floor", "primary_ceil"]],
                      on=["study", "image_id", "arm"], how="left")
        span = df["primary_ceil"] - df["primary_floor"]
        for src, dst in (("primary_score", "skill"), ("primary_decoded", "skill_decoded")):
            s = (pd.to_numeric(df[src], errors="coerce") - df["primary_floor"]) / span
            df[dst] = np.where(span >= 0.05, s.clip(0, 1), np.nan)
    if "invalid_type" in df:
        it = df["invalid_type"].where(df["invalid_type"].notna(), None)
        df["output_type"] = [("refusal" if not ok else "map") if pd.isna(t) or t in ("", "nan") else t
                             for t, ok in zip(it, df["ok"].fillna(False).astype(bool))]
        # the §9.4 finer palettes are not judged by the validity rule
        finer = df["experiment"].str.startswith("illustrative/") & df["valid"].isna() & (df["output_type"] == "map")
        df.loc[finer, "output_type"] = "not assessed"
    df = df.merge(eye_labels(), on=["model", "study", "image_id", "arm", "draw"], how="left")
    df = df.copy()
    df.insert(0, "item_uid", [item_uid(s, i) for s, i in zip(df["study"], df["image_id"])])
    df.insert(0, "output_uid", [f"{e.replace('/', '-')}__{u}__{a}__{m}__d{d}" for e, u, a, m, d in
                                zip(df["experiment"], df["item_uid"], df["arm"], df["model"], df["draw"])])
    df = df.sort_values(["experiment", "study", "image_id", "arm", "model", "draw"]).reset_index(drop=True)
    out_csv = out_csv or (C.OUT / "outputs.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df
