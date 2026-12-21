"""Pilot calibration (design §4.3, §6.2, §6.5, §10). Runs after `score preflight crossprov`, before the freeze.
Every result is written to a small registered JSON file under prereg/, which the code reads at import, so no
code is edited after the pilot:

  prereg/routes.json        route per model: the rule (models.route_rank) on documented capabilities, then the
                            pre-flight check (PNG returned and call success >= 90 %); a failing route is swapped
                            for its twin if the twin passes. Scores are never used to choose a route.
  prereg/pilot_prices.json  mean settled cost per call per model from the ledger (replaces the list prices)
  prereg/validity.json      validity thresholds (validity.calibrate) from perfect answers on the 1024 grid and
                            flat maps in wrong shades (all must be valid) against photo-like controls built from
                            the inputs (all must be invalid)

It also writes output/study2/calibration/: the by-eye contact sheet of pilot outputs the rule calls invalid or
borderline, and the prompt-bias table (share of each model's outputs that use the palette at all)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from . import config as C
from .evaluate import evaluate, slice_ref
from .models import BY_TAG, ROUTE_TWIN, route_rank
from .pool import item_dir, load_prepared
from .prepare import Mapping
from .roundtrip import default_grid, oracle_bytes
from .validity import THRESHOLDS, calibrate, is_label_map, painted_controls, synthetic_controls

PREREG = C.ROOT / "prereg"
CAL_OUT = C.OUT / "calibration"
PASS_SHARE = 0.90
PAINTED_CASES = ("control_painted", "control_tinted", "control_painted_dark")

# Documented capabilities of each route (provider API docs, checked 2026-12-20): can PNG be requested, can
# prompt rewriting be switched off (True where the model has none), can a seed be set.
CAPS = {
    "nb3": {"png": True, "seed": False}, "nb3_or": {"png": False, "seed": False},
    "gpt26s": {"png": True, "seed": False}, "gpt26s_fal": {"png": True, "seed": False},
    "seedream55": {"png": True, "seed": True}, "seedream55_or": {"png": True, "seed": False},
    "flux31": {"png": True, "seed": True, "no_rewrite": True}, "flux31_or": {"png": True, "seed": False,
                                                                             "no_rewrite": False},
    "qwen3": {"png": True, "seed": True, "no_rewrite": True}, "qwen3_or": {"png": False, "seed": True,
                                                                           "no_rewrite": False},
    "nb1": {"png": True, "seed": False}, "nb1_or": {"png": False, "seed": False},
    "gpt2": {"png": True, "seed": False}, "gpt2_fal": {"png": True, "seed": False},
    "klein": {"png": True, "seed": True, "no_rewrite": True}, "klein_or": {"png": True, "seed": True,
                                                                           "no_rewrite": False},
}


def documented_choice(tag: str) -> str:
    twin = ROUTE_TWIN[tag]
    a = route_rank({**CAPS[tag], "provider": BY_TAG[tag].provider})
    b = route_rank({**CAPS[twin], "provider": BY_TAG[twin].provider})
    return tag if a >= b else twin


def route_check(calls: pd.DataFrame) -> dict:
    """calls: scored pre-flight and cross-provider rows (model, valid, returned_format, error)."""
    out = {}
    for tag, twin in ROUTE_TWIN.items():
        stats = {}
        for t in (tag, twin):
            g = calls[calls["model"] == t]
            n = len(g)
            stats[t] = {"n": n, "ok_share": float(g["returned_format"].notna().mean()) if n else None,
                        "png_share": float((g["returned_format"] == "png").mean()) if n else None}
        first = documented_choice(tag)
        other = twin if first == tag else tag
        passes = lambda t: bool(stats[t]["n"]) and stats[t]["ok_share"] >= PASS_SHARE and \
            stats[t]["png_share"] >= PASS_SHARE
        if not passes(first) and not passes(other):
            out[tag] = {"documented_choice": first, "chosen": None, "swap": False, "check": stats, "gate": "fail"}
            continue
        chosen = first if passes(first) else other
        out[tag] = {"documented_choice": first, "chosen": chosen, "swap": chosen != tag, "check": stats,
                    "gate": "pass"}
    return out


class GateError(RuntimeError):
    """A pre-registered pilot gate failed: phase B stops; the fix is decided and logged before the freeze."""


def pilot_prices(ledger_rows: pd.DataFrame) -> dict:
    """ledger_rows: scored rows with model and cost_usd (first draws)."""
    g = ledger_rows.dropna(subset=["cost_usd"]).groupby("model")["cost_usd"]
    return {m: {"mean": round(float(v.mean()), 4), "n": int(v.size)} for m, v in g}


def _features(row: dict) -> dict:
    return {k[3:]: v for k, v in row.items() if k.startswith("vf_")}


def validity_sets(items: list[tuple[str, str]], seed: int = C.SEED_BASE) -> tuple[list, list, pd.DataFrame]:
    """Valid: the perfect answer on the 1024 grid, at native resolution and as a JPEG (quality 90), and the same map
    in wrong shades (all channels moved by 35 levels, then flat). Invalid: synthetic photo-like controls built from
    the input as a whole output frame, and the input with the perfect answer painted on, tinted in, or painted on a
    darkened photo (CHANGELOG 52)."""
    rng = np.random.default_rng(seed)
    valid, invalid, rows = [], [], []
    for study, iid in items:
        rec, ref, png = load_prepared(study, iid, "base")
        base_hw = tuple(json.loads((item_dir(study, iid) / "item.json").read_text())["native_hw"])
        m = Mapping.from_dict(rec["mapping"])
        sref = slice_ref(ref, m, base_hw)
        if "boxes" in sref:
            sref = dict(sref, hw=(m.ref_h, m.ref_w))
        grid = default_grid("standard", m.aspect)
        perfect = oracle_bytes(study, sref, m, grid)
        native = (int(round(m.canvas_w * m.ref_w / (m.box[2] - m.box[0]))),
                  int(round(m.canvas_h * m.ref_h / (m.box[3] - m.box[1]))))
        perfect_native = oracle_bytes(study, sref, m, native)
        frame = cv2.imdecode(np.frombuffer(perfect, np.uint8), cv2.IMREAD_COLOR)
        shade = np.clip(frame.astype(int) + np.array([35, -35, 35]), 0, 255).astype(np.uint8)
        shade[frame.max(2) == 0] = 0  # keep the black frame and background black
        inp = cv2.resize(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), grid,
                         interpolation=cv2.INTER_AREA)
        cases = [("perfect", perfect, True), ("perfect_native", perfect_native, True),
                 ("perfect_jpeg", oracle_bytes(study, sref, m, grid, codec="jpeg"), True),
                 ("wrong_shade", cv2.imencode(".png", shade)[1].tobytes(), True)]
        cases += [(f"control_{k}", cv2.imencode(".png", v)[1].tobytes(), False)
                  for k, v in {**synthetic_controls(inp, rng), **painted_controls(inp, frame)}.items()]
        for kind, data, should_be_valid in cases:
            r = evaluate(study, data, m, ref, png, base_hw)
            f = _features(r)
            if not f:
                continue
            (valid if should_be_valid else invalid).append({**f, "task": C.STUDY[study].task, "study": study,
                                                             "case": kind})
            rows.append({"study": study, "image_id": iid, "case": kind, "should_be_valid": should_be_valid, **f})
    return valid, invalid, pd.DataFrame(rows)


def calibrate_validity(items: list[tuple[str, str]]) -> dict:
    valid, invalid, df = validity_sets(items)
    # the painted controls (CHANGELOG 52) are reported, not gated: on an image whose photo is already flat (dark
    # fluorescence, black backgrounds) a photo with the answer painted on is a label map by construction
    painted = [f for f in invalid if f["case"] in PAINTED_CASES]
    th = calibrate(valid, [f for f in invalid if f["case"] not in PAINTED_CASES])
    t = {k: th[k] for k in THRESHOLDS}
    th["painted_controls_accepted"] = {c: round(float(np.mean([is_label_map(f, f["task"], t) for f in painted
                                                                if f["case"] == c])), 3) for c in PAINTED_CASES}
    CAL_OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(CAL_OUT / "validity_sets.csv", index=False)
    return th


def eye_sample(scored: pd.DataFrame, th: dict, valid_share: float = 0.10, seed: int = C.SEED_BASE,
               exclude: pd.DataFrame | None = None, min_random: int = 0, prefix: str = "E") -> pd.DataFrame:
    """The pre-defined by-eye set (§6.2): every output the rule calls invalid; every output near a threshold
    (flatness within 0.05 of flat_min; palette fit within 0.10 of palette_fit_min where the input correlation is
    at least 0.80; input correlation within 0.05 of input_corr_same; textured share within 0.02 of tex_share_max);
    and a seeded 10 % sample (at least min_random) of the remaining valid outputs, so both error directions are
    checked. Outputs in `exclude` (an earlier, already judged set) are left out. Rows get blind ids (model, route
    and scores hidden)."""
    s = scored.dropna(subset=["vf_flat"]).copy() if "vf_flat" in scored else scored.iloc[:0].copy()
    keys = ["model", "study", "image_id", "arm", "draw"]
    if exclude is not None and len(exclude):
        seen = set(map(tuple, exclude[keys].astype(str).values))
        s = s[[tuple(r) not in seen for r in s[keys].astype(str).values]]
    near = ((s["vf_flat"] - th["flat_min"]).abs() < 0.05) | \
        (((s["vf_palette_fit"] - th["palette_fit_min"]).abs() < 0.10) & (s["vf_input_corr"] >= 0.80)) | \
        ((s["vf_input_corr"] - th["input_corr_same"]).abs() < 0.05)
    if "vf_tex_share" in s and "tex_share_max" in th:
        near |= (s["vf_tex_share"] - th["tex_share_max"]).abs() < 0.02
    inval = ~s["valid"].astype(bool)
    rest = s[~(inval | near)]
    n_rand = min(len(rest), max(min_random, int(round(valid_share * len(rest)))))
    extra = rest.sample(n=n_rand, random_state=seed % (2 ** 32)) if n_rand else rest.iloc[:0]
    pick = pd.concat([s[inval | near], extra]).drop_duplicates(subset=keys)
    pick = pick.sample(frac=1.0, random_state=(seed + 1) % (2 ** 32)).reset_index(drop=True)  # blind order
    pick["eye_id"] = [f"{prefix}{i:03d}" for i in range(len(pick))]
    return pick


def _find_output(model: str, study: str, iid: str, arm: str, draw: int):
    d = C.RUNS / "calls" / model
    for h in (d.rglob("*.json") if d.is_dir() else []):
        rec = json.loads(h.read_text())
        if rec.get("label", "").endswith(f"/{study}/{iid}/{arm}") and rec.get("draw", 1) == draw \
                and h.with_suffix(".out").is_file():
            return h.with_suffix(".out").read_bytes()
    return None


def eye_sheet(pick: pd.DataFrame, out_dir, per_page: int = 48) -> list[str]:
    """Contact sheets of the eye sample, labelled only by blind id; every row is shown (paginated); an output
    that cannot be decoded gets a placeholder tile, never skipped."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = []
    for r in pick.itertuples():
        data = _find_output(r.model, r.study, r.image_id, getattr(r, "arm", "base") or "base", int(getattr(r, "draw", 1)))
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if img is None:
            img = np.full((256, 256, 3), 200, np.uint8)
        t = cv2.resize(img, (256, 214))
        t = cv2.copyMakeBorder(t, 22, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, r.eye_id, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        tiles.append(t)
    pages = []
    cols = 6
    for k in range(0, len(tiles), per_page):
        page = tiles[k:k + per_page]
        while len(page) % cols:
            page.append(np.full_like(tiles[0], 255))
        sheet = np.vstack([np.hstack(page[i:i + cols]) for i in range(0, len(page), cols)])
        p = out_dir / f"eye_check_{k // per_page + 1:02d}.png"
        cv2.imwrite(str(p), sheet)
        pages.append(str(p))
    return pages


def prompt_bias(scored: pd.DataFrame) -> pd.DataFrame:
    """§6.5: does each model use the palette (pure colours > 0.5) on at least one pilot unit, and on what share."""
    s = scored.dropna(subset=["vf_palette_pure"])
    g = s.assign(uses=s["vf_palette_pure"] > 0.5).groupby("model")["uses"]
    return pd.DataFrame({"model": g.mean().index, "share_pure_over_half": g.mean().values,
                         "uses_palette_at_least_once": g.any().values})


def calibrate_files(items: list[tuple[str, str]] | None = None) -> dict:
    """Step 1 of the pilot calibration: routes (with the route gate), pilot prices, validity thresholds on every
    selected image. Writes the three registered files. The pilot must then be re-scored in a fresh process so
    the scores use the calibrated thresholds (pipeline phase B does this) before eye_and_bias()."""
    from .selector import load_selection
    sel = load_selection()
    items = items or [(k, r["image_id"]) for k, s in sel["studies"].items()
                      for r in s["sequence"][:C.N_SEQUENCE] + s["dev"]]
    parts = [pd.read_csv(C.OUT / "scores" / f"{e}.csv", dtype={"image_id": str})
             for e in ("preflight", "crossprov") if (C.OUT / "scores" / f"{e}.csv").is_file()]
    if not parts:
        raise FileNotFoundError("score preflight and crossprov first")
    scored = pd.concat(parts, ignore_index=True)
    CAL_OUT.mkdir(parents=True, exist_ok=True)
    routes = route_check(scored)
    (PREREG / "routes.json").write_text(json.dumps(routes, indent=1))
    failed = [t for t, r in routes.items() if r.get("gate") == "fail"]
    if failed:
        raise GateError(f"route gate failed for {failed}: neither route returns PNG on >= 90 % of calls")
    prices = pilot_prices(scored[scored["draw"] == 1] if "draw" in scored else scored)
    (PREREG / "pilot_prices.json").write_text(json.dumps(prices, indent=1))
    th = calibrate_validity(items)  # raises if the rule cannot separate the calibration sets
    th_used = {k: th[k] for k in THRESHOLDS}
    (PREREG / "validity.json").write_text(json.dumps({"thresholds": th_used, "report": th}, indent=1))
    return {"routes": {k: v["chosen"] for k, v in routes.items()}, "prices": prices, "validity": th}


def eye_and_bias() -> dict:
    """Step 2, after re-scoring the pilot with the calibrated thresholds: the blind eye sample and sheets,
    the label template prereg/eye_check.csv (judgement: 'map' or 'not_map' per id), the key (not registered,
    output/), and the prompt-bias table. Since CHANGELOG 52 this is the held-out test set: outputs already judged
    in the development round (prereg/eye_check_dev.csv) are excluded, at least 20 accepted outputs are drawn at
    random, and ids start with F."""
    parts = [pd.read_csv(C.OUT / "scores" / f"{e}.csv", dtype={"image_id": str})
             for e in ("preflight", "crossprov") if (C.OUT / "scores" / f"{e}.csv").is_file()]
    scored = pd.concat(parts, ignore_index=True)
    th = json.loads((PREREG / "validity.json").read_text())["thresholds"]
    dev_key = CAL_OUT / "eye_check_dev_key.csv"
    dev = pd.read_csv(dev_key, dtype={"image_id": str}) if dev_key.is_file() else None
    pick = eye_sample(scored, th, exclude=dev, min_random=20, prefix="F" if dev is not None else "E")
    pages = eye_sheet(pick, CAL_OUT)
    cols = [c for c in ["eye_id", "model", "study", "image_id", "arm", "draw", "valid", "invalid_type", "vf_flat",
                        "vf_palette_fit", "vf_input_corr", "vf_tex_share"] if c in pick]
    pick[cols].to_csv(CAL_OUT / "eye_check_key.csv", index=False)
    tpl = PREREG / "eye_check.csv"
    if not tpl.is_file():
        pd.DataFrame({"eye_id": pick["eye_id"], "judgement": "", "error_type": "", "note": ""}).to_csv(tpl, index=False)
    pb = prompt_bias(scored)
    pb.to_csv(CAL_OUT / "prompt_bias.csv", index=False)
    return {"eye_tiles": len(pick), "pages": pages, "prompt_bias": pb.to_dict("records")}


def eye_agreement(min_agreement: float | None = None) -> dict:
    """Before the freeze: every id judged; the agreement of the rule with the blind by-eye judgement is measured and
    reported. Since CHANGELOG 55 the rule is descriptive (format score, gated sensitivity), so agreement is reported,
    not gated, unless min_agreement is given. Disagreements are listed for the CHANGELOG. The thresholds are never
    refitted to the eye labels."""
    lab = pd.read_csv(PREREG / "eye_check.csv", dtype=str).fillna("")
    key = pd.read_csv(CAL_OUT / "eye_check_key.csv", dtype={"eye_id": str})
    if (lab["judgement"].str.strip() == "").any():
        raise GateError("prereg/eye_check.csv has unjudged ids")
    m = key.merge(lab, on="eye_id")
    rule_map = m["valid"].astype(str).str.lower().isin(["true", "1"]) | (m["invalid_type"].fillna("") == "empty")
    eye_map = m["judgement"].str.strip().str.lower() == "map"
    agree = float((rule_map == eye_map).mean()) if len(m) else 1.0
    dis = m[rule_map != eye_map][["eye_id", "model", "study", "image_id", "invalid_type", "judgement"]]
    res = {"n": int(len(m)), "agreement": agree, "disagreements": dis.to_dict("records")}
    (CAL_OUT / "eye_agreement.json").write_text(json.dumps(res, indent=1, default=str))
    if min_agreement is not None and agree < min_agreement:
        raise GateError(f"by-eye agreement {agree:.2f} < {min_agreement}: revise the rule, log it, recalibrate")
    return res


def run(items: list[tuple[str, str]] | None = None) -> dict:
    """Both steps in one process (tests and manual use); phase B re-scores between them."""
    res = calibrate_files(items)
    res.update(eye_and_bias())
    return res
