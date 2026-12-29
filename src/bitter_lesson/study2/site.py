"""Benchmark website (design §7.4, §16): a static data browser in site/, built from the analysis outputs. It
needs no server and loads no external scripts, so it can be hosted anywhere (Cloudflare Pages, GitHub Pages)
or opened from disk. It is not a copy of the paper: it shows the scorecard, per-study results, the change
between generations, and every benchmark image with every model's output.

  index.html, app.css, app.js   the app (copied from site_assets/)
  data/bench.js                 every number the app shows (window.BENCH), so it also works from file://
  data/*.csv                    the analysis tables, for download
  img/<item_uid>/               input.webp, ref.webp, thumb.webp and <model>.webp per benchmark image, cropped
                                to the image area (padding removed); outputs are shown as returned, resized
  paper.pdf                     the preprint with its supplement, when built

Images are cached by output hash in output/study2/site_cache, so a rebuild re-encodes only new outputs.
With simulated=True the site is built from the simulated outputs, without images, and carries a banner."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

ASSETS = Path(__file__).with_name("site_assets")
LONG_SIDE, THUMB_SIDE, QUALITY = 768, 180, 82
EXPERIMENTS = ("exp1", "refs", "exp2")          # stage-1 images: current models, open references, earliest

STUDY_BLURB = {
    "wheat": "Field photos of wheat canopies. Colour every pixel as head, stem, leaf or background.",
    "rosettes": "Top-down photos of Arabidopsis rosettes. Give every leaf its own colour.",
    "cells": "Microscope images of leaf epidermis. Give every pavement cell and stoma its own colour.",
    "lesions": "Photos of diseased plants. Mark the lesions against healthy tissue and background.",
    "anatomy": "Microscope cross-sections of pearl millet and sorghum roots. Colour nine tissue types.",
    "prmi": "Minirhizotron images of roots growing in soil. Mark root against soil.",
    "veins": "Cleared leaves of many tree species. Trace the vein network inside the annotated region.",
    "colonies": "Photos of agar plates. Paint each bacterial colony as a separate blob; scored by detection.",
    "scs": "Drone images of a soybean field. Mark plant canopy against soil.",
    "fungal": "Photos of fungal colonies on plates. Mark the colony against the medium.",
}

SCORE_DEFS = [
    ("overall", "Overall skill", "Primary score rescaled per image: 0 = the best constant answer, 1 = a perfect "
     "answer. Mean over the 10 studies."),
    ("format", "Follows the format", "Share of outputs that are a label map in the requested shape, with the grey padding painted black as asked."),
    ("coded", "Codes every pixel", "How much of the image is painted in an allowed colour, relative to a perfect "
     "answer."),
    ("pure", "Pure colours", "How much of the image uses exactly the allowed colours, relative to a perfect "
     "answer."),
    ("foreground", "Finds the foreground", "Skill at separating target from background, ignoring classes."),
    ("alignment", "Stays aligned", "Share of label maps not shifted against the input, among those accurate enough to judge."),
    ("counting", "Counts objects", "Count accuracy where objects are counted (leaves, cells, colonies)."),
]

# What a user should know about a model beyond its settings, which are read from the recorded calls.
MODEL_NOTE = {
    "nb3": "Takes no seed. We developed the prompts with this model, which may favour it.",
    "gpt26s": "Takes no seed or resolution setting. Images that were not square came back larger, up to 1536 pixels.",
    "mai27": "Release date is that of the public preview.",
    "grok2": "Returned JPEG although we asked for PNG. Takes no quality setting.",
    "hy35": "A preview version, so it may change. Release date is that of the preview.",
    "nb1": "Takes no seed.",
    "gpt2": "OpenAI's earliest image model still available. Takes no seed or resolution setting. Images that were not "
            "square came back larger, up to 1536 pixels.",
    "seedream4": "Returns JPEG only. Its prompt rewriting cannot be switched off.",
    "kontext": "Takes one input image, so a worked example cannot be added.",
    "qwen1": "Open weights. Takes one input image, so a worked example cannot be added.",
    "klein": "Open weights, 5.6 billion parameters, non-commercial licence.",
    "kontext_dev": "Open weights, 12 billion parameters. Takes one input image, so a worked example cannot be added.",
}

TYPE_LABEL = {"map": "label map", "photo": "photo returned", "invented": "invented scene", "empty": "empty", "not assessed": "not assessed",
              "refusal": "refused", "error": "error"}


def _num(x, d=4):
    try:
        return None if x is None or pd.isna(x) else round(float(x), d)
    except (TypeError, ValueError):
        return None


def _selection() -> dict:
    p = C.SELECTION if C.SELECTION.is_file() else C.DATA / "selection_dryrun.json"
    d = json.loads(p.read_text())
    return d["studies"] if "studies" in d else d


# ------------------------------------------------------------------ images
def _encode(img_bgr: np.ndarray, path: Path, side: int) -> None:
    import cv2
    h, w = img_bgr.shape[:2]
    s = side / max(h, w)
    if s < 1:
        interp = cv2.INTER_AREA
        img_bgr = cv2.resize(img_bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img_bgr, [cv2.IMWRITE_WEBP_QUALITY, QUALITY])


def _crop(img: np.ndarray, box, canvas_wh) -> np.ndarray:
    """Crop a whole frame (input canvas, reference or model output at any size) to the content box."""
    H, W = img.shape[:2]
    sx, sy = W / canvas_wh[0], H / canvas_wh[1]
    x0, y0 = int(round(box[0] * sx)), int(round(box[1] * sy))
    x1, y1 = int(round(box[2] * sx)), int(round(box[3] * sy))
    return img[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]


def _decode(path: Path) -> np.ndarray | None:
    import cv2
    if not path.is_file():
        return None
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:                       # composite on black, as the scorer reads it
        a = img[:, :, 3:4].astype(np.float32) / 255
        img = (img[:, :, :3].astype(np.float32) * a).astype(np.uint8)
    return img


def _item_images(study: str, iid: str, uid: str, cache: Path) -> dict:
    """Input, reference and thumbnail for one benchmark image; returns the crop box for the outputs."""
    from .analysis.gallery import _input_and_reference
    from .pool import item_dir
    rec = json.loads((item_dir(study, iid) / "item.json").read_text())
    m = rec["mapping"]
    box, canvas = m["box"], (m["canvas_w"], m["canvas_h"])
    d = cache / "items" / uid
    # Keep the older cached vein reference from hiding the unannotated region.
    ref_name = "ref-with-roi.webp" if study == "veins" else "ref.webp"
    if not (d / ref_name).is_file():
        inp, ref = _input_and_reference(study, iid)
        ci = _crop(inp, box, canvas)
        _encode(ci, d / "input.webp", LONG_SIDE)
        _encode(ci, d / "thumb.webp", THUMB_SIDE)
        _encode(_crop(ref, box, canvas), d / ref_name, LONG_SIDE)
    import cv2
    t = cv2.imread(str(d / "input.webp"))
    return {"box": box, "canvas": canvas, "w": int(t.shape[1]), "h": int(t.shape[0]), "ref_name": ref_name}


def _output_image(row, box, canvas, cache: Path) -> Path | None:
    sha = row.get("output_sha256")
    if not isinstance(sha, str) or not isinstance(row.get("output_file"), str):
        return None
    p = cache / "outputs" / sha[:2] / f"{sha}.webp"
    if not p.is_file():
        img = _decode(C.ROOT / row["output_file"])
        if img is None:
            return None
        _encode(_crop(img, box, canvas), p, LONG_SIDE)
    return p


# ------------------------------------------------------------------ data
def _options(settings: dict) -> list[str]:
    """The settings sent with every call, in words. Shape and seed values differ by image."""
    out = []
    if "resolution" in settings:
        out.append("1K output")
    elif "image_size" in settings:
        out.append("size set to about 1 megapixel")
    if settings.get("quality"):
        out.append(f"{settings['quality']} quality")
    if settings.get("output_format"):
        out.append(f"{settings['output_format'].upper()} requested")
    if settings.get("background"):
        out.append(f"{settings['background']} background")
    if False in (settings.get("enable_prompt_expansion"), settings.get("enhance_prompt")):
        out.append("prompt rewriting off")
    if "seed" in settings:
        out.append("seed set")
    return out


def _use(tag: str, g: pd.DataFrame) -> dict:
    """How a model was called in the benchmark, and what one image cost, from its recorded first-draw calls."""
    from .models import BY_TAG, release_month
    m = BY_TAG[tag]
    page = "https://fal.ai/models/" if m.provider == "fal" else "https://openrouter.ai/"
    e = {"provider": {"fal": "fal", "openrouter": "OpenRouter"}[m.provider], "endpoint": m.endpoint,
         "url": page + m.endpoint, "weights": m.weights or None, "released": release_month(tag) or m.release,
         "note": MODEL_NOTE.get(tag, "")}
    if len(g):
        c = pd.to_numeric(g["cost_usd"], errors="coerce")
        e.update(options=_options(json.loads(g["settings"].iloc[0])), n=len(g), secs=_num(g["latency_s"].median(), 0),
                 cost={"mean": _num(c.mean()), "lo": _num(c.min()), "hi": _num(c.max()),
                       "billed": bool((g["cost_source"] == "provider").all()),
                       "by_study": {s: _num(v) for s, v in c.groupby(g["study"]).mean().items()}})
    return e


def _models() -> dict:
    from .models import BY_TAG, PAIRS_T0_T1
    gen_of_pair = {t: lab for lab, ts in PAIRS_T0_T1.items() for t in ts}
    out = {}
    for t, m in BY_TAG.items():
        if m.gen not in ("T1", "T0", "R"):
            continue
        out[t] = {"name": m.name, "lab": m.lab, "gen": m.gen, "pair_lab": gen_of_pair.get(t)}
    return out


def bench_data(base: Path, with_images: bool, img_out: Path | None) -> dict:
    from .models import PAIRS_T0_T1
    from .release import SOURCES
    ana = base / "analysis"
    read = lambda f: pd.read_csv(ana / f) if (ana / f).is_file() else pd.DataFrame()  # noqa: E731
    card, mbs, gens = read("scorecard.csv"), read("model_by_study.csv"), read("generations.csv")
    res = json.loads((ana / "results.json").read_text()) if (ana / "results.json").is_file() else {}
    models = _models()

    scorecard = []
    for r in card.to_dict("records"):
        e = {"model": r["model"], "rank": _num(r.get("rank"), 0), "rank_lo": _num(r.get("rank_lo"), 0),
             "rank_hi": _num(r.get("rank_hi"), 0), "tier": _num(r.get("tier"), 0),
             "cost": _num(r.get("cost_per_image"), 4), "per_dollar": _num(r.get("skill_per_dollar"), 2), "frontier": bool(r.get("on_frontier")) if
             pd.notna(r.get("on_frontier")) else False, "alignment_n": _num(r.get("alignment_n"), 0)}
        for k, _, _ in SCORE_DEFS:
            e[k] = [_num(r.get(k)), _num(r.get(f"{k}_lo")), _num(r.get(f"{k}_hi"))]
        scorecard.append(e)

    by_study = [{"model": r["model"], "study": r["study"], "mean": _num(r["mean"]), "lo": _num(r["lo"]),
                 "hi": _num(r["hi"]), "n": int(r["n"])} for r in mbs.to_dict("records")]

    generations = [{"lab": r["lab"], "t0": r["t0"], "t1": r["t1"], "score": r["score"],
                    "t0_mean": _num(r["t0_mean"]), "t1_mean": _num(r["t1_mean"]), "diff": _num(r["diff"]),
                    "lo": _num(r["lo"]), "hi": _num(r["hi"])} for r in gens.to_dict("records")]

    # benchmark images and every output on them (first draws, base arm)
    sel = _selection()
    o = pd.read_csv(base / "outputs.csv", low_memory=False) if (base / "outputs.csv").is_file() else pd.DataFrame()
    if len(o):
        o = o[o["experiment"].isin(EXPERIMENTS) & (o["arm"].fillna("base") == "base") & (o["draw"] == 1)]
        if with_images:                                     # recorded calls only: simulated ones have no real cost
            for t in models:
                models[t].update(_use(t, o[o["model"] == t]))
    anc = pd.read_csv(base / "anchors" / "exp1.csv") if (base / "anchors" / "exp1.csv").is_file() else pd.DataFrame()
    ceil = anc.groupby("study")["primary_ceil"].mean() if len(anc) else pd.Series(dtype=float)
    floor = anc.groupby("study")["primary_floor"].mean() if len(anc) else pd.Series(dtype=float)
    cache = C.OUT / "site_cache"
    studies, items = [], []
    for s in C.STUDIES:
        if s.key not in sel:
            continue
        seq = sel[s.key]["sequence"][:10]                   # stage 1: positions 1-10
        source, _, source_url = SOURCES[s.key]
        if s.key == "prmi":
            source_url = "https://doi.org/10.5061/dryad.2v6wwpzp4"  # The dataset DOI cited in the paper.
        studies.append({"key": s.key, "title": s.title.split(" (")[0], "source": source, "source_url": source_url,
                        "task": s.task, "metric": s.primary,
                        "blurb": STUDY_BLURB.get(s.key, ""), "ceiling": _num(ceil.get(s.key)),
                        "floor": _num(floor.get(s.key))})
        for e in seq:
            iid = e["image_id"]
            g = o[(o["study"] == s.key) & (o["image_id"] == iid)] if len(o) else pd.DataFrame()
            if not len(g):
                continue
            uid = g["item_uid"].iloc[0]
            it = {"uid": uid, "study": s.key, "id": iid, "pos": int(e.get("pos", 0) or g["pos"].iloc[0]),
                  "stratum": str(g["stratum"].iloc[0]) if pd.notna(g["stratum"].iloc[0]) else "",
                  "thick": _num(e.get("thick_p10"), 1), "contrast": _num(e.get("bhatt"), 3),
                  "ceiling": _num(anc[(anc["study"] == s.key) & (anc["image_id"] == iid)]["primary_ceil"].mean())
                  if len(anc) else None, "out": {}}
            geo = None
            if with_images:
                try:
                    geo = _item_images(s.key, iid, uid, cache)
                    it.update(w=geo["w"], h=geo["h"])
                    for f in ("input.webp", "ref.webp", "thumb.webp"):
                        dst = img_out / uid / f
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(cache / "items" / uid / (geo["ref_name"] if f == "ref.webp" else f), dst)
                except FileNotFoundError:
                    geo = None
            for r in g.to_dict("records"):
                t = r["model"]
                if t not in models:
                    continue
                typ = r.get("output_type") if isinstance(r.get("output_type"), str) else (
                    "error" if not r.get("ok") else "empty")
                rec = {"score": _num(r.get("primary_score")), "skill": _num(r.get("skill")), "type": typ}
                if r.get("retried") is True or str(r.get("retried")) == "True":
                    rec["retry"] = 1                     # retried after the freeze (CHANGELOG 61)
                if geo is not None:
                    p = _output_image(r, geo["box"], geo["canvas"], cache)
                    if p is not None:
                        shutil.copyfile(p, img_out / uid / f"{t}.webp")
                        rec["img"] = 1
                it["out"][t] = rec
            items.append(it)

    published = []
    if with_images:                          # real builds only, like the finer-label examples
        from .published import MASKS, comparison
        if MASKS.is_file():
            published = [{k: r[k] for k in ("study", "metric", "ours", "lo", "hi", "model", "note", "same_images", "better")}
                         for r in comparison()]
    beyond = []
    if with_images and img_out:
        from .illustrative import ALL_VARIANTS, SHORT, panels
        from .index import item_uid
        from .pool import item_dir
        for p in panels("chosen") + panels("fixed"):
            v, (title, names) = ALL_VARIANTS[p["variant"]], SHORT[p["variant"]]
            m = json.loads((item_dir(p["study"], p["image_id"]) / "item.json").read_text())["mapping"]
            box, canvas, uid = m["box"], (m["canvas_w"], m["canvas_h"]), item_uid(p["study"], p["image_id"])
            row = {"set": p["set"], "variant": p["variant"], "title": title, "study": p["study"], "gap": _num(p["gap"], 2),
                   "type_agreement": _num(p["type_agreement"], 2),
                   "measures": [{"name": x["name"], "value": _num(x["value"], 3)} for x in p["measures"]],
                   "classes": [[n, "rgb({},{},{})".format(*c)] for n, (_, c) in zip(names, v.palette[1:])]}
            d = img_out / "beyond"
            _item_images(p["study"], p["image_id"], uid, cache)
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy(cache / "items" / uid / "input.webp", d / f"{uid}__input.webp")
            row["input"] = f"img/beyond/{uid}__input.webp"
            for k in ("standard", "finer"):
                img = _decode(p[k]) if p[k] else None
                if img is not None:
                    n = f"{uid}__{p['variant'] if k == 'finer' else 'standard'}.webp"
                    _encode(_crop(img, box, canvas), d / n, LONG_SIDE)
                    row[k] = f"img/beyond/{n}"
            beyond.append(row)

    # mean score behind the gain in H2: the earliest and the current models on the same images
    exp = json.loads((ana / "exploratory.json").read_text()) if (ana / "exploratory.json").is_file() else {}
    pc = exp.get("paired_changes") or []
    level = lambda k: _num(sum(p[k] for p in pc) / len(pc), 3) if pc else None  # noqa: E731
    reg_file = C.PREREG / "registered_prompt_results.json"
    reg = json.loads(reg_file.read_text())["H2"] if with_images and reg_file.is_file() else {}

    A = res.get("family_A") or {}
    h1, h2 = A.get("H1") or {}, A.get("H2") or {}
    hv = ((res.get("family_A_sensitivity") or {}).get("valid_only") or {}).get("H2") or {}
    B, Cc = res.get("family_B") or {}, res.get("family_C") or {}
    held = lambda fam, k: bool(((fam.get("holm") or {}).get(k) or {}).get("reject"))  # noqa: E731
    tests = [{"q": q, "ok": ok, "est": _num(e, 2), "ci": [_num(x, 2) for x in (c or [None, None])]} for q, ok, e, c in (
        ("Do at least two other models come close to Nano Banana 3 on half the studies?", bool(h1.get("holds")), None, None),
        ("Do current models beat the same labs' earliest ones?", held(A, "H2"), h2.get("estimate"), h2.get("ci95")),
        ("Within a study, do images with thicker structures score higher?", held(B, "H3a"),
         (B.get("H3a") or {}).get("rho"), (B.get("H3a") or {}).get("ci_rho")),
        ("Within a study, do images with better colour separation score higher?", held(B, "H3b"),
         (B.get("H3b") or {}).get("rho"), (B.get("H3b") or {}).get("ci_rho")),
        ("Does drawing the same crop at twice the size help?", held(Cc, "H4"),
         (Cc.get("H4") or {}).get("estimate"), (Cc.get("H4") or {}).get("ci95")),
        ("Does added noise hurt?", held(Cc, "H5p"), (Cc.get("H5p") or {}).get("estimate"),
         (Cc.get("H5p") or {}).get("ci95")))] if res else []
    try:
        eye = _num(json.loads((C.OUT / "calibration" / "eye_agreement.json").read_text())["agreement"], 2)
    except Exception:  # noqa: BLE001
        eye = None
    osf = C.ROOT / "prereg" / "OSF.txt"
    return {
        "version": "v1 (round 1)", "osf": osf.read_text().strip() if osf.is_file() else None,
        "models": models, "pairs": {lab: ts for lab, ts in PAIRS_T0_T1.items()},
        "score_defs": [{"key": k, "label": lab, "desc": d} for k, lab, d in SCORE_DEFS],
        "type_label": TYPE_LABEL, "scorecard": scorecard, "by_study": by_study, "generations": generations,
        "studies": studies, "items": items,
        "h1": {"holds": h1.get("holds"), "p": _num(h1.get("p"), 3), "n_studies": h1.get("n_studies_positive")},
        "h2": {"from": level("t0"), "to": level("t1"), "reg": _num(reg.get("estimate"), 3),
               "est": _num(h2.get("estimate"), 3), "ci": [_num(x, 3) for x in (h2.get("ci95") or [None, None])],
               "valid": _num(hv.get("estimate"), 3), "valid_pairs": sum((hv.get("n_pairs") or {}).values()),
               "pairs": sum((h2.get("n_pairs") or {}).values())},
        "tests": tests, "eye_agreement": eye, "beyond": beyond, "published": published,
    }


def build(simulated: bool = False, out_dir=None) -> str:
    base = C.OUT / "simulated" if simulated else C.OUT
    out = Path(out_dir or (C.ROOT / ("site-preview" if simulated else "site")))
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    for f in ASSETS.iterdir():
        if f.is_file():
            shutil.copy(f, out / f.name)
    for f in ("scorecard.csv", "ranks.csv", "pairwise.csv", "generations.csv", "model_by_study.csv"):
        if (base / "analysis" / f).is_file():
            shutil.copy(base / "analysis" / f, out / "data" / f)
    if not simulated and (base / "outputs.csv").is_file():
        shutil.copy(base / "outputs.csv", out / "data" / "outputs.csv")
    pdf = C.ROOT / "manuscript-study2" / "preprint.pdf"
    if not simulated and pdf.is_file():
        shutil.copy(pdf, out / "paper.pdf")
    data = bench_data(base, with_images=not simulated, img_out=out / "img")
    data["simulated"] = simulated
    data["has_paper"] = (out / "paper.pdf").is_file()
    (out / "data" / "bench.js").write_text("window.BENCH=" + json.dumps(data, separators=(",", ":")) + ";\n")
    return str(out / "index.html")
