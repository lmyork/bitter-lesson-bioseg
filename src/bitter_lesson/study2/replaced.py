"""Root anatomy outputs of the registered prompt, replaced after the benchmark (CHANGELOG 72-73).

The registered text did not say that the reference leaves cell walls as background. Every benchmark call on that
study was made again with the corrected text, and the first outputs were moved, not deleted, from the call store to
runs/study2/replaced_calls/. They are scored here only to show what the change did (supplement of the paper).

prereg/registered_prompt_results.json keeps the main results as they stood with the first outputs."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C

ARCHIVE = C.RUNS / "replaced_calls"
BEFORE = C.PREREG / "registered_prompt_results.json"
STUDY = "anatomy"
EXPERIMENTS = ("exp1", "refs", "exp2", "zoom", "draws2")


def archive() -> int:
    """Move every benchmark record made with the registered text of a revised study out of the call store."""
    from .prompts import REVISED, build
    from .release import parse_label
    old = {k: build(k, registered=True)[1] for k in REVISED}
    n = 0
    for rp in sorted((C.RUNS / "calls").glob("*/*/*.json")):
        rec = json.loads(rp.read_text())
        exp, study, _, _ = parse_label(rec.get("label", ""))
        if exp not in EXPERIMENTS or rec.get("prompt_sha256") != old.get(study):
            continue
        dst = ARCHIVE / rp.relative_to(C.RUNS / "calls")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rp.with_suffix(".out").is_file():
            rp.with_suffix(".out").replace(dst.with_suffix(".out"))
        rp.replace(dst)
        n += 1
    return n


def scores(experiments=("exp1", "refs", "exp2")) -> pd.DataFrame:
    """Primary score and skill of the replaced outputs, by the benchmark's own scoring."""
    from .benchmark import load_anchors
    from .evaluate import evaluate
    from .pool import item_dir, load_prepared
    from .prepare import Mapping
    from .prompts import build
    from .providers import Client
    from .runner import jobs_for
    from .selector import load_selection
    sel = load_selection()
    text = build(STUDY, registered=True)[0]
    cl = Client({}, None, ARCHIVE, dry=True)
    an = load_anchors()
    an = an[(an["study"] == STUDY) & (an["arm"] == "base")].drop_duplicates("image_id").set_index("image_id")
    rows = []
    for e in experiments:
        for j in jobs_for(e, sel):
            if j.study != STUDY:
                continue
            rec, ref, png = load_prepared(j.study, j.image_id, j.arm)
            m = Mapping.from_dict(rec["mapping"])
            r = cl.call(j.model, text, png, m.aspect, j.draw)
            if r.record.get("error") == "dry run":
                raise FileNotFoundError(f"replaced output missing: {j}")
            hw = tuple(json.loads((item_dir(j.study, j.image_id) / "item.json").read_text())["native_hw"])
            y = evaluate(j.study, r.data, m, ref, png, hw, error=r.record.get("error")).get(C.STUDY[STUDY].primary)
            y = 0.0 if y is None or pd.isna(y) else float(y)
            a = an.loc[j.image_id]
            rows.append({"experiment": e, "model": j.model, "image_id": j.image_id, "y": y, "skill": float(
                np.clip((y - a["primary_floor"]) / (a["primary_ceil"] - a["primary_floor"]), 0, 1))})
    return pd.DataFrame(rows)


def wall_share() -> float:
    """Share of the root section that the reference leaves uncoloured between cells (walls and small gaps): the
    section is the coloured area closed by 0.8% of the image's long side. Mean over the ten benchmark images."""
    from scipy import ndimage as nd
    from .pool import load_prepared
    from .runner import jobs_for
    out = []
    for iid in sorted({j.image_id for j in jobs_for("exp1") if j.study == STUDY}):
        import cv2
        lab = load_prepared(STUDY, iid, "base")[1]["labels"].astype(np.uint8)
        s = 1000 / max(lab.shape)
        lab = cv2.resize(lab, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0
        q = np.pad(lab, 16)
        grown = nd.distance_transform_edt(~q) <= 8
        section = nd.distance_transform_edt(grown)[16:-16, 16:-16] > 8
        section |= lab
        out.append(1 - lab.sum() / section.sum())
    return float(np.mean(out))


def compare(n_boot: int = 10000) -> pd.DataFrame:
    """Per model: mean score with the registered and the corrected text on the same images, with a paired image
    bootstrap. Written to output/study2/analysis/anatomy_prompt.csv (per output) and .json (per model)."""
    old = scores()
    o = pd.read_csv(C.OUT / "outputs.csv", dtype={"image_id": str}, low_memory=False)
    o = o[(o["study"] == STUDY) & (o["arm"] == "base") & (o["draw"] == 1)]
    new = o[["experiment", "model", "image_id", "primary_score", "skill"]].copy()
    new["primary_score"] = pd.to_numeric(new["primary_score"], errors="coerce").fillna(0.0)
    m = old.merge(new.rename(columns={"primary_score": "y_new", "skill": "skill_new"}),
                  on=["experiment", "model", "image_id"], validate="one_to_one")
    if len(m) != len(old):
        raise ValueError("an anatomy output has no counterpart")
    m.to_csv(C.OUT / "analysis" / "anatomy_prompt.csv", index=False)
    rng = np.random.default_rng(C.SEED_BOOT)

    def row(name, exp, d):
        d = np.asarray(d, float)
        b = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
        return {"model": name, "experiment": exp, "n": len(d), "change": float(d.mean()),
                "lo": float(np.quantile(b, .025)), "hi": float(np.quantile(b, .975))}

    out = []
    for (e, t), g in m.groupby(["experiment", "model"]):
        out.append({**row(t, e, g["y_new"] - g["y"]), "old": float(g["y"].mean()), "new": float(g["y_new"].mean())})
    for e, g in m.groupby("experiment"):                   # images resampled, models kept together
        per = g.assign(d=g["y_new"] - g["y"]).groupby("image_id")["d"].mean()
        out.append({**row("all", e, per), "old": float(g["y"].mean()), "new": float(g["y_new"].mean()),
                    "old_skill": float(g["skill"].mean()), "new_skill": float(g["skill_new"].mean())})
    df = pd.DataFrame(out)
    (C.OUT / "analysis" / "anatomy_prompt.json").write_text(json.dumps(
        {"rows": df.astype(object).where(df.notna(), None).to_dict("records"),
         "wall_share": wall_share(), "n_archived": len(list(ARCHIVE.glob("*/*/*.json")))}, indent=1))
    return df
