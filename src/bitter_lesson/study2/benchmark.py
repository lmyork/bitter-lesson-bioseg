"""Per-image anchors for the benchmark scorecard (design §7.4): floors and ceilings that depend on the image
only, never on the models tested, so the scale is fixed for models added later.

floor    the best constant answer (every pixel one class: blank, all foreground, or each class for the
         semantic studies; for colonies, no colony or one colony covering the plate), scored by scoring.score
ceiling  the perfect answer painted on the standard 1024 grid for the image's aspect, PNG, read back, decoded
         and scored by exactly the same code as a model output (roundtrip.roundtrip)

Written to output/study2/anchors/<experiment>.csv, one row per (study, image_id, arm)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .evaluate import slice_ref
from .pool import item_dir, load_prepared
from .prepare import Mapping
from .roundtrip import default_grid, roundtrip
from .scoring import score


def constant_answers(task: str, ref: dict) -> list[dict]:
    """Every constant answer for this task at reference resolution."""
    if task == "colony":
        h, w = ref["hw"]
        e = np.zeros(0)
        # no colony (detection F1 = 0). A single central dot was dropped (CHANGELOG 43): it scores only when a
        # colony happens to cover the plate centre, which is luck, not a constant answer's skill
        return [{"px": e, "py": e, "pboxes": np.zeros((0, 4))}]
    G = ref["labels"]
    n = ref.get("n_classes", 2) if task == "semantic" else 2
    return [{"labels": np.full(G.shape, c, G.dtype if task != "instance" else np.int32)} for c in range(n)]


def floors(study: str, ref: dict, m: Mapping) -> dict:
    sd = C.STUDY[study]
    best = {"primary_floor": 0.0, "fg_floor": 0.0}
    for pred in constant_answers(sd.task, ref):
        s = score(study, sd.task, pred, ref, m)
        fg = None if sd.task == "colony" else s.get("fg_miou")
        best["primary_floor"] = max(best["primary_floor"], float(s.get(sd.primary) or 0.0))
        best["fg_floor"] = np.nan if fg is None else max(best["fg_floor"], float(fg))
    return best


def ceilings(study: str, ref: dict, m: Mapping, png: bytes, base_hw: tuple[int, int]) -> dict:
    from .analysis.scorecard import raw_components
    row = roundtrip(study, "standard", ref, m, png, base_hw, grid=default_grid("standard", m.aspect))
    ok = bool(row.get("valid"))
    if not ok:  # the ceiling is the decoded score even if the (provisional) validity rule rejects it; flagged
        row = {**row, **{k[4:]: v for k, v in row.items() if k.startswith("raw_")}, "valid": True, "invalid_type": None}
    r = raw_components(pd.DataFrame([row])).iloc[0]
    return {"primary_ceil": r["primary"], "fg_ceil": r["fg"], "pure_ceil": r["pure"], "coded_ceil": r["coded"],
            "count_ceil": r["count_acc"], "ceil_valid": ok}


def anchors_for(study: str, image_id: str, arm: str = "base") -> dict:
    rec, ref, png = load_prepared(study, image_id, arm)
    base = json.loads((item_dir(study, image_id) / "item.json").read_text())
    base_hw = tuple(base["native_hw"])
    m = Mapping.from_dict(rec["mapping"])
    sref = slice_ref(ref, m, base_hw)
    if "boxes" in sref:
        sref = dict(sref, hw=(m.ref_h, m.ref_w))
    row = {"study": study, "image_id": image_id, "arm": arm, "aspect": m.aspect}
    row.update(floors(study, sref, m))
    row.update(ceilings(study, ref, m, png, base_hw))
    return row


def build_anchors(experiment: str) -> pd.DataFrame:
    from .runner import jobs_for
    seen, rows = set(), []
    for j in jobs_for(experiment):
        k = (j.study, j.image_id, j.arm)
        if k in seen:
            continue
        seen.add(k)
        rows.append(anchors_for(*k))
    df = pd.DataFrame(rows)
    (C.OUT / "anchors").mkdir(parents=True, exist_ok=True)
    df.to_csv(C.OUT / "anchors" / f"{experiment}.csv", index=False)
    bad = df[~df["ceil_valid"]] if len(df) else df
    if len(bad):
        print(f"warning: {len(bad)} perfect answers on the 1024 grid fail the validity rule (recalibrate it, "
              f"§6.2): {bad[['study', 'image_id']].values.tolist()}")
    return df


def load_anchors() -> pd.DataFrame:
    d = C.OUT / "anchors"
    parts = [pd.read_csv(p, dtype={"image_id": str}) for p in sorted(d.glob("*.csv"))] if d.is_dir() else []
    return pd.concat(parts).drop_duplicates(["study", "image_id", "arm"]) if parts else pd.DataFrame()
