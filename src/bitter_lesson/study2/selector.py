"""Balanced sequential draw (design §3.2).

For each study (seed SEED_BASE + study number):
  1. pool = one image per eligible unit, each with a predictor cell (tertile of thick_p10 x tertile of
     bhatt; colony counting: tertile of reference colony count);
  2. reserves first: 3 replacement reserves at random. Development (pilot) units come from the units already
     excluded as used (paper 1, pilots, development; CHANGELOG 35), so the pilot costs no benchmark unit:
     one used unit per study, with the sequence's most frequent aspect, drawn with seed + 1; then
     cover_aspects() adds units for any aspect of any sequence no development unit has (§4.4). Only a study with no eligible used unit draws its development unit from
     the pool, at random, before the reserves (the original rule);
  3. a sequence of 20 without replacement; at each step keep candidates that break no cap, choose the
     biological stratum with the fewest picks, then the predictor cell with the fewest picks, then a
     random candidate (ties at each level broken at random);
  4. prefixes define the stages (1-20 frozen set, 1-10 stage 1, 1-5 T0); zoom and separation parents
     are the first 3 stage-1 positions in the lower half of thick_p10 / upper half of bhatt."""

from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import random

import numpy as np

from . import config as C
from .studies.base import dhash


def tertile_cuts(x: np.ndarray) -> list[float]:
    return [float(np.quantile(x, 1 / 3)), float(np.quantile(x, 2 / 3))]


def tertile(v: float, cuts: list[float]) -> int:
    return 0 if v <= cuts[0] else (1 if v <= cuts[1] else 2)


def cap_ok(seq: list[dict], cand: dict, caps: tuple) -> bool:
    pos = len(seq) + 1
    for field, limits in caps:
        val = cand.get(field) or cand.get("meta", {}).get(field)
        if not val:
            continue
        for upto, mx in limits:
            if pos <= upto:
                n = sum(1 for r in seq[:upto] if (r.get(field) or r.get("meta", {}).get(field)) == val) + 1
                if n > mx:
                    return False
    return True


def _flat(row: dict) -> dict:
    c = row["candidate"]
    f = row.get("features") or {}
    return {"image_id": c["image_id"], "unit": c["unit"], "cluster": c["cluster"], "stratum": c["stratum"],
            "meta": c.get("meta", {}), "thick_p10": f.get("thick_p10"), "bhatt": f.get("bhatt"),
            "fg_pct": f.get("fg_pct"), "perim_per_area": f.get("perim_per_area"),
            "n_ref": f.get("n_ref"), "input_sha256": row.get("input_sha256"), "aspect": row.get("aspect")}


def choose_dev(study: str, used_rows: list[dict], seq: list[dict], seed: int) -> list[dict]:
    """One development unit from the already-used units: one with the sequence's most frequent aspect
    (ties by name) if any used unit has it, else any used unit; drawn at random with seed + 1."""
    rng = random.Random(seed + 1)
    used = sorted((_flat(r) for r in used_rows), key=lambda r: r["image_id"])
    if not used:
        return []
    counts = collections.Counter(r.get("aspect") for r in seq)
    for a in sorted(counts, key=lambda a: (-counts[a], str(a))):
        match = [r for r in used if r.get("aspect") == a]
        if match:
            return [{**rng.choice(match), "used": True}]
    return [{**rng.choice(used), "used": True}]


def cover_aspects(selections: dict[str, dict], used: dict[str, list[dict]], pools: dict[str, list[dict]]) -> list:
    """§4.4: every aspect used by any benchmark sequence must appear among the pre-flight calls, for every
    model. Aspects missing from the development units are covered, one unit each, by the study with the most
    sequence images at that aspect (ties by study order): a used unit of that aspect if it has one, else an
    undrawn pool unit of that aspect, which then never enters the benchmark. Seeded per study (seed + 2)."""
    added = []
    have = {r.get("aspect") for d in selections.values() for r in d["dev"]}
    need = collections.Counter(r.get("aspect") for d in selections.values() for r in d["sequence"])
    for a in sorted(set(need) - have - {None}, key=str):
        counts = {k: sum(r.get("aspect") == a for r in d["sequence"]) for k, d in selections.items()}
        k = max(counts, key=lambda k: counts[k])
        d = selections[k]
        rng = random.Random(d["seed"] + 2)
        taken = {r["image_id"] for r in d["dev"] + d["reserves"] + d["sequence"]}
        cands = [dict(_flat(r), used=True) for r in used.get(k, []) if r.get("aspect") == a]
        if not cands:
            cands = [dict(_flat(r), used=False) for r in pools.get(k, [])
                     if r.get("aspect") == a and r["candidate"]["image_id"] not in taken]
        if cands:
            pick = rng.choice(sorted(cands, key=lambda r: r["image_id"]))
            d["dev"].append(pick)
            added.append((k, a, pick["image_id"], pick["used"]))
        else:
            d.setdefault("dev_uncovered_aspects", []).append(a)
    return added


def draw(study: str, pool_rows: list[dict], n_seq: int = C.N_SEQUENCE, seed: int | None = None,
         used_rows: list[dict] | None = None) -> dict:
    sdef = C.STUDY[study]
    seed = C.SEED_BASE + sdef.number if seed is None else seed
    rng = random.Random(seed)
    items = sorted((_flat(r) for r in pool_rows), key=lambda r: r["image_id"])
    if study == "colonies":
        cuts = {"n_ref": tertile_cuts(np.array([r["n_ref"] for r in items], float))}
        for r in items:
            r["cell"] = f"n{tertile(r['n_ref'], cuts['n_ref'])}"
    else:
        cuts = {"thick_p10": tertile_cuts(np.array([r["thick_p10"] for r in items], float)),
                "bhatt": tertile_cuts(np.array([r["bhatt"] for r in items], float))}
        for r in items:
            r["cell"] = f"t{tertile(r['thick_p10'], cuts['thick_p10'])}b{tertile(r['bhatt'], cuts['bhatt'])}"
    remaining = items[:]
    rng.shuffle(remaining)
    dev = [] if used_rows else [remaining.pop() for _ in range(min(C.N_DEV, len(remaining)))]
    reserves = [remaining.pop() for _ in range(min(C.N_RESERVES, len(remaining)))]
    seq: list[dict] = []
    while len(seq) < n_seq and remaining:
        ok = [r for r in remaining if cap_ok(seq, r, sdef.caps)]
        if not ok:
            break
        s_count = collections.Counter(r["stratum"] for r in seq)
        min_s = min(s_count[r["stratum"]] for r in ok)
        strata = sorted({r["stratum"] for r in ok if s_count[r["stratum"]] == min_s})
        st = rng.choice(strata)
        in_st = [r for r in ok if r["stratum"] == st]
        c_count = collections.Counter(r["cell"] for r in seq)
        min_c = min(c_count[r["cell"]] for r in in_st)
        cells = sorted({r["cell"] for r in in_st if c_count[r["cell"]] == min_c})
        cell = rng.choice(cells)
        pick = rng.choice(sorted((r for r in in_st if r["cell"] == cell), key=lambda r: r["image_id"]))
        remaining.remove(pick)
        seq.append({**pick, "pos": len(seq) + 1})
    if used_rows:
        dev = choose_dev(study, used_rows, seq, seed)
    stage1 = seq[:C.N_STAGE1]
    zoom = sep = []
    if sdef.zoom and stage1 and study != "colonies":
        med = float(np.median([r["thick_p10"] for r in stage1]))
        zoom = [r["image_id"] for r in stage1 if r["thick_p10"] <= med][:C.N_ZOOM_PARENTS]
    if sdef.separation and stage1 and study != "colonies":
        med = float(np.median([r["bhatt"] for r in stage1]))
        sep = [r["image_id"] for r in stage1 if r["bhatt"] >= med][:C.N_SEP_PARENTS]
    return {"study": study, "seed": seed, "pool_n": len(items), "cuts": cuts, "dev": dev, "reserves": reserves, "sequence": seq, "shortfall": max(0, n_seq - len(seq)), "zoom_parents": zoom, "separation_parents": sep,
            "balance": balance_report(seq, items)}


def balance_report(seq: list[dict], pool: list[dict]) -> dict:
    rep = {}
    for n in (5, 10, 20):
        s = seq[:n]
        rep[str(n)] = {"n": len(s), "strata": dict(collections.Counter(r["stratum"] for r in s)),
                       "cells": dict(collections.Counter(r["cell"] for r in s)),
                       "clusters": dict(collections.Counter(r["cluster"] for r in s))}
    rep["pool"] = {"strata": dict(collections.Counter(r["stratum"] for r in pool)),
                   "cells": dict(collections.Counter(r["cell"] for r in pool))}
    return rep


def near_duplicates(study: str, ids: list[str], max_bits: int = 20) -> list[tuple[str, str, int]]:
    """Pairs among the drawn images whose difference hashes differ by <= max_bits of 256 (for review by eye)."""
    import cv2
    from .pool import item_dir
    hs = {}
    for i in ids:
        img = cv2.imread(str(item_dir(study, i) / "input.png"), cv2.IMREAD_COLOR)
        if img is not None:
            hs[i] = dhash(img)
    out = []
    keys = sorted(hs)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            d = bin(hs[keys[a]] ^ hs[keys[b]]).count("1")
            if d <= max_bits:
                out.append((keys[a], keys[b], d))
    return out


def replace_duplicate(sel: dict, image_id: str) -> dict:
    """Frozen rule: replace a confirmed duplicate by the first reserve in the same stratum, else the first
    reserve; the replacement takes the duplicate's position."""
    seq = sel["sequence"]
    i = next(k for k, r in enumerate(seq) if r["image_id"] == image_id)
    res = sel["reserves"]
    j = next((k for k, r in enumerate(res) if r["stratum"] == seq[i]["stratum"]), 0 if res else None)
    if j is None:
        raise ValueError("no reserve left")
    new = res.pop(j)
    sel.setdefault("replacements", []).append({"replaced": image_id, "by": new["image_id"], "pos": seq[i]["pos"]})
    seq[i] = {**new, "pos": seq[i]["pos"]}
    return sel


def freeze(selections: dict[str, dict], path=C.SELECTION) -> dict:
    from .prereg import code_manifest
    units_py = (C.AUDIT / "units.py").read_bytes()
    doc = {"design": "docs/study-design-v1.1.md", "version": "1.1", "created": dt.datetime.now(dt.timezone.utc).isoformat(),
           "seed_base": C.SEED_BASE, "units_py_sha256": hashlib.sha256(units_py).hexdigest(),
           "code_manifest_sha256": hashlib.sha256(json.dumps(code_manifest(), sort_keys=True).encode()).hexdigest(),
           "studies": selections}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, default=str))
    return doc


def load_selection(path=C.SELECTION) -> dict:
    return json.loads(path.read_text())


def stage_ids(sel_study: dict, stage: str) -> list[str]:
    seq = sel_study["sequence"]
    return {"frozen": [r["image_id"] for r in seq[:20]], "stage1": [r["image_id"] for r in seq[:10]],
            "t0": [r["image_id"] for r in seq[:5]], "stage2": [r["image_id"] for r in seq[10:20]],
            "dev": [r["image_id"] for r in sel_study["dev"]], "zoom": sel_study["zoom_parents"],
            "separation": sel_study["separation_parents"]}[stage]
