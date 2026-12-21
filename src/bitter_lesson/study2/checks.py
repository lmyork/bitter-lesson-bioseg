"""Offline checks before the freeze (design §4.4 "verified end to end on offline fixtures", §14.1):
native round trips score 1; per-model round trips; crop contact sheets; simulations."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from . import config as C
from .pool import item_dir, load_prepared, read_pool
from .prepare import Mapping
from .roundtrip import roundtrip


def offline_checks(studies: list[str]) -> pd.DataFrame:
    """For every pool image already prepared: the perfect answer at native resolution, decoded and scored by the
    benchmark code (decoder and mapping validation). Semantic, binary, thin and colony studies must score 1 and
    be valid. Instance studies (rosettes, cells) score below 1 by construction: the prompt asks for a 1-px black
    gap between touching objects, which removes a large share of small leaves at native resolution; their
    ceiling on the 1024 output grid is what the skill scale uses (§7.4). Writes
    output/study2/checks/native_roundtrip.csv."""
    rows = []
    for s in studies:
        try:
            pool = read_pool(s)
        except FileNotFoundError:
            print(f"[{s}] no pool yet")
            continue
        for r in pool:
            iid = r["candidate"]["image_id"]
            if not (item_dir(s, iid) / "item.json").is_file():
                continue
            rec, ref, png = load_prepared(s, iid)
            m = Mapping.from_dict(rec["mapping"])
            row = roundtrip(s, None, ref, m, png, tuple(rec["native_hw"]))
            prim = C.STUDY[s].primary
            rows.append({"study": s, "image_id": iid, "primary": row.get(prim), "valid": row.get("valid"),
                         "invalid_type": row.get("invalid_type")})
        sub = [x for x in rows if x["study"] == s]
        if sub:
            v = np.array([x["primary"] for x in sub], float)
            print(f"[{s}] native round trip: n {len(v)}  min {np.nanmin(v):.4f}  mean {np.nanmean(v):.4f}  "
                  f"invalid {sum(not x['valid'] for x in sub)}")
    df = pd.DataFrame(rows)
    (C.OUT / "checks").mkdir(parents=True, exist_ok=True)
    df.to_csv(C.OUT / "checks" / "native_roundtrip.csv", index=False)
    return df


def model_roundtrips(experiment: str) -> pd.DataFrame:
    """Round-trip reference for every image x model of an experiment (grid from the call log)."""
    from .runner import jobs_for
    rows = []
    seen = set()
    for j in jobs_for(experiment):
        k = (j.study, j.image_id, j.arm, j.model)
        if k in seen:
            continue
        seen.add(k)
        rec, ref, png = load_prepared(j.study, j.image_id, j.arm)
        base = json.loads((item_dir(j.study, j.image_id) / "item.json").read_text())
        r = roundtrip(j.study, j.model, ref, Mapping.from_dict(rec["mapping"]), png, tuple(base["native_hw"]))
        r.update(experiment=experiment, image_id=j.image_id, arm=j.arm)
        rows.append(r)
    df = pd.DataFrame(rows)
    (C.OUT / "roundtrip").mkdir(parents=True, exist_ok=True)
    df.to_csv(C.OUT / "roundtrip" / f"{experiment}.csv", index=False)
    return df


def contact_sheet(study: str, ids: list[str], path, max_n: int = 30) -> None:
    """Prepared inputs with the reference outline, to check crops by eye (anatomy crop rule, pots, cells)."""
    tiles = []
    for iid in ids[:max_n]:
        rec, ref, png = load_prepared(study, iid)
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        m = Mapping.from_dict(rec["mapping"])
        if "labels" in ref:
            from .prepare import content_grid, ref_on_canvas
            x0, y0, x1, y1 = content_grid(m)
            lab = ref_on_canvas((ref["labels"] > 0).astype(np.uint8), m)
            cnts, _ = cv2.findContours(lab, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img[y0:y1, x0:x1], cnts, -1, (0, 255, 255), 1)
        t = cv2.resize(img, (256, int(256 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
        t = cv2.copyMakeBorder(t, 0, 256 - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) if t.shape[0] < 256 else t[:256]
        cv2.putText(t, iid[:30], (3, 12), 0, 0.35, (255, 255, 255), 1)
        tiles.append(t)
    if not tiles:
        return
    while len(tiles) % 6:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), grid)


def simulations(quick: bool = False) -> dict:
    from .analysis import hypotheses as H
    from .analysis import simulate as SIM
    out = {}
    sel = None
    if C.SELECTION.is_file():
        sel = json.loads(C.SELECTION.read_text())
    n = (20, 200) if quick else (200, 1000)
    out["h1_size"] = SIM.h1_size(n_sim=n[0], n_boot=n[1], sel=sel)
    print("H1 size:", out["h1_size"])
    out["power_3b"] = [SIM.power_3b(d=d, tau_study=t, n_sim=n[0], n_boot=n[1] // 2)
                       for d in (0.4, 0.65, 0.9) for t in (0.0, 0.3)]
    print("3b power:", out["power_3b"])
    pools = {}
    for s in C.STUDIES:
        try:
            pools[s.key] = read_pool(s.key)
        except FileNotFoundError:
            pass
    if pools:
        inf = SIM.h3_inflation(pools, n_sim=10 if quick else 50)
        out["h3_inflation"] = inf.to_dict(orient="records")
        print(inf)
    sims = SIM.simulated_outputs(sel)
    d = C.OUT / "simulated"
    (d / "scores").mkdir(parents=True, exist_ok=True)
    (d / "anchors").mkdir(parents=True, exist_ok=True)
    for k, df in sims.items():
        df.to_csv(d / ("anchors" if k == "anchors" else "scores") / f"{'exp1' if k == 'anchors' else k}.csv", index=False)
    old = C.OUT
    try:
        C.OUT = d
        res = H.run_all(n_boot=200 if quick else 2000)
        from .analysis.figures import all_figures
        out["simulated_figures"] = all_figures()
    finally:
        C.OUT = old
    out["simulated_results"] = H.jsonable({k: v for k, v in res.items()})
    (C.OUT / "checks").mkdir(parents=True, exist_ok=True)
    (C.OUT / "checks" / "simulations.json").write_text(json.dumps(H.jsonable(out), indent=1, default=str))
    return out


def colony_oracle_report(allow_demo: bool = False, scales=(1.0, 0.77)) -> pd.DataFrame:
    """Colony counting ceiling: inscribed-ellipse oracle at native resolution, at the 1 MP grid and at a
    0.59 MP grid (Muse, HY), for every plate in the colony pool. Shows how many touching colonies merge."""
    from .models import wh_for
    from .prepare import build_canvas, encode_png
    from .studies import get
    from .studies.base import Candidate
    a = get("colonies", **({"allow_demo": True} if allow_demo else {}))
    rows = []
    for r in read_pool("colonies"):
        c = Candidate.from_dict(r["candidate"])
        s = a.load(c)
        canvas, m = build_canvas(s.image)
        png = encode_png(canvas)
        row = {"image_id": c.image_id, "stratum": c.stratum, "background": c.meta.get("background"),
               "n_ref": len(s.ref["boxes"])}
        row["native"] = roundtrip("colonies", None, s.ref, m, png, s.image.shape[:2])["det_f1"]
        g = wh_for(m.aspect)
        for k in scales:
            row[f"grid_{k:g}"] = roundtrip("colonies", "nb3", s.ref, m, png, s.image.shape[:2],
                                           grid=(int(g["width"] * k), int(g["height"] * k)))["det_f1"]
        rows.append(row)
    df = pd.DataFrame(rows)
    (C.OUT / "checks").mkdir(parents=True, exist_ok=True)
    df.to_csv(C.OUT / "checks" / "colony_oracle.csv", index=False)
    print(df.describe().round(3))
    return df
