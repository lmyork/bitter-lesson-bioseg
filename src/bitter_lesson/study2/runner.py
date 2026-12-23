"""Experiments as job lists, scheduling and scoring (design §4.4, §6.4-6.5, §7, §9).

Jobs are (experiment, study, image_id, arm, model, draw). Within an experiment, images form blocks; the
block order is random (seeded) and the model order inside each block is random, so models are
interleaved in time. Second draws run last and double as drift sentinels. If the ledger refuses a call
(cap reached), the current block is finished as far as possible and the run stops."""

from __future__ import annotations

import concurrent.futures as cf
import csv
import json
import random
import threading
from dataclasses import asdict, dataclass

import numpy as np

from . import config as C
from .evaluate import evaluate
from .models import T0, T1, T1_NO_GROK
from .pool import item_dir, load_prepared
from .prepare import Mapping
from .prompts import build as build_prompt
from .providers import BudgetExceeded, Client
from .selector import load_selection, stage_ids

EXPERIMENTS = ("preflight", "crossprov", "seedcheck", "exp1", "exp2", "refs", "zoom", "separation", "draws2", "stretch", "stage2")


@dataclass(frozen=True)
class Job:
    experiment: str
    study: str
    image_id: str
    arm: str
    model: str
    draw: int = 1


def second_draw_images(sel: dict, n: int = C.N_SECOND_DRAWS) -> list[tuple[str, str]]:
    """Position 1 of every study plus position 2 of six studies chosen with the schedule seed."""
    out = [(k, s["sequence"][0]["image_id"]) for k, s in sel["studies"].items() if s["sequence"]]
    rng = random.Random(C.SEED_SCHEDULE)
    keys = sorted(k for k, s in sel["studies"].items() if len(s["sequence"]) > 1)
    for k in rng.sample(keys, min(n - len(out), len(keys))):
        out.append((k, sel["studies"][k]["sequence"][1]["image_id"]))
    return out[:n]


def jobs_for(experiment: str, sel: dict | None = None) -> list[Job]:
    sel = sel or load_selection()
    S = sel["studies"]
    J: list[Job] = []
    if experiment == "preflight":
        from .models import MODELS
        for k, s in S.items():
            for iid in stage_ids(s, "dev"):
                J += [Job("preflight", k, iid, "base", m.tag) for m in MODELS if m.gen in ("T1", "T0", "R")]
    elif experiment == "crossprov":  # route and cross-provider check (§4.3)
        from .models import FULL_CHECK_TWINS, ROUTE_TWIN
        route_studies = [k for k in ("wheat", "cells", "veins") if k in S]  # semantic, instance, thin
        for k, s in S.items():
            dev = stage_ids(s, "dev")
            for t in ROUTE_TWIN.values():
                ids = dev if t in FULL_CHECK_TWINS else (dev[:1] if k in route_studies else [])
                J += [Job("crossprov", k, iid, "base", t) for iid in ids]
    elif experiment == "seedcheck":  # §4.4 item 4: fixed-seed repeat (draw 1001) and a new seed (draw 2)
        from .models import MODELS
        k = next((k for k in ("wheat", "cells", "veins") if k in S and stage_ids(S[k], "dev")), None)
        if k:
            iid = stage_ids(S[k], "dev")[0]
            for m in MODELS:
                if m.gen in ("T1", "T0", "R") and m.seed:
                    J += [Job("seedcheck", k, iid, "base", m.tag, draw=1001), Job("seedcheck", k, iid, "base", m.tag,
                                                                                    draw=2)]
    elif experiment == "exp1":
        J = [Job("exp1", k, iid, "base", t) for k, s in S.items() for iid in stage_ids(s, "stage1") for t in T1]
    elif experiment == "stage2":
        J = [Job("stage2", k, iid, "base", t) for k, s in S.items() for iid in stage_ids(s, "stage2") for t in T1]
    elif experiment == "exp2":
        J = [Job("exp2", k, iid, "base", t) for k, s in S.items() for iid in stage_ids(s, "t0") for t in T0]
    elif experiment == "refs":  # open-weight references on the stage-1 images (§7.5); scorecard only
        from .models import REFS
        J = [Job("refs", k, iid, "base", t) for k, s in S.items() for iid in stage_ids(s, "stage1") for t in REFS]
    elif experiment == "zoom":
        J = [Job("zoom", k, iid, arm, t) for k, s in S.items() for iid in s.get("zoom_parents", [])
             for arm in ("zoom1x", "zoom2x") for t in T1_NO_GROK]
    elif experiment == "separation":
        J = [Job("separation", k, iid, "noise", t) for k, s in S.items() for iid in s.get("separation_parents", [])
             for t in T1_NO_GROK]
    elif experiment == "stretch":
        J = [Job("stretch", k, iid, "stretch", t) for k, s in S.items() for iid in s.get("separation_parents", [])
             for t in T1_NO_GROK]
    elif experiment == "draws2":
        J = [Job("draws2", k, iid, "base", t, draw=2) for k, iid in second_draw_images(sel) for t in T1_NO_GROK]
    else:
        raise ValueError(experiment)
    return J


def schedule(jobs: list[Job], seed: int = C.SEED_SCHEDULE) -> list[list[Job]]:
    blocks: dict[tuple, list[Job]] = {}
    for j in jobs:
        blocks.setdefault((j.study, j.image_id, j.arm, j.draw), []).append(j)
    rng = random.Random(seed)
    keys = sorted(blocks)
    rng.shuffle(keys)
    out = []
    for k in keys:
        b = sorted(blocks[k], key=lambda j: j.model)
        rng.shuffle(b)
        out.append(b)
    out.sort(key=lambda b: b[0].draw)  # stable: second draws last
    return out


def estimate_cost(jobs: list[Job]) -> float:
    from .models import BY_TAG
    return float(sum(BY_TAG[j.model].price for j in jobs))


PILOT = ("preflight", "crossprov", "seedcheck")  # called and re-scored with the registered (pre-pilot) routes


def _model_for(j: Job):
    from .models import ORIGINAL
    return ORIGINAL[j.model] if j.experiment in PILOT else None


def _prompt_for(j: Job) -> str:
    """The pilot ran, and is re-scored, with the registered text; the benchmark uses the current one (CHANGELOG 73)."""
    return build_prompt(j.study, registered=j.experiment in PILOT)[0]


def run(experiments: list[str], client: Client, workers: int = 6, log=print, models: list[str] | None = None) -> dict:
    sel = load_selection()
    jobs = [j for e in experiments for j in jobs_for(e, sel) if not models or j.model in models]
    blocks = schedule(jobs)
    stop = threading.Event()
    done = {"ok": 0, "failed": 0, "cached": 0}

    def one(j: Job):
        if stop.is_set():
            return
        rec, _, png = load_prepared(j.study, j.image_id, j.arm)
        try:
            r = client.call(j.model, _prompt_for(j), png, rec["mapping"]["aspect"], j.draw,
                            label=f"{j.experiment}/{j.study}/{j.image_id}/{j.arm}", model=_model_for(j))
        except BudgetExceeded as e:
            log(f"BUDGET STOP: {e}")
            stop.set()
            return
        done["ok" if r.ok else "failed"] += 1

    with cf.ThreadPoolExecutor(workers) as ex:
        for i, b in enumerate(blocks):
            if stop.is_set():
                break
            list(ex.map(one, b))
            if (i + 1) % 10 == 0:
                t = client.ledger.totals()
                log(f"block {i + 1}/{len(blocks)}  ok {done['ok']}  failed {done['failed']}  spent ${t['total']:.2f}")
    t = client.ledger.totals()
    log(f"finished: ok {done['ok']} failed {done['failed']} spent ${t['total']:.2f} (stopped: {stop.is_set()})")
    return {**done, "stopped": stop.is_set(), "spent": t}


# ------------------------------------------------------------------ scoring
def jpeg_reencode(data: bytes, quality: int = 90) -> bytes:
    """JPEG-rescored sensitivity (design §4.3): decode, re-encode as 4:2:0 JPEG, return the JPEG bytes."""
    import cv2
    from .readout import decode_bytes
    img, _ = decode_bytes(data)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                                         cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420])
    return buf.tobytes()


def score_experiment(experiment: str, client: Client, out_csv=None, jpeg_rescore: bool = False) -> list[dict]:
    """Score every job of an experiment from the call cache (no new calls)."""
    sel = load_selection()
    pos = {(k, r["image_id"]): r for k, s in sel["studies"].items() for r in s["sequence"] + s["dev"] + s["reserves"]}
    rows = []
    for j in jobs_for(experiment, sel):
        rec, ref, png = load_prepared(j.study, j.image_id, j.arm)
        base_rec = json.loads((item_dir(j.study, j.image_id, "base") / "item.json").read_text())
        m = Mapping.from_dict(rec["mapping"])
        cached = Client(client.keys, client.ledger, client.out_root, client.drops, dry=True)
        r = cached.call(j.model, _prompt_for(j), png, m.aspect, j.draw, model=_model_for(j))
        if not r.record.get("ok") and r.record.get("error") == "dry run":
            continue  # not run
        data = r.data
        if jpeg_rescore and data is not None and (r.record.get("returned") or {}).get("format") == "png":
            data = jpeg_reencode(data)
        row = evaluate(j.study, data, m, ref, png, tuple(base_rec["native_hw"]), error=r.record.get("error"))
        p = pos.get((j.study, j.image_id), {})
        row.update(asdict(j))
        row.update(pos=p.get("pos"), unit=p.get("unit"), cluster=p.get("cluster"), stratum=p.get("stratum"),
                   thick_p10=p.get("thick_p10"), bhatt=p.get("bhatt"), fg_pct=p.get("fg_pct"),
                   perim_per_area=p.get("perim_per_area"), cost_usd=r.record.get("cost_usd"),
                   latency_s=r.record.get("latency_s"), version=r.record.get("version"),
                   returned_format=(r.record.get("returned") or {}).get("format"),
                   returned_w=(r.record.get("returned") or {}).get("width"),
                   returned_h=(r.record.get("returned") or {}).get("height"),
                   seed=r.record.get("seed"), output_sha256=(r.record.get("returned") or {}).get("sha256"))
        rows.append(row)
    out_csv = out_csv or (C.OUT / "scores" / f"{experiment}{'_jpeg' if jpeg_rescore else ''}.csv")
    write_rows(out_csv, rows)
    return rows


def missing_jobs(experiment: str, sel: dict | None = None) -> list[Job]:
    """Planned jobs with no cached record (neither an output nor a recorded model failure). Analysis and
    publication refuse to run while any remain; a rerun of `run` fills them (cached calls are free)."""
    sel = sel or load_selection()
    dry = Client({}, None, dry=True)
    out = []
    for j in jobs_for(experiment, sel):
        rec, _, png = load_prepared(j.study, j.image_id, j.arm)
        r = dry.call(j.model, _prompt_for(j), png, rec["mapping"]["aspect"], j.draw, model=_model_for(j))
        if r.record.get("error") == "dry run":
            out.append(j)
    return out


def write_rows(path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def prepare_arms(log=print) -> None:
    """Build the zoom, noise and stretch inputs for the frozen parents (before any call)."""
    from .manipulations import noise_challenge, stretch_arm, zoom_arms
    from .studies import get
    import cv2
    sel = load_selection()
    for k, s in sel["studies"].items():
        sd = C.STUDY[k]
        a = get(k)
        cands = {r["candidate"]["image_id"]: r["candidate"] for r in _pool_rows(k)}
        for iid in s.get("zoom_parents", []):
            rec, ref, png = load_prepared(k, iid)
            m = Mapping.from_dict(rec["mapping"])
            parent = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            from .studies.base import Candidate
            native = a.load(Candidate.from_dict(cands[iid])).image
            z = zoom_arms(native, parent, m, iid)
            for arm in ("zoom1x", "zoom2x"):
                save_arm(k, iid, arm, z[arm][0], z[arm][1], ref,
                         {"window_canvas": z["window_canvas"], "ref_window": z["ref_window"],
                          "achieved_scale": z["achieved_scale"][arm]})
            log(f"[{k}] zoom arms for {iid}: scale {z['achieved_scale']}")
        for iid in s.get("separation_parents", []):
            rec, ref, png = load_prepared(k, iid)
            m = Mapping.from_dict(rec["mapping"])
            parent = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            n = noise_challenge(parent, m, ref, sd.task, k, iid)
            save_arm(k, iid, "noise", n["canvas"], m, ref, {x: n[x] for x in n if x not in ("canvas", "mapping")})
            st = stretch_arm(parent, m, ref, sd.task, k)
            save_arm(k, iid, "stretch", st["canvas"], m, ref, {x: st[x] for x in st if x not in ("canvas", "mapping")})
            log(f"[{k}] noise for {iid}: sigma {n['sigma_lab']:.2f}, bhatt {n['bhatt_parent']:.3f} -> "
                f"{n['bhatt_realised']:.3f} (ratio {n['ratio']:.3f}, within tol {n['within_tol']}), clipped {n['clipped_pct']:.2f}%")


def _pool_rows(k):
    from .pool import read_pool
    return read_pool(k)


def save_arm(study: str, image_id: str, arm: str, canvas, mapping: Mapping, ref: dict, extra: dict) -> None:
    from .prepare import encode_png, sha256
    d = item_dir(study, image_id, arm)
    d.mkdir(parents=True, exist_ok=True)
    png = encode_png(canvas)
    (d / "input.png").write_bytes(png)
    arrays = {k: v for k, v in ref.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(d / "ref.npz", **arrays)
    base = json.loads((item_dir(study, image_id, "base") / "item.json").read_text())
    rec = {**base, "arm": arm, "mapping": mapping.to_dict(), "input_sha256": sha256(png), **extra}
    (d / "item.json").write_text(json.dumps(rec, indent=1, default=lambda o: float(o) if hasattr(o, "item") else str(o)))
