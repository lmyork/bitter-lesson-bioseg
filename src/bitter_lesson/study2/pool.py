"""Eligible pools (design §3.1-3.2 step 1): exclusions, one randomly chosen eligible image per unit,
the prepared canvas and reference for each, and the image metrics used by the balanced draw."""

from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from .image_metrics import image_metrics, target_masks
from .prepare import Mapping, build_canvas, content_grid, encode_png, ref_on_canvas, sha256
from .studies import get
from .studies.base import Candidate, Sample, StudyAdapter, pixel_hash


MAX_TRIES = 25  # images tried per unit (in seeded random order) before the unit is dropped as ineligible


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:120]


def item_dir(study: str, image_id: str, arm: str = "base") -> Path:
    return C.PREPARED / study / safe(image_id) / arm


def save_prepared(study: str, c: Candidate, s: Sample, arm: str = "base", canvas: np.ndarray | None = None,
                  mapping: Mapping | None = None, extra: dict | None = None) -> dict:
    """Write the exact bytes to send (input.png), the reference (ref.npz) and the mapping (item.json)."""
    if canvas is None:
        canvas, mapping = build_canvas(s.image)
    png = encode_png(canvas)
    d = item_dir(study, c.image_id, arm)
    d.mkdir(parents=True, exist_ok=True)
    (d / "input.png").write_bytes(png)
    ref = {k: v for k, v in s.ref.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(d / "ref.npz", **ref)
    rec = {"study": study, "image_id": c.image_id, "unit": c.unit, "arm": arm, "mapping": mapping.to_dict(),
           "input_sha256": sha256(png), "ref_sha256": {k: sha256(np.ascontiguousarray(v).tobytes()) for k, v in ref.items()},
           "image_sha256": sha256(np.ascontiguousarray(s.image).tobytes()), "crop": s.crop,
           "ref_scalars": {k: v for k, v in s.ref.items() if not isinstance(v, np.ndarray)},
           "native_hw": list(s.image.shape[:2]), **(extra or {})}
    (d / "item.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


def load_prepared(study: str, image_id: str, arm: str = "base") -> tuple[dict, dict, bytes]:
    d = item_dir(study, image_id, arm)
    rec = json.loads((d / "item.json").read_text())
    z = np.load(d / "ref.npz", allow_pickle=False)
    ref = {k: z[k] for k in z.files}
    ref.update(rec.get("ref_scalars", {}))
    return rec, ref, (d / "input.png").read_bytes()


def canvas_metrics(adapter: StudyAdapter, canvas: np.ndarray, m: Mapping, ref: dict, seed: int) -> dict | None:
    x0, y0, x1, y1 = content_grid(m)
    img = canvas[y0:y1, x0:x1]
    lab = ref_on_canvas(ref["labels"], m)
    roi = ref_on_canvas(ref["roi"].astype(np.uint8), m) > 0 if "roi" in ref else None
    tgt, excl = target_masks(adapter.task, adapter.key, lab, roi)
    ntgt, _ = target_masks(adapter.task, adapter.key, ref["labels"], ref.get("roi"))
    return image_metrics(img, tgt, excl, rng_seed=seed, native_target=ntgt, native_scale=m.out_px_per_ref_px)


def build(study: str, limit_units: int | None = None, allow_demo: bool = False, log=print) -> Path:
    """Build POOLS/<study>.jsonl. Re-running is cheap: source files are cached."""
    sdef = C.STUDY[study]
    adapter = get(study, **({"allow_demo": True} if study == "colonies" and allow_demo else {}))
    t0 = time.time()
    cands = adapter.candidates()
    excl = adapter.excluded_units()
    bad_hash = adapter.excluded_pixel_hashes()
    by_unit: dict[str, list[Candidate]] = {}
    for c in cands:
        by_unit.setdefault(c.unit, []).append(c)
    log(f"[{study}] {len(cands)} candidate images in {len(by_unit)} units; {len(excl)} units excluded by rule")
    rng = random.Random(C.SEED_BASE + sdef.number)
    units = sorted(by_unit)
    rng.shuffle(units)
    if limit_units:
        units = units[:limit_units]
    out_rows, dropped = [], []
    for k, u in enumerate(units):
        if u in excl:
            dropped.append({"unit": u, "reason": excl[u]})
            continue
        chosen, reasons, hash_reason = _choose(study, adapter, by_unit[u], u, bad_hash)
        if hash_reason:
            dropped.append({"unit": u, "reason": hash_reason})
        elif chosen:
            out_rows.append(chosen)
        else:
            dropped.append({"unit": u, "reason": "no eligible image: " + "; ".join(sorted(set(reasons)))[:300]})
        if (k + 1) % 25 == 0:
            log(f"[{study}] {k + 1}/{len(units)} units, {len(out_rows)} in pool, {time.time() - t0:.0f} s")
    C.POOLS.mkdir(parents=True, exist_ok=True)
    p = C.POOLS / f"{study}.jsonl"
    with open(p, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, default=str) + "\n")
    (C.POOLS / f"{study}_dropped.json").write_text(json.dumps(dropped, indent=1))
    log(f"[{study}] pool {len(out_rows)} units; dropped {len(dropped)}; {time.time() - t0:.0f} s -> {p}")
    if not limit_units:
        build_used(study, allow_demo=allow_demo, log=log)
    return p


def _colony_aspect(c: Candidate) -> str | None:
    """Colony plates are prepared at selection time; their aspect is read from the image header."""
    from PIL import Image
    from .prepare import nearest_aspect
    try:
        with Image.open(c.src["image"]) as im:
            w, h = im.size
    except Exception:  # noqa: BLE001
        return None
    return nearest_aspect(w, h)


def _choose(study: str, adapter: StudyAdapter, imgs: list[Candidate], u: str, bad_hash: dict) -> tuple:
    """One eligible image for unit u, tried in seeded random order: (row or None, reasons, hash exclusion)."""
    sdef = C.STUDY[study]
    imgs = sorted(imgs, key=lambda c: c.image_id)
    random.Random(f"{C.SEED_BASE + sdef.number}|{u}").shuffle(imgs)
    reasons = []
    for c in imgs[:MAX_TRIES]:
        if study == "colonies":
            ok, why = colony_meta_eligible(adapter, c)
            if ok:
                n = c.meta["n_boxes"] if adapter.INCLUDE_CONTAMINATION else c.meta["n_boxes"] - c.meta["n_contamination"]
                return {"candidate": c.to_dict(), "features": {"n_ref": n}, "aspect": _colony_aspect(c)}, reasons, ""
            reasons.append(why)
            continue
        try:
            s = adapter.load(c)
        except Exception as e:  # noqa: BLE001 - unreadable source files are recorded, not fatal
            reasons.append(f"load failed: {type(e).__name__}: {e}")
            continue
        if bad_hash and pixel_hash(s.image) in bad_hash:
            return None, reasons, bad_hash[pixel_hash(s.image)]
        ok, why = adapter.eligible(s)
        if not ok:
            reasons.append(why)
            continue
        canvas, m = build_canvas(s.image)
        rec = save_prepared(study, c, s, canvas=canvas, mapping=m)
        feats = canvas_metrics(adapter, canvas, m, s.ref, C.SEED_BASE + sdef.number) if sdef.in_h3 else {}
        if sdef.in_h3 and feats is None:
            reasons.append("image metrics undefined (target too small or no ring)")
            continue
        return ({"candidate": c.to_dict(), "features": feats, "input_sha256": rec["input_sha256"],
                 "aspect": m.aspect, "native_hw": rec["native_hw"]}, reasons, "")
    return None, reasons, ""


# Exclusion reasons that mark a unit as already shown to models or to us (paper 1, pilots, development,
# the AGAR public demo). Units excluded for other reasons (e.g. on both sides of the source split) are
# never used, not even for development.
USED_REASONS = ("paper 1", "pilot", "development", "public demo")


def is_used_reason(reason: str) -> bool:
    return reason.startswith(USED_REASONS)


def build_used(study: str, allow_demo: bool = False, log=print) -> Path:
    """POOLS/<study>_used.jsonl: one eligible image per already-used unit (CHANGELOG 35). These units are
    excluded from the benchmark; the development (pilot) units are chosen from them, so no benchmark unit is
    spent on the pilot. Requires the pool's <study>_dropped.json."""
    adapter = get(study, **({"allow_demo": True} if study == "colonies" and allow_demo else {}))
    dropped = json.loads((C.POOLS / f"{study}_dropped.json").read_text())
    used = {d["unit"]: d["reason"] for d in dropped if is_used_reason(d["reason"])}
    by_unit: dict[str, list[Candidate]] = {}
    for c in adapter.candidates():
        if c.unit in used:
            by_unit.setdefault(c.unit, []).append(c)
    rows = []
    for u in sorted(by_unit):
        row, reasons, _ = _choose(study, adapter, by_unit[u], u, {})
        if row:
            row["used_reason"] = used[u]
            rows.append(row)
        else:
            log(f"[{study}] used unit {u} has no eligible image: {'; '.join(sorted(set(reasons)))[:200]}")
    p = C.POOLS / f"{study}_used.jsonl"
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    log(f"[{study}] used units {len(used)}; eligible for development {len(rows)} -> {p}")
    return p


def colony_meta_eligible(adapter, c: Candidate) -> tuple[bool, str]:
    n_listed = c.meta.get("colonies_number")
    if n_listed is None or n_listed < 0:
        return False, "uncountable plate"
    if c.meta["n_boxes"] - c.meta["n_contamination"] != n_listed:
        return False, "boxes incomplete"
    n = c.meta["n_boxes"] if adapter.INCLUDE_CONTAMINATION else n_listed
    if not (adapter.MIN_COLONIES <= n <= adapter.MAX_COLONIES):
        return False, "outside 5-80 colonies"
    return True, ""


def read_pool(study: str, used: bool = False) -> list[dict]:
    p = C.POOLS / (f"{study}_used.jsonl" if used else f"{study}.jsonl")
    if used and not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def prepare_selected(study: str, image_ids: list[str], allow_demo: bool = False) -> None:
    """Load and prepare images not prepared at pool time (colony plates), and verify checksums of the rest."""
    adapter = get(study, **({"allow_demo": True} if study == "colonies" and allow_demo else {}))
    pool = {r["candidate"]["image_id"]: r for r in read_pool(study, used=True) + read_pool(study)}
    for iid in image_ids:
        c = Candidate.from_dict(pool[iid]["candidate"])
        d = item_dir(study, iid)
        if (d / "item.json").is_file():
            continue
        s = adapter.load(c)
        ok, why = adapter.eligible(s)
        if not ok:
            print(f"[{study}] WARNING {iid} fails the full eligibility check: {why}", file=sys.stderr)
        save_prepared(study, c, s, extra={"eligible": ok, "eligibility_note": why})
