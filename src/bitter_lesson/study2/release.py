"""Standardised data release (design §16.3). Builds release/v1/, one self-describing folder for Zenodo or a
Hugging Face dataset repository:

  README.md            datasheet: what is inside, how it was made, how to use it, limits
  LICENSES.md          licence of every source dataset (all permit redistribution with attribution; two are
                       non-commercial) and of the code, outputs and scores
  CITATION.cff
  items.csv            one row per image and arm: study, image id, unit, cluster, stratum, position, source
                       dataset and licence, native size, the mapping to the sent canvas, SHA-256 of every file
  inputs/<study>/<id>__<arm>.png         the exact PNG bytes sent to every model
  references/<study>/<id>__<arm>.png     labels: 8-bit class index (semantic, binary, thin) or 16-bit instance
                                         id (instance); colonies: references/<study>/<id>__<arm>.json (boxes)
  references/<study>/<id>__<arm>_roi.png scored region, where the dataset defines one
  prompts/<study>.txt  the prompt per study (anatomy_registered.txt: the one it replaced)
  outputs/<model>/<study>/<id>__<arm>__d<draw>.<png|jpg|webp>   raw model output bytes, unmodified
  outputs.csv          one row per output: ids, call metadata, file path and SHA-256, validity, primary score
                       (as scored and as decoded), floor, ceiling and skill (index.py)
  calls.csv            every call: experiment, model, provider, endpoint, settings, seed, cost, latency,
                       version string, returned format and size, error (no keys are ever recorded)
  superseded_calls/, retries.jsonl   the first attempt of every retried call, its error and why it was retried
  replaced_calls/      root anatomy outputs of the registered prompt, replaced by the corrected prompt's (CHANGELOG 73)
  scores/, anchors/, analysis/   every score, anchor and analysis table
  MANIFEST.sha256      checksum of every file

Images keep their sources' licences; outputs, scores and code are released under CC BY 4.0 / MIT."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil

import cv2
import numpy as np

from . import config as C

# Source dataset, licence and attribution per study (licences checked on the source records, 2026-12-20).
SOURCES = {
    "wheat": ("GWFSS v1.0 (Global Wheat Full Semantic Segmentation)", "CC BY 4.0",
              "https://huggingface.co/datasets/GlobalWheat/GWFSS_v1.0"),
    "rosettes": ("Aberystwyth Leaf Evaluation Dataset (ALED)", "CC BY 4.0", "https://zenodo.org/records/168158"),
    "cells": ("StomataQuant Supplementary Dataset S2", "CC BY 4.0", "https://zenodo.org/records/18934358"),
    "lesions": ("PlantSeg", "CC BY-NC 4.0", "https://zenodo.org/records/17719108"),
    "anatomy": ("Root segmentation beyond species boundaries", "CC BY 4.0", "https://zenodo.org/records/17726414"),
    "prmi": ("PRMI minirhizotron images", "CC0 1.0", "https://zenodo.org/records/5974905"),
    "veins": ("LeafVeinCNN images", "CC BY 4.0", "https://zenodo.org/records/4008614"),
    "colonies": ("AGAR (Annotated Germs for Automated Recognition), public demo set (AGAR_representative)",
                 "CC BY-NC 2.0", "https://agar.neurosys.com/"),
    "scs": ("Soybean Canopy Segmentation (SCS)", "CC BY 4.0", "https://zenodo.org/records/22233849"),
    "fungal": ("MicroVision MV003", "CC BY 4.0", "https://zenodo.org/records/18611664"),
}
EXT = {"png": "png", "jpeg": "jpg", "jpg": "jpg", "webp": "webp", "gif": "gif"}


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(s))


def _write_label(path, arr: np.ndarray) -> None:
    a = np.asarray(arr)
    if a.dtype == bool:
        a = a.astype(np.uint8)
    a = a.astype(np.uint16 if a.max() > 255 else np.uint8)
    cv2.imwrite(str(path), a)


def release_set(sel: dict) -> dict[tuple[str, str, str], str]:
    """(study, image id, arm) -> role, for exactly the frozen items: every image any experiment sends (development
    unit, stage-1/2 sequence, earliest-model subset, zoom and separation arms), the reserves, and the §9.4 plates.
    Nothing else that happens to be prepared on disk is released."""
    from .runner import EXPERIMENTS, jobs_for
    roles: dict = {}
    for k, s in sel["studies"].items():
        for r in s["reserves"]:
            roles[(k, r["image_id"], "base")] = "reserve"
    for e in EXPERIMENTS:
        for j in jobs_for(e, sel):
            roles[(j.study, j.image_id, j.arm)] = "development" if e in ("preflight", "crossprov", "seedcheck") \
                else "benchmark"
    plan = C.DATA / "illustrative_plan.json"
    if plan.is_file():
        col = json.loads(plan.read_text()).get("colony") or {}
        for iid in col.get("queries", []):
            roles[("colonies", iid, "base")] = "illustrative"
        if col.get("example"):
            roles[("colonies", col["example"], "base")] = "illustrative_example"
        from .illustrative import ALL_VARIANTS, CHOSEN
        for k, iid in CHOSEN:              # hand-picked examples (CHANGELOG 65); a role they already have is kept
            roles.setdefault((ALL_VARIANTS[k].study, iid, "base"), "illustrative_chosen")
    return roles


def legend() -> dict:
    """Class index -> name and the RGB colour each prompt asks for, per study."""
    from .studies import get
    out = {}
    for s in C.STUDIES:
        try:
            a = get(s.key) if s.key != "colonies" else get(s.key, allow_demo=True)
            out[s.key] = {"task": s.task, "classes": [{"index": i, "name": n, "rgb": list(c)}
                                                      for i, (n, c) in enumerate(a.palette)]}
        except Exception as e:  # noqa: BLE001
            out[s.key] = {"task": s.task, "error": str(e)}
    return out


def export_items(out, sel: dict | None = None) -> list[dict]:
    from .pool import item_dir, load_prepared
    from .selector import load_selection
    sel = sel or load_selection()
    rows = []
    for (study, iid, arm), role in sorted(release_set(sel).items()):
        if not (item_dir(study, iid, arm) / "item.json").is_file():
            rows.append({"study": study, "image_id": iid, "arm": arm, "role": role, "missing": True})
            continue
        s = sel["studies"].get(study, {"sequence": [], "dev": [], "reserves": []})
        info = {r["image_id"]: r for r in s["sequence"] + s["dev"] + s["reserves"]}
        rec, ref, png = load_prepared(study, iid, arm)
        stem = f"{_safe(iid)}__{arm}"
        (out / "inputs" / study).mkdir(parents=True, exist_ok=True)
        (out / "references" / study).mkdir(parents=True, exist_ok=True)
        files = {}
        if study not in C.RELEASE_WITHHOLD_INPUTS:
            ip = out / "inputs" / study / f"{stem}.png"
            ip.write_bytes(png)
            files["input"] = ip
        if "labels" in ref:
            rp = out / "references" / study / f"{stem}.png"
            _write_label(rp, ref["labels"])
            files["reference"] = rp
        if "roi" in ref:
            rp = out / "references" / study / f"{stem}_roi.png"
            _write_label(rp, ref["roi"])
            files["roi"] = rp
        if "boxes" in ref:
            rp = out / "references" / study / f"{stem}.json"
            sp = ref.get("species")
            rp.write_text(json.dumps({"format": "x y w h in native pixels",
                                      "boxes": np.asarray(ref["boxes"]).tolist(),
                                      "species": np.asarray(sp).tolist() if sp is not None else None}))
            files["reference"] = rp
        p = info.get(iid, {})
        src = SOURCES[study]
        rows.append({"study": study, "image_id": iid, "arm": arm, "role": role, "unit": rec.get("unit"),
                     "cluster": p.get("cluster"), "stratum": p.get("stratum"), "position": p.get("pos"),
                     "source": src[0], "licence": src[1], "source_url": src[2],
                     "native_h": rec["native_hw"][0], "native_w": rec["native_hw"][1],
                     "mapping": json.dumps(rec["mapping"]), "crop": json.dumps(rec.get("crop")),
                     "source_image_sha256": rec.get("image_sha256"), "input_sha256": rec.get("input_sha256"),
                     "input_withheld": study in C.RELEASE_WITHHOLD_INPUTS,
                     **{f"{k}_file": str(v.relative_to(out)) for k, v in files.items()},
                     **{f"{k}_sha256": sha(v) for k, v in files.items()}})
    return rows


def parse_label(label: str) -> tuple[str, str, str, str]:
    """Call label -> (experiment, study, image id, arm). Benchmark calls are `exp/study/id/arm`; §9.4 calls are
    `illustrative/<variant>/study/id`."""
    parts = (label or "").split("/")
    if parts[0] == "illustrative":
        v, study = (parts[1:] + ["", ""])[:2]
        return f"illustrative/{v}", study, "/".join(parts[3:]), "base"
    if len(parts) < 4:
        exp, study, iid, arm = (parts + ["", "", "", ""])[:4]
        return exp, study, iid, arm
    # image ids may themselves contain "/" (wheat: UQ_new/<hash>.png)
    return parts[0], parts[1], "/".join(parts[2:-1]), parts[-1]


def replay(out, sel_path=None) -> Path:
    """release/<v>/replay: the minimal tree the scoring reads (prepared items of the release set, the selection,
    the illustrative plan, the call records and outputs, the registered calibration JSON), so that
    `make rescore-release REL=release/v1/replay` re-derives every score and table with no calls."""
    from .pool import item_dir
    from .selector import load_selection
    r = out / "replay"
    sel = load_selection()
    for (study, iid, arm) in release_set(sel):
        d = item_dir(study, iid, arm)
        if (d / "item.json").is_file():
            ign = shutil.ignore_patterns("input.png") if study in C.RELEASE_WITHHOLD_INPUTS else None
            shutil.copytree(d, r / d.relative_to(C.ROOT), dirs_exist_ok=True, ignore=ign)
    for f in (C.SELECTION, C.DATA / "illustrative_plan.json", C.RUNS / "dropped_settings.json"):
        if f.is_file():
            (r / f.relative_to(C.ROOT)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, r / f.relative_to(C.ROOT))
    if (C.RUNS / "calls").is_dir():
        shutil.copytree(C.RUNS / "calls", r / "runs" / "study2" / "calls", dirs_exist_ok=True)
    if (C.RUNS / "retries.jsonl").is_file():   # the retried-error sensitivity (CHANGELOG 61) reads it
        shutil.copy(C.RUNS / "retries.jsonl", r / "runs" / "study2" / "retries.jsonl")
    if (C.RUNS / "replaced_calls").is_dir():
        shutil.copytree(C.RUNS / "replaced_calls", r / "runs" / "study2" / "replaced_calls", dirs_exist_ok=True)
    for f in ("routes.json", "pilot_prices.json", "validity.json", "registered_prompt_results.json"):
        if (C.PREREG / f).is_file():
            (r / "prereg").mkdir(parents=True, exist_ok=True)
            shutil.copy(C.PREREG / f, r / "prereg" / f)
    (r / "README.md").write_text(
        "Replay tree: the files the scoring reads. From the code repository, run\n\n"
        "    make rescore-release REL=<path to this folder>\n\nto re-derive output/study2/ here with no model "
        "calls, then compare with ../scores and ../analysis.\n"
        + (f"\nWithheld source images ({', '.join(C.RELEASE_WITHHOLD_INPUTS)}): download them from the source link in "
           "items.csv and rebuild their inputs with the released code (`pools`, then the selection preparation); "
           "each rebuilt input must match `input_sha256` in items.csv.\n" if C.RELEASE_WITHHOLD_INPUTS else ""))
    return r


def export_calls(out) -> list[dict]:
    calls = C.RUNS / "calls"
    rows = []
    if not calls.is_dir():
        return rows
    for rp in sorted(calls.glob("*/*/*.json")):
        rec = json.loads(rp.read_text())
        exp, study, iid, arm = parse_label(rec.get("label", ""))
        fmt = (rec.get("returned") or {}).get("format")
        out_file = ""
        if rp.with_suffix(".out").is_file() and fmt:
            d = out / "outputs" / rec["model"] / (study or "other")
            d.mkdir(parents=True, exist_ok=True)
            op = d / f"{_safe(iid) or rec['cache_key'][:16]}__{arm or 'base'}__d{rec.get('draw', 1)}" \
                     f"__{rec['cache_key'][:8]}.{EXT.get(fmt, 'bin')}"
            shutil.copy(rp.with_suffix(".out"), op)
            out_file = str(op.relative_to(out))
        ret = rec.get("returned") or {}
        rows.append({"experiment": exp, "study": study, "image_id": iid, "arm": arm, "draw": rec.get("draw"),
                     "model": rec.get("model"), "provider": rec.get("provider"), "endpoint": rec.get("endpoint"),
                     "settings": json.dumps(rec.get("settings")), "dropped": json.dumps(rec.get("dropped")),
                     "seed": rec.get("seed"), "prompt_sha256": rec.get("prompt_sha256"),
                     "input_sha256": rec.get("input_sha256"), "ok": rec.get("ok"), "error": rec.get("error"),
                     "cost_usd": rec.get("cost_usd"), "cost_source": rec.get("cost_source"),
                     "latency_s": rec.get("latency_s"), "version": rec.get("version"),
                     "routed_provider": rec.get("routed_provider"), "t_start": rec.get("t_start"),
                     "returned_format": fmt, "returned_w": ret.get("width"), "returned_h": ret.get("height"),
                     "output_sha256": ret.get("sha256"), "output_file": out_file, "cache_key": rec.get("cache_key")})
    return rows


def _csv(path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def datasheet(n_items: int, n_calls: int, n_outputs: int) -> str:
    held = ", ".join(C.RELEASE_WITHHOLD_INPUTS)
    withheld = (f"\n**Withheld inputs.** The input images of these studies are not included, because their source does "
                f"not clearly permit redistribution: {held}. `items.csv` marks them (`input_withheld`) and gives the "
                "source link and the SHA-256 each rebuilt input must match; `replay/README.md` says how to rebuild "
                "them.\n") if held else ""
    lic = "\n".join(f"| {k} | {v[0]} | {v[1]} | {v[2]} |" for k, v in SOURCES.items())
    return f"""# Plant and microbe segmentation by image generators: benchmark v1 data release

**What it is.** The inputs, references, model outputs and scores of benchmark v1 (round 1): {n_items}
image-arm items from 10 public plant and microbial datasets, {n_calls} model calls and {n_outputs} raw outputs
from image generation and editing models of 10 labs, each prompted to draw a colour-coded label map with one
frozen protocol. Design, pre-registration and code: see the repository and its `prereg/` folder.
{withheld}
**Layout.** See the module docstring of `bitter_lesson/study2/release.py`; every file is listed with its SHA-256
in `MANIFEST.sha256`.

**Formats.** Inputs are the exact PNG bytes sent. References are PNG label images (8-bit class index, or 16-bit
instance id where the study is an instance task) at native resolution; colony references are JSON boxes. Model
outputs are the unmodified bytes each provider returned (PNG unless the model returned another format; the format
is in `calls.csv`). `calls.csv` holds the final record of each call; the first attempts of retried calls are in
`superseded_calls/` with the reasons in `retries.jsonl`. Root anatomy was run again with a corrected prompt after the
registered one was found not to say that cell walls are background; the first outputs are in `replaced_calls/`. `items.csv` maps each native reference onto the sent canvas (`mapping`: canvas size, content
box, reference box, aspect).

**How it was made.** Images were drawn from the test split of each source by a pre-registered balanced draw
(design §3). Each was cropped by a fixed image-only rule, padded with grey to one of five aspect ratios and resized
to a 1024 px long side. Each model got the same PNG, prompt and settings; see `calls.csv` for exactly what was
sent and returned.

**Uses.** Re-scoring the outputs with other metrics; studying failure modes; scoring new models on the same images
on the same scale (use the released code and anchors); teaching.

**Limits.** All images come from public datasets, so models may have seen them in training. Samples are balanced
to span variation, so means describe this benchmark set, not the source datasets. Some outputs are not label maps
(the scoring marks them invalid).

## Source licences

| Study | Source | Licence | Link |
|---|---|---|---|
{lic}

Images and references keep the licence of their source; two sources are non-commercial (PlantSeg, CC BY-NC
4.0; AGAR, CC BY-NC 2.0), so the release as a whole may not be used commercially. Images were cropped, padded and
resized. Scores, tables and model outputs: CC BY 4.0, except outputs for the lesion and colony studies, which can
reproduce the photograph and so stay under its licence. Code: MIT.
"""


def build(out_dir=None, version: str = "v1") -> str:
    out = out_dir or (C.ROOT / "release" / version)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    items = export_items(out)
    _csv(out / "items.csv", items)
    calls = export_calls(out)
    _csv(out / "calls.csv", calls)
    # the one-row-per-output tracking file, with paths inside the release (CHANGELOG 54)
    from . import index
    ix = index.build(out_csv=C.OUT / "outputs.csv")
    if len(ix):
        rel = {c["cache_key"]: c["output_file"] for c in calls}
        ix["output_file"] = ix["cache_key"].map(rel).fillna("")
        ix = ix.drop(columns=["call_record"])
        ix["retry_previous_record"] = ix["retry_previous_record"].str.replace("runs/study2/", "", regex=False)
        ix.to_csv(out / "outputs.csv", index=False)
    if (C.RUNS / "superseded_calls").is_dir():
        shutil.copytree(C.RUNS / "superseded_calls", out / "superseded_calls")
    if (C.RUNS / "replaced_calls").is_dir():
        shutil.copytree(C.RUNS / "replaced_calls", out / "replaced_calls")
    if (C.RUNS / "retries.jsonl").is_file():
        (out / "retries.jsonl").write_text((C.RUNS / "retries.jsonl").read_text().replace("runs/study2/", ""))
    from .prompts import REVISED, build as build_prompt
    (out / "prompts").mkdir()
    for s in C.STUDIES:
        try:
            (out / "prompts" / f"{s.key}.txt").write_text(build_prompt(s.key)[0])
        except Exception as e:  # noqa: BLE001
            (out / "prompts" / f"{s.key}.txt").write_text(f"(prompt unavailable: {e})")
    for k in REVISED:                                # the text frozen before the benchmark, for the record
        (out / "prompts" / f"{k}_registered.txt").write_text(build_prompt(k, registered=True)[0])
    (out / "legend.json").write_text(json.dumps(legend(), indent=1))
    for sub in ("scores", "anchors", "analysis", "calibration", "checks", "roundtrip", "figures"):
        if (C.OUT / sub).is_dir():
            shutil.copytree(C.OUT / sub, out / sub)
    (out / "prereg").mkdir(exist_ok=True)
    for f in ("routes.json", "pilot_prices.json", "validity.json", "MANIFEST.json", "OSF.txt", "CHANGELOG.md",
              "eye_check.md", "eye_check.csv", "eye_check_dev.csv", "registered_prompt_results.json"):
        if (C.PREREG / f).is_file():
            shutil.copy(C.PREREG / f, out / "prereg" / f)
    for f in (C.SELECTION, C.DATA / "illustrative_plan.json", C.ROOT / "docs" / "study-design-v1.1.md",
              C.RUNS / "ledger.jsonl", C.RUNS / "dropped_settings.json"):
        if f.is_file():
            shutil.copy(f, out / "prereg" / f.name if f.parent.name == "prereg" else out / f.name)
    replay(out)
    n_out = sum(1 for c in calls if c["output_file"])
    (out / "README.md").write_text(datasheet(len(items), len(calls), n_out))
    (out / "LICENSES.md").write_text(datasheet(len(items), len(calls), n_out).split("## Source licences")[1])
    nc = any(SOURCES[r["study"]][1].startswith("CC BY-NC") for r in items if not r.get("missing"))
    (out / "CITATION.cff").write_text(
        "cff-version: 1.2.0\ntitle: Plant and microbe segmentation by image generators, benchmark v1 data release\n"
        "authors:\n  - family-names: York\n    given-names: Larry M.\n"
        f"license: {'CC-BY-NC-4.0' if nc else 'CC-BY-4.0'}\ntype: dataset\n"
        "message: Images and references keep their source licences (see LICENSES.md).\n")
    lines = [f"{sha(p)}  {p.relative_to(out)}" for p in sorted(out.rglob("*")) if p.is_file()]
    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    return str(out)
