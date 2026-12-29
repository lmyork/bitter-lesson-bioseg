#!/usr/bin/env python3
"""Reproduce the paper from any of three starting points. Everything is written under reproduction/, never over the
published results. See README.md.

    python scripts/reproduce.py charts         the nine charts, from the result tables                         (no key)
    python scripts/reproduce.py tables         1. from the result tables: statistics, numbers, tables, charts  (no key)
    python scripts/reproduce.py scores         2. from the raw model outputs: every score, then all of the above (no key)
    python scripts/reproduce.py figures        all figures, image panels included, from the published scores    (no key)
    python scripts/reproduce.py run MODEL..    3. from the images: call one or more models, then score them  (needs keys)
    python scripts/reproduce.py run all        the same for every call in the paper

`scores`, `figures` and `run` need the archives on Zenodo; they are downloaded once to reproduction/downloads (or give
a folder that holds them with --archives). `run` prints its estimated cost and stops unless --yes is given."""
import argparse
import concurrent.futures as cf
import csv
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BASE = HERE / "reproduction"
CLI = HERE / "scripts" / "28_study2.py"
RES = HERE / "results" / "study2"
SCORES = ("exp1", "exp2", "refs", "zoom", "separation", "draws2", "preflight", "crossprov", "seedcheck")
PILOT = ("preflight", "crossprov", "seedcheck")
# measured on the images or on files that are not redistributed; carried over where those are absent
CARRIED = ("spent.json", "published_masks.csv", "published_anatomy.csv", "thin_all_target.csv", "anatomy_prompt.csv", "anatomy_prompt.json", "exploratory.json")


# ---------------------------------------------------------------- archives
def digest(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def archive(kind: str, folder: Path | None) -> Path:
    a = json.loads((HERE / "reproduce" / "archives.json").read_text())[kind]
    if folder:
        p = folder / a["file"]
        if not p.is_file():
            sys.exit(f"{p} not found")
    else:
        p = BASE / "downloads" / a["file"]
        if not p.is_file():
            p.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {a['file']} ({a['bytes'] / 1e6:.0f} MB) from {a['url']}", flush=True)
            part = p.with_suffix(".part")
            try:
                with urllib.request.urlopen(a["url"], timeout=120) as r, open(part, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            except urllib.error.URLError as e:
                sys.exit(f"download failed ({e}). Get {a['file']} from https://doi.org/{a['doi']} and pass its folder "
                         "with --archives")
            part.replace(p)
    print(f"checking {p.name}", flush=True)
    if digest(p) != a["sha256"]:
        sys.exit(f"{p} does not match the checksum in reproduce/archives.json; delete it and try again")
    return p


# ---------------------------------------------------------------- the working folder
def records(name: str) -> list[dict]:
    with gzip.open(HERE / "reproduce" / "records" / f"{name}.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def safe(s: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:120]                 # as in pool.py


def item_dir(root: Path, r: dict) -> Path:
    return root / "data" / "study2" / "prepared" / r["study"] / safe(r["image_id"]) / r["arm"]


def fresh(name: str) -> Path:
    root = BASE / name
    if root.exists():
        shutil.rmtree(root)
    for d in ("prereg", "results/preliminary"):
        shutil.copytree(HERE / d, root / d)
    for f in ("selection_v1.1.json", "illustrative_plan.json"):
        (root / "data" / "study2").mkdir(parents=True, exist_ok=True)
        shutil.copy(HERE / "data" / "study2" / f, root / "data" / "study2" / f)
    for r in records("items"):
        d = item_dir(root, r)
        d.mkdir(parents=True, exist_ok=True)
        (d / "item.json").write_text(json.dumps(r, indent=1))
    return root


def call_records(root: Path) -> list[dict]:
    calls = records("calls")
    for c in calls:
        k = c["record"]["cache_key"]
        c["path"] = root / "runs" / "study2" / c["store"] / c["record"]["model"] / k[:2] / f"{k}.json"
        c["path"].parent.mkdir(parents=True, exist_ok=True)
        c["path"].write_text(json.dumps(c["record"], indent=1))
    (root / "runs" / "study2" / "calls" / "calls.jsonl").write_text(
        "".join(json.dumps(c["record"]) + "\n" for c in calls))
    shutil.copy(HERE / "runs" / "study2" / "retries.jsonl", root / "runs" / "study2" / "retries.jsonl")
    return calls


def put_inputs(root: Path, zp: Path) -> None:
    """The exact pictures sent, and the references rebuilt from the archive; every array is checked."""
    import cv2
    import numpy as np
    items = {(r["study"], r["image_id"], r["arm"]): r for r in records("items")}
    n = 0
    with zipfile.ZipFile(zp) as z:
        top = z.namelist()[0].split("/")[0]
        table = lambda f: list(csv.DictReader(io.StringIO(z.read(f"{top}/{f}").decode())))  # noqa: E731
        parents = {(r["study"], r["image_id"]): r for r in table("images.csv")}
        arms = [(r["study"], r["image_id"], r["arm"], r["image"]) for r in table("arms/images.csv")]
        for k, i, arm, img in [(k, i, "base", r["image"]) for (k, i), r in parents.items()] + arms:
            rec, d = items[(k, i, arm)], item_dir(root, items[(k, i, arm)])
            png = z.read(f"{top}/{img}")
            assert hashlib.sha256(png).hexdigest() == rec["input_sha256"], img
            (d / "input.png").write_bytes(png)
            ref, name = {}, parents[(k, i)]["reference"]
            if name.endswith(".json"):
                boxes = json.loads(z.read(f"{top}/{name}"))
                ref["boxes"] = np.array(boxes["boxes"], np.float64)
            else:
                read = lambda f: cv2.imdecode(np.frombuffer(z.read(f"{top}/{f}"), np.uint8), cv2.IMREAD_UNCHANGED)  # noqa: E731
                ref["labels"] = read(name).astype(np.int32 if k in ("rosettes", "cells") else np.uint8)
                if "roi" in rec["ref_sha256"]:
                    ref["roi"] = read(name.replace(".png", "_roi.png")).astype(bool)
            assert set(ref) == set(rec["ref_sha256"]), (k, i, sorted(ref))
            for a, v in ref.items():
                assert hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() == rec["ref_sha256"][a], (k, i, a)
            np.savez_compressed(d / "ref.npz", **ref)
            n += 1
        for f in z.namelist():                                      # the label map shown with the one-shot plate
            if f.endswith("_as_sent.png"):
                ex = json.loads((root / "data" / "study2" / "illustrative_plan.json").read_text())["colony"]["example"]
                (item_dir(root, items[("colonies", ex, "base")]) / "example_map.png").write_bytes(z.read(f))
            if f.startswith(f"{top}/preliminary/") and not f.endswith("/"):
                p = root / f[len(top) + 1:]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.read(f))
    print(f"{n} images and references in place, all checksums match", flush=True)


def put_outputs(root: Path, zp: Path) -> None:
    """Every raw output beside its call record, found by checksum."""
    calls, n = call_records(root), 0
    with zipfile.ZipFile(zp) as z:
        top = z.namelist()[0].split("/")[0]
        at = {}
        for line in z.read(f"{top}/SHA256SUMS").decode().splitlines():
            h, f = line.split("  ", 1)
            if f.startswith(("outputs/", "replaced_root_anatomy/")):
                at[h] = f
        for c in calls:
            if not c["has_output"]:
                continue
            h = c["record"]["returned"]["sha256"]
            data = z.read(f"{top}/{at[h]}")
            assert hashlib.sha256(data).hexdigest() == h, at[h]
            c["path"].with_suffix(".out").write_bytes(data)
            n += 1
    print(f"{n} raw outputs in place, all checksums match", flush=True)


# ---------------------------------------------------------------- running and comparing
def cli(root: Path, *args: str, log: bool = False) -> None:
    env = {**os.environ, "BL_STUDY2_ROOT": str(root)}
    if log:                                                          # parallel steps: one log file each
        env |= {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        f = root / "logs" / ("_".join(a.strip("-") for a in args) + ".txt")
        f.parent.mkdir(exist_ok=True)
        with open(f, "w") as out:
            r = subprocess.run([sys.executable, "-I", str(CLI), *args], env=env, stdout=out, stderr=subprocess.STDOUT)
        print(f"  {'done' if r.returncode == 0 else 'FAILED'}: {' '.join(args)}", flush=True)
        if r.returncode:
            sys.exit(f"see {f}")
        return
    print("==>", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-W", "ignore", "-I", str(CLI), *args], env=env)
    if r.returncode:
        sys.exit(f"step failed: {' '.join(args)}")


def parallel(root: Path, steps: list[tuple], jobs: int) -> None:
    print(f"==> {len(steps)} scoring steps, {jobs} at a time (logs in {root / 'logs'})", flush=True)
    with cf.ThreadPoolExecutor(jobs) as ex:
        for f in [ex.submit(cli, root, *s, log=True) for s in steps]:
            f.result()


PATHS = {"output_file", "retry_previous_record", "call_record"}                     # where a file lies, which differs by design


def same_table(a: Path, b: Path) -> str:
    """'' if two result files agree: text and whole numbers exactly, decimals to 1 part in 10^9."""
    import numpy as np
    import pandas as pd
    if a.suffix == ".csv":
        x, y = (pd.read_csv(p, low_memory=False) for p in (a, b))
        if len(x) != len(y) or set(x.columns) - PATHS != set(y.columns) - PATHS:
            return f"shape {x.shape} against {y.shape}"
        for c in sorted(set(x.columns) - PATHS):
            u, v = x[c], y[c]
            if pd.api.types.is_numeric_dtype(u) and pd.api.types.is_numeric_dtype(v):
                ok = np.isclose(u.astype(float), v.astype(float), rtol=1e-9, atol=1e-9, equal_nan=True).all()
            else:
                ok = (u.fillna("").astype(str).values == v.fillna("").astype(str).values).all()
            if not ok:
                return f"column {c}"
        return ""
    if a.suffix == ".json":
        def walk(u, v, at=""):
            if isinstance(u, dict) and isinstance(v, dict):
                if set(u) != set(v):
                    return f"{at}: keys {sorted(set(u) ^ set(v))[:3]}"
                return next((d for k in u if (d := walk(u[k], v[k], f"{at}/{k}"))), "")
            if isinstance(u, list) and isinstance(v, list):
                if len(u) != len(v):
                    return f"{at}: length"
                return next((d for i, (p, q) in enumerate(zip(u, v)) if (d := walk(p, q, f"{at}/{i}"))), "")
            if isinstance(u, float) or isinstance(v, float):
                try:
                    return "" if np.isclose(u, v, rtol=1e-9, atol=1e-9, equal_nan=True) else f"{at}: {u} against {v}"
                except TypeError:
                    return f"{at}: {u} against {v}"
            return "" if u == v else f"{at}: {u} against {v}"
        return walk(json.loads(a.read_text()), json.loads(b.read_text()))
    return "" if a.read_text() == b.read_text() else "text"


def compare(root: Path, folders: tuple, skip: tuple = ()) -> int:
    print("\nCompared with the published results (results/study2):")
    bad = n = 0
    files = [p for d in folders for p in sorted((RES / d).rglob("*") if (RES / d).is_dir() else [RES / d]) if p.is_file()]
    for p in files:
        rel = p.relative_to(RES)
        if p.name in skip:
            continue
        q = root / "output" / "study2" / rel
        d = same_table(q, p) if q.is_file() else "not made"
        n += 1
        bad += bool(d)
        if d:
            print(f"  DIFFERS  {rel}: {d}")
    if skip:
        print("  carried over, not recomputed:", ", ".join(skip))
    print(f"  {n - bad} of {n} files agree" + ("" if bad else ": everything recomputed matches the paper"))
    return bad


def copy_tables(root: Path, analysis: bool) -> None:
    out = root / "output" / "study2"
    for p in sorted(RES.rglob("*")):
        rel = p.relative_to(RES)
        if not p.is_file() or rel.parts[0] in ("paper", "README.md", "figures.json"):
            continue
        if rel.parts[0] == "analysis" and not analysis and p.name not in CARRIED:
            continue
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, out / rel)


def tables(a) -> int:
    root = fresh("tables")
    call_records(root)
    copy_tables(root, analysis=False)
    for step in ("analyse", "exploratory", "paper", "figures"):
        cli(root, step)
    bad = compare(root, ("analysis", "paper"), CARRIED[:-1])
    print("  from exploratory.json, two values measured on the images were carried over: floor_ceiling/unchanged_photo, "
          f"seed_pixels\n\nNumbers and tables: {root / 'output/study2/paper'}\nCharts: {root / 'figures'}")
    return bad


def charts(a) -> int:
    root = fresh("charts")
    copy_tables(root, analysis=True)
    cli(root, "figures")
    print(f"\nCharts: {root / 'figures'}")
    return 0


def full(name: str, a) -> Path:
    img, out = archive("images", a.archives), archive("outputs", a.archives)
    root = fresh(name)
    put_inputs(root, img)
    put_outputs(root, out)
    return root


def figures(a) -> int:
    root = full("figures", a)
    copy_tables(root, analysis=True)
    o = root / "output" / "study2" / "outputs.csv"                   # paths of the outputs in this folder
    import pandas as pd
    d = pd.read_csv(o, dtype=str, keep_default_na=False)
    d["output_file"] = [f"runs/study2/calls/{m}/{k[:2]}/{k}.out" if f else "" for m, k, f in
                        zip(d["model"], d["cache_key"], d["output_file"])]
    d.to_csv(o, index=False)
    cli(root, "figures")
    print(f"\nFigures: {root / 'figures'}")
    return 0


def scores(a) -> int:
    root = full("scores", a)
    out = root / "output" / "study2"
    for d in ("calibration", "checks"):                              # pilot labels and simulations: inputs here
        shutil.copytree(RES / d, out / d)
    (out / "analysis").mkdir()
    for f in ("published_masks.csv", "published_anatomy.csv", "spent.json"):
        shutil.copy(RES / "analysis" / f, out / "analysis")
    parallel(root, [("score", "exp1"), ("score", "exp1", "--jpeg-rescore"), ("roundtrip", "exp1"), ("score", "zoom"),
                    ("score", "exp2"), ("anchors", "exp1", "exp2", "refs", "zoom", "separation", "draws2"),
                    *[("score", e) for e in SCORES if e not in ("exp1", "zoom", "exp2")], ("illustrative", "score")], a.jobs)
    for step in ("analyse", "index", "exploratory", "replaced", "paper", "figures"):
        cli(root, step)
    bad = compare(root, ("scores", "anchors", "roundtrip", "outputs.csv", "analysis", "paper"), ("published_masks.csv", "published_anatomy.csv", "spent.json"))
    print(f"\nScores: {out}\nFigures: {root / 'figures'}")
    return bad


def run(a) -> int:
    if not a.models:
        sys.exit("name a model tag (see the README), or `all`")
    root = BASE / "rerun"
    if not (root / "ready").is_file():
        img = archive("images", a.archives)
        put_inputs(fresh("rerun"), img)
        (root / "ready").touch()                                     # finished calls are kept and never paid for twice
    everything = a.models == ["all"]
    ex = [*PILOT, "exp1", "refs", "exp2", "zoom", "separation", "draws2"] if everything else None
    tags = [] if everything else a.models
    if not everything:
        gen = subprocess.run([sys.executable, "-I", "-c", "import sys;sys.path.insert(0,sys.argv[1]);from bitter_lesson.study2.models import T1,T0,REFS;"
                              "import json;print(json.dumps([T1,T0,REFS]))", str(HERE / "src")], capture_output=True, text=True, check=True)
        T1, T0, REFS = json.loads(gen.stdout)
        if (x := [t for t in tags if t not in T1 + T0 + REFS]):
            sys.exit(f"unknown model {x}. Current: {T1}. Earliest: {T0}. Open weights: {REFS}")
        ex = [e for e, g in (("exp1", T1), ("exp2", T0), ("refs", REFS)) if set(tags) & set(g)]
    extra = [*(["--models", *tags] if tags else []), *(["--env-file", str(Path(a.env_file).resolve())] if a.env_file else [])]
    env = {**os.environ, "BL_STUDY2_ROOT": str(root)}
    if subprocess.run([sys.executable, "-I", str(CLI), "run", *ex, *extra, *(["--yes"] if a.yes else [])], env=env).returncode and a.yes:
        return 1
    if not a.yes:
        print("Nothing was called or spent. Add YES=1 (make) or --yes to go ahead.")
        return 0
    if everything:
        cli(root, "illustrative", "run", "--yes", *(["--env-file", str(Path(a.env_file).resolve())] if a.env_file else []))
    parallel(root, [("score", e) for e in ex], a.jobs)
    import pandas as pd
    rows = []
    for e in ex if not everything else ("exp1", "exp2", "refs"):
        new, old = (pd.read_csv(p / "scores" / f"{e}.csv", low_memory=False) for p in (root / "output" / "study2", RES))
        old = old[old["model"].isin(new["model"].unique()) & (old["draw"] == 1)]
        for (m, s), g in new[new["draw"] == 1].groupby(["model", "study"]):
            col = {"wheat": "miou", "anatomy": "miou", "rosettes": "sbd", "cells": "f1_050", "colonies": "det_f1"}.get(s, "iou")
            o = old[(old["model"] == m) & (old["study"] == s)]
            rows.append({"model": m, "study": s, "images": len(g), "metric": col, "new": as_decoded(g, col), "paper": as_decoded(o, col)})
    t = pd.DataFrame(rows)
    t["difference"] = t["new"] - t["paper"]
    t.to_csv(root / "comparison.csv", index=False)
    print("\nMean score per study, new calls against the paper. Hosted models change and vary between calls, so expect "
          "similar values, not the same ones.\n" + t.round(3).to_string(index=False) + f"\n\n{root / 'comparison.csv'}")
    return 0


def as_decoded(d, col: str) -> float:
    """Mean score with every output scored as decoded and failures as 0, as the paper reports it."""
    import pandas as pd
    y = pd.to_numeric(d[col], errors="coerce")
    if f"raw_{col}" in d:
        r = pd.to_numeric(d[f"raw_{col}"], errors="coerce")
        y = y.where(d["valid"].astype(str).str.lower().isin(("true", "1", "1.0")) | r.isna(), r)
    return float(y.fillna(0.0).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["charts", "tables", "scores", "figures", "run"])
    ap.add_argument("models", nargs="*", help="for run: model tags, or all")
    ap.add_argument("--archives", type=Path, help="folder that already holds the two Zenodo zips")
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--env-file", help="file with OPENROUTER_API_KEY and FAL_KEY (default: .env)")
    ap.add_argument("--yes", action="store_true", help="for run: spend the money")
    a = ap.parse_args()
    return {"charts": charts, "tables": tables, "scores": scores, "figures": figures, "run": run}[a.what](a)


if __name__ == "__main__":
    sys.exit(main())
