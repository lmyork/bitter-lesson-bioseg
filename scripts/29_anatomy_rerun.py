"""Root anatomy rerun with the corrected prompt (prereg/CHANGELOG.md, entries 72-73). Run once, 2026-12-23.

    uv run python scripts/29_anatomy_rerun.py call    # paid; into runs/anatomy_prompt_trial, finished calls reused
    uv run python scripts/29_anatomy_rerun.py adopt   # no calls: archive the registered-prompt outputs, move these in

The zoom and second-draw anatomy calls were then made by the normal runner:
    uv run python scripts/28_study2.py run zoom draws2 --yes"""
import concurrent.futures as cf
import hashlib
import json
import shutil
import sys

from bitter_lesson.study2 import config as C
from bitter_lesson.study2.pool import load_prepared
from bitter_lesson.study2.prompts import build
from bitter_lesson.study2.providers import Client, Ledger, load_keys
from bitter_lesson.study2.runner import jobs_for

RUN = C.ROOT / "runs" / "anatomy_prompt_trial"  # holds the trial calls, so Nano Banana 3 was not paid for twice
CAP = 16.0  # $110 in all, less the $93.96 spent outside this ledger
JOBS = [j for e in ("exp1", "refs", "exp2") for j in jobs_for(e) if j.study == "anatomy"]


def call() -> None:
    text = build("anatomy")[0]
    cl = Client(load_keys(), Ledger(RUN / "ledger.jsonl", cap=CAP, provider_caps={"fal": CAP, "openrouter": CAP}),
                RUN / "calls")

    def one(j):
        rec, _, png = load_prepared("anatomy", j.image_id, "base")
        return cl.call(j.model, text, png, rec["mapping"]["aspect"], 1, label="anatomy rerun").ok

    with cf.ThreadPoolExecutor(6) as ex:
        ok = list(ex.map(one, JOBS))
    print(f"{len(ok)} calls, {len(ok) - sum(ok)} without an image", Ledger(RUN / "ledger.jsonl").totals())


def adopt() -> None:
    from bitter_lesson.study2.replaced import archive
    want = hashlib.sha256(build("anatomy")[0].encode()).hexdigest()
    label = {}
    for j in JOBS:
        rec, _, png = load_prepared("anatomy", j.image_id, "base")
        label[(j.model, hashlib.sha256(png).hexdigest())] = f"{j.experiment}/anatomy/{j.image_id}/base"
    new = {}
    for rp in sorted((RUN / "calls").glob("*/*/*.json")):
        rec = json.loads(rp.read_text())
        if rec["prompt_sha256"] == want:
            new[(rec["model"], rec["input_sha256"])] = (rp, rec)
    if set(new) != set(label):
        raise SystemExit(f"{len(set(label) - set(new))} calls missing")
    print("archived", archive())
    with open(C.RUNS / "calls" / "calls.jsonl", "a") as log:
        for k, (rp, rec) in new.items():
            dst = C.RUNS / "calls" / rp.relative_to(RUN / "calls")
            if dst.is_file():
                continue
            rec["label"] = label[k]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(rp.with_suffix(".out"), dst.with_suffix(".out"))
            dst.write_text(json.dumps(rec, indent=1, default=str))
            log.write(json.dumps(rec, default=str) + "\n")
    # one ledger for everything that was spent, prompt trials included
    main = C.RUNS / "ledger.jsonl"
    have = {(e["kind"], e["id"], e["t"]) for e in map(json.loads, main.read_text().splitlines())}
    with open(main, "a") as f:
        for d in ("anatomy_prompt_trial", "vein_prompt_trial"):
            for line in (C.ROOT / "runs" / d / "ledger.jsonl").read_text().splitlines():
                e = json.loads(line)
                if (e["kind"], e["id"], e["t"]) not in have:
                    f.write(line + "\n")
    print("adopted", len(new), Ledger().totals())


{"call": call, "adopt": adopt}[sys.argv[1]]()
