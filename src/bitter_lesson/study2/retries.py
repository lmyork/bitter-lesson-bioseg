"""Retries after the freeze (CHANGELOG 61). A failed call can be superseded: its record is moved out of the call
cache to runs/study2/superseded_calls/ (kept, never deleted) and the reason is logged in runs/study2/retries.jsonl,
so the next run makes the call again under the same cache key. The tracking file (outputs.csv) marks every
retried output with the first attempt's error and the reason, so a retried result is never silent."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from . import config as C

LOG = C.RUNS / "retries.jsonl"
ARCHIVE = C.RUNS / "superseded_calls"


def failed_records(experiments: tuple[str, ...] | None = None) -> list[Path]:
    from .release import parse_label
    out = []
    for rp in sorted((C.RUNS / "calls").glob("*/*/*.json")):
        rec = json.loads(rp.read_text())
        if rec.get("ok"):
            continue
        exp = parse_label(rec.get("label", ""))[0]
        if experiments is None or exp in experiments:
            out.append(rp)
    return out


def supersede(rp: Path, reason: str, changelog: int) -> dict:
    rec = json.loads(rp.read_text())
    dst = ARCHIVE / rp.relative_to(C.RUNS / "calls")
    dst.parent.mkdir(parents=True, exist_ok=True)
    rp.replace(dst)
    entry = {"cache_key": rec.get("cache_key"), "model": rec.get("model"), "label": rec.get("label"),
             "previous_error": str(rec.get("error"))[:300], "previous_record": str(dst.relative_to(C.ROOT)),
             "reason": reason, "changelog": changelog, "t": dt.datetime.now(dt.timezone.utc).isoformat()}
    with open(LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def log() -> dict[str, dict]:
    """Latest retry entry per cache key."""
    if not LOG.is_file():
        return {}
    out = {}
    for line in LOG.read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            out[e["cache_key"]] = e
    return out
