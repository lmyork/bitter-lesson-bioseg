"""Pre-registration record: SHA-256 of every pre-registered file, and the change log.

prereg/MANIFEST.json      written by `python -m bitter_lesson.study2 prereg freeze`
prereg/CHANGELOG.md       append-only; every change to a registered file after the freeze is logged here
`prereg verify` recomputes the hashes and lists any file that changed without a log entry naming it."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

from . import config as C

REGISTERED_GLOBS = [
    "src/bitter_lesson/study2/**/*.py",
    "tests/study2/**/*.py",
    "docs/study-design-v1.1.md",
    "audit/independence/units.py",
    "audit/independence/*_units.csv",
    "audit/independence/plantseg_Metadata.csv",
    "prereg/routes.json",          # pilot calibration results (calibration.py)
    "prereg/pilot_prices.json",
    "prereg/validity.json",
    "prereg/eye_check.md",         # the by-eye validity check and its labels
    "prereg/eye_check.csv",
    "prereg/eye_check_dev.csv",    # development round of the by-eye check (CHANGELOG 51-52)
    "reproduce/*",                 # run book and environment lock
    "Makefile",
    "scripts/28_study2.py",
    "pyproject.toml",
]


def registered_files() -> list[Path]:
    out = set()
    for g in REGISTERED_GLOBS:
        out.update(p for p in C.ROOT.glob(g) if p.is_file() and "__pycache__" not in p.parts)
    return sorted(out)


def code_manifest() -> dict[str, str]:
    return {str(p.relative_to(C.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in registered_files()}


def freeze(note: str = "") -> Path:
    from .prompts import all_prompts
    C.PREREG.mkdir(parents=True, exist_ok=True)
    doc = {"design": "docs/study-design-v1.1.md", "version": "1.1",
           "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "note": note,
           "files": code_manifest(), "prompts": {k: {"sha256": v["sha256"], "version": v["version"]}
                                                 for k, v in all_prompts().items()}}
    from .illustrative import all_prompts as illustrative_prompts
    doc["illustrative_prompts"] = {k: v["sha256"] for k, v in illustrative_prompts().items()}
    log = C.PREREG / "CHANGELOG.md"
    if log.is_file():  # entries after this number are deviations (listed in the supplement)
        import re
        doc["changelog_entries"] = max((int(i) for i in re.findall(r"^(\d+)\. \*\*", log.read_text(), re.M)),
                                       default=0)
    if C.SELECTION.is_file():
        doc["selection_sha256"] = hashlib.sha256(C.SELECTION.read_bytes()).hexdigest()
        doc["jobs_sha256"], doc["inputs"] = job_and_input_hashes()
    import subprocess
    r = subprocess.run(["git", "-C", str(C.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    doc["git_commit"] = r.stdout.strip() if r.returncode == 0 else None
    p = C.PREREG / "MANIFEST.json"
    p.write_text(json.dumps(doc, indent=1))
    return p


def job_and_input_hashes() -> tuple[dict, dict]:
    """The registered workload: SHA-256 of each experiment's job list, and of every prepared input and reference
    (from item.json) that any job uses. A run or analysis on a different workload is detected by verify()."""
    from .runner import EXPERIMENTS, jobs_for
    from .selector import load_selection
    sel = load_selection()
    jobs, inputs = {}, {}
    for e in EXPERIMENTS:
        try:
            J = jobs_for(e, sel)
        except (KeyError, ValueError, FileNotFoundError):
            continue
        jobs[e] = hashlib.sha256("\n".join(sorted(f"{j.study}|{j.image_id}|{j.arm}|{j.model}|{j.draw}"
                                                   for j in J)).encode()).hexdigest()
        for j in J:
            k = f"{j.study}/{j.image_id}/{j.arm}"
            if k not in inputs:
                ip = C.PREPARED / j.study / _safe_id(j.image_id) / j.arm / "item.json"
                if ip.is_file():
                    rec = json.loads(ip.read_text())
                    inputs[k] = {"input": rec.get("input_sha256"), "ref": rec.get("ref_sha256")}
    return jobs, inputs


def _safe_id(iid: str) -> str:
    from .pool import safe
    return safe(iid)


def post_freeze_log(frozen_doc: dict) -> str:
    """CHANGELOG text of the entries after the freeze (numbered above changelog_entries)."""
    log = (C.PREREG / "CHANGELOG.md").read_text() if (C.PREREG / "CHANGELOG.md").is_file() else ""
    n = frozen_doc.get("changelog_entries")
    if n is None:
        return log
    parts = re.split(r"(?m)^(?=\d+\. \*\*)", log)
    return "".join(p for p in parts if (m := re.match(r"(\d+)\. ", p)) and int(m.group(1)) > int(n))


def verify() -> dict:
    """Changed or added registered files, and those without a post-freeze CHANGELOG entry naming them (by
    relative path or file name). Also checks the frozen selection and workload."""
    p = C.PREREG / "MANIFEST.json"
    if not p.is_file():
        return {"status": "not frozen"}
    doc = json.loads(p.read_text())
    frozen = doc["files"]
    now = code_manifest()
    tokens = set(re.findall(r"`([^`]+)`", post_freeze_log(doc)))
    names = tokens | {t.split(":")[0].strip() for t in tokens}

    def logged(k: str) -> bool:
        return k in names or Path(k).name in names or any(k.endswith("/" + t) for t in names if "/" in t)
    changed = sorted(k for k in frozen if now.get(k) != frozen[k])
    added = sorted(k for k in now if k not in frozen)
    out = {"changed": changed, "added": added, "unlogged": [k for k in changed + added if not logged(k)]}
    if "selection_sha256" in doc:
        cur = hashlib.sha256(C.SELECTION.read_bytes()).hexdigest() if C.SELECTION.is_file() else None
        out["selection_changed"] = cur != doc["selection_sha256"]
    if "jobs_sha256" in doc:
        jobs, inputs = job_and_input_hashes()
        out["jobs_changed"] = sorted(e for e in doc["jobs_sha256"] if jobs.get(e) != doc["jobs_sha256"][e])
        out["inputs_changed"] = sorted(k for k in doc["inputs"] if inputs.get(k) != doc["inputs"][k])
    out["ok"] = not (out["unlogged"] or out.get("selection_changed") or out.get("jobs_changed")
                     or out.get("inputs_changed"))
    return out
