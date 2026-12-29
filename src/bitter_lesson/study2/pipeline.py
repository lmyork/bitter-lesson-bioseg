"""The run book (design §16): every step from the frozen selection to the scorecard, website, data release and
preprint, in four phases. Each phase checks that the one before it finished; the phases that spend money need
--yes, and the ledger caps (config.BUDGET_CAP_USD, PROVIDER_CAPS_USD) stop any run that would exceed them.

  A  offline (no calls):   selection frozen; arms; offline checks; simulations; anchors
  B  pilot (~$12):         pre-flight and route/cross-provider check; scoring; calibration (routes, prices,
                           validity, prompt bias); writes the by-eye sheet, then stops for the by-eye check
  C  freeze (no calls):    by-eye check recorded; prereg freeze; git tag; stops until the OSF registration URL
                           is recorded in prereg/OSF.txt (the author registers; nobody else can)
  D  benchmark (~$85):     Experiments 1, 2, 3b, references, second draws, §9.4; scoring (with the JPEG
                           rescore); round trips; anchors; all analyses and figures; website; data release;
                           preprint numbers and PDF

Every step is idempotent: model calls are cached by content, so rerunning a phase after a stop spends nothing
on calls already made."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from . import config as C

PHASE_D_RUNS = ("exp1", "refs", "exp2", "zoom", "separation", "draws2")
PHASE_D_SCORES = PHASE_D_RUNS + ("preflight", "crossprov", "seedcheck")
PREREG = C.ROOT / "prereg"
SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "28_study2.py"  # the code, not the data root
LOG = C.OUT / "pipeline_log.jsonl"


def _log(step: str, **kw) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "step": step, **kw}, default=str) + "\n")
    print(f"[pipeline] {step} {kw if kw else ''}")


def _cli(*args: str) -> None:
    from .__main__ import main
    rc = main(list(args))
    if rc not in (0, None):
        raise SystemExit(f"step failed: {' '.join(args)}")


def _fresh(*args: str) -> None:
    """Run a step in a new process, so files written earlier in this phase (calibrated thresholds, routes,
    prices) are read at import."""
    import sys
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), *args])
    if r.returncode != 0:
        raise SystemExit(f"step failed: {' '.join(args)}")


def _incomplete(experiments) -> dict:
    from .runner import missing_jobs
    return {e: len(m) for e in experiments if (m := missing_jobs(e))}


def status() -> dict:
    s = {
        "selection_frozen": C.SELECTION.is_file(),
        "pilot_scored": all((C.OUT / "scores" / f"{e}.csv").is_file() for e in ("preflight", "crossprov")),
        "calibrated": all((PREREG / f).is_file() for f in ("routes.json", "pilot_prices.json", "validity.json")),
        "eye_check_recorded": (PREREG / "eye_check.md").is_file(),
        "frozen": (PREREG / "MANIFEST.json").is_file(),
        "registered": (PREREG / "OSF.txt").is_file() and (PREREG / "OSF.txt").read_text().strip() != "",
        "benchmark_scored": all((C.OUT / "scores" / f"{e}.csv").is_file() for e in ("exp1", "exp2")),
        "analysed": (C.OUT / "analysis" / "results.json").is_file(),
        "site": (C.ROOT / "site" / "index.html").is_file(),
        "release": (C.ROOT / "release" / "v1" / "MANIFEST.sha256").is_file(),
        "paper": (C.ROOT / "manuscript-study2" / "preprint.pdf").is_file() and not (C.ROOT / "manuscript-study2" /
                                                                                ".simulated").is_file(),
    }
    try:
        from .providers import Ledger
        s["spent_usd"] = round(Ledger().totals()["total"], 2)
    except Exception:  # noqa: BLE001
        s["spent_usd"] = None
    return s


def phase_a(quick: bool = False) -> None:
    if not C.SELECTION.is_file():
        raise SystemExit("freeze the selection first: `select`, review the dry run, then `freeze-selection`")
    _cli("arms")
    _cli("check")
    _cli("illustrative", "prepare")
    _cli("simulate", *(["--quick"] if quick else []))
    _cli("anchors", "exp1", "exp2", "refs", "zoom", "separation", "draws2")
    _log("A done")


def phase_b(yes: bool, env_file: str | None = None) -> None:
    if not C.SELECTION.is_file():
        raise SystemExit("phase A first")
    extra = (["--yes"] if yes else []) + (["--env-file", env_file] if env_file else [])
    _cli("run", "preflight", "crossprov", "seedcheck", *extra)
    if not yes:
        return
    if (inc := _incomplete(("preflight", "crossprov", "seedcheck"))):
        raise SystemExit(f"pilot incomplete {inc}: rerun phase B (cached calls are free)")
    _fresh("score", "preflight", "crossprov", "seedcheck")
    from .calibration import calibrate_files
    res = calibrate_files()                       # routes gate, prices, strict validity calibration
    _fresh("score", "preflight", "crossprov")     # re-score with the calibrated thresholds
    _fresh("calibrate", "--eye")                   # blind eye sample and prompt bias from the re-scored pilot
    _log("B calibrated", routes=res["routes"])
    print("By-eye check: judge every id in output/study2/calibration/eye_check_*.png as 'map' or 'not_map' in "
          "prereg/eye_check.csv, summarise in prereg/eye_check.md, log disagreements, then run phase C.")


def _registered_clean() -> list[str]:
    from .prereg import registered_files
    files = [str(p.relative_to(C.ROOT)) for p in registered_files()] + ["prereg/CHANGELOG.md"]
    r = subprocess.run(["git", "-C", str(C.ROOT), "status", "--porcelain", "--", *files], capture_output=True,
                       text=True)
    return [l for l in r.stdout.splitlines() if l.strip()]


def phase_c(note: str = "") -> None:
    for f in ("routes.json", "pilot_prices.json", "validity.json", "eye_check.md", "eye_check.csv"):
        if not (PREREG / f).is_file():
            raise SystemExit(f"prereg/{f} missing: finish phase B and the by-eye check first")
    from .calibration import eye_agreement
    eye_agreement()                                  # raises unless every id is judged; agreement is reported
    if not (PREREG / "MANIFEST.json").is_file():
        _cli("prereg", "freeze", "--note", note or "v1.1 freeze after pilot calibration")
        _log("C frozen")
    dirty = _registered_clean()
    if dirty:
        raise SystemExit("commit the registered files and prereg/ (including MANIFEST.json) before tagging:\n"
                         + "\n".join(dirty[:20]))
    tag = "study2-v1.1-prereg"
    r = subprocess.run(["git", "-C", str(C.ROOT), "tag", tag], capture_output=True, text=True)
    if r.returncode != 0 and "already exists" not in r.stderr:
        raise SystemExit(f"git tag failed: {r.stderr}")
    if not (PREREG / "OSF.txt").is_file() or not (PREREG / "OSF.txt").read_text().strip():
        raise SystemExit("register on OSF (upload prereg/MANIFEST.json, the design document and the tagged "
                         "commit), then put the registration URL in prereg/OSF.txt and run phase D")


def _gate_d() -> None:
    st = status()
    if not (st["frozen"] and st["registered"]):
        raise SystemExit("phase C first (frozen and registered)")
    from .prereg import verify
    v = verify()
    if not v.get("ok", False):
        raise SystemExit(f"registered workload or files changed without a post-freeze CHANGELOG entry: {v}")


def phase_d(yes: bool, env_file: str | None = None, n_boot: int = C.N_BOOT) -> None:
    _gate_d()
    extra = (["--yes"] if yes else []) + (["--env-file", env_file] if env_file else [])
    _cli("run", *PHASE_D_RUNS, *extra)
    if not yes:
        return
    if (inc := _incomplete(PHASE_D_RUNS)):
        raise SystemExit(f"benchmark incomplete {inc}: rerun phase D (cached calls are free); analysis is blocked")
    _fresh("score", "exp1")                          # the §9.4 models are chosen from Experiment 1's scores
    _cli("illustrative", "plan")
    _cli("illustrative", "run", *extra)
    analyse_all(n_boot)
    _log("D done", spent=status()["spent_usd"])


def analyse_all(n_boot: int = C.N_BOOT, products: bool = True) -> None:
    """Everything from stored outputs (no calls): the same steps `make rescore` runs."""
    _fresh("score", *PHASE_D_SCORES)
    _fresh("score", "exp1", "--jpeg-rescore")
    plan = C.DATA / "illustrative_plan.json"
    if plan.is_file() and "models" in json.loads(plan.read_text()):
        _fresh("illustrative", "score")
    _fresh("roundtrip", "exp1")
    _fresh("anchors", "exp1", "exp2", "refs", "zoom", "separation", "draws2")
    _fresh("analyse", "--n-boot", str(n_boot))
    from . import index, published
    try:                                             # dataset authors' released masks on our images (CHANGELOG 66)
        published.released_masks()
    except (FileNotFoundError, KeyError, OSError) as e:  # needs the source archives; a replay without them keeps
        _log("released masks not rescored (source archives missing); kept the released table", error=str(e))
    index.build()                                    # output/study2/outputs.csv, one row per output
    from .analysis import exploratory
    exploratory.run()                                # exploratory analyses and figures (CHANGELOG 69)
    from . import replaced
    if replaced.ARCHIVE.is_dir():
        replaced.compare()                           # root anatomy with the registered prompt (CHANGELOG 73)
    if products:
        finish()


def finish(simulated: bool = False) -> None:
    """Products from whatever analysis exists: website, data release, preprint numbers and PDF. Simulated
    builds go to separate destinations (site-preview/, main-simulated.pdf) and never touch the release."""
    from . import paper, release, site
    paper.build(simulated=simulated)     # first: the site ships the PDF
    site.build(simulated=simulated)
    if not simulated:
        release.build()
