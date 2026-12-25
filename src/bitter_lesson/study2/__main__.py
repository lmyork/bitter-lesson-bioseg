"""Command line for Study 2. Run with the project venv and -I when source data are involved:

  .venv/bin/python -I -m bitter_lesson.study2 <command> [options]       (PYTHONPATH=src)

Stages, in order (no step before `run` spends money):
  pools     build eligible pools (downloads source files into data/study2/cache)
  select    balanced draw for every study; dry-run report; near-duplicate pairs
  freeze-selection   write data/study2/selection_v1.1.json
  arms      build zoom, noise and stretch inputs for the frozen parents
  check     offline checks: native round trips must score 1; crops contact sheet
  prereg    freeze | verify the code manifest
  plan      list jobs and estimated cost of experiments
  run       call the models (requires keys; spends money; asks for --yes)
  score     score an experiment from the call cache
  roundtrip per-model round-trip references for scored images
  anchors   per-image floors and ceilings for the benchmark scorecard (§7.4; no model calls)
  analyse   all confirmatory tests, sensitivity analyses and figures
  simulate  H1 size, H3 inflation, 3b power, and the whole analysis on simulated outputs
  illustrative prepare | plan | run | score   §9.4 examples (after Experiment 1; run spends money)
  index     output/study2/outputs.csv: one row per model output (ids, call metadata, file, validity, scores)
  calibrate pilot calibration: routes, pilot prices, validity thresholds, by-eye sheet, prompt bias (§6.2)
  pipeline  status | A | B | C | D | finish   the run book (design §16); B and D spend money with --yes
  exploratory | replaced   exploratory analyses; root anatomy with the registered prompt
  figures   every figure of the paper into figures/, numbered as in the paper
  site | release | paper   website, data release, preprint from the analysis outputs (--simulated for a preview)
"""

from __future__ import annotations

import argparse
import json
import sys

from . import config as C


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bitter_lesson.study2", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pools")
    p.add_argument("studies", nargs="*", default=[s.key for s in C.STUDIES])
    p.add_argument("--limit-units", type=int)
    p.add_argument("--allow-demo", action="store_true", help="AGAR: use the public demo as the pool (now the registered default, config.AGAR_USE_DEMO; CHANGELOG 44)")
    p.add_argument("--used-only", action="store_true", help="only rebuild the used-unit (development) pools")
    p = sub.add_parser("select")
    p.add_argument("studies", nargs="*", default=[s.key for s in C.STUDIES])
    sub.add_parser("freeze-selection")
    sub.add_parser("arms")
    p = sub.add_parser("check")
    p.add_argument("studies", nargs="*", default=[s.key for s in C.STUDIES])
    p = sub.add_parser("prereg")
    p.add_argument("action", choices=["freeze", "verify", "list"])
    p.add_argument("--note", default="")
    p = sub.add_parser("plan")
    p.add_argument("experiments", nargs="+")
    p = sub.add_parser("run")
    p.add_argument("experiments", nargs="+")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--env-file")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--models", nargs="*", help="only these model tags (e.g. scoring one new model)")
    p = sub.add_parser("score")
    p.add_argument("experiments", nargs="+")
    p.add_argument("--jpeg-rescore", action="store_true")
    p = sub.add_parser("roundtrip")
    p.add_argument("experiment")
    p = sub.add_parser("anchors")
    p.add_argument("experiments", nargs="+")
    p = sub.add_parser("analyse")
    p.add_argument("--n-boot", type=int, default=C.N_BOOT)
    p = sub.add_parser("simulate")
    p.add_argument("--quick", action="store_true")
    p = sub.add_parser("illustrative")
    p.add_argument("action", choices=["prepare", "plan", "run", "score"])
    p.add_argument("--env-file")
    p.add_argument("--yes", action="store_true")
    sub.add_parser("index")
    p = sub.add_parser("calibrate")
    p.add_argument("--eye", action="store_true", help="step 2: eye sample and prompt bias (after re-scoring)")
    p.add_argument("--agreement", action="store_true", help="check the recorded by-eye labels (gate)")
    p = sub.add_parser("pipeline")
    p.add_argument("phase", choices=["status", "A", "B", "C", "D", "rescore", "finish"])
    p.add_argument("--yes", action="store_true")
    p.add_argument("--env-file")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--simulated", action="store_true")
    p.add_argument("--note", default="")
    sub.add_parser("exploratory")
    sub.add_parser("replaced")
    sub.add_parser("figures")
    for name in ("site", "release", "paper"):
        p = sub.add_parser(name)
        p.add_argument("--simulated", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "pools":
        from .pool import build, build_used
        for s in a.studies:
            if a.used_only:
                build_used(s, allow_demo=a.allow_demo)
            else:
                build(s, a.limit_units, allow_demo=a.allow_demo)
    elif a.cmd == "select":
        from .pool import read_pool
        from .selector import draw, near_duplicates
        out = {}
        for s in a.studies:
            d = draw(s, read_pool(s), used_rows=read_pool(s, used=True))
            ids = [r["image_id"] for r in d["sequence"] + d["reserves"]]
            d["near_duplicates"] = near_duplicates(s, ids) if s != "colonies" else []
            out[s] = d
            print(f"[{s}] dev {[(r['image_id'], r.get('aspect')) for r in d['dev']]} "
                  f"({'used' if d['dev'] and d['dev'][0].get('used') else 'pool'})")
            print(f"[{s}] pool {d['pool_n']}  drawn {len(d['sequence'])}  shortfall {d['shortfall']}  "
                  f"zoom {d['zoom_parents']}  sep {d['separation_parents']}  near-dups {len(d['near_duplicates'])}")
            for n in ("5", "10", "20"):
                b = d["balance"][n]
                print(f"   first {n:>2}: strata {b['strata']}  cells {b['cells']}")
        from .selector import cover_aspects
        added = cover_aspects(out, {s: read_pool(s, used=True) for s in out}, {s: read_pool(s) for s in out})
        for k, asp, iid, was_used in added:
            print(f"[{k}] extra development unit for aspect {asp}: {iid} ({'used' if was_used else 'undrawn pool'})")
        C.DATA.mkdir(parents=True, exist_ok=True)
        (C.DATA / "selection_dryrun.json").write_text(json.dumps(out, indent=1, default=str))
        print(f"dry run -> {C.DATA / 'selection_dryrun.json'} (review near-duplicates, then freeze-selection)")
    elif a.cmd == "freeze-selection":
        from .pool import prepare_selected
        from .selector import freeze
        dry = json.loads((C.DATA / "selection_dryrun.json").read_text())
        for s, d in dry.items():
            prepare_selected(s, [r["image_id"] for r in d["sequence"] + d["dev"] + d["reserves"]])
        freeze(dry)
        print(f"frozen -> {C.SELECTION}")
    elif a.cmd == "arms":
        from .runner import prepare_arms
        prepare_arms()
    elif a.cmd == "check":
        from .checks import offline_checks
        offline_checks(a.studies)
    elif a.cmd == "prereg":
        from .prereg import code_manifest, freeze, verify
        if a.action == "freeze":
            print(f"frozen -> {freeze(a.note)}")
        elif a.action == "verify":
            print(json.dumps(verify(), indent=1))
        else:
            print(json.dumps(code_manifest(), indent=1))
    elif a.cmd == "plan":
        from .runner import estimate_cost, jobs_for
        tot = 0.0
        for e in a.experiments:
            j = jobs_for(e)
            c = estimate_cost(j)
            tot += c
            print(f"{e:12s} {len(j):5d} calls  ${c:7.2f}")
        print(f"{'total':12s}        ${tot:7.2f}")
    elif a.cmd == "run":
        from pathlib import Path
        from .providers import Client, Ledger, load_keys
        from .runner import estimate_cost, jobs_for, run
        cost = sum(estimate_cost([j for j in jobs_for(e) if not a.models or j.model in a.models]) for e in a.experiments)
        print(f"about to run {a.experiments}: estimated ${cost:.2f}")
        if not a.yes:
            print("add --yes to spend money")
            return 1
        keys = load_keys(Path(a.env_file) if a.env_file else None)
        st = run(a.experiments, Client(keys, Ledger()), workers=a.workers, models=a.models)
        if st["stopped"]:
            print("run stopped by the ledger cap: rerun after resolving; analysis is blocked until jobs are complete")
            return 1
    elif a.cmd == "score":
        from .providers import Client, Ledger
        from .runner import score_experiment
        for e in a.experiments:
            rows = score_experiment(e, Client({}, Ledger(), dry=True), jpeg_rescore=a.jpeg_rescore)
            print(f"{e}: {len(rows)} rows scored")
    elif a.cmd == "roundtrip":
        from .checks import model_roundtrips
        model_roundtrips(a.experiment)
    elif a.cmd == "anchors":
        from .benchmark import build_anchors
        for e in a.experiments:
            df = build_anchors(e)
            print(f"{e}: {len(df)} images -> {C.OUT / 'anchors' / (e + '.csv')}")
    elif a.cmd == "analyse":
        from .analysis.figures import all_figures
        from .analysis.hypotheses import run_all
        res = run_all(a.n_boot)
        print(json.dumps({k: v for k, v in res.items() if k.startswith("family")}, indent=1, default=str)[:4000])
        print(all_figures())
    elif a.cmd == "simulate":
        from .checks import simulations
        simulations(quick=a.quick)
    elif a.cmd == "illustrative":
        return illustrative_cmd(a)
    elif a.cmd == "index":
        from . import index
        d = index.build()
        print(f"output/study2/outputs.csv: {len(d)} rows")
    elif a.cmd == "calibrate":
        from . import calibration as CAL
        res = CAL.eye_and_bias() if a.eye else (CAL.eye_agreement() if a.agreement else CAL.calibrate_files())
        print(json.dumps(res, indent=1, default=str)[:4000])
    elif a.cmd == "pipeline":
        from . import pipeline as P
        if a.phase == "status":
            print(json.dumps(P.status(), indent=1))
        elif a.phase == "A":
            P.phase_a(quick=a.quick)
        elif a.phase == "B":
            P.phase_b(a.yes, a.env_file)
        elif a.phase == "C":
            P.phase_c(a.note)
        elif a.phase == "D":
            P.phase_d(a.yes, a.env_file)
        elif a.phase == "rescore":
            P.analyse_all(products=False)
        else:
            P.finish(simulated=a.simulated)
    elif a.cmd == "exploratory":
        from .analysis import exploratory
        exploratory.run()
    elif a.cmd == "replaced":
        from . import replaced
        replaced.compare()
    elif a.cmd == "figures":
        from .analysis.paper_figures import build
        for name, state in build().items():
            print(f"{name:14s} {state}")
    elif a.cmd == "site":
        from .site import build
        print(build(simulated=a.simulated))
    elif a.cmd == "release":
        from .release import build
        print(build())
    elif a.cmd == "paper":
        from .paper import build
        print(build(simulated=a.simulated))
    return 0


def illustrative_cmd(a) -> int:
    """§9.4: prepare the colony plates, then (after Experiment 1 is scored) choose the models, plan, run
    and score. The plan file records the images, the example plate, the models and the prompts."""
    import csv
    from pathlib import Path
    from . import illustrative as IL
    from .models import BY_TAG
    from .providers import Client, Ledger, load_keys
    from .selector import load_selection
    plan_p = C.DATA / "illustrative_plan.json"
    if a.action == "prepare":
        colony = IL.prepare_colony_plates()
        plan = {"colony": colony, "prompts": IL.all_prompts()}
        plan_p.write_text(json.dumps(plan, indent=1))
        print(f"-> {plan_p}")
        return 0
    plan = json.loads(plan_p.read_text())
    if "models" not in plan:
        exp1 = C.OUT / "scores" / "exp1.csv"
        if not exp1.is_file():
            print("score Experiment 1 first: the models are chosen from its stage-1 index")
            return 1
        with open(exp1) as f:
            plan["models"] = IL.choose_models(list(csv.DictReader(f)))
        plan_p.write_text(json.dumps(plan, indent=1))
    sel = load_selection()
    J = IL.jobs(sel, plan["models"], plan["colony"])
    J += IL.chosen_jobs(plan["models"])
    cost = sum(BY_TAG[j["model"]].price for j in J)
    print(f"illustrative: models {plan['models']}; {len(J)} calls (cached calls are free); estimated <= ${cost:.2f}")
    if a.action == "plan":
        return 0
    if a.action == "run":
        if not a.yes:
            print("add --yes to spend money")
            return 1
        client = Client(load_keys(Path(a.env_file) if a.env_file else None), Ledger())
        for j in J:
            IL.call(j, client, plan["colony"])
        print(f"spent ${client.ledger.totals()['total']:.2f} in total on the ledger")
        return 0
    from .runner import write_rows
    rows = IL.score_all(Client({}, Ledger(), dry=True), plan["models"], plan["colony"], sel)
    out = C.OUT / "scores" / "illustrative.csv"
    write_rows(out, rows)
    print(f"{len(rows)} rows -> {out}")
    rows = IL.score_all(Client({}, Ledger(), dry=True), plan["models"], plan["colony"], sel,
                        IL.chosen_jobs(plan["models"]))
    if rows:
        write_rows(C.OUT / "scores" / "illustrative_chosen.csv", rows)
        print(f"{len(rows)} rows for the chosen examples")
    return 0


if __name__ == "__main__":
    sys.exit(main())
