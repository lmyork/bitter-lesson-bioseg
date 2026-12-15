#!/usr/bin/env python3
"""Stage 3: Run Nano Banana via OpenRouter (or --cache-only offline re-evaluation) and write output/<id>/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bitter_lesson.datasets import get_adapter  # noqa: E402
from bitter_lesson.openrouter_client import OpenRouterImageClient  # noqa: E402
from bitter_lesson.registry import load_registry  # noqa: E402


def parse_arms(arg: str, dataset_id: str) -> set[str]:
    if arg.strip().lower() == "all":
        return {"zero_shot", "two_shot", "tiled"} if dataset_id == "populus_veins" else {"zero_shot", "two_shot"}
    return {x.strip() for x in arg.split(",") if x.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="all", help="Dataset ID, comma-separated IDs, or 'all'")
    ap.add_argument("--model", default=None, help="OpenRouter model ID (default from datasets.xml)")
    ap.add_argument("--arm", default="all", help="zero_shot, two_shot, tiled, or 'all'")
    ap.add_argument("--env-file", type=Path, default=None, help="Optional .env path containing OPENROUTER_API_KEY")
    ap.add_argument("--cache-only", action="store_true", help="Re-decode and score cached outputs offline with zero API calls")
    ap.add_argument("--dry-run", action="store_true", help="Print planned runs without calling OpenRouter")
    ap.add_argument("--force", action="store_true", help="Ignore cached predictions and re-query OpenRouter")
    ap.add_argument("--xml", type=Path, default=ROOT / "datasets.xml", help="Path to datasets.xml")
    args = ap.parse_args()

    reg = load_registry(args.xml)
    model_id = args.model or reg.default_model
    if args.dataset.strip().lower() == "all":
        targets = [d.id for d in reg.datasets]
    else:
        targets = [x.strip() for x in args.dataset.split(",") if x.strip()]
        for did in targets:
            if did not in reg.by_id:
                raise SystemExit(f"Unknown dataset {did!r}. Available: {[d.id for d in reg.datasets]}")

    client = None
    if not args.dry_run:
        client = OpenRouterImageClient(env_file=args.env_file, cache_only=args.cache_only)

    for did in targets:
        ds = reg.by_id[did]
        prep_dir = ROOT / "data" / "prepared" / did
        out_dir = ROOT / "output" / did
        arms = parse_arms(args.arm, did)
        print(f"[03_run] {did} | model={model_id} | arms={sorted(arms)} | cache_only={args.cache_only}")
        summary = get_adapter(did).run_benchmark(
            ds,
            prep_dir=prep_dir,
            out_dir=out_dir,
            client=client,
            model_id=model_id,
            arms=arms,
            force=args.force,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            print("  ->", summary)
        else:
            agg = summary.get("aggregate_zero_shot_all10") or summary.get("aggregate_zero_shot_all") or {}
            print(f"  -> wrote {out_dir / 'results.json'} & metrics_table.csv (cost=${agg.get('total_cost_usd', 0.0):.4f})")


if __name__ == "__main__":
    main()
