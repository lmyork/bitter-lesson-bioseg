#!/usr/bin/env python3
"""Stage 2: Extract, crop, palette-standardize, and write relative manifests for Nano Banana."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bitter_lesson.datasets import get_adapter  # noqa: E402
from bitter_lesson.registry import load_registry  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="all", help="Dataset ID, comma-separated IDs, or 'all'")
    ap.add_argument("--dry-run", action="store_true", help="Inspect preparation plan without modifying files")
    ap.add_argument("--skip-sanity-sheets", action="store_true", help="Skip rendering sanity sheet PNGs")
    ap.add_argument("--xml", type=Path, default=ROOT / "datasets.xml", help="Path to datasets.xml")
    args = ap.parse_args()

    reg = load_registry(args.xml)
    if args.dataset.strip().lower() == "all":
        targets = [d.id for d in reg.datasets]
    else:
        targets = [x.strip() for x in args.dataset.split(",") if x.strip()]
        for did in targets:
            if did not in reg.by_id:
                raise SystemExit(f"Unknown dataset {did!r}. Available: {[d.id for d in reg.datasets]}")

    for did in targets:
        ds = reg.by_id[did]
        raw_dir = ROOT / "data" / "raw" / did
        prep_dir = ROOT / "data" / "prepared" / did
        fig_dir = ROOT / "output" / "figures" / did
        print(f"[02_prepare] {did} -> {prep_dir}")
        res = get_adapter(did).prepare_inputs(
            ds,
            raw_dir=raw_dir,
            prep_dir=prep_dir,
            figures_dir=fig_dir,
            dry_run=args.dry_run,
            skip_sanity_sheet=args.skip_sanity_sheets,
        )
        print("  ->", json.dumps(res))


if __name__ == "__main__":
    main()
