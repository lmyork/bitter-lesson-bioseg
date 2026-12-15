#!/usr/bin/env python3
"""Stage 1: Download raw minimal slices / files from upstream repositories defined in datasets.xml."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bitter_lesson.datasets import get_adapter  # noqa: E402
from bitter_lesson.registry import BenchmarkRegistry, load_registry  # noqa: E402


def resolve_targets(reg: BenchmarkRegistry, arg: str) -> list[str]:
    if arg.strip().lower() == "all":
        return [d.id for d in reg.datasets]
    ids = [x.strip() for x in arg.split(",") if x.strip()]
    for did in ids:
        if did not in reg.by_id:
            raise SystemExit(f"Unknown dataset {did!r}. Available: {[d.id for d in reg.datasets]}")
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="all", help="Dataset ID, comma-separated IDs, or 'all'")
    ap.add_argument("--list", action="store_true", help="List datasets registered in datasets.xml and exit")
    ap.add_argument("--dry-run", action="store_true", help="Inspect download plan without fetching files")
    ap.add_argument("--force", action="store_true", help="Overwrite already-downloaded raw files")
    ap.add_argument("--populus-source-dir", type=Path, default=None, help="Local directory containing ORNL Populus scan & GT folders")
    ap.add_argument("--xml", type=Path, default=ROOT / "datasets.xml", help="Path to datasets.xml")
    args = ap.parse_args()

    reg = load_registry(args.xml)
    if args.list:
        for ds in reg.datasets:
            print(f"{ds.order}. {ds.id:18s} | n_test={ds.n_test:2d} | {ds.citation.get('dataset_doi')} | {ds.title}")
        return

    targets = resolve_targets(reg, args.dataset)
    for did in targets:
        ds = reg.by_id[did]
        raw_dir = ROOT / "data" / "raw" / did
        print(f"[01_download] {did} ({ds.source_type}) -> {raw_dir}")
        try:
            res = get_adapter(did).download_raw(
                ds,
                raw_dir=raw_dir,
                dry_run=args.dry_run,
                force=args.force,
                populus_source_dir=args.populus_source_dir if did == "populus_veins" else None,
            )
            print("  ->", json.dumps(res))
        except FileNotFoundError as err:
            print(f"  ! Notice for {did}: {err}", file=sys.stderr)
            if did != "populus_veins" or len(targets) == 1:
                raise SystemExit(1) from err


if __name__ == "__main__":
    main()
