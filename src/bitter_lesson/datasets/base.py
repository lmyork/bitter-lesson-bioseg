"""Shared adapter interface and helper utilities for all 7 benchmark datasets."""

from __future__ import annotations

import csv
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..openrouter_client import OpenRouterImageClient
from ..registry import DatasetSpec


def load_manifest(prep_dir: Path) -> dict[str, Any]:
    mpath = prep_dir / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(
            f"Prepared manifest not found at {mpath}. Run scripts/02_prepare_nanobanana.py first."
        )
    return json.loads(mpath.read_text(encoding="utf-8"))


def save_manifest(prep_dir: Path, payload: dict[str, Any]) -> Path:
    mpath = prep_dir / "manifest.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return mpath


def resolve_rel_path(prep_dir: Path, raw_or_rel: str) -> Path:
    p = Path(raw_or_rel)
    return p if p.is_absolute() else (prep_dir / p).resolve()


def select_lowest_and_median(rows: list[dict[str, Any]], score_key: str) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda r: float(r["metrics"][score_key]))
    picked: list[dict[str, Any]] = []
    for cand in (ordered[0], ordered[1], ordered[len(ordered) // 2]):
        if cand not in picked:
            picked.append(cand)
    return picked


def write_sanity_sheet(
    records: list[dict[str, Any]],
    prep_dir: Path,
    out_path: Path,
    title: str,
    subtitle_fn: Any,
    img_key: str = "image_path",
    vis_key: str = "mask_vis_path",
) -> Path:
    test_recs = [r for r in records if r["role"] == "test"]
    ex_recs = [r for r in records if r["role"] == "exemplar"]
    ordered = test_recs + ex_recs
    n_rows = max(1, (len(ordered) + 1) // 2)
    fig, axes = plt.subplots(n_rows, 4, figsize=(15, 3.3 * n_rows + 1.0), dpi=130)
    if n_rows == 1:
        axes = axes[None, :]
    fig.patch.set_facecolor("#0f1116")

    for i, rec in enumerate(ordered):
        r = i // 2
        c0 = (i % 2) * 2
        img_p = resolve_rel_path(prep_dir, rec[img_key])
        vis_p = resolve_rel_path(prep_dir, rec[vis_key])
        img_rgb = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
        vis_rgb = cv2.cvtColor(cv2.imread(str(vis_p)), cv2.COLOR_BGR2RGB)

        ax_img = axes[r, c0]
        ax_msk = axes[r, c0 + 1]
        ax_img.imshow(img_rgb)
        ax_msk.imshow(vis_rgb)

        tag = "TRAIN EX" if rec["role"] == "exemplar" else f"TEST #{i + 1}"
        t_left, t_right = subtitle_fn(rec, tag)
        ax_img.set_title(t_left, color="#f1f5f9", fontsize=8.8, fontweight="bold", pad=4)
        ax_msk.set_title(t_right, color="#cbd5e1", fontsize=8.3, pad=4)
        for ax in (ax_img, ax_msk):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#facc15" if rec["role"] == "exemplar" else "#334155")
                sp.set_linewidth(1.5 if rec["role"] == "exemplar" else 0.8)

    for j in range(len(ordered), n_rows * 2):
        r = j // 2
        c0 = (j % 2) * 2
        axes[r, c0].axis("off")
        axes[r, c0 + 1].axis("off")

    fig.suptitle(title, color="#f8fafc", fontsize=11.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.968])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def baselines_to_dict(spec: DatasetSpec) -> dict[str, Any]:
    return {b.id: {"label": b.label, **b.metrics} for b in spec.published_baselines}


def palette_bgr_from_spec(spec: DatasetSpec) -> np.ndarray:
    return np.array([c.bgr for c in spec.palette], dtype=np.int32)


class DatasetAdapter(ABC):
    """Uniform lifecycle interface implemented by every benchmark dataset module."""

    @abstractmethod
    def download_raw(
        self,
        spec: DatasetSpec,
        raw_dir: Path,
        dry_run: bool = False,
        force: bool = False,
        populus_source_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Download minimal required upstream files into data/raw/<id>/."""

    @abstractmethod
    def prepare_inputs(
        self,
        spec: DatasetSpec,
        raw_dir: Path,
        prep_dir: Path,
        figures_dir: Path,
        dry_run: bool = False,
        skip_sanity_sheet: bool = False,
    ) -> dict[str, Any]:
        """Extract/crop/standardize Nano Banana inputs + GT masks into data/prepared/<id>/."""

    @abstractmethod
    def run_benchmark(
        self,
        spec: DatasetSpec,
        prep_dir: Path,
        out_dir: Path,
        client: OpenRouterImageClient | None,
        model_id: str,
        arms: set[str],
        force: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Run inference (or --cache-only evaluation) and write results.json + metrics_table.csv."""
