"""Image figures (design §11): Figure 1 (one input and its reference per study), Figure 4 (earliest and current
model per lab on the median image of each study) and Figure 7 (failure modes). Images are shown as sent and as
returned; the reference is painted with the study's palette by the same code that paints perfect answers.
Figures 4 and 7 need real outputs in the call cache and are skipped otherwise."""

from __future__ import annotations

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import config as C
from ..models import BY_TAG, PAIRS_T0_T1

STUDY_LABEL = {s.key: s.title.split(" (")[0] for s in C.STUDIES}


def _selection() -> dict:
    p = C.SELECTION if C.SELECTION.is_file() else C.DATA / "selection_dryrun.json"
    d = json.loads(p.read_text())
    return d["studies"] if "studies" in d else d


def _rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _input_and_reference(study: str, iid: str) -> tuple[np.ndarray, np.ndarray]:
    from ..evaluate import slice_ref
    from ..pool import item_dir, load_prepared
    from ..prepare import Mapping
    from ..roundtrip import default_grid, oracle_bytes
    rec, ref, png = load_prepared(study, iid, "base")
    base_hw = tuple(json.loads((item_dir(study, iid) / "item.json").read_text())["native_hw"])
    m = Mapping.from_dict(rec["mapping"])
    sref = slice_ref(ref, m, base_hw)
    if "boxes" in sref:
        sref = dict(sref, hw=(m.ref_h, m.ref_w))
    inp = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    ref_img = cv2.imdecode(np.frombuffer(oracle_bytes(study, sref, m, default_grid("standard", m.aspect)), np.uint8),
                           cv2.IMREAD_COLOR)
    return inp, ref_img


def overview(path) -> bool:
    """Figure 1: position-1 image of every study and its reference."""
    sel = _selection()
    keys = [s.key for s in C.STUDIES if s.key in sel and sel[s.key]["sequence"]]
    if not keys:
        return False
    fig, axes = plt.subplots(2, len(keys), figsize=(1.75 * len(keys), 3.9), dpi=200)
    for j, k in enumerate(keys):
        for a in axes[:, j]:
            a.axis("off")
        axes[0, j].set_title(STUDY_LABEL[k], fontsize=6.5)
        try:
            inp, ref = _input_and_reference(k, sel[k]["sequence"][0]["image_id"])
        except FileNotFoundError:
            axes[0, j].text(0.5, 0.5, "not prepared", ha="center", va="center", fontsize=6, color="#6b6b6b",
                            transform=axes[0, j].transAxes)
            continue
        axes[0, j].imshow(_rgb(inp))
        axes[1, j].imshow(_rgb(ref))
    axes[0, 0].text(-0.08, 0.5, "input", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right",
                    fontsize=7)
    axes[1, 0].text(-0.08, 0.5, "reference", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right",
                    fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)
    return True


def _output(model: str, study: str, iid: str, arm: str = "base", draw: int = 1) -> np.ndarray | None:
    d = C.RUNS / "calls" / model
    if not d.is_dir():
        return None
    for rp in d.rglob("*.json"):
        rec = json.loads(rp.read_text())
        if rec.get("label", "").endswith(f"/{study}/{iid}/{arm}") and rec.get("draw", 1) == draw \
                and rp.with_suffix(".out").is_file():
            return cv2.imdecode(np.frombuffer(rp.with_suffix(".out").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    return None


def what_changed(e1: pd.DataFrame, e2: pd.DataFrame, path) -> bool:
    """Figure 4: for each study, the image whose mean current-generation score is the median among positions
    1-5; rows: input, reference, then earliest and current model of each lab."""
    if not (len(e1) and len(e2)):
        return False
    from .hypotheses import primary
    a = e1[(e1["draw"] == 1) & (e1["pos"] <= 5)].assign(y=lambda d: primary(d))
    picks = {}
    for k, g in a.groupby("study"):
        m = g.groupby("image_id")["y"].mean().sort_values()
        picks[k] = m.index[len(m) // 2]
    labs = list(PAIRS_T0_T1)
    rows = 2 + 2 * len(labs)
    keys = [s.key for s in C.STUDIES if s.key in picks]
    fig, axes = plt.subplots(rows, len(keys), figsize=(1.45 * len(keys), 1.45 * rows), dpi=170)
    for j, k in enumerate(keys):
        inp, ref = _input_and_reference(k, picks[k])
        tiles = [("input", inp), ("reference", ref)]
        for lab in labs:
            for t in PAIRS_T0_T1[lab]:
                tiles.append((BY_TAG[t].name, _output(t, k, picks[k])))
        for i, (name, img) in enumerate(tiles):
            ax = axes[i, j]
            ax.axis("off")
            if img is not None:
                ax.imshow(_rgb(img))
            if j == 0:
                ax.text(-0.06, 0.5, name, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=5)
        axes[0, j].set_title(STUDY_LABEL[k], fontsize=6)
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)
    return True


def failures(e1: pd.DataFrame, path, per_type: int = 3) -> bool:
    """Figure 7: examples of each failure mode (invalid types, misaligned, invented structure)."""
    if not len(e1):
        return False
    d = e1[e1["draw"] == 1]
    groups = []
    for t in ("photo", "invented", "empty", "refusal"):
        g = d[d.get("invalid_type", pd.Series(dtype=str)) == t].head(per_type)
        if len(g):
            groups.append((t, g))
    if "shift_grid_px" in d:
        g = d[d["shift_grid_px"] > C.TOL_OUT_PX].sort_values("shift_grid_px", ascending=False).head(per_type)
        if len(g):
            groups.append(("misaligned", g))
    tiles = []
    for t, g in groups:
        for r in g.itertuples():
            img = _output(r.model, r.study, r.image_id)
            if img is not None:
                tiles.append((f"{t}: {BY_TAG[r.model].name if r.model in BY_TAG else r.model}, {STUDY_LABEL[r.study]}",
                              img))
    if not tiles:
        return False
    cols = per_type
    rws = int(np.ceil(len(tiles) / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(2.3 * cols, 2.3 * rws), dpi=170, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, img) in zip(axes.flat, tiles):
        ax.imshow(_rgb(img))
        ax.set_title(name, fontsize=5.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)
    return True


def all_gallery(fig_dir=None) -> list[str]:
    fig_dir = fig_dir or (C.OUT / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    if overview(fig_dir / "fig1_overview.png"):
        made.append("fig1_overview.png")
    sc = C.OUT / "scores"
    e1 = pd.read_csv(sc / "exp1.csv", dtype={"image_id": str}) if (sc / "exp1.csv").is_file() else pd.DataFrame()
    e2 = pd.read_csv(sc / "exp2.csv", dtype={"image_id": str}) if (sc / "exp2.csv").is_file() else pd.DataFrame()
    if what_changed(e1, e2, fig_dir / "fig4_what_changed.png"):
        made.append("fig4_what_changed.png")
    if failures(e1, fig_dir / "fig7_failures.png"):
        made.append("fig7_failures.png")
    return made
