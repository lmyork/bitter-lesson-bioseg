"""Every figure of the paper, under the number it has there (CHANGELOG 89). `scripts/28_study2.py figures` writes them
to figures/. The nine charts need only the result tables; the image panels also need the images and raw outputs, and
are skipped without them."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil

import cv2
import numpy as np

from .. import config as C

# number in the paper -> (file the drawing code writes, "chart" | "images")
FIGURES = {
    "figure_1": ("fig1_overview", "images"),
    "figure_2": ("fig0_progress", "chart"),
    "figure_3": ("fig7_failures", "images"),
    "figure_4": ("fig2_heatmap", "chart"),
    "figure_5": ("fig8_beyond", "images"),
    "figure_S1": ("fig3_emergence", "chart"),
    "figure_S2": ("fig3b_paired_change", "chart"),
    "figure_S3": ("fig4_what_changed", "images"),
    "figure_S4": ("fig5b_forest_bhatt", "chart"),
    "figure_S5": ("fig5a_forest_thick", "chart"),
    "figure_S6": ("bench_scorecard", "chart"),
    "figure_S7": ("fig6_zoom_separation", "chart"),
    "figure_S8": ("bench_value", "chart"),
    "figure_S9": ("figS1_beyond_all", "images"),
    "figure_S10": ("figS4_strict_overlap", "images"),
    "figure_S11": ("figS2_preliminary", "images"),
}

# Preliminary study: panel title, data set, image, file suffix of the decoded map (results/preliminary/maps)
PRELIMINARY = (("A   Rosette", "arabidopsis_aled", "aled_07_d37", "inst"), ("B   Wheat", "wheat_gwfss", "gwfss_0200", "cls"),
               ("C   Lesions", "plantseg_disease", "pseg_04_bean", "bin"),
               ("D   Veins", "populus_veins", "C_1_14_18_bot", "vein"), ("E   Cells", "plant_cells", "cell_03", "inst"),
               ("F   Anatomy", "root_anatomy", "root_02_millet_45", "cls"),
               ("G   Soil roots", "roots_prmi", "prmi_05_peanut", "bin"))
DARK = "#152e42"
CLASS_COLOURS = {"wheat_gwfss": (DARK, "#ffbc3b", "#68abef", "#51ae91"),
                 "root_anatomy": (DARK, "#48ae95", "#e06c55", "#4277b4", "#ffc653", "#6ddae4", "#bf699b", "#ffffff", "#e4964b")}


def preliminary(path) -> bool:
    """Preliminary study: input, reference and decoded map for one image of each preliminary data set. The maps were decoded
    from the raw outputs by scripts/03_run_nanobanana.py."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    from ...metrics import render_vivid_instances
    from . import figures  # noqa: F401  (sets the shared chart style, so the fonts match however this is called)
    base = next((p for p in (C.ROOT, C.ROOT / "release" / "benchmark-images-v1")
                 if (p / "preliminary" / "images.csv").is_file()), None)
    if base is None:
        return False
    with open(base / "preliminary" / "images.csv") as f:
        rec = {(r["data_set"], r["image_id"]): r for r in csv.DictReader(f)}
    fig = plt.figure(figsize=(7.1, 5.22))
    for i, (title, ds, iid, kind) in enumerate(PRELIMINARY):
        r = rec[(ds, iid)]
        img = cv2.imread(str(base / r["image"]), cv2.IMREAD_COLOR)[..., ::-1]
        ref = cv2.imread(str(base / r["reference"]), cv2.IMREAD_UNCHANGED)
        out = cv2.imread(str(C.CODE_ROOT / "results" / "preliminary" / "maps" / f"{iid}_{kind}.png"), cv2.IMREAD_UNCHANGED)
        if kind == "vein":                                   # a 460-pixel window around the middle of the veins
            y, x = np.where((ref if ref.ndim == 2 else ref[..., 0]) > 128)
            cy, cx = int(np.median(y)), int(np.median(x))
            img, ref, out = (a[cy - 230:cy + 230, cx - 230:cx + 230] for a in (img, ref, out))
        if kind == "inst":
            ref, out = (render_vivid_instances(a)[..., ::-1] for a in (ref, out))
        elif kind == "cls":
            pal = np.uint8(np.array([to_rgb(c) for c in CLASS_COLOURS[ds]]) * 255)
            ref, out = pal[ref], pal[out]
        row, left = i % 4, (i // 4) * .515
        for j, (a, label) in enumerate(((img, title), (ref, "Reference"), (out, "Zero-shot"))):
            ax = fig.add_axes((left + j * .485 / 3, 1 - (row + 1) / 4, .485 / 3 - .006, .25 - .038))
            ax.imshow(a, cmap="gray", vmin=0, vmax=255, interpolation="antialiased")
            ax.set_axis_off()
            fig.text(left + (j + .5) * .485 / 3, 1 - row / 4 - .008, label, va="top", ha="center", fontsize=8,
                     color=DARK, fontweight="bold" if j == 0 else "normal")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.025)
    plt.close(fig)
    return True


def pixels(path) -> str:
    """Hash of the picture itself, not of the file's metadata."""
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return hashlib.sha256(str(im.shape).encode() + im.tobytes()).hexdigest()


def build() -> dict[str, str]:
    """Draw what can be drawn, copy it to figures/ and say how each compares with the published picture."""
    from . import exploratory
    from .figures import all_figures
    src, dst = C.OUT / "figures", C.ROOT / "figures"
    src.mkdir(parents=True, exist_ok=True)
    dst.mkdir(exist_ok=True)
    for name, _ in FIGURES.values():                         # never pass off an older picture as rebuilt
        (src / f"{name}.png").unlink(missing_ok=True)
    all_figures()
    exploratory.figures()
    preliminary(src / "figS2_preliminary.png")
    f = C.CODE_ROOT / "results" / "study2" / "figures.json"
    want = json.loads(f.read_text()) if f.is_file() else {}
    out = {}
    for n, (name, kind) in FIGURES.items():
        p = src / f"{name}.png"
        if not p.is_file():
            out[n] = "skipped: needs the image archives" if kind == "images" else "NOT MADE"
            (dst / f"{n}.png").unlink(missing_ok=True)
            continue
        shutil.copy(p, dst / f"{n}.png")
        h = pixels(p)
        out[n] = "made" if n not in want else "identical to the paper" if want[n] == h else \
            "made; pixels differ from the paper (expected with other versions of matplotlib or its fonts)"
    return out


def record() -> None:
    """Store the hashes of the published pictures (author, after building the paper)."""
    (C.CODE_ROOT / "results" / "study2" / "figures.json").write_text(json.dumps(
        {n: pixels(C.ROOT / "figures" / f"{n}.png") for n in FIGURES}, indent=1) + "\n")
