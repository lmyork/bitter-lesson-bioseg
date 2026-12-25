"""Image figures (design §11): Figure 1 (a typical result of the best model per study), Figure 4 (earliest and current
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
from .figures import COL_W, INK, INK2, TEXT_W, save  # noqa: F401

STUDY_LABEL = {s.key: s.title.split(" (")[0] for s in C.STUDIES}


def _selection() -> dict:
    p = C.SELECTION if C.SELECTION.is_file() else C.DATA / "selection_dryrun.json"
    d = json.loads(p.read_text())
    return d["studies"] if "studies" in d else d


def _rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


UNSCORED = (110, 110, 110)           # grey over the part of a reference nobody annotated


def _input_and_reference(study: str, iid: str, mark_unscored: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The picture as sent and its painted reference. Where the source annotated only part of a picture (leaf veins),
    the rest of the reference is grey: it is not scored."""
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
    if mark_unscored and "roi" in sref:
        area = _content(ref_img, rec["mapping"])  # a view: painting it changes ref_img
        roi = cv2.resize((np.asarray(sref["roi"]) > 0).astype(np.uint8), area.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT)
        area[roi == 0] = UNSCORED
    return inp, ref_img


def _short(key: str) -> str:
    """Study label broken over two lines for narrow columns."""
    return STUDY_LABEL[key].replace(" ", "\n", 1)


OVERVIEW_MODEL = "nb3"               # highest overall skill
METRIC = {"wheat": "mIoU", "rosettes": "SBD", "cells": "F1", "lesions": "IoU", "anatomy": "mIoU", "prmi": "IoU",
          "veins": "IoU", "colonies": "F1", "scs": "IoU", "fungal": "IoU"}


def overview(path, e1: pd.DataFrame) -> bool:
    """Figure 1: photo, reference and the best model's output for every study, five studies to a row, ordered by the
    model's mean skill. The image is its typical one: the fifth best of its ten by score (first draws)."""
    d = _skills(e1)
    if d is None:
        return False
    d = d[(d["model"] == OVERVIEW_MODEL) & (d["draw"] == 1)]
    order = d.groupby("study")["skill"].mean().sort_values(ascending=False).index
    nc, rows, h, tg, head, foot = 5, ("photo", "correct answer", BY_TAG[OVERVIEW_MODEL].name), 1.05, 0.04, 0.24, 0.22
    x0, gap = 0.2, 0.06
    w, bh = (TEXT_W - x0 - gap * (nc - 1)) / nc, head + 3 * h + 2 * tg + foot
    H = bh * 2
    fig = plt.figure(figsize=(TEXT_W, H))
    for n, k in enumerate(order):
        r, c = divmod(n, nc)
        g = d[d["study"] == k].sort_values(["score", "image_id"], ascending=False)
        row = g.iloc[4]
        x, top = x0 + c * (w + gap), H - r * bh
        m = _mapping(k, row["image_id"])
        inp, ref = _input_and_reference(k, row["image_id"])
        fig.text((x + w / 2) / TEXT_W, (top - 0.12) / H, STUDY_LABEL[k], ha="center", va="center", fontsize=8.5,
                 fontweight="bold")
        for i, img in enumerate((inp, ref, _output(OVERVIEW_MODEL, k, row["image_id"]))):
            y = top - head - (i + 1) * h - i * tg
            if c == 0:
                fig.text(0.08 / TEXT_W, (y + h / 2) / H, rows[i], rotation=90, ha="center", va="center", fontsize=8)
            if img is None:
                return False
            ax = fig.add_axes((x / TEXT_W, y / H, w / TEXT_W, h / H))
            ax.axis("off")
            ax.imshow(_rgb(_content(img, m)), interpolation="antialiased")
        fig.text((x + w / 2) / TEXT_W, (top - head - 3 * h - 2 * tg - 0.09) / H, f"{METRIC[k]} {row['score']:.2f}",
                 ha="center", va="center", fontsize=8, color=INK2)
    save(fig, path)
    return True


def _mapping(study: str, iid: str) -> dict:
    from ..pool import item_dir
    return json.loads((item_dir(study, iid) / "item.json").read_text())["mapping"]


def _skills(e1: pd.DataFrame) -> pd.DataFrame | None:
    """Experiment 1 with the score as decoded and its skill, per output."""
    f = C.OUT / "outputs.csv"
    if not (len(e1) and f.is_file()):
        return None
    o = pd.read_csv(f, dtype={"image_id": str}, low_memory=False)
    o = o[(o["experiment"] == "exp1") & (o["arm"] == "base")]
    return o[["model", "study", "image_id", "draw"]].assign(score=o["primary_decoded"], skill=o["skill_decoded"])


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


def _wrap(name: str, width: int = 13) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(name, width))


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
    fig, axes = plt.subplots(rows, len(keys), figsize=(TEXT_W, 8.6),
                             gridspec_kw={"left": 0.135, "right": 0.998, "top": 0.955, "bottom": 0.002,
                                          "wspace": 0.04, "hspace": 0.04})
    for j, k in enumerate(keys):
        inp, ref = _input_and_reference(k, picks[k])
        tiles = [("input", inp), ("reference", ref)]
        for lab in labs:
            for t in PAIRS_T0_T1[lab]:
                tiles.append((_wrap(BY_TAG[t].name), _output(t, k, picks[k])))
        for i, (name, img) in enumerate(tiles):
            ax = axes[i, j]
            ax.axis("off")
            if img is not None:
                ax.imshow(_rgb(img))
            if j == 0:
                ax.text(-0.06, 0.5, name, transform=ax.transAxes, va="center", ha="right", fontsize=7.5)
        bb = axes[0, j].get_subplotspec().get_position(fig)
        fig.text((bb.x0 + bb.x1) / 2, 0.962, _short(k), fontsize=7.5, ha="center", va="bottom")
    save(fig, path, 250)
    return True


# Figure 7 examples (CHANGELOG 70), picked by eye so that each shows its failure plainly; the first outputs the
# validity rule had flagged included shaded label maps it had misread. (experiment, model, study, image, title, note)
FAILURES = (
    ("exp2", "qwen1", "wheat", "Arvalis/ARVALIS_ (10).png", "Photo returned", "almost unchanged; one blue line added"),
    ("exp2", "nb1", "lesions", "banana_anthracnose_Google_0227.jpg", "Photo painted on", "colour added, background kept"),
    ("exp2", "kontext", "cells", "fsq_0054", "Scene invented", "none of these cells are in the photo"),
    ("exp1", "muse2", "lesions", "wheat_head_scab_Baidu_0185.jpg", "Nothing drawn", "diseased heads missed, map left black"),
    ("exp2", "kontext", "scs", "SCS_SHD_019", "Wrong colour", "rows found, but green instead of magenta"),
    ("exp1", "mai27", "scs", "SCS_SHD_019", "Shifted", "right shapes, moved up; white: true outline"),
)


def _panel_rows(fig_w: float, blocks: list[dict], tile_max: float, path, heads: tuple[str, ...], dpi: int = 300) -> None:
    """Blocks two to a row; each a title, up to three tiles under column heads, and a key or note below."""
    gap, tg = 0.22, 0.05
    bw = (fig_w - gap) / 2
    tw = (bw - 2 * tg) / 3
    rows = [blocks[i:i + 2] for i in range(0, len(blocks), 2)]
    title_h, line_h, head_h = 0.2, 0.15, 0.17

    def key_lines(b):
        """Greedy layout of the colour key into lines of (x, colour, text)."""
        lines, x = [[]], 0.0
        for n, c in b.get("key", ()):
            w = 0.14 + 0.058 * len(n) + 0.1
            if x + w > bw and lines[-1]:
                lines.append([])
                x = 0.0
            lines[-1].append((x, c, n))
            x += w
        return lines if b.get("key") else []

    def tile_h(b):
        return min(tile_max, max(im.shape[0] / im.shape[1] for im in b["tiles"] if im is not None) * tw)

    hs = [title_h + max(tile_h(b) for b in r) + 0.05 + line_h * max(max(len(key_lines(b)), 1) for b in r) + 0.1
          for r in rows]
    H = head_h + sum(hs)
    fig = plt.figure(figsize=(fig_w, H))
    y = H
    for i in (0, 1):
        for c, n in enumerate(heads):
            fig.text((i * (bw + gap) + c * (tw + tg) + tw / 2) / fig_w, (H - 0.09) / H, n, ha="center", va="center",
                     fontsize=8, color=INK2)
    y -= head_h
    for r, h in zip(rows, hs):
        th = max(tile_h(b) for b in r)
        for i, b in enumerate(r):
            x = i * (bw + gap)
            sp, _, rest = b["title"].rpartition("|")          # "species|rest": the species name in italics
            kw = {"fontsize": 8.5, "fontweight": "bold", "va": "center"}
            tx = x / fig_w
            if sp:
                it = fig.text(tx, (y - title_h / 2) / H, sp, style="italic", **kw)
                tx = it.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width
            fig.text(tx, (y - title_h / 2) / H, rest, **kw)
            if b.get("side"):
                fig.text((x + bw) / fig_w, (y - title_h / 2) / H, b["side"], fontsize=7.5, va="center", ha="right",
                         color=INK2)
            for c, im in enumerate(b["tiles"]):
                if im is None:
                    continue
                ax = fig.add_axes(((x + c * (tw + tg)) / fig_w, (y - title_h - th) / H, tw / fig_w, th / H))
                ax.axis("off")
                ax.imshow(im, interpolation="antialiased")
                ax.set_anchor("N")
                if c == 2 and b.get("outline") is not None:
                    ax.contour(b["outline"], levels=[0.5], colors="white", linewidths=0.7)
            y0 = y - title_h - th - 0.05
            for li, line in enumerate(key_lines(b)):
                yy = y0 - line_h * (li + 0.5)
                for kx, col, n in line:
                    fig.add_artist(plt.Rectangle(((x + kx) / fig_w, (yy - 0.045) / H), 0.09 / fig_w, 0.09 / H,
                                                 transform=fig.transFigure, color=[v / 255 for v in col]))
                    fig.text((x + kx + 0.13) / fig_w, yy / H, n, fontsize=7.5, va="center")
            if b.get("note"):
                fig.text(x / fig_w, (y0 - line_h / 2) / H, b["note"], fontsize=7.5, va="center")
        y -= h
    save(fig, path, dpi)


def _content(img: np.ndarray, m: dict) -> np.ndarray:
    """The image area of a canvas-shaped picture, without the padding."""
    x0, y0, x1, y1 = m["box"]
    sx, sy = img.shape[1] / m["canvas_w"], img.shape[0] / m["canvas_h"]
    return img[int(y0 * sy):int(round(y1 * sy)), int(x0 * sx):int(round(x1 * sx))]


def failures(path) -> bool:
    """Figure 7: one plain example of each failure mode, as photo, correct answer and what the model returned."""
    from ..pool import item_dir
    blocks = []
    for exp, model, study, iid, title, note in FAILURES:
        out = _output(model, study, iid)
        if out is None:
            return False
        m = json.loads((item_dir(study, iid) / "item.json").read_text())["mapping"]
        inp, ref = (_content(x, m) for x in _input_and_reference(study, iid))
        out = _content(out, m)
        b = {"title": title, "side": BY_TAG[model].name, "note": f"{STUDY_LABEL[study]}: {note}",
             "tiles": [_rgb(inp), _rgb(ref), _rgb(out)]}
        if title == "Shifted":
            b["outline"] = cv2.resize((ref.max(2) > 127).astype(np.uint8), out.shape[1::-1],
                                      interpolation=cv2.INTER_NEAREST)
        blocks.append(b)
    _panel_rows(TEXT_W, blocks, 1.1, path, ("photo", "correct answer", "model's output"))
    return True


# Picked by eye after the results were seen, to show what strict overlap does not (CHANGELOG 88)
STRICT = [("lesions", "wheat_leaf_rust_Google_0058.jpg", "Rust on wheat", "reference outlines the leaf"),
          ("lesions", "bean_rust_8.jpg", "Rust on bean", "reference outlines the leaves"),
          ("prmi", "Sesame_T012_L044_2012.08.01_135606_BCC_DPI150.jpg", "Roots in soil", "same roots, other width"),
          ("veins", "BNT-T208-B2SH", "Leaf veins", "right places, too thin")]


def strict_overlap(path) -> bool:
    """Supplementary figure: photo, reference and Nano Banana 3's map where strict overlap is low or moderate."""
    from ..pool import item_dir
    s = pd.read_csv(C.OUT / "scores" / "exp1.csv", dtype={"image_id": str}, low_memory=False)
    s = s[(s["model"] == "nb3") & (s["draw"] == 1)].set_index(["study", "image_id"])["iou"]
    blocks = []
    for study, iid, title, note in STRICT:
        out = _output("nb3", study, iid)
        if out is None:
            return False
        m = json.loads((item_dir(study, iid) / "item.json").read_text())["mapping"]
        inp, ref = (_content(x, m) for x in _input_and_reference(study, iid))
        blocks.append({"title": title, "side": f"IoU {s[(study, iid)]:.2f}", "note": note,
                       "tiles": [_rgb(inp), _rgb(ref), _rgb(_content(out, m))]})
    _panel_rows(TEXT_W, blocks, 1.1, path, ("photo", "reference", "Nano Banana 3"))
    return True


def _beyond_tiles(p: dict) -> list:
    """Input, standard output and finer output of one §9.4 panel, cropped to the image area."""
    from ..pool import item_dir, load_prepared
    m = json.loads((item_dir(p["study"], p["image_id"]) / "item.json").read_text())["mapping"]
    x0, y0, x1, y1 = m["box"]
    out = []
    for t in (cv2.imdecode(np.frombuffer(load_prepared(p["study"], p["image_id"])[2], np.uint8), 1),
              p["standard"] and cv2.imread(str(p["standard"])), p["finer"] and cv2.imread(str(p["finer"]))):
        if t is None:
            out.append(None)
            continue
        sx, sy = t.shape[1] / m["canvas_w"], t.shape[0] / m["canvas_h"]
        out.append(_rgb(t[int(y0 * sy):int(round(y1 * sy)), int(x0 * sx):int(round(x1 * sx))]))
    return out


def _beyond_block(p: dict, title: str, side: str = "") -> dict:
    from ..illustrative import ALL_VARIANTS, SHORT
    v = p["variant"]
    return {"title": title, "side": side, "tiles": _beyond_tiles(p),
            "key": [(n, c) for n, (_, c) in zip(SHORT[v][1], ALL_VARIANTS[v].palette[1:])]}


def beyond_labels(path) -> bool:
    """Figure S3 (§9.4): every finer-label output of the set fixed in advance."""
    from ..illustrative import SHORT, VARIANTS, panels
    ps = panels("fixed")
    if not ps:
        return False
    blocks = []
    for k in VARIANTS:
        for n, p in enumerate([p for p in ps if p["variant"] == k][:2]):
            b = _beyond_block(p, SHORT[k][0])
            if k == "colony_types_oneshot":          # same plates as the row above
                b["tiles"] = [None, None, b["tiles"][2]]
            blocks.append(b)
    _panel_rows(TEXT_W, blocks, 1.0, path, ("photo", "standard labels", "finer labels"), 250)
    return True


CHOSEN_TITLES = {"tomato_late_blight_google_0221.jpg": "Tomato: disease by organ",
                 "Peanut_T032_L104_2017.07.13_105501_EED_DPI120.jpg": "Peanut: root orders",
                 "2024-12-28__23_FG_N-100_4_MV.003": "Fusarium graminearum|: colony zones",
                 "2024-12-30__30_LE_N-100_3_MV.003": "Linnemannia elongata|: colony zones"}


def beyond_chosen(path) -> bool:
    """Figure 8: the hand-picked examples, then the first wheat image and the first mixed plate of the fixed set."""
    from ..illustrative import panels
    ch, fx = panels("chosen"), panels("fixed")
    if not ch or not fx:
        return False
    first = lambda k: next(p for p in fx if p["variant"] == k)  # noqa: E731
    ps = [(p, CHOSEN_TITLES[p["image_id"]]) for p in ch] + [
        (first("wheat_awns"), "Wheat: awns and spike"), (first("colony_types"), "Mixed plate: two colony types")]
    _panel_rows(TEXT_W, [_beyond_block(p, title) for p, title in ps], 1.12, path,
                ("photo", "standard labels", "finer labels"))
    return True


def all_gallery(fig_dir=None) -> list[str]:
    if not any(C.PREPARED.glob("*/*/base/input.png")):      # tables only
        return []
    fig_dir = fig_dir or (C.OUT / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    sc = C.OUT / "scores"
    e1 = pd.read_csv(sc / "exp1.csv", dtype={"image_id": str}) if (sc / "exp1.csv").is_file() else pd.DataFrame()
    e2 = pd.read_csv(sc / "exp2.csv", dtype={"image_id": str}) if (sc / "exp2.csv").is_file() else pd.DataFrame()
    if overview(fig_dir / "fig1_overview.png", e1):
        made.append("fig1_overview.png")
    if what_changed(e1, e2, fig_dir / "fig4_what_changed.png"):
        made.append("fig4_what_changed.png")
    if failures(fig_dir / "fig7_failures.png"):
        made.append("fig7_failures.png")
    if beyond_chosen(fig_dir / "fig8_beyond.png"):
        made.append("fig8_beyond.png")
    if strict_overlap(fig_dir / "figS4_strict_overlap.png"):
        made.append("figS4_strict_overlap.png")
    if beyond_labels(fig_dir / "figS1_beyond_all.png"):
        made.append("figS1_beyond_all.png")
    return made
