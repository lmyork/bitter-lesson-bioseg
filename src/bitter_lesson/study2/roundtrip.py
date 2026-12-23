"""Round-trip references (design §2.1, §5.3 step 4): the reference is painted as a perfect answer on each
model's output grid (and codec), then read, decoded and scored by exactly the same code as a model
output. It is a pipeline reference, not a strict upper bound. At native resolution it must score 1
(decoder validation)."""

from __future__ import annotations

import json

import cv2
import numpy as np

from . import config as C
from .evaluate import adapter, evaluate, slice_ref
from .models import BY_TAG, wh_for
from .prepare import Mapping

VIVID = np.array([[45, 45, 255], [255, 230, 30], [30, 235, 255], [240, 50, 240], [50, 255, 50], [255, 95, 45],
                  [35, 145, 255], [255, 120, 180], [180, 255, 40], [135, 65, 255], [30, 255, 185], [220, 40, 140]],
                 np.uint8)


def instance_borders(inst: np.ndarray) -> np.ndarray:
    b = np.zeros(inst.shape, bool)
    d = (inst[:, 1:] != inst[:, :-1]) & (inst[:, 1:] > 0) & (inst[:, :-1] > 0)
    b[:, 1:] |= d
    d = (inst[1:] != inst[:-1]) & (inst[1:] > 0) & (inst[:-1] > 0)
    b[1:] |= d
    return b


def colour_instances(inst: np.ndarray, palette: np.ndarray = VIVID) -> np.ndarray:
    """Greedy graph colouring: touching instances differ and colours vary; 1-px black lines where instances touch."""
    from scipy import ndimage
    n = int(inst.max())
    out = np.zeros((*inst.shape, 3), np.uint8)
    if n == 0:
        return out
    adj = {i: set() for i in range(1, n + 1)}
    for a, b in ((inst[:, 1:], inst[:, :-1]), (inst[1:], inst[:-1])):
        m = (a != b) & (a > 0) & (b > 0)
        for x, y in set(zip(a[m].tolist(), b[m].tolist())):
            adj[x].add(y)
            adj[y].add(x)
    col = {}
    for i in sorted(adj, key=lambda k: -len(adj[k])):
        used = {col[j] for j in adj[i] if j in col}
        # start from a different colour for each instance, so instances that do not touch differ too (CHANGELOG 74)
        turn = [(i - 1 + c) % len(palette) for c in range(len(palette))]
        col[i] = next((c for c in turn if c not in used), turn[0])
    lut = np.zeros((n + 1, 3), np.uint8)
    for i, c in col.items():
        lut[i] = palette[c]
    out = lut[inst]
    out[instance_borders(inst)] = 0
    return out


def paint_reference(study: str, ref: dict, out_wh: tuple[int, int]) -> np.ndarray:
    """Perfect answer for the content region at the output grid size out_wh (BGR)."""
    a = adapter(study)
    W, H = out_wh
    if a.task == "colony":
        rh, rw = ref["hw"]
        sx, sy = W / rw, H / rh
        inst = np.zeros((H, W), np.int32)
        order = np.argsort(-(ref["boxes"][:, 2] * ref["boxes"][:, 3]), kind="stable")  # large first, small on top
        for k, (x, y, w, h) in enumerate(ref["boxes"][order], 1):
            c = (int(round((x + w / 2) * sx - 0.5)), int(round((y + h / 2) * sy - 0.5)))
            ax = (max(0, int(round(w * sx / 2 - 0.5))), max(0, int(round(h * sy / 2 - 0.5))))
            cv2.ellipse(inst, c, ax, 0, 0, 360, k, -1)
        img = np.zeros((H, W, 3), np.uint8)
        img[inst > 0] = a.palette_bgr[1]
        img[instance_borders(inst)] = 0
        return img
    lab = cv2.resize(ref["labels"].astype(np.uint16), (W, H), interpolation=cv2.INTER_NEAREST_EXACT)
    if a.task == "instance":
        return colour_instances(lab.astype(np.int32))
    pal = a.palette_bgr.astype(np.uint8)
    img = pal[np.clip(lab, 0, len(pal) - 1)]
    if "roi" in ref:  # outside the traced region the model may paint anything; paint background
        roi = cv2.resize(ref["roi"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST_EXACT) > 0
        img[~roi] = pal[0]
    return img


def observed_grid(model: str, aspect: str) -> tuple[int, int] | None:
    """Most common returned (width, height) for this model and aspect in the call log."""
    p = C.RUNS / "calls" / "calls.jsonl"
    if not p.is_file():
        return None
    from collections import Counter
    c = Counter()
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r.get("model") == model and r.get("aspect") == aspect and r.get("ok") and r.get("returned"):
            c[(r["returned"]["width"], r["returned"]["height"])] += 1
    return c.most_common(1)[0][0] if c else None


def default_grid(model: str, aspect: str) -> tuple[int, int]:
    d = wh_for(aspect)
    return d["width"], d["height"]


def oracle_bytes(study: str, ref: dict, m: Mapping, grid: tuple[int, int], codec: str = "png") -> bytes:
    """A whole output frame at `grid` (black outside the content box) holding the perfect answer."""
    W, H = grid
    sx, sy = W / m.canvas_w, H / m.canvas_h
    x0, y0, x1, y1 = (int(round(m.box[0] * sx)), int(round(m.box[1] * sy)),
                      int(round(m.box[2] * sx)), int(round(m.box[3] * sy)))
    frame = np.zeros((H, W, 3), np.uint8)
    r = dict(ref)
    if "boxes" in ref:
        r["hw"] = (m.ref_h, m.ref_w)
    frame[y0:y1, x0:x1] = paint_reference(study, r, (x1 - x0, y1 - y0))
    if codec == "jpeg":
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    else:
        ok, buf = cv2.imencode(".png", frame)
    return buf.tobytes()


def roundtrip(study: str, model: str | None, ref: dict, m: Mapping, input_png: bytes, base_hw: tuple[int, int],
              grid: tuple[int, int] | None = None) -> dict:
    """model None = native resolution (decoder validation: must score 1)."""
    sref = slice_ref(ref, m, base_hw)
    if model is None:
        grid = (int(round(m.canvas_w * m.ref_w / (m.box[2] - m.box[0]))),
                int(round(m.canvas_h * m.ref_h / (m.box[3] - m.box[1]))))
        codec = "png"
    else:
        grid = grid or observed_grid(model, m.aspect) or default_grid(model, m.aspect)
        codec = "jpeg" if model in ("grok2", "seedream4") else "png"
    data = oracle_bytes(study, sref, m, grid, codec)
    row = evaluate(study, data, m, ref, input_png, base_hw)
    row.update(model=model or "native", grid_w=grid[0], grid_h=grid[1], codec=codec)
    return row
