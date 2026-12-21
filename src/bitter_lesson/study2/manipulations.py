"""Experiment 3b inputs (design §9): matched-context 2x zoom arms, the noise separation challenge and
the optional stretch dissociation arm. Everything is built before any model call; the reference is
used only to set the noise dose (the same isotropic noise is added everywhere)."""

from __future__ import annotations

import cv2
import numpy as np

from . import config as C
from .image_metrics import bhatt_only, lab_to_bgr, target_masks, true_lab
from .prepare import Mapping, content_grid, ref_on_canvas
from .studies.base import max_variance_window, stable_seed


def _resize(img: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    h, w = img.shape[:2]
    if (w, h) == wh:
        return img.copy()
    return cv2.resize(img, wh, interpolation=cv2.INTER_AREA if wh[0] < w else cv2.INTER_CUBIC)


# ------------------------------------------------------------------ zoom (H4)
def zoom_window(parent_canvas: np.ndarray, m: Mapping, seed: int) -> tuple[int, int, int]:
    """Square window (x, y, side) on the parent canvas: side = half the shorter canvas side (limited by the
    content), placed inside the content at the highest local grey-level variance (image-only)."""
    x0, y0, x1, y1 = content_grid(m)
    side = min(min(m.canvas_w, m.canvas_h) // 2, x1 - x0, y1 - y0)
    content = parent_canvas[y0:y1, x0:x1]
    wx, wy = max_variance_window(content, side, seed=seed, stride=4)
    return x0 + wx, y0 + wy, side


def zoom_arms(native: np.ndarray, parent_canvas: np.ndarray, m: Mapping, image_id: str) -> dict:
    """Two 1:1 canvases with identical content: (a) the crop at 1x (parent scale) centred on grey;
    (b) the same crop scaled 2x. Returns {'zoom1x': (canvas, Mapping), 'zoom2x': (canvas, Mapping), 'window': ...}."""
    wx, wy, side = zoom_window(parent_canvas, m, stable_seed(C.SEED_MANIP, image_id, "zoom"))
    s = m.out_px_per_ref_px
    bx0, by0 = m.box[0], m.box[1]
    rx0 = int(round((wx - bx0) / s)) + m.ref_box[0]
    ry0 = int(round((wy - by0) / s)) + m.ref_box[1]
    rside = int(round(side / s))
    rx0 = min(max(m.ref_box[0], rx0), m.ref_box[2] - rside)
    ry0 = min(max(m.ref_box[1], ry0), m.ref_box[3] - rside)
    crop = native[ry0 - m.ref_box[1]: ry0 - m.ref_box[1] + rside, rx0 - m.ref_box[0]: rx0 - m.ref_box[0] + rside]
    L = C.CANVAS_LONG
    out = {"window_canvas": [wx, wy, side], "ref_window": [rx0, ry0, rx0 + rside, ry0 + rside]}
    for name, k in (("zoom1x", 1.0), ("zoom2x", C.ZOOM_FACTOR)):
        n = int(round(side * k))
        n = min(n, L)
        canvas = np.empty((L, L, 3), np.uint8)
        canvas[:] = C.PAD_GREY
        o = (L - n) // 2
        canvas[o:o + n, o:o + n] = _resize(crop, (n, n))
        out[name] = (canvas, Mapping(L, L, (o, o, o + n, o + n), (rx0, ry0, rx0 + rside, ry0 + rside), "1:1"))
    out["achieved_scale"] = {"zoom1x": side / rside, "zoom2x": min(L, round(side * C.ZOOM_FACTOR)) / rside}
    return out


# ------------------------------------------------------------------ separation challenge (H5')
def _targets(task: str, study: str, ref: dict, m: Mapping):
    lab = ref_on_canvas(ref["labels"], m)
    roi = ref_on_canvas(ref["roi"].astype(np.uint8), m) > 0 if "roi" in ref else None
    return target_masks(task, study, lab, roi)


def add_lab_noise(content: np.ndarray, z: np.ndarray, sigma: float) -> tuple[np.ndarray, float]:
    lab = true_lab(content)
    noisy = lab + sigma * z
    out = lab_to_bgr(noisy)
    rgb = cv2.cvtColor(noisy.astype(np.float32), cv2.COLOR_LAB2BGR)
    clipped = float(((rgb < 0) | (rgb > 1)).any(-1).mean() * 100)
    return out, clipped


def noise_challenge(parent_canvas: np.ndarray, m: Mapping, ref: dict, task: str, study: str, image_id: str,
                    target_fraction: float = C.NOISE_TARGET_FRACTION) -> dict:
    """Isotropic i.i.d. Gaussian noise in CIELAB on the content (not the grey padding), dosed by bisection
    on sigma so the realised bhatt is target_fraction x the parent's (within NOISE_TOL)."""
    x0, y0, x1, y1 = content_grid(m)
    content = parent_canvas[y0:y1, x0:x1]
    tgt, excl = _targets(task, study, ref, m)
    seed = stable_seed(C.SEED_MANIP, image_id, "noise")
    b0 = bhatt_only(content, tgt, excl, rng_seed=seed)
    goal = target_fraction * b0
    z = np.random.default_rng(seed).standard_normal(content.shape).astype(np.float32)
    lo, hi = 0.0, 1.0
    while bhatt_only(add_lab_noise(content, z, hi)[0], tgt, excl, rng_seed=seed) > goal and hi < 256:
        lo, hi = hi, hi * 2
    best = None
    for _ in range(40):
        mid = (lo + hi) / 2
        img, clip = add_lab_noise(content, z, mid)
        b = bhatt_only(img, tgt, excl, rng_seed=seed)
        best = (mid, img, clip, b)
        if abs(b / goal - 1) <= C.NOISE_TOL / 4:
            break
        lo, hi = (mid, hi) if b > goal else (lo, mid)
    sigma, img, clip, b = best
    canvas = parent_canvas.copy()
    canvas[y0:y1, x0:x1] = img
    lab0, lab1 = true_lab(content), true_lab(img)
    from .image_metrics import ciede2000
    return {"canvas": canvas, "mapping": m, "sigma_lab": sigma, "bhatt_parent": b0, "bhatt_realised": b,
            "ratio": b / b0 if b0 else None, "within_tol": abs(b / goal - 1) <= C.NOISE_TOL,
            "clipped_pct": clip,
            "de2000_means_parent": float(ciede2000(lab0[tgt].mean(0), lab0[~excl].mean(0))) if (~excl).any() else None,
            "de2000_means_realised": float(ciede2000(lab1[tgt].mean(0), lab1[~excl].mean(0))) if (~excl).any() else None}


# ------------------------------------------------------------------ optional stretch arm
def stretch_arm(parent_canvas: np.ndarray, m: Mapping, ref: dict, task: str, study: str,
                factor: float = C.STRETCH_FACTOR) -> dict:
    """Linear stretch along the target-background axis in CIELAB about the midpoint of the two means.
    Raises Delta E between means; bhatt is invariant to affine maps (up to clipping)."""
    x0, y0, x1, y1 = content_grid(m)
    content = parent_canvas[y0:y1, x0:x1]
    tgt, excl = _targets(task, study, ref, m)
    r = C.RING_OUT_PX
    ring = (cv2.dilate(tgt.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0) & ~excl
    lab = true_lab(content)
    mt, mr = lab[tgt].mean(0), lab[ring].mean(0)
    u = (mt - mr) / (np.linalg.norm(mt - mr) + 1e-9)
    c = (mt + mr) / 2
    proj = ((lab - c) @ u)[..., None]
    out = lab_to_bgr(lab + (factor - 1) * proj * u)
    canvas = parent_canvas.copy()
    canvas[y0:y1, x0:x1] = out
    return {"canvas": canvas, "mapping": m,
            "bhatt_parent": bhatt_only(content, tgt, excl), "bhatt_realised": bhatt_only(out, tgt, excl)}
