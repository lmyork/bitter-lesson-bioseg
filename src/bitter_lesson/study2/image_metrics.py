"""Image metrics on the prepared reference (design §3.1, §8.2).

Computed on the canvas content grid (the 1024 long-side grid sent to the models), so every length is
in output pixels. Confirmatory predictors: thick_p10 and bhatt. The functions are ported unchanged
from scripts/25_image_metrics.py (the exploratory analysis) except that the ring excludes other
target instances and classes and is restricted to the scored region."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from . import config as C


def ciede2000(lab1, lab2):
    """CIEDE2000 (Sharma, Wu & Dalal 2005) for arrays (..., 3) of true CIELAB."""
    L1, a1, b1 = np.moveaxis(np.asarray(lab1, float), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(lab2, float), -1, 0)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    zero = (C1p * C2p) == 0
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(zero, 0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    hbp = np.where(zero, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dth = 30 * np.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def true_lab(img_bgr: np.ndarray) -> np.ndarray:
    """True CIELAB (L 0-100), sRGB D65, from 8-bit BGR."""
    return cv2.cvtColor(img_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def lab_to_bgr(lab: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def bhattacharyya(x: np.ndarray, y: np.ndarray) -> float:
    """Bhattacharyya distance between Gaussian fits to two (n, 3) samples."""
    m1, m2 = x.mean(0), y.mean(0)
    S1, S2 = np.cov(x.T) + 1e-3 * np.eye(3), np.cov(y.T) + 1e-3 * np.eye(3)
    S = (S1 + S2) / 2
    d = m1 - m2
    return float(d @ np.linalg.solve(S, d) / 8 + 0.5 * np.log(np.linalg.det(S) / np.sqrt(np.linalg.det(S1) * np.linalg.det(S2))))


def local_thickness(fg: np.ndarray) -> np.ndarray:
    """Local thickness per foreground pixel (Hildebrand & Ruegsegger 1997): diameter of the largest
    inscribed disc containing the pixel. Radii: every distinct Euclidean distance-transform value up to 8 px
    (sqrt of integers, so thin structures get sub-pixel steps instead of whole pixels), then 4 % steps."""
    u8 = fg.astype(np.uint8)
    edt = cv2.distanceTransform(u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    rmax = float(edt.max())
    e = edt[fg.astype(bool)]
    radii = np.unique(np.round(e[(e >= 1.0) & (e <= 8.0)], 4))
    if rmax > 8:
        radii = np.r_[radii, np.geomspace(8.0, rmax, int(np.log(rmax / 8) / np.log(1.04)) + 2)[1:]]
    thick = np.zeros(fg.shape, np.float32)
    for r in radii:
        centres = (edt >= r).astype(np.uint8)
        d = cv2.distanceTransform(1 - centres, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        thick[(d <= r) & fg] = 2 * r - 1
    return thick[fg]


def instance_interiors(inst: np.ndarray) -> np.ndarray:
    """Instance pixels minus the 1-px lines where two different instances touch."""
    b = np.zeros(inst.shape, bool)
    d = (inst[:, 1:] != inst[:, :-1]) & (inst[:, 1:] > 0) & (inst[:, :-1] > 0)
    b[:, 1:] |= d
    b[:, :-1] |= d
    d = (inst[1:] != inst[:-1]) & (inst[1:] > 0) & (inst[:-1] > 0)
    b[1:] |= d
    b[:-1] |= d
    return (inst > 0) & ~b


def target_masks(task: str, study: str, labels: np.ndarray, roi: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(target, exclude) for the H3 metrics (design §8.2 target table)."""
    if task == "instance":
        return instance_interiors(labels), labels > 0
    if task == "semantic":
        if study == "wheat":
            return labels == 1, labels > 0          # heads; ring excludes stems and leaves
        return labels > 0, labels > 0               # anatomy: union of tissue classes
    tgt = labels > 0
    excl = tgt.copy()
    if roi is not None:
        tgt = tgt & roi
        excl = excl | ~roi                          # ring stays inside the traced region
    return tgt, excl


def image_metrics(img: np.ndarray, target: np.ndarray, exclude: np.ndarray | None = None,
                  rng_seed: int = 0, native_target: np.ndarray | None = None, native_scale: float = 1.0) -> dict | None:
    """img BGR uint8 on the 1024 grid; target bool; exclude = pixels that may not be in the ring.
    native_target: the same target at the reference's native resolution; when given, thick_p10 and thick_med
    are measured there and converted to 1024-grid px by native_scale (grid px per native px), so that they are
    not limited to whole pixels of the grid. The grid-measured values are kept as thick_*_grid."""
    if img is None or target is None or img.shape[:2] != target.shape or target.sum() < 4 or target.all():
        return None
    fg = target.astype(bool)
    excl = fg if exclude is None else (exclude.astype(bool) | fg)
    h, w = fg.shape
    m: dict = {"fg_pct": 100 * fg.mean()}
    lt = local_thickness(fg)
    m["thick_med_grid"] = float(np.median(lt))
    m["thick_p10_grid"] = float(np.percentile(lt, 10))
    if native_target is not None and native_target.sum() >= 4:
        ltn = local_thickness(native_target.astype(bool)) * native_scale
        m["thick_med"], m["thick_p10"] = float(np.median(ltn)), float(np.percentile(ltn, 10))
    else:
        m["thick_med"], m["thick_p10"] = m["thick_med_grid"], m["thick_p10_grid"]
    n, _, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    areas = areas[areas >= 4]
    m["n_comp"] = int(len(areas))
    m["comp_area_med"] = float(np.median(areas)) if len(areas) else 0.0
    bd = fg & ~ndimage.binary_erosion(fg)
    m["perim_per_area"] = float(bd.sum() / fg.sum())
    r = C.RING_OUT_PX
    ring = (cv2.dilate(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0) & ~excl
    if ring.sum() < 4:
        return None
    lab = true_lab(img)
    rs = np.random.default_rng(rng_seed)
    sub = lambda a: a if len(a) <= 200_000 else a[rs.choice(len(a), 200_000, replace=False)]
    F, R = sub(lab[fg]), sub(lab[ring])
    mf, mr = F.mean(0), R.mean(0)
    m["de2000"] = float(ciede2000(mf, mr))
    m["de76"] = float(np.linalg.norm(mf - mr))
    m["dL"] = float(mf[0] - mr[0])
    m["cnr_L"] = float(abs(mf[0] - mr[0]) / (R[:, 0].std() + 1e-6))
    d = (mf - mr) / (np.linalg.norm(mf - mr) + 1e-9)
    m["fisher"] = float((d @ (mf - mr)) ** 2 / (d @ (np.cov(F.T) + np.cov(R.T)) @ d + 1e-6))
    m["bhatt"] = bhattacharyya(F, R)
    L = lab[..., 0]
    gm = np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1))
    m["edge_ratio"] = float(gm[bd].mean() / (gm[~bd].mean() + 1e-6))
    m["L_mean"] = float(L.mean())
    m["rms_contrast"] = float(L.std())
    B, Gc, Rr = [c.astype(float) for c in cv2.split(img)]
    rg, yb = Rr - Gc, 0.5 * (Rr + Gc) - B
    m["colorfulness"] = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    hist = np.histogram(L, 64, (0, 100))[0] / L.size
    m["entropy_L"] = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
    m["sharpness"] = float(cv2.Laplacian(L, cv2.CV_32F).var())
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()}


def bhatt_only(img: np.ndarray, target: np.ndarray, exclude: np.ndarray | None = None, rng_seed: int = 0) -> float:
    """bhatt alone (used to dose the separation challenge)."""
    fg = target.astype(bool)
    excl = fg if exclude is None else (exclude.astype(bool) | fg)
    r = C.RING_OUT_PX
    ring = (cv2.dilate(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0) & ~excl
    lab = true_lab(img)
    rs = np.random.default_rng(rng_seed)
    sub = lambda a: a if len(a) <= 200_000 else a[rs.choice(len(a), 200_000, replace=False)]
    return bhattacharyya(sub(lab[fg]), sub(lab[ring]))
