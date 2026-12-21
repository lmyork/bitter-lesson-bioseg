"""Scores per study (design §2, §2.1, §6.3).

Every study has one primary score (confirmatory), one trait, and secondary scores. Tolerances are
given in output pixels of the 1024 grid and converted to reference pixels per image (Mapping.tol_ref_px).
Outputs with no image (refusals, errors, an empty content region) are scored by score_invalid(): primary 0,
traits missing. Every other output is scored as decoded, whatever the validity rule says (CHANGELOG 55)."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import optimize, signal
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from . import config as C
from .prepare import Mapping


# ------------------------------------------------------------------ primitives
def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def iou(p: np.ndarray, g: np.ndarray) -> float:
    p, g = p.astype(bool), g.astype(bool)
    u = int((p | g).sum())
    return float((p & g).sum() / u) if u else 1.0


def f1(p: np.ndarray, g: np.ndarray) -> float:
    p, g = p.astype(bool), g.astype(bool)
    d = int(p.sum() + g.sum())
    return float(2 * (p & g).sum() / d) if d else 1.0


def tolerant_f1(p: np.ndarray, g: np.ndarray, r: int) -> float:
    """Precision = share of predicted pixels within r of the reference; recall the converse."""
    p, g = p.astype(bool), g.astype(bool)
    if not p.any() and not g.any():
        return 1.0
    if not p.any() or not g.any():
        return 0.0
    k = _disk(r)
    gd = cv2.dilate(g.astype(np.uint8), k) > 0
    pd = cv2.dilate(p.astype(np.uint8), k) > 0
    prec = (p & gd).sum() / p.sum()
    rec = (g & pd).sum() / g.sum()
    return float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0


def _contour(m: np.ndarray) -> np.ndarray:
    m = m.astype(bool)
    inner = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE) > 0
    return m & ~inner


def boundary_f1(p: np.ndarray, g: np.ndarray, r: int) -> float:
    return tolerant_f1(_contour(p), _contour(g), r)


def invented_share(p: np.ndarray, g: np.ndarray, r: int) -> float | None:
    """Share of predicted structure farther than r from any reference structure."""
    p, g = p.astype(bool), g.astype(bool)
    if not p.any():
        return None
    gd = cv2.dilate(g.astype(np.uint8), _disk(r)) > 0
    return float((p & ~gd).sum() / p.sum())


def miou(pred: np.ndarray, gt: np.ndarray, n: int) -> tuple[float, dict]:
    """One convention (design §2): background included; a class absent from both is excluded;
    a class present in only one scores 0."""
    cm = np.bincount(gt.astype(np.int64).ravel() * n + pred.astype(np.int64).ravel(), minlength=n * n).reshape(n, n)
    per = {}
    for c in range(n):
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]
        if tp + fp + fn == 0:
            continue
        per[c] = float(tp / (tp + fp + fn))
    return (float(np.mean(list(per.values()))) if per else 0.0), per


def pct(m: np.ndarray, within: np.ndarray | None = None) -> float:
    m = m.astype(bool)
    if within is None:
        return float(m.mean() * 100)
    return float((m & within).sum() / max(1, within.sum()) * 100)


def fg_miou(p: np.ndarray, g: np.ndarray, roi: np.ndarray | None = None) -> float:
    """Mean of the foreground and the background IoU (inside roi if given): a constant answer cannot score
    high unless one class nearly fills the image (scorecard "foreground", §7.4)."""
    p, g = p.astype(bool), g.astype(bool)
    if roi is None:
        return (iou(p, g) + iou(~p, ~g)) / 2
    return (iou(p & roi, g & roi) + iou(~p & roi, ~g & roi)) / 2


def grid_px(dx_ref: int, dy_ref: int, m: Mapping) -> float:
    """Length of a shift in reference px, in output px of the 1024 grid."""
    return float(np.hypot(dx_ref, dy_ref) * m.out_px_per_ref_px)


# ------------------------------------------------------------------ shift correction
def best_shift(p: np.ndarray, g: np.ndarray, max_shift: int) -> tuple[int, int, float]:
    """Integer translation (dx, dy) of p, |dx|,|dy| <= max_shift, maximising IoU with g (zero fill).
    Exact for all shifts at once by FFT correlation."""
    p, g = p.astype(np.float32), g.astype(np.float32)
    H, W = p.shape
    inter = signal.fftconvolve(g, p[::-1, ::-1], mode="full")
    inside = signal.fftconvolve(np.ones_like(g), p[::-1, ::-1], mode="full")
    # index (H-1+dy, W-1+dx) holds the value for p shifted by (dx, dy)
    best = (0, 0, -1.0)
    gs = float(g.sum())
    cy, cx = H - 1, W - 1
    ys = slice(max(0, cy - max_shift), min(2 * H - 1, cy + max_shift + 1))
    xs = slice(max(0, cx - max_shift), min(2 * W - 1, cx + max_shift + 1))
    I = np.rint(inter[ys, xs])
    P = np.rint(inside[ys, xs])
    U = P + gs - I
    with np.errstate(invalid="ignore", divide="ignore"):
        S = np.where(U > 0, I / U, 1.0)
    # prefer the smallest shift among ties
    dyv = np.arange(ys.start, ys.stop) - cy
    dxv = np.arange(xs.start, xs.stop) - cx
    dist = dyv[:, None] ** 2 + dxv[None, :] ** 2
    order = np.lexsort((dist.ravel(), -S.ravel()))
    k = order[0]
    iy, ix = divmod(k, S.shape[1])
    best = (int(dxv[ix]), int(dyv[iy]), float(S[iy, ix]))
    return best


def shift_labels(lab: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(lab)
    H, W = lab.shape
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = lab[ys, xs]
    return out


def shift_on_grid(pred_fg: np.ndarray, gt_fg: np.ndarray, m: Mapping) -> tuple[int, int]:
    """Best shift found on the 1024-grid content raster, returned in reference pixels."""
    from .prepare import content_grid
    x0, y0, x1, y1 = content_grid(m)
    wh = (x1 - x0, y1 - y0)
    p = cv2.resize(pred_fg.astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST_EXACT)
    g = cv2.resize(gt_fg.astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST_EXACT)
    dx, dy, _ = best_shift(p, g, C.SHIFT_MAX_OUT_PX)
    s = m.out_px_per_ref_px
    return int(round(dx / s)), int(round(dy / s))


# ------------------------------------------------------------------ instances
def instance_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    ids_p = np.unique(pred)
    ids_p = ids_p[ids_p > 0]
    ids_g = np.unique(gt)
    ids_g = ids_g[ids_g > 0]
    n_p, n_g = len(ids_p), len(ids_g)
    out = {"n_pred": n_p, "n_ref": n_g, "count_error": n_p - n_g, "fg_iou": iou(pred > 0, gt > 0)}
    if n_p == 0 or n_g == 0:
        out.update(sbd=1.0 if n_p == n_g else 0.0, f1_050=1.0 if n_p == n_g else 0.0)
        return out
    stride = int(gt.max()) + 1
    mat = np.bincount(pred.astype(np.int64).ravel() * stride + gt.astype(np.int64).ravel(),
                      minlength=(int(pred.max()) + 1) * stride).reshape(-1, stride)
    sub = mat[np.ix_(ids_p, ids_g)].astype(float)
    ap = mat.sum(1)[ids_p][:, None].astype(float)
    ag = mat.sum(0)[ids_g][None, :].astype(float)
    dice = 2 * sub / (ap + ag)
    ious = sub / (ap + ag - sub)
    out["sbd"] = float(min(dice.max(1).mean(), dice.max(0).mean()))   # symmetric best Dice (Scharr et al.)
    r, c = optimize.linear_sum_assignment(-ious)
    tp = int((ious[r, c] >= 0.5).sum())
    out["f1_050"] = 2 * tp / (n_p + n_g)
    return out


# ------------------------------------------------------------------ colonies
def match_colonies(px: np.ndarray, py: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """One-to-one maximum-cardinality matching; a predicted centroid may match a reference box (x, y, w, h)
    if it lies inside it (edges inclusive). Returns, per prediction, the matched box index or -1."""
    n_p, n_g = len(px), len(boxes)
    if n_p == 0 or n_g == 0:
        return np.full(n_p, -1)
    bx, by, bw, bh = (boxes[:, i][None, :] for i in range(4))
    inside = (px[:, None] >= bx - 0.5) & (px[:, None] <= bx + bw - 0.5) & \
             (py[:, None] >= by - 0.5) & (py[:, None] <= by + bh - 0.5)
    m = maximum_bipartite_matching(csr_matrix(inside.astype(np.int8)), perm_type="column")
    return np.asarray(m)


def colony_scores(px: np.ndarray, py: np.ndarray, pboxes: np.ndarray, boxes: np.ndarray) -> dict:
    n_p, n_g = len(px), len(boxes)
    match = match_colonies(px, py, boxes)
    tp = int((match >= 0).sum())
    out = {"n_pred": n_p, "n_ref": n_g, "tp": tp, "fp": n_p - tp, "fn": n_g - tp,
           "det_f1": (2 * tp / (n_p + n_g)) if (n_p + n_g) else 1.0,
           "det_precision": tp / n_p if n_p else None, "det_recall": tp / n_g if n_g else None,
           "count_bias": n_p - n_g, "count_abs_error": abs(n_p - n_g),
           "count_rel_error": (n_p - n_g) / n_g if n_g else None}
    if tp:
        ious = []
        for i in np.where(match >= 0)[0]:
            a, b = pboxes[i], boxes[match[i]]
            ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
            iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
            inter = ix * iy
            ious.append(inter / (a[2] * a[3] + b[2] * b[3] - inter))
        out["box_iou_mean"] = float(np.mean(ious))
    else:
        out["box_iou_mean"] = None
    return out


def colony_shift_corrected(px, py, boxes, m: Mapping) -> float:
    return colony_shift(px, py, boxes, m)[0]


def colony_shift(px, py, boxes, m: Mapping) -> tuple[float, int, int]:
    """Best detection F1 over translations of all centroids within +-40 output px: a 4 px grid, then
    a 1 px refinement (+-3 px) around the best coarse shift; ties go to the smallest shift. Returns the F1 and
    the shift (dx, dy) in output px of the 1024 grid."""
    if len(px) == 0 or len(boxes) == 0:
        return colony_scores(px, py, np.zeros((len(px), 4)), boxes)["det_f1"], 0, 0
    step = 1 / m.out_px_per_ref_px
    lim = C.SHIFT_MAX_OUT_PX

    def tp_at(dx, dy):
        return int((match_colonies(px + dx * step, py + dy * step, boxes) >= 0).sum())

    coarse = max(((tp_at(dx, dy), -(dx * dx + dy * dy), dx, dy)
                  for dy in range(-lim, lim + 1, 4) for dx in range(-lim, lim + 1, 4)))
    _, _, cx, cy = coarse
    fine = max(((tp_at(dx, dy), -(dx * dx + dy * dy), dx, dy) for dy in range(max(-lim, cy - 3), min(lim, cy + 3) + 1)
                for dx in range(max(-lim, cx - 3), min(lim, cx + 3) + 1)))
    best = max(fine, coarse)
    return 2 * best[0] / (len(px) + len(boxes)), best[2], best[3]


# ------------------------------------------------------------------ per study
def score(study: str, task: str, pred: dict, ref: dict, m: Mapping) -> dict:
    """pred/ref hold 'labels' (and ref 'roi' for veins; 'boxes' for colonies; pred 'points' for colonies).
    Returns a flat dict: primary under the study's primary name, the trait, secondaries."""
    r = m.tol_ref_px(C.TOL_OUT_PX)
    out: dict = {"tol_ref_px": r}
    if task == "colony":
        px, py, pb = pred["px"], pred["py"], pred["pboxes"]
        out.update(colony_scores(px, py, pb, ref["boxes"]))
        out["shift_det_f1"], sx, sy = colony_shift(px, py, ref["boxes"], m)
        out["shift_grid_px"] = float(np.hypot(sx, sy))
        return out
    P, G = pred["labels"], ref["labels"]
    if P.shape != G.shape:
        raise ValueError(f"prediction {P.shape} and reference {G.shape} differ")
    if task == "semantic":
        n = ref["n_classes"]
        out["miou"], per = miou(P, G, n)
        out.update({f"iou_c{c}": v for c, v in per.items()})
        out["fg_iou"] = iou(P > 0, G > 0)
        out["fg_miou"] = fg_miou(P > 0, G > 0)   # scorecard "foreground" (§7.4)
        if study == "wheat":
            ph, gh = P == 1, G == 1
            out["head_area_bias"] = pct(ph) - pct(gh)
            out["head_iou"] = iou(ph, gh)
            out["head_tol_f1"] = tolerant_f1(ph, gh, r)
            out["head_boundary_f1"] = boundary_f1(ph, gh, r)
            out["target_iou"] = out["head_iou"]
        elif study == "anatomy":
            out["aerenchyma_area_bias"] = pct(P == 4) - pct(G == 4)
            out["tissue_iou"] = iou(P > 0, G > 0)
            out["target_iou"] = out["tissue_iou"]
        dx, dy = shift_on_grid(P > 0, G > 0, m)
        out["shift_dx_ref"], out["shift_dy_ref"] = dx, dy
        out["shift_miou"] = miou(shift_labels(P, dx, dy), G, n)[0]
        out["shift_grid_px"] = grid_px(dx, dy, m)
        return out
    if task == "instance":
        out.update(instance_scores(P, G))
        out["fg_miou"] = fg_miou(P > 0, G > 0)
        dx, dy = shift_on_grid(P > 0, G > 0, m)
        out["shift_dx_ref"], out["shift_dy_ref"] = dx, dy
        out["shift_grid_px"] = grid_px(dx, dy, m)
        sh = instance_scores(shift_labels(P, dx, dy), G)
        out["shift_" + ("sbd" if study == "rosettes" else "f1_050")] = sh["sbd" if study == "rosettes" else "f1_050"]
        return out
    # binary and thin
    roi = ref.get("roi")
    p, g = P > 0, G > 0
    if roi is not None:
        p, g = p & roi, g & roi
    out["iou"] = iou(p, g)
    out["fg_miou"] = fg_miou(p, g, roi)
    out["target_iou"] = out["iou"]
    out["f1"] = f1(p, g)
    out["tol_f1"] = tolerant_f1(p, g, r)
    out["boundary_f1"] = boundary_f1(p, g, r)
    out["pred_pct"], out["ref_pct"] = pct(p, roi), pct(g, roi)
    if task == "thin":
        out["density_bias"] = out["pred_pct"] - out["ref_pct"]
    else:
        out["area_bias"] = out["pred_pct"] - out["ref_pct"]
    if study in ("prmi", "veins"):
        out["invented_share"] = invented_share(p, g, r)
    dx, dy = shift_on_grid(p, g, m)
    out["shift_dx_ref"], out["shift_dy_ref"] = dx, dy
    out["shift_grid_px"] = grid_px(dx, dy, m)
    ps = shift_labels(P > 0, dx, dy)
    out["shift_iou"] = iou(ps & roi if roi is not None else ps, g)
    return out


def score_invalid(study: str, task: str, primary: str) -> dict:
    """Invalid outputs (design §6.2): primary and the other overlap scores 0; traits missing."""
    zero = {"semantic": ["miou", "target_iou", "shift_miou", "fg_iou", "fg_miou"],
            "instance": ["sbd", "f1_050", "fg_iou", "fg_miou"],
            "binary": ["iou", "f1", "tol_f1", "boundary_f1", "target_iou", "shift_iou", "fg_miou"],
            "thin": ["iou", "f1", "tol_f1", "boundary_f1", "target_iou", "shift_iou", "fg_miou"],
            "colony": ["det_f1", "shift_det_f1"]}[task]
    out = {k: 0.0 for k in zero}
    out[primary] = 0.0
    if study == "wheat":
        out.update(head_iou=0.0, head_tol_f1=0.0, head_boundary_f1=0.0)
    return out


def is_finite(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))
