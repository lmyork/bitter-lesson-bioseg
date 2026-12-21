"""Output validity (design §6.2). An output is invalid if it is
  refusal      no image (error, refusal, undecodable)
  empty        a single colour / no target pixels (unless an empty map is correct for that image)
  photo        the photo returned or edited: nearly the input, or not a flat label map and similar to the input
  invented     a different scene: not a flat label map and not similar to the input
A flat map in the wrong shades is a label map: it is decoded to the nearest palette colour and penalised by
the scorecard's pure-colours score (§7.4), not made invalid (CHANGELOG 39).
Invalid outputs score 0 and are counted by type.

Thresholds are calibrated before the freeze on perfect labels (must all be valid) and synthetic
photo-like controls (must all be invalid), checked on the pilot outputs with a held-out half, then
frozen in THRESHOLDS (and logged in prereg/CHANGELOG.md)."""

from __future__ import annotations

import cv2
import numpy as np

from . import config as C
from .decode import nearest_palette

# Frozen after calibration (calibrate()); the values below are the pre-calibration defaults.
THRESHOLDS = {"flat_min": 0.60, "max_colours_95": 30, "input_corr_same": 0.90, "palette_fit_min": 0.60,
              "input_corr_photo": 0.30, "min_target_px_frac": 1e-4,
              "palette_pure_min": 0.50,       # "off the palette" for the returned-input test (CHANGELOG 48)
              "input_corr_copy": 0.97,        # near-copy of the input (CHANGELOG 48) ...
              "copy_pure_max": 0.95,          # ... unless almost every pixel is a pure palette colour
              "copy_max_colours": 6,          # ... and it has no more colours than a label map
              "max_control_pass_share": 0.01,
              "tex_share_max": 0.04}          # photo left behind (CHANGELOG 52): textured share away from map edges  # calibration gate: at most 1 % of photo-like controls accepted
_CAL = C.ROOT / "prereg" / "validity.json"
if _CAL.is_file():  # registered calibration result (calibration.py, §6.2)
    import json as _json
    THRESHOLDS.update(_json.loads(_CAL.read_text())["thresholds"])


def features(content: np.ndarray, input_content: np.ndarray, palette_bgr: np.ndarray | None, task: str) -> dict:
    """content = output content region; input_content = the image sent, resized to the same grid."""
    f = {}
    if task == "instance":
        # vivid instance maps: any flat colour counts; fit = share of black or saturated-bright pixels
        val = content.max(2).astype(int)
        sat = val - content.min(2).astype(int)
        f["palette_fit"] = float(((val < 40) | ((sat > 60) & (val > 120))).mean())
    else:
        _, dist = nearest_palette(content, palette_bgr)
        f["palette_fit"] = float((dist < C.PALETTE_QC_RGB).mean())
        # scorecard "pure colours" (§7.4): within PURE_RGB of a palette colour
        f["palette_pure"] = float((dist <= C.PURE_RGB).mean())
    sm = cv2.GaussianBlur(content, (3, 3), 0).astype(np.int16)
    step = np.zeros(content.shape[:2], np.int16)
    step[:, 1:] = np.abs(sm[:, 1:] - sm[:, :-1]).max(2)
    step[1:] = np.maximum(step[1:], np.abs(sm[1:] - sm[:-1]).max(2))
    f["flat"] = float((step < 12).mean())
    if task == "instance":
        # any flat colour is allowed: pure = near-black, or a vivid colour with no step to its neighbours
        raw = content.astype(np.int16)
        st = np.zeros(content.shape[:2], np.int16)
        st[:, 1:] = np.abs(raw[:, 1:] - raw[:, :-1]).max(2)
        st[:, :-1] = np.maximum(st[:, :-1], st[:, 1:])
        sv = np.zeros_like(st)
        sv[1:] = np.abs(raw[1:] - raw[:-1]).max(2)
        sv[:-1] = np.maximum(sv[:-1], sv[1:])
        st = np.maximum(st, sv)
        f["palette_pure"] = float(((val <= C.PURE_RGB) | ((sat > 60) & (val > 120) & (st <= C.PURE_RGB))).mean())
    g1 = cv2.cvtColor(content, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g0 = cv2.cvtColor(cv2.resize(input_content, g1.shape[::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float64)
    a, b = g0 - g0.mean(), g1 - g1.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    f["input_corr"] = float((a * b).sum() / den) if den > 0 else 0.0
    q = (content // 32).reshape(-1, 3).astype(np.int32)
    codes = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    cnt = np.sort(np.bincount(codes, minlength=512))[::-1]
    f["n_colours_95"] = int(np.searchsorted(np.cumsum(cnt), 0.95 * cnt.sum()) + 1)
    f["top_colour_share"] = float(cnt[0] / cnt.sum())
    f.update(photo_left(content, g1, g0))
    return f


def photo_left(content: np.ndarray, g1: np.ndarray, g0: np.ndarray) -> dict:
    """Photo left behind (CHANGELOG 52). A label map, in any shades, is flat inside its regions; a photo with colour
    painted on, or tinted, keeps the input's fine texture somewhere. Away from the output's own colour edges (a band
    of EDGE_BAND px, which also holds JPEG ringing), measure
      tex_share    share of pixels whose 5x5 grey-level SD exceeds TEX_SD (texture present), and
      detail_corr  correlation of the output's fine detail (grey minus a Gaussian blur, sigma 1.5) with the input's
                   over those pixels (the texture is the input's, not invented)."""
    raw = content.astype(np.int16)
    e = np.zeros(g1.shape, bool)
    e[:, 1:] |= np.abs(raw[:, 1:] - raw[:, :-1]).max(2) > EDGE_STEP
    e[1:] |= np.abs(raw[1:] - raw[:-1]).max(2) > EDGE_STEP
    band = cv2.dilate(e.astype(np.uint8), np.ones((2 * EDGE_BAND + 1, 2 * EDGE_BAND + 1), np.uint8)) > 0
    inner = ~band
    if inner.sum() < 0.01 * inner.size:
        return {"tex_share": 0.0, "detail_corr": 0.0, "inner_share": float(inner.mean())}
    mu = cv2.blur(g1, (5, 5))
    sd = np.sqrt(np.maximum(cv2.blur(g1 * g1, (5, 5)) - mu * mu, 0))
    tex = sd > TEX_SD
    h1 = (g1 - cv2.GaussianBlur(g1, (0, 0), 1.5))[inner]
    h0 = (g0 - cv2.GaussianBlur(g0, (0, 0), 1.5))[inner]
    a, b = h1 - h1.mean(), h0 - h0.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return {"tex_share": float(tex[inner].mean()), "detail_corr": float((a * b).sum() / den) if den > 0 else 0.0,
            "inner_share": float(inner.mean())}


EDGE_STEP, EDGE_BAND, TEX_SD = 24, 4, 4.0  # fixed a priori (CHANGELOG 52): not tuned on any output


def is_label_map(f: dict, task: str | None = None, th: dict | None = None) -> bool:
    """Not a label map if either
      - the input came back: nearly the input *and* off the palette (a perfect map of bright objects on a dark
        background can correlate highly with the input, so similarity alone is not enough); or
      - it is textured like a photo: not flat *and* many colours. Each alone is normal in real label maps:
        thin roots and veins make a correct map unflat, and anti-aliased edges between many classes add
        colours. Instance maps need a colour per object, so for them flatness alone decides.
    Off-palette shades alone never make an output invalid: they are a purity fault (§7.4). Everything else
    is scored; a poor map simply scores low."""
    th = th or THRESHOLDS
    returned_input = returned_input_rule(f, th) or photo_left_rule(f, th)
    unflat = f["flat"] < th["flat_min"]
    textured = unflat if task == "instance" else (unflat and f["n_colours_95"] > th["max_colours_95"])
    return not returned_input and not textured


def photo_left_rule(f: dict, th: dict) -> bool:
    """Photo left behind (CHANGELOG 52): more than tex_share_max of the output, away from its own colour edges, still
    carries photo texture. A label map in any shades is flat there (perfect answers, JPEG copies and wrong-shade
    maps all score 0); painted or tinted photos do not."""
    return f.get("tex_share", 0.0) > th.get("tex_share_max", 1.0)


def returned_input_rule(f: dict, th: dict) -> bool:
    """The input came back (CHANGELOG 48): similar to the input (grey-level correlation >= 0.90) and mostly off the
    palette (< 50 % pure palette pixels); or a near-copy (correlation >= 0.97) that is not almost entirely pure
    palette colours in at most a label map's number of colours. A perfect map of bright objects on a dark background
    correlates highly with the input but is pure and has few colours, so it is not caught."""
    if f["input_corr"] >= th["input_corr_same"] and f["palette_pure"] < th["palette_pure_min"]:
        return True
    return f["input_corr"] >= th["input_corr_copy"] and (f["palette_pure"] < th["copy_pure_max"] or
                                                          f["n_colours_95"] > th["copy_max_colours"])


def classify(f: dict | None, target_frac: float | None, empty_ok: bool = False, th: dict | None = None,
             task: str | None = None) -> str:
    """'valid' or the invalid type. target_frac = share of predicted target pixels after decoding."""
    th = th or THRESHOLDS
    if f is None:
        return "refusal"
    if not is_label_map(f, task, th):
        # type only (descriptive, CHANGELOG 56): a painted or recoloured photo keeps the input's layout, so its grey
        # levels correlate with the input in either direction; an invented scene does not
        return "photo" if abs(f["input_corr"]) >= th["input_corr_photo"] else "invented"
    # empty = (almost) no target pixels after decoding. The single-colour share is used only when the target share
    # is unknown: a correct map of a sparse target (PRMI: 134 root pixels, 0.03 %) is > 99.9 % one colour
    # (CHANGELOG 46).
    if (target_frac < th["min_target_px_frac"]) if target_frac is not None else f["top_colour_share"] > 0.999:
        return "valid" if empty_ok else "empty"
    return "valid"


def synthetic_controls(img: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Photo-like controls that must be classed invalid: the input itself, a JPEG of it, a recoloured
    copy, a blurred copy, and a texture scene unrelated to the input."""
    out = {"input": img.copy()}
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    out["jpeg"] = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(int) + 60) % 180
    out["recoloured"] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    out["blurred"] = cv2.GaussianBlur(img, (9, 9), 3)
    noise = rng.integers(0, 255, (img.shape[0] // 8 + 1, img.shape[1] // 8 + 1, 3), dtype=np.uint8)
    out["scene"] = cv2.GaussianBlur(cv2.resize(noise, img.shape[1::-1], interpolation=cv2.INTER_CUBIC), (5, 5), 0)
    return out


def painted_controls(img: np.ndarray, perfect: np.ndarray) -> dict[str, np.ndarray]:
    """Photos with the answer drawn on (CHANGELOG 52), the failure seen most often by eye in the pilot. perfect = the
    perfect answer on the same grid (black = background). painted: target pixels set to their map colour, photo kept
    elsewhere; tinted: map colour blended 50:50 into the photo over the target; darkened: painted, with the photo
    elsewhere dimmed to 35 %."""
    tgt = perfect.max(2) > 0
    painted = img.copy()
    painted[tgt] = perfect[tgt]
    tinted = img.copy()
    tinted[tgt] = ((img[tgt].astype(np.uint16) + perfect[tgt]) // 2).astype(np.uint8)
    dark = (img.astype(np.float32) * 0.35).astype(np.uint8)
    dark[tgt] = perfect[tgt]
    return {"painted": painted, "tinted": tinted, "painted_dark": dark}


def calibrate(valid_feats: list[dict], invalid_feats: list[dict], strict: bool = True) -> dict:
    """Choose flat_min (0.30-0.90, steps of 0.005) so that the full rule (is_label_map) accepts every map that must
    be valid (perfect answers at native resolution and on the 1024 grid, flat maps in wrong shades) and accepts as
    few photo-like controls as possible; among the candidates that do, the midpoint of the widest run is chosen.
    Gate (CHANGELOG 48): every valid map accepted and at most max_control_pass_share of controls accepted; if not,
    strict=True raises and the rule must be revised and logged. Perfect separation of the synthetic controls is not
    required: a recoloured or blurred photo of a flat image can match a real map on every feature, and real maps
    reach an input correlation of 0.94 in the pilot; real outputs are checked by the blind by-eye sample."""
    th = dict(THRESHOLDS)
    grid = np.round(np.arange(0.30, 0.9001, 0.005), 3)

    def counts(fm):
        t = {**th, "flat_min": fm}
        return (sum(not is_label_map(f, f.get("task"), t) for f in valid_feats),
                sum(is_label_map(f, f.get("task"), t) for f in invalid_feats))
    cand = {float(fm): counts(fm) for fm in grid}
    ok = {fm: c for fm, c in cand.items() if c[0] == 0}
    best_n = min((c[1] for c in ok.values()), default=None)
    limit = th["max_control_pass_share"] * max(1, len(invalid_feats))
    if best_n is None or best_n > limit:
        bad_valid = min(c[0] for c in cand.values())
        msg = (f"validity gate failed: at best {bad_valid} valid maps rejected / "
               f"{best_n if best_n is not None else '-'} of {len(invalid_feats)} controls accepted (limit {limit:.0f})")
        if strict:
            raise ValueError(msg + ": revise the rule and log it")
        th.update(flat_min_margin=float("nan"), separated=False, gate=msg)
        return th
    good = sorted(fm for fm, c in ok.items() if c[1] == best_n)
    runs, cur = [], [good[0]]
    for a, b in zip(good, good[1:]):
        if b - a <= 0.0051:
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    best = max(runs, key=len)
    th["flat_min"] = float(round((best[0] + best[-1]) / 2, 3))
    th["flat_min_margin"] = float(round((best[-1] - best[0]) / 2, 3))
    th["separated"] = best_n == 0
    th["controls_accepted"] = int(best_n)
    t = dict(th)
    th["controls_accepted_detail"] = [{k: f.get(k) for k in ("study", "case", "input_corr", "flat", "n_colours_95",
                                                            "palette_fit")}
                                      for f in invalid_feats if is_label_map(f, f.get("task"), t)]
    th["valid_over_max_colours"] = int(sum(f["n_colours_95"] > th["max_colours_95"] for f in valid_feats))
    th["controls_caught"] = {
        "returned_input": int(sum(returned_input_rule(f, th) for f in invalid_feats)),
        "textured": int(sum(f["flat"] < th["flat_min"] and (f.get("task") == "instance" or
                                                            f["n_colours_95"] > th["max_colours_95"])
                            for f in invalid_feats))}
    th["n_valid"], th["n_controls"] = len(valid_feats), len(invalid_feats)
    return th
