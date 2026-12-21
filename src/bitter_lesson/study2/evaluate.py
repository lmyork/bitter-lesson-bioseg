"""One output -> one row of scores: read (alpha, aspect, unpad), validity, decode, score (design §5.3, §6.2)."""

from __future__ import annotations

import cv2
import numpy as np

from . import config as C
from .decode import INSTANCE_PARAMS, colony_components, nearest_palette, vivid_instances
from .prepare import Mapping
from .readout import labels_to_ref, points_to_ref, read_output
from .scoring import score, score_invalid
from .studies import get
from .validity import classify, features

_ADAPTERS: dict = {}


def adapter(study: str):
    if study not in _ADAPTERS:
        _ADAPTERS[study] = get(study, **({"allow_demo": True} if study == "colonies" else {}))
    return _ADAPTERS[study]


def slice_ref(ref: dict, m: Mapping, base_hw: tuple[int, int]) -> dict:
    """Reference restricted to the mapping's ref_box (zoom arms score only the crop region)."""
    x0, y0, x1, y1 = m.ref_box
    if (x0, y0, x1, y1) == (0, 0, base_hw[1], base_hw[0]):
        return ref
    out = dict(ref)
    for k in ("labels", "roi"):
        if k in ref:
            out[k] = ref[k][y0:y1, x0:x1]
    if "boxes" in ref:
        b = ref["boxes"].copy()
        b[:, 0] -= x0
        b[:, 1] -= y0
        cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
        keep = (cx >= 0) & (cy >= 0) & (cx < x1 - x0) & (cy < y1 - y0)
        out["boxes"] = b[keep]
    return out


def ref_target_px(ref: dict) -> int:
    """Target pixels (or colony boxes) in the scored reference region."""
    if "boxes" in ref:
        return int(len(ref["boxes"]))
    lab = ref.get("labels")
    if lab is None:
        return -1
    t = np.asarray(lab) > 0
    if "roi" in ref:
        t &= np.asarray(ref["roi"]) > 0
    return int(t.sum())


def evaluate(study: str, data: bytes | None, m: Mapping, ref: dict, input_png: bytes, base_hw: tuple[int, int],
             error: str | None = None) -> dict:
    sd = C.STUDY[study]
    a = adapter(study)
    ref = slice_ref(ref, m, base_hw)
    row: dict = {"study": study, "ref_target_px": ref_target_px(ref)}
    if data is None:
        row.update(valid=False, invalid_type="refusal", error=error, **score_invalid(study, sd.task, sd.primary))
        return row
    try:
        r = read_output(data, m)
    except ValueError as e:
        row.update(valid=False, invalid_type="refusal", error=str(e), **score_invalid(study, sd.task, sd.primary))
        return row
    row.update({f"out_{k}": v for k, v in r.flags.items()})
    inp = cv2.imdecode(np.frombuffer(input_png, np.uint8), cv2.IMREAD_COLOR)
    bx = m.box
    inp_content = inp[int(round(bx[1])):int(round(bx[3])), int(round(bx[0])):int(round(bx[2]))]
    if r.content.size == 0:
        row.update(valid=False, invalid_type="invented", **score_invalid(study, sd.task, sd.primary))
        return row
    f = features(r.content, inp_content, a.palette_bgr, sd.task)
    row.update({f"vf_{k}": v for k, v in f.items()})
    pred: dict = {}
    if sd.task == "colony":
        comps = colony_components(r.content, a.palette_bgr, r.grid_scale)
        px, py = points_to_ref(np.array([c["cx"] for c in comps]), np.array([c["cy"] for c in comps]), r)
        pb = np.array([[c["x"] / r.per_ref[0], c["y"] / r.per_ref[1], c["w"] / r.per_ref[0], c["h"] / r.per_ref[1]]
                       for c in comps]).reshape(-1, 4)
        pred = {"px": px, "py": py, "pboxes": pb}
        tfrac = sum(c["area"] for c in comps) / max(1, r.content.shape[0] * r.content.shape[1])
    elif sd.task == "instance":
        inst, info = vivid_instances(r.content, **INSTANCE_PARAMS[study])
        row.update({f"dec_{k}": v for k, v in info.items()})
        pred = {"labels": labels_to_ref(inst.astype(np.uint16), m).astype(np.int32)}
        tfrac = float((inst > 0).mean())
    else:
        cls, dist = nearest_palette(r.content, a.palette_bgr)
        row["palette_fit_rgb60"] = float((dist < C.PALETTE_QC_RGB).mean())
        pred = {"labels": labels_to_ref(cls, m)}
        tfrac = float((cls > 0).mean())
    # where the scored region holds no target (a zoom crop chosen from the image alone can miss it), an empty map
    # is the correct answer (CHANGELOG 47)
    kind = classify(f, tfrac, empty_ok=row["ref_target_px"] == 0, task=sd.task)
    # validity is descriptive (CHANGELOG 55): it feeds "follows the format" and the gated sensitivity analysis.
    # Every output that holds an image is scored as decoded; only refusals and frames with no content score 0.
    row["valid"], row["invalid_type"] = kind == "valid", (None if kind == "valid" else kind)
    row.update(score(study, sd.task, pred, ref, m))
    return row
