"""Reading a model output (design §5.3): magic bytes, alpha, aspect fidelity, unpadding, and the
mapping from output-grid pixels back to reference coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import config as C
from .decode import resize_labels
from .prepare import Mapping


def sniff(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    return "unknown"


def decode_bytes(data: bytes) -> tuple[np.ndarray, dict]:
    """Decode with alpha; composite any alpha onto black. Returns BGR uint8 and facts about the file."""
    fmt = sniff(data)
    raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"undecodable output ({fmt}, {len(data)} bytes)")
    info = {"format": fmt, "bytes": len(data), "dtype": str(raw.dtype)}
    if raw.dtype == np.uint16:
        raw = (raw / 257.0 + 0.5).astype(np.uint8)
    if raw.ndim == 2:
        info["channels"] = 1
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        info["alpha"] = False
    else:
        info["channels"] = raw.shape[2]
        if raw.shape[2] == 4:
            a = raw[..., 3:4].astype(np.float32) / 255.0
            info["alpha"] = True
            info["alpha_min"] = int(raw[..., 3].min())
            info["alpha_transparent_pct"] = round(float((raw[..., 3] < 255).mean() * 100), 3)
            bgr = (raw[..., :3].astype(np.float32) * a + 0.5).astype(np.uint8)  # over black
        else:
            info["alpha"] = False
            bgr = raw[..., :3].copy()
    info["height"], info["width"] = bgr.shape[:2]
    return bgr, info


@dataclass
class Readout:
    content: np.ndarray        # BGR content region on the output grid
    origin: tuple[float, float]  # top-left of the content box on the output grid (float)
    per_ref: tuple[float, float]  # output pixels per reference pixel (x, y)
    grid_scale: float          # output pixels per 1024-canvas pixel (mean of x, y)
    flags: dict


def read_output(data: bytes, m: Mapping) -> Readout:
    """Full frame is mapped proportionally onto the requested canvas (a stretch if the aspect differs,
    which is flagged), then the content box is cut out on the output grid."""
    bgr, info = decode_bytes(data)
    oh, ow = bgr.shape[:2]
    req = m.canvas_w / m.canvas_h
    got = ow / oh
    flags = dict(info)
    flags["aspect_requested"] = round(req, 4)
    flags["aspect_returned"] = round(got, 4)
    flags["aspect_mismatch"] = bool(abs(got / req - 1) > C.ASPECT_TOL)
    sx, sy = ow / m.canvas_w, oh / m.canvas_h
    x0, y0, x1, y1 = m.box
    ix0, iy0 = max(0, int(round(x0 * sx))), max(0, int(round(y0 * sy)))
    ix1, iy1 = min(ow, int(round(x1 * sx))), min(oh, int(round(y1 * sy)))
    content = bgr[iy0:iy1, ix0:ix1]
    # border check: the grey padding should have been painted black (prompt); report what came back
    if (ix0, iy0, ix1, iy1) != (0, 0, ow, oh):
        pad = np.ones((oh, ow), bool)
        pad[iy0:iy1, ix0:ix1] = False
        pv = bgr[pad].astype(np.int32)
        flags["pad_black_pct"] = round(float((pv.max(1) < 40).mean() * 100), 2) if len(pv) else None
        flags["pad_grey_pct"] = round(float((np.abs(pv - 128).max(1) < 20).mean() * 100), 2) if len(pv) else None
    per_ref = ((ix1 - ix0) / m.ref_w, (iy1 - iy0) / m.ref_h)
    return Readout(content, (float(ix0), float(iy0)), per_ref, float((sx + sy) / 2), flags)


def labels_to_ref(labels_out: np.ndarray, m: Mapping) -> np.ndarray:
    """Labels on the output content grid -> reference resolution (pixel-centred nearest)."""
    return resize_labels(labels_out, (m.ref_w, m.ref_h))


def points_to_ref(xs: np.ndarray, ys: np.ndarray, r: Readout) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-index coordinates on the content grid -> pixel-index coordinates in the reference crop."""
    return (np.asarray(xs) + 0.5) / r.per_ref[0] - 0.5, (np.asarray(ys) + 0.5) / r.per_ref[1] - 0.5
