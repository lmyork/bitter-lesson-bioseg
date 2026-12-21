"""Input preparation (design §5.1-5.2): pad to the nearest allowed aspect with neutral grey, resize the
padded canvas to a 1024 px long side, encode once as lossless 8-bit sRGB PNG, and keep the exact
mapping between canvas, output grid and reference coordinates."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from . import config as C


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def aspect_value(aspect: str) -> float:
    a, b = (int(x) for x in aspect.split(":"))
    return a / b


def nearest_aspect(w: int, h: int, allowed: tuple[str, ...] = C.ASPECTS) -> str:
    """Allowed aspect closest to w/h on a log scale; ties go to the earlier entry (1:1 first)."""
    r = math.log(w / h)
    return min(allowed, key=lambda a: (abs(math.log(aspect_value(a)) - r), allowed.index(a)))


def canvas_size(aspect: str, long_side: int = C.CANVAS_LONG) -> tuple[int, int]:
    a = aspect_value(aspect)
    return (long_side, int(round(long_side / a))) if a >= 1 else (int(round(long_side * a)), long_side)


@dataclass(frozen=True)
class Mapping:
    """Where the reference region sits on the canvas sent to the model.

    canvas_w/h   size of the canvas sent (pixels)
    box          content rectangle on the canvas, floats (x0, y0, x1, y1) in canvas pixels
    ref_box      the same content in reference coordinates (x0, y0, x1, y1), integers
    aspect       requested aspect string
    """
    canvas_w: int
    canvas_h: int
    box: tuple[float, float, float, float]
    ref_box: tuple[int, int, int, int]
    aspect: str

    @property
    def ref_w(self) -> int:
        return self.ref_box[2] - self.ref_box[0]

    @property
    def ref_h(self) -> int:
        return self.ref_box[3] - self.ref_box[1]

    @property
    def out_px_per_ref_px(self) -> float:
        """Scale of the content on the 1024 canvas relative to reference pixels."""
        return (self.box[2] - self.box[0]) / self.ref_w

    def tol_ref_px(self, out_px: float) -> int:
        """Convert a tolerance in 1024-grid output pixels to reference pixels (at least 1)."""
        return max(1, int(round(out_px / self.out_px_per_ref_px)))

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Mapping":
        return Mapping(int(d["canvas_w"]), int(d["canvas_h"]), tuple(float(v) for v in d["box"]),
                       tuple(int(v) for v in d["ref_box"]), d["aspect"])


def _resize(img: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    h, w = img.shape[:2]
    if (w, h) == tuple(wh):
        return img.copy()
    shrink = wh[0] * wh[1] < w * h
    return cv2.resize(img, wh, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)


def build_canvas(img_bgr: np.ndarray, aspect: str | None = None,
                 ref_origin: tuple[int, int] = (0, 0)) -> tuple[np.ndarray, Mapping]:
    """Pad (centred, grey) to the aspect at native resolution, then resize the padded canvas.

    ref_origin is the top-left of img_bgr in reference coordinates (non-zero for zoom crops)."""
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8:
        raise ValueError("expected 8-bit 3-channel BGR image")
    h, w = img_bgr.shape[:2]
    aspect = aspect or nearest_aspect(w, h)
    a = aspect_value(aspect)
    # pad only along one axis, to within one pixel of the aspect
    pw, ph = (max(w, int(round(h * a))), h) if w / h <= a else (w, max(h, int(round(w / a))))
    pl, pt = (pw - w) // 2, (ph - h) // 2
    padded = np.empty((ph, pw, 3), np.uint8)
    padded[:] = C.PAD_GREY
    padded[pt:pt + h, pl:pl + w] = img_bgr
    cw, ch = canvas_size(aspect)
    canvas = _resize(padded, (cw, ch))
    sx, sy = cw / pw, ch / ph
    ox, oy = ref_origin
    m = Mapping(cw, ch, (pl * sx, pt * sy, (pl + w) * sx, (pt + h) * sy), (ox, oy, ox + w, oy + h), aspect)
    return canvas, m


def encode_png(img_bgr: np.ndarray) -> bytes:
    """Deterministic lossless PNG (8-bit sRGB, no alpha, fixed compression level)."""
    ok, buf = cv2.imencode(".png", img_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise RuntimeError("PNG encoding failed")
    data = buf.tobytes()
    back = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if back is None or back.shape != img_bgr.shape or not np.array_equal(back, img_bgr):
        raise RuntimeError("PNG round trip is not lossless")
    return data


def content_grid(m: Mapping) -> tuple[int, int, int, int]:
    """Integer content rectangle on the canvas (used to compute image metrics on the 1024 grid)."""
    x0, y0, x1, y1 = m.box
    return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))


def ref_on_canvas(labels: np.ndarray, m: Mapping) -> np.ndarray:
    """Reference labels resampled (nearest, pixel-centred) onto the canvas content grid."""
    x0, y0, x1, y1 = content_grid(m)
    return cv2.resize(labels, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST_EXACT)
