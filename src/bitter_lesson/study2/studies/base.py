"""Shared machinery for study adapters.

An adapter answers four questions for its study:
  candidates()  every eligible image in the test pool, with unit, cluster and stratum (no pixels read)
  load(c)       the native image and the full-resolution reference for one candidate
  crop(...)     the image-only crop (design §5.2), applied identically for every model
  eligible(s)   technical eligibility fixed in advance (mask present, separable pot, countable plate)

Pixels are fetched lazily from the source archives (HTTP range requests into Zenodo / Hugging Face
zips, or local archives) and cached under data/study2/cache/<study>/. Downloaded bytes are untrusted
data: they are only ever decoded as images, JSON or numpy arrays (allow_pickle=False)."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .. import config as C


@dataclass
class Candidate:
    study: str
    image_id: str          # unique within the study
    unit: str              # independent unit (one image per unit)
    cluster: str           # coarser grouping for sensitivity clustering and caps
    stratum: str           # biological stratum used first in the balanced draw
    split: str
    src: dict = field(default_factory=dict)   # how to fetch
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Candidate":
        return Candidate(**d)


@dataclass
class Sample:
    """A prepared-to-be sample: the cropped image and its reference in the same (reference) coordinates."""
    image: np.ndarray                 # BGR uint8, the study crop of the native image
    ref: dict                         # 'labels' (+ 'roi', 'n_classes') or 'boxes' (+ 'species')
    crop: dict                        # how the crop was taken, in native coordinates
    meta: dict = field(default_factory=dict)


class ZipSource:
    """Members of a (remote or local) zip archive, cached on disk by member name."""

    def __init__(self, study: str, url_or_path: str, tag: str = "zip"):
        self.study, self.loc, self.tag = study, url_or_path, tag
        self.dir = C.CACHE / study / tag
        self._zf = None
        self._fh = None

    def _open(self) -> zipfile.ZipFile:
        if self._zf is None:
            if re.match(r"https?://", self.loc):
                from ...datasets.remote_zip import HTTPSeekableFile
                self._fh = HTTPSeekableFile(self.loc)
                self._zf = zipfile.ZipFile(self._fh, "r")
            else:
                self._zf = zipfile.ZipFile(self.loc, "r")
        return self._zf

    def names(self) -> list[str]:
        p = self.dir / "_names.json"
        if p.is_file():
            return json.loads(p.read_text())
        names = self._open().namelist()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(names))
        return names

    def read(self, name: str) -> bytes:
        h = hashlib.sha1(name.encode()).hexdigest()[:16]
        p = self.dir / "files" / f"{h}{Path(name).suffix.lower()}"
        if p.is_file():
            return p.read_bytes()
        data = self._open().read(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return data

    def image(self, name: str, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
        arr = cv2.imdecode(np.frombuffer(self.read(name), np.uint8), flags)
        if arr is None:
            raise ValueError(f"cannot decode {name}")
        return arr

    def npy(self, name: str) -> np.ndarray:
        return np.load(io.BytesIO(self.read(name)), allow_pickle=False)


def stable_seed(base: int, *parts) -> int:
    """Deterministic seed from a base and any labels (independent of Python's hash randomisation)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return (base + int.from_bytes(h[:4], "little")) % (2 ** 32)


def to_bgr8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint16:
        img = (img / 257.0 + 0.5).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return img[..., :3].copy()
    return img


def pixel_hash(img: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(img).tobytes() + str(img.shape).encode()).hexdigest()


def dhash(img: np.ndarray, size: int = 16) -> int:
    """Difference hash for near-duplicate screening."""
    g = cv2.cvtColor(to_bgr8(img), cv2.COLOR_BGR2GRAY)
    s = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def max_variance_window(img: np.ndarray, side: int, valid: np.ndarray | None = None, seed: int = 0,
                        stride: int = 8) -> tuple[int, int]:
    """Top-left of the side x side window with the highest grey-level variance (image-only rule).
    Windows must lie fully inside `valid` when given. Ties (within 1e-9) broken by seed."""
    g = cv2.cvtColor(to_bgr8(img), cv2.COLOR_BGR2GRAY).astype(np.float64)
    H, W = g.shape
    if side > min(H, W):
        raise ValueError("window larger than image")
    ii = cv2.integral(g)
    ii2 = cv2.integral(g * g)
    ys = np.arange(0, H - side + 1, stride)
    xs = np.arange(0, W - side + 1, stride)
    if ys[-1] != H - side:
        ys = np.r_[ys, H - side]
    if xs[-1] != W - side:
        xs = np.r_[xs, W - side]
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    def box(I):
        return I[Y + side, X + side] - I[Y, X + side] - I[Y + side, X] + I[Y, X]
    n = side * side
    var = box(ii2) / n - (box(ii) / n) ** 2
    if valid is not None:
        iv = cv2.integral((~valid.astype(bool)).astype(np.uint8))
        bad = box(iv.astype(np.float64)) > 0
        var = np.where(bad, -np.inf, var)
    best = var.max()
    if not np.isfinite(best):
        raise ValueError("no valid window")
    ties = np.argwhere(var >= best - 1e-9)
    k = np.random.default_rng(seed).integers(len(ties)) if len(ties) > 1 else 0
    iy, ix = ties[k]
    return int(X[iy, ix]), int(Y[iy, ix])


class StudyAdapter(ABC):
    key: str
    task: str
    palette: list[tuple[str, tuple[int, int, int]]]   # (name, RGB) in class order; index 0 is background
    n_classes: int = 2

    @abstractmethod
    def candidates(self) -> list[Candidate]:
        ...

    @abstractmethod
    def load(self, c: Candidate) -> Sample:
        ...

    def eligible(self, s: Sample) -> tuple[bool, str]:
        lab = s.ref.get("labels")
        if lab is not None and not (lab > 0).any():
            return False, "empty reference"
        return True, ""

    def excluded_units(self) -> dict[str, str]:
        """Units used in paper 1, pilots or development: unit -> reason."""
        return {}

    def excluded_pixel_hashes(self) -> dict[str, str]:
        """Pixel hashes of paper-1/pilot images whose unit IDs are unknown (matched after loading)."""
        return {}

    @property
    def palette_bgr(self) -> np.ndarray:
        return np.array([c[::-1] for _, c in self.palette], np.int32)


def prepared_records(dataset_id: str) -> list[dict]:
    p = C.ROOT / "data" / "prepared" / dataset_id / "manifest.json"
    return json.loads(p.read_text())["records"] if p.is_file() else []


def read_units_csv(name: str) -> list[dict]:
    import csv
    with open(C.AUDIT / f"{name}_units.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# One target colour for every two-class study (binary, thin network, colony counting): magenta, which no plant,
# soil, agar or stain in these images has naturally, so a returned photo cannot pass for a label map.
BINARY_TARGET_RGB = (255, 0, 255)
