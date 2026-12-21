import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def blobs(h, w, n, rng, rmin=6, rmax=20, classes=1):
    """Label map with n random discs (class ids 1..classes) and an image coloured per class."""
    import cv2
    lab = np.zeros((h, w), np.uint8)
    img = np.full((h, w, 3), (40, 90, 60), np.uint8)
    img = (img + rng.integers(0, 20, img.shape)).astype(np.uint8)
    cols = [(200, 220, 230), (30, 30, 200), (220, 60, 30), (90, 200, 250), (250, 250, 250)]
    for i in range(n):
        c = int(rng.integers(1, classes + 1))
        x, y, r = int(rng.integers(rmax, w - rmax)), int(rng.integers(rmax, h - rmax)), int(rng.integers(rmin, rmax))
        cv2.circle(lab, (x, y), r, c, -1)
    for c in range(1, classes + 1):
        img[lab == c] = cols[(c - 1) % len(cols)]
    return img, lab
