"""Instance-F1 matching convention (metrics.hungarian_f1_sweep): one assignment maximising total IoU, then
thresholded. Pinned so a change of convention is a deliberate decision, not an accident."""

import numpy as np

from bitter_lesson.metrics import hungarian_f1_sweep


def test_max_total_iou_assignment_then_threshold():
    # diagonal total 1.35 beats anti-diagonal 1.20, so the 0.45 pair is kept and fails the 0.5 threshold,
    # although pairing off the diagonal would give two matches above 0.5
    iou = np.array([[0.90, 0.60], [0.60, 0.45]])
    f1 = hungarian_f1_sweep(iou)
    assert f1["0.50"] == 2 * 1 / 4
    assert f1["0.90"] == 2 * 1 / 4


def test_empty_sides_score_zero():
    assert hungarian_f1_sweep(np.zeros((0, 3)))["0.50"] == 0.0
    assert hungarian_f1_sweep(np.zeros((2, 0)))["0.50"] == 0.0
