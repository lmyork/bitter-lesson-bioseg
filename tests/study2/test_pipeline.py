"""Offline fixtures for the runner pipeline (design §4.4): oracle labels, JPEG round trips, 1-px
translations, alpha, wrong aspect ratios, grey-border handling; plus metrics and decoders."""

import cv2
import numpy as np
import pytest

from bitter_lesson.study2 import config as C
from bitter_lesson.study2.decode import INSTANCE_PARAMS, colony_components, nearest_palette, vivid_instances
from bitter_lesson.study2.evaluate import evaluate
from bitter_lesson.study2.image_metrics import ciede2000, image_metrics, local_thickness
from bitter_lesson.study2.prepare import build_canvas, canvas_size, encode_png, nearest_aspect
from bitter_lesson.study2.readout import decode_bytes, read_output, sniff
from bitter_lesson.study2.roundtrip import colour_instances, oracle_bytes, roundtrip
from bitter_lesson.study2.scoring import best_shift, colony_scores, iou, match_colonies, miou, tolerant_f1

from conftest import blobs


# ------------------------------------------------------------------ preparation
@pytest.mark.parametrize("w,h,asp", [(1000, 1000, "1:1"), (1600, 1200, "4:3"), (1200, 1600, "3:4"),
                                     (1920, 1080, "16:9"), (720, 510, "4:3"), (510, 720, "3:4"), (3000, 1000, "16:9")])
def test_aspect_and_mapping(w, h, asp, rng):
    assert nearest_aspect(w, h) == asp
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    canvas, m = build_canvas(img)
    assert (canvas.shape[1], canvas.shape[0]) == canvas_size(asp)
    assert max(canvas.shape[:2]) == 1024
    x0, y0, x1, y1 = m.box
    assert abs((x1 - x0) / (y1 - y0) - w / h) < 0.02
    # padding is grey and outside the content box
    if x0 > 1:
        assert (canvas[:, : max(0, int(x0) - 3)] == 128).all()  # bicubic upscaling bleeds <= 2 px
    if y0 > 1:
        assert (canvas[: max(0, int(y0) - 3)] == 128).all()


def test_png_lossless(rng):
    img = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    data = encode_png(img)
    assert sniff(data) == "png"
    back, info = decode_bytes(data)
    assert np.array_equal(back, img) and info["alpha"] is False


def test_alpha_composited_on_black():
    rgba = np.zeros((10, 10, 4), np.uint8)
    rgba[..., 2] = 255
    rgba[..., 3] = 0
    rgba[:5, :, 3] = 255
    ok, buf = cv2.imencode(".png", rgba)
    bgr, info = decode_bytes(buf.tobytes())
    assert info["alpha"] and (bgr[5:] == 0).all() and (bgr[:5, :, 2] == 255).all()


# ------------------------------------------------------------------ oracle round trips per task
def _prep(study, img, ref):
    canvas, m = build_canvas(img)
    return m, encode_png(canvas)


def test_binary_oracle_native_and_grids(rng):
    img, lab = blobs(600, 800, 12, rng)
    ref = {"labels": lab}
    m, png = _prep("lesions", img, ref)
    r = roundtrip("lesions", None, ref, m, png, lab.shape)
    assert r["valid"] and r["iou"] == pytest.approx(1.0)
    for grid in [(1184, 880), (1024, 768), (832, 624)]:  # model grids for 4:3
        r = roundtrip("lesions", "nb3", ref, m, png, lab.shape, grid=grid)
        assert r["iou"] > 0.95


def test_wrong_aspect_is_flagged_and_stretched(rng):
    img, lab = blobs(600, 800, 8, rng)
    ref = {"labels": lab}
    m, png = _prep("lesions", img, ref)
    data = oracle_bytes("lesions", ref, m, (1024, 1024))  # square returned for a 4:3 request
    r = evaluate("lesions", data, m, ref, png, lab.shape)
    assert r["out_aspect_mismatch"] is True
    assert r["iou"] > 0.9  # the full frame is stretched back


def test_one_pixel_translation_detected(rng):
    img, lab = blobs(512, 512, 10, rng, rmin=3, rmax=8)
    ref = {"labels": lab}
    m, png = _prep("scs", img, ref)
    data = oracle_bytes("scs", ref, m, (1024, 1024))
    arr, _ = decode_bytes(data)
    shifted = np.roll(arr, (0, 6), axis=(0, 1))
    ok, buf = cv2.imencode(".png", shifted)
    r = evaluate("scs", buf.tobytes(), m, ref, png, lab.shape)
    assert r["shift_iou"] > r["iou"] + 0.05
    assert abs(r["shift_dx_ref"] + 3) <= 1  # 6 output px = 3 reference px at 2x


def test_jpeg_round_trip_degrades_little(rng):
    img, lab = blobs(512, 512, 10, rng)
    ref = {"labels": lab}
    m, png = _prep("scs", img, ref)
    data = oracle_bytes("scs", ref, m, (1024, 1024), codec="jpeg")
    assert sniff(data) == "jpeg"
    r = evaluate("scs", data, m, ref, png, lab.shape)
    assert r["iou"] > 0.97


def test_grey_border_painted_grey_is_reported(rng):
    img, lab = blobs(400, 800, 6, rng)  # 16:9 with padding top and bottom
    ref = {"labels": lab}
    m, png = _prep("lesions", img, ref)
    frame, _ = decode_bytes(oracle_bytes("lesions", ref, m, (1024, 576)))
    frame[: int(m.box[1])] = 128
    frame[int(round(m.box[3])):] = 128
    ok, buf = cv2.imencode(".png", frame)
    r = evaluate("lesions", buf.tobytes(), m, ref, png, lab.shape)
    assert r["out_pad_grey_pct"] > 90 and r["iou"] > 0.95


def test_semantic_oracle(rng):
    img, lab = blobs(512, 512, 30, rng, classes=3)
    ref = {"labels": lab, "n_classes": 4}
    m, png = _prep("wheat", img, ref)
    r = roundtrip("wheat", None, ref, m, png, lab.shape)
    assert r["miou"] == pytest.approx(1.0) and r["valid"]


def test_thin_with_roi(rng):
    lab = np.zeros((600, 600), np.uint8)
    for k in range(20):
        cv2.line(lab, (int(rng.integers(0, 600)), 0), (int(rng.integers(0, 600)), 599), 1, 2)
    roi = np.zeros_like(lab, bool)
    roi[50:550, 50:550] = True
    img = np.where(lab[..., None] > 0, 60, 200).astype(np.uint8).repeat(3, 2)
    ref = {"labels": (lab & roi).astype(np.uint8), "roi": roi}
    m, png = _prep("veins", img, ref)
    r = roundtrip("veins", None, ref, m, png, lab.shape)
    assert r["iou"] == pytest.approx(1.0)
    assert r["invented_share"] == pytest.approx(0.0)


def test_instance_oracle_non_nb3_palette(rng):
    img, _ = blobs(512, 512, 1, rng)
    inst = np.zeros((512, 512), np.int32)
    k = 1
    for y in range(0, 512, 64):
        for x in range(0, 512, 64):
            inst[y + 2:y + 62, x + 2:x + 62] = k
            k += 1
    ref = {"labels": inst}
    m, png = _prep("cells", img, ref)
    r = roundtrip("cells", None, ref, m, png, inst.shape)
    assert r["f1_050"] == pytest.approx(1.0)
    # a different (non-NB3) palette at a smaller grid
    pal = np.array([[0, 128, 255], [255, 0, 128], [128, 255, 0], [255, 255, 0], [0, 255, 255], [255, 0, 255]], np.uint8)
    out = colour_instances(cv2.resize(inst.astype(np.uint16), (832, 832), interpolation=cv2.INTER_NEAREST_EXACT).astype(np.int32), pal)
    dec, info = vivid_instances(out, **INSTANCE_PARAMS["cells"])
    assert abs(info["n_instances"] - 64) <= 2


def test_colony_oracle_and_matching(rng):
    H, W = 3000, 4000
    boxes = []
    for i in range(40):
        s = int(rng.integers(30, 120))
        boxes.append([int(rng.integers(0, W - s)), int(rng.integers(0, H - s)), s, s])
    boxes = np.array(boxes, float)
    img = np.full((H, W, 3), 200, np.uint8)
    ref = {"boxes": boxes}
    m, png = _prep("colonies", img, ref)
    r = roundtrip("colonies", None, ref, m, png, (H, W))
    assert r["det_f1"] > 0.9  # overlapping random boxes can merge; at native res near 1
    # one-to-one matching: two centroids in one box give one TP
    mt = match_colonies(np.array([10.0, 12.0]), np.array([10.0, 11.0]), np.array([[0, 0, 30, 30.0]]))
    assert (mt >= 0).sum() == 1
    s = colony_scores(np.array([10.0, 12.0]), np.array([10.0, 11.0]), np.zeros((2, 4)) + [0, 0, 30, 30],
                      np.array([[0, 0, 30, 30.0]]))
    assert s["det_f1"] == pytest.approx(2 / 3) and s["count_bias"] == 1


def test_colony_count_right_but_wrong_place_scores_low():
    boxes = np.array([[0, 0, 10, 10], [100, 100, 10, 10]], float)
    s = colony_scores(np.array([50.0, 60.0]), np.array([50.0, 60.0]), np.zeros((2, 4)), boxes)
    assert s["count_bias"] == 0 and s["det_f1"] == 0


# ------------------------------------------------------------------ metrics
def test_miou_convention():
    g = np.array([[0, 0, 1, 1]])
    p = np.array([[0, 0, 1, 2]])
    v, per = miou(p, g, 4)
    assert 3 not in per and per[2] == 0.0 and v == pytest.approx(np.mean([1.0, 0.5, 0.0]))


def test_best_shift_exact(rng):
    _, g = blobs(200, 200, 8, rng)
    p = np.roll(g, (3, -5), axis=(0, 1))
    dx, dy, s = best_shift(p, g, 10)
    assert (dx, dy) == (5, -3) and s > 0.95


def test_tolerant_f1():
    g = np.zeros((50, 50), bool)
    g[25, 5:45] = True
    p = np.roll(g, 2, axis=0)
    assert iou(p, g) == 0 and tolerant_f1(p, g, 3) == 1.0


def test_local_thickness_and_ciede2000():
    for wd in (1, 3, 7, 20):
        t = np.zeros((100, 100), bool)
        t[10:90, 50 - wd // 2:50 - wd // 2 + wd] = True
        assert abs(np.median(local_thickness(t)) - wd) <= 1
    assert abs(float(ciede2000([50, 2.6772, -79.7751], [50, 0, -82.7485])) - 2.0425) < 1e-3


def test_image_metrics_defined(rng):
    img, lab = blobs(512, 512, 10, rng)
    m = image_metrics(img, lab > 0)
    assert m["thick_p10"] > 5 and m["bhatt"] > 1


def test_nearest_palette():
    pal = np.array([[0, 0, 0], [0, 0, 255]])
    img = np.array([[[10, 10, 10], [20, 20, 240]]], np.uint8)
    cls, d = nearest_palette(img, pal)
    assert cls.tolist() == [[0, 1]]


# ------------------------------------------------------------------ benchmark scorecard (§7.4)
def _anchor_row(study, ref, m, png, hw, image_id="x"):
    from bitter_lesson.study2.benchmark import ceilings, floors
    r = {"study": study, "image_id": image_id, "arm": "base"}
    sref = dict(ref, hw=hw) if "boxes" in ref else ref
    r.update(floors(study, sref, m))
    r.update(ceilings(study, ref, m, png, hw))
    return r


@pytest.mark.parametrize("study,classes", [("lesions", 1), ("wheat", 3)])
def test_scorecard_perfect_one_blank_zero_photo_fails_format(study, classes, rng):
    import pandas as pd
    from bitter_lesson.study2.analysis.scorecard import add_scores
    img, lab = blobs(400, 800, 14, rng, classes=classes)   # 16:9: padding top and bottom
    ref = {"labels": lab, "n_classes": 4} if study == "wheat" else {"labels": lab}
    m, png = _prep(study, img, ref)
    anc = pd.DataFrame([_anchor_row(study, ref, m, png, lab.shape)])
    assert anc["primary_ceil"].iloc[0] > 0.9 and anc["pure_ceil"].iloc[0] > 0.99
    if study == "lesions":
        assert anc["primary_floor"].iloc[0] == pytest.approx((lab > 0).mean(), abs=0.01)  # all-foreground answer
    grid = (1024, 576)
    perfect = oracle_bytes(study, ref, m, grid)
    blank = cv2.imencode(".png", np.zeros((576, 1024, 3), np.uint8))[1].tobytes()
    photo = cv2.imencode(".png", cv2.resize(cv2.imdecode(np.frombuffer(png, np.uint8), 1), grid))[1].tobytes()
    rows = []
    fr, _ = decode_bytes(perfect)
    shifted = cv2.imencode(".png", np.roll(fr, 10, axis=1))[1].tobytes()   # 10 px to the right on the grid
    for name, data in (("perfect", perfect), ("blank", blank), ("photo", photo), ("refusal", None),
                       ("shifted", shifted)):
        r = evaluate(study, data, m, ref, png, lab.shape)
        r.update(image_id="x", model=name, draw=1, arm="base")
        rows.append(r)
    d = add_scores(pd.DataFrame(rows), anc).set_index("model")
    assert d.loc["perfect", "overall"] == pytest.approx(1.0, abs=0.01)
    assert d.loc["perfect", ["format", "coded", "pure", "foreground", "alignment"]].min() > 0.98
    assert d.loc["blank", "overall"] == 0 and d.loc["blank", "foreground"] == 0
    # the returned photo fails the format and scores 0 on coding and purity, but its primary score is the decoded
    # score (CHANGELOG 55); this toy photo is flat blobs, so it decodes well
    assert d.loc["photo", "format_valid_map"] == 0 and d.loc["photo", "format"] < 1
    assert d.loc["photo", ["coded", "pure"]].max() == 0 and d.loc["photo", "overall"] > 0
    assert d.loc["refusal", ["overall", "format", "coded", "pure"]].max() == 0
    assert d.loc["perfect", "alignment"] == 1 and d.loc["shifted", "alignment"] == 0
    assert d.loc["shifted", "raw_shift_px"] == pytest.approx(10, abs=1.5)
    assert anc["fg_floor"].iloc[0] < 0.5   # mean of fg and bg IoU: a constant answer stays low


def test_scorecard_colonies_and_counting(rng):
    import pandas as pd
    from bitter_lesson.study2.analysis.scorecard import add_scores
    img = np.full((600, 600, 3), 40, np.uint8)
    boxes = []
    for i in range(12):
        x, y = 60 + (i % 4) * 130, 80 + (i // 4) * 150
        cv2.circle(img, (x + 15, y + 15), 15, (220, 220, 220), -1)
        boxes.append([x, y, 30, 30])
    ref = {"boxes": np.array(boxes, float)}
    m, png = _prep("colonies", img, ref)
    anc = pd.DataFrame([_anchor_row("colonies", ref, m, png, img.shape[:2])])
    assert anc["primary_floor"].iloc[0] < 0.2 and anc["count_ceil"].iloc[0] == pytest.approx(1.0)
    r = evaluate("colonies", oracle_bytes("colonies", dict(ref, hw=img.shape[:2]), m, (1024, 1024)), m, ref, png,
                 img.shape[:2])
    r.update(image_id="x", model="perfect", draw=1, arm="base")
    d = add_scores(pd.DataFrame([r]), anc).iloc[0]
    assert d["overall"] == pytest.approx(1.0) and d["counting"] == pytest.approx(1.0)


def test_trait_agreement_separates_bias_from_order():
    from bitter_lesson.study2.analysis.exploratory import trait_agreement
    r = np.arange(1.0, 11.0)
    a = trait_agreement(r + 5, r)                       # a shared bias keeps the order
    assert a["bias"] == 5 and a["mae"] == 5 and a["rho"] == pytest.approx(1)
    b = trait_agreement(r[::-1], r)                     # no bias, order reversed
    assert b["bias"] == 0 and b["mae"] == 5 and b["rho"] == pytest.approx(-1)
    assert np.isnan(trait_agreement(np.ones(10), r)["rho"])


def test_published_comparison_interval():
    """The t interval is the textbook one, and a published score inside it is never called a clear difference."""
    from bitter_lesson.study2.published import t_interval
    m, lo, hi = t_interval([0.0, 1.0, 2.0, 3.0, 4.0])
    assert m == 2.0 and abs((hi - lo) / 2 - 2.776445 * (2.5 ** 0.5) / 5 ** 0.5) < 1e-5
