"""Selector, manipulations, statistics, providers (offline) and the validity rule."""

import json

import numpy as np
import pandas as pd
import pytest

from bitter_lesson.study2 import config as C
from bitter_lesson.study2.analysis import stats as S
from bitter_lesson.study2.manipulations import noise_challenge, zoom_arms
from bitter_lesson.study2.models import BY_TAG, MODELS, body
from bitter_lesson.study2.prepare import build_canvas, content_grid
from bitter_lesson.study2.providers import BudgetExceeded, Client, Ledger, cache_key, draw_seed
from bitter_lesson.study2.selector import draw, replace_duplicate
from bitter_lesson.study2.validity import calibrate, classify, features, synthetic_controls

from conftest import blobs


def fake_pool(n, strata, rng, study="cells", clusters=None):
    rows = []
    for i in range(n):
        rows.append({"candidate": {"image_id": f"im{i:03d}", "unit": f"u{i:03d}", "cluster": (clusters or strata)[i % len(clusters or strata)],
                                   "stratum": strata[i % len(strata)], "meta": {}},
                     "features": {"thick_p10": float(rng.lognormal()), "bhatt": float(rng.lognormal()), "n_ref": int(rng.integers(5, 80))},
                     "input_sha256": "x", "aspect": "1:1"})
    return rows


def test_selector_balance_caps_prefix(rng):
    pool = fake_pool(37, ["a", "b", "c"], rng, clusters=["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9"])
    d = draw("cells", pool)
    seq = d["sequence"]
    assert len(seq) == 20 and len({r["unit"] for r in seq}) == 20
    ids = {r["image_id"] for r in seq} | {r["image_id"] for r in d["dev"] + d["reserves"]}
    assert len(ids) == 24
    from collections import Counter
    c10 = Counter(r["cluster"] for r in seq[:10])
    c20 = Counter(r["cluster"] for r in seq)
    assert max(c10.values()) <= 2 and max(c20.values()) <= 3  # contributor caps
    s5 = Counter(r["stratum"] for r in seq[:6])
    assert set(s5.values()) == {2}  # strata balanced first
    assert draw("cells", pool) == d  # deterministic


def test_colony_strata_first_four(rng):
    pool = fake_pool(60, ["1_bsubtilis_single", "2_mixed_with_paeruginosa", "3_other_mixed", "4_other_single"], rng)
    d = draw("colonies", pool)
    assert {r["stratum"] for r in d["sequence"][:4]} == {"1_bsubtilis_single", "2_mixed_with_paeruginosa",
                                                         "3_other_mixed", "4_other_single"}


def test_shortfall_and_replacement(rng):
    pool = fake_pool(12, ["a"], rng)
    d = draw("scs", pool)
    assert len(d["sequence"]) == 8 and d["shortfall"] == 12
    first = d["sequence"][0]["image_id"]
    d = replace_duplicate(d, first)
    assert d["sequence"][0]["image_id"] != first and len(d["reserves"]) == 2


def test_zoom_arms_same_content(rng):
    img, lab = blobs(900, 1200, 20, rng)
    canvas, m = build_canvas(img)
    z = zoom_arms(img, canvas, m, "x")
    (c1, m1), (c2, m2) = z["zoom1x"], z["zoom2x"]
    assert m1.ref_box == m2.ref_box
    assert (m2.box[2] - m2.box[0]) == pytest.approx(2 * (m1.box[2] - m1.box[0]), abs=1)
    assert z["achieved_scale"]["zoom2x"] == pytest.approx(2 * z["achieved_scale"]["zoom1x"], rel=0.02)


def test_noise_dose_hits_target(rng):
    img, lab = blobs(512, 512, 12, rng)
    canvas, m = build_canvas(img)
    n = noise_challenge(canvas, m, {"labels": lab}, "binary", "scs", "x")
    assert n["within_tol"] and abs(n["ratio"] - 0.5) < 0.02
    # the noise is applied everywhere in the content (no spatial information from the reference)
    x0, y0, x1, y1 = content_grid(m)
    changed = (n["canvas"][y0:y1, x0:x1] != canvas[y0:y1, x0:x1]).any(-1)
    from bitter_lesson.study2.prepare import ref_on_canvas
    lc = ref_on_canvas(lab, m)
    assert changed[lc > 0].mean() > 0.5 and changed[lc == 0].mean() > 0.5


def test_holm():
    h = S.holm({"a": 0.01, "b": 0.04})
    assert h["a"]["reject"] and h["b"]["reject"]
    h = S.holm({"a": 0.03, "b": 0.04})
    assert not h["a"]["reject"] and not h["b"]["reject"]


def test_meta_known_values():
    z = np.arctanh(np.array([0.4, 0.5, 0.45, 0.3, 0.6]))
    v = np.full(5, 1.06 / 7)
    r = S.meta(z, v)
    assert 0.35 < r["rho"] < 0.55 and r["p_one_sided"] < 0.05 and r["se"] >= r["se_reml"]


def test_h1_detects_clear_breadth(rng):
    rows = []
    for s in [x.key for x in C.STUDIES]:
        for u in range(10):
            ue = rng.normal(0, 0.1)
            for m in ["nb3", "a", "b", "c"]:
                mu = 0.6 if m in ("nb3", "a", "b") else 0.2
                rows.append({"study": s, "unit": f"{s}{u}", "model": m, "y": mu + ue + rng.normal(0, 0.05)})
    r = S.h1_maxt(pd.DataFrame(rows), ["nb3", "a", "b", "c"], n_boot=500)
    assert r["holds"] and set(r["models_meeting"]) == {"a", "b"} and r["p"] < 0.025


def test_paired_effect_direction():
    d = pd.DataFrame({"study": ["s1"] * 3 + ["s2"] * 3, "image_id": list("abcabc"), "d": [0.1, 0.12, 0.08, 0.05, 0.07, 0.06]})
    r = S.paired_effect(d, n_boot=500)
    assert r["estimate"] > 0 and r["p"] < 0.05
    r2 = S.paired_effect(d.assign(d=-d["d"]), n_boot=500, alternative="less")
    assert r2["p"] < 0.05


def test_request_bodies_png_and_seeds():
    for m in MODELS:
        b = body(m, "p", "data:image/png;base64,AAA", "4:3", 123)
        if m.tag not in ("seedream4",):
            assert b.get("output_format", "png") == "png"
        assert ("seed" in b) == m.seed
        assert not any(k in b for k in m.drop)
    assert draw_seed("abc", "qwen3", 1) != draw_seed("abc", "qwen3", 2)
    m = BY_TAG["qwen3"]
    assert cache_key(m, "i", "p", {"seed": 1}, 1) != cache_key(m, "i", "p", {"seed": 1}, 2)


def test_ledger_caps(tmp_path):
    led = Ledger(tmp_path / "l.jsonl", cap=0.1, provider_caps={"fal": 0.1, "openrouter": 0.1})
    led.reserve("a", "fal", 0.06)
    with pytest.raises(BudgetExceeded):
        led.reserve("b", "fal", 0.06)  # in-flight reservation counts
    led.settle("a", 0.02)
    led.reserve("b", "fal", 0.06)
    assert led.totals()["total"] == pytest.approx(0.08)


def test_dry_client_makes_no_call(tmp_path, rng):
    from bitter_lesson.study2.prepare import encode_png
    c = Client({}, Ledger(tmp_path / "l.jsonl"), out_root=tmp_path / "calls", dry=True)
    r = c.call("nb3", "p", encode_png(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)), "1:1")
    assert not r.ok and r.record["error"] == "dry run"
    assert "FAL_KEY" not in json.dumps(r.record)


def test_validity_perfect_valid_controls_invalid(rng):
    from bitter_lesson.study2.roundtrip import oracle_bytes
    from bitter_lesson.study2.readout import decode_bytes
    from bitter_lesson.study2.studies import get
    img, lab = blobs(512, 512, 15, rng)
    canvas, m = build_canvas(img)
    pal = get("scs").palette_bgr
    perfect, _ = decode_bytes(oracle_bytes("scs", {"labels": lab}, m, (1024, 1024)))
    fv = features(perfect, img, pal, "binary")
    assert classify(fv, 0.1) == "valid"
    inv = []
    for name, ctrl in synthetic_controls(img, rng).items():
        f = features(ctrl, img, pal, "binary")
        inv.append(f)
        assert classify(f, 0.1) != "valid", name
    # a flat map in the wrong shades (darker, shifted hue) is still a label map: valid, but not pure
    dark = (perfect.astype(np.int16) * 0.6 + np.array([20, 40, 10])).clip(0, 255).astype(np.uint8)
    # compared with a textured photo: the synthetic "image" here is itself a flat map, so a recoloured map of it
    # is indistinguishable from the input returned in other shades (CHANGELOG 48)
    photo = np.clip(img.astype(int) + rng.normal(0, 45, img.shape), 0, 255).astype(np.uint8)
    fd = features(dark, photo, pal, "binary")
    assert classify(fd, 0.1) == "valid" and fd["palette_pure"] < 0.5 < fv["palette_pure"]
    th = calibrate([fv, fd], inv)
    assert th["controls_accepted"] <= 0.01 * th["n_controls"] and th["flat_min_margin"] >= 0  # gate (CHANGELOG 48)


def test_partial_spearman_removes_confounder():
    import numpy as np
    from bitter_lesson.study2.analysis.stats import partial_spearman_z, spearman_z
    rng = np.random.default_rng(3)
    w = rng.normal(size=200)
    x = w + 0.3 * rng.normal(size=200)
    y = w + 0.3 * rng.normal(size=200)
    z_raw = spearman_z(x, y)[0]
    z_par, v, n, note = partial_spearman_z(x, y, w)
    assert np.tanh(z_raw) > 0.7 and abs(np.tanh(z_par)) < 0.2
    assert v == 1.06 / (n - 4)


def test_illustrative_variants_merge_and_prompts():
    from bitter_lesson.study2 import illustrative as IL
    from bitter_lesson.study2 import config as CFG
    for k, v in IL.VARIANTS.items():
        assert v.study in CFG.STUDY
        if v.kind == "labels":
            assert len(v.merge) == len(v.palette) and v.merge[0] == 0
            assert max(v.merge) < max(2, len(v.merge))
        cols = [c for _, c in v.palette]
        assert len(set(cols)) == len(cols)
        t = IL.prompt(k)
        assert "label map" in t and ("second image" in t) == v.oneshot


def test_example_images_change_key_but_not_single_image_requests():
    from bitter_lesson.study2.models import BY_TAG, body
    from bitter_lesson.study2.providers import Client, Ledger
    import numpy as np
    from bitter_lesson.study2.prepare import encode_png
    png = encode_png(np.zeros((8, 8, 3), np.uint8))
    ex = encode_png(np.ones((8, 8, 3), np.uint8))
    c = Client({}, Ledger(), dry=True, drops={})
    b0, i0 = c.request_body(BY_TAG["nb3"], "p", png, "1:1", 1)
    b1, i1 = c.request_body(BY_TAG["nb3"], "p", png, "1:1", 1, (ex, ex))
    assert len(b0["image_urls"]) == 1 and len(b1["image_urls"]) == 3
    assert i0["input_sha256"] != i1["input_sha256"]
    bo = body(BY_TAG["mai27"], "p", "u", "1:1", 1, ("e",))
    assert len(bo["input_references"]) == 2
    import pytest
    with pytest.raises(ValueError):
        body(BY_TAG["kontext"], "p", "u", "1:1", 1, ("e",))


def test_dev_units_from_used_images_cost_no_pool_unit(rng):
    """CHANGELOG 35: the development unit comes from already-used units, so no benchmark unit is spent on the
    pilot; aspects missing from every development unit are covered across studies (§4.4)."""
    from bitter_lesson.study2.selector import cover_aspects
    pool = fake_pool(23, ["a", "b"], rng, study="fungal")
    for i, r in enumerate(pool):
        r["aspect"] = "1:1" if i % 3 else "4:3"
    used = fake_pool(3, ["a"], rng)
    for i, r in enumerate(used):
        r["candidate"]["image_id"] = r["candidate"]["unit"] = f"used{i}"
    assert draw("fungal", pool)["shortfall"] == 1                       # old rule: 1 dev + 3 reserves + 19
    d = draw("fungal", pool, used_rows=used)
    assert len(d["sequence"]) == 20 and len(d["reserves"]) == 3          # new rule: 3 reserves + 20
    assert [r["image_id"] for r in d["dev"]] and d["dev"][0]["image_id"].startswith("used") and d["dev"][0]["used"]
    assert draw("fungal", pool, used_rows=used) == d                     # deterministic
    assert d["dev"][0]["aspect"] == "1:1" and "4:3" in {r["aspect"] for r in d["sequence"]}
    # all 23 units drawn: no spare 4:3 unit, so the aspect is recorded as uncovered
    assert cover_aspects({"fungal": d}, {"fungal": used}, {"fungal": pool}) == []
    assert d["dev_uncovered_aspects"] == ["4:3"]
    # one more pool unit: the undrawn 4:3 unit becomes an extra development unit
    extra_row = fake_pool(1, ["a"], rng)[0]
    extra_row["candidate"]["image_id"] = extra_row["candidate"]["unit"] = "spare"
    extra_row["aspect"] = "4:3"
    d = draw("fungal", pool, used_rows=used)
    assert cover_aspects({"fungal": d}, {"fungal": used}, {"fungal": pool + [extra_row]}) == [("fungal", "4:3", "spare", False)]
    assert {r["aspect"] for r in d["sequence"]} <= {r["aspect"] for r in d["dev"]}


def test_colony_demo_fallback_excludes_illustrative_plates():
    from bitter_lesson.study2.illustrative import demo_mixed_plates
    from bitter_lesson.study2.studies.microbe_uav import Colonies
    a = Colonies(root=C.ROOT / "no_full_set_here", allow_demo=True)
    if not a.DEMO.is_dir():
        pytest.skip("AGAR demo not downloaded")
    assert set(a.excluded_units()) == {f"sample:{i}" for i in Colonies.ILLUSTRATIVE_DEMO}
    assert [c.image_id for c, _ in demo_mixed_plates()] == ["11884", "11761", "11764"]


def test_scorecard_skill_pairing_and_generations(rng):
    """Skill is (score - floor) / (ceiling - floor) clipped to [0, 1], undefined for a narrow range; paired
    comparisons separate a consistent small gap; T1 - T0 and the share of the gap closed."""
    from bitter_lesson.study2.analysis import scorecard as SC
    s = SC.skill([0.1, 0.55, 1.2, 0.5], [0.1, 0.1, 0.1, 0.48], [1.0, 1.0, 1.0, 0.5])
    assert s[0] == 0 and s[1] == pytest.approx(0.5) and s[2] == 1 and np.isnan(s[3])
    rows = []
    for st in ("lesions", "veins", "prmi"):
        for i in range(10):
            u = rng.normal(0.5, 0.15)
            for mdl, off in (("nb3", 0.04), ("flux31", 0.0), ("kontext", -0.2)):
                rows.append({"study": st, "image_id": f"{st}{i}", "model": mdl, "draw": 1, "arm": "base",
                             "valid": True, "iou": float(np.clip(u + off + rng.normal(0, 0.01), 0, 1)),
                             "shift_iou": float(np.clip(u + off + 0.01, 0, 1)), "vf_palette_fit": 1.0,
                             "vf_palette_pure": 0.9, "out_aspect_mismatch": False})
    df = pd.DataFrame(rows)
    anc = df.drop_duplicates(["study", "image_id"])[["study", "image_id"]].assign(
        primary_floor=0.0, primary_ceil=1.0, fg_floor=0.0, fg_ceil=1.0, pure_ceil=0.9, coded_ceil=1.0, count_ceil=np.nan)
    d = SC.add_scores(df, anc)
    assert (d["pure"] == 1).all() and (d["format"] == 1).all() and d["counting"].isna().all()
    card = SC.scorecard(d[d.model != "kontext"], n_boot=300)
    assert list(card["model"]) == ["nb3", "flux31"] and card["overall_studies"].iloc[0] == 3
    pw = SC.pairwise(d[d.model != "kontext"], n_boot=300).iloc[0]
    assert pw["a"] == "flux31" and pw["diff"] == pytest.approx(-0.04, abs=0.01) and pw["separated"]
    assert pw["win_rate_a"] < 0.1
    ranks = SC.rank_intervals(d, n_boot=300)
    assert list(ranks["model"]) == ["nb3", "flux31", "kontext"] and ranks["rank_hi"].iloc[0] == 1
    g = SC.generations(d[d.model == "flux31"], d[d.model == "kontext"], n_boot=300)
    o = g[g.score == "overall"].iloc[0]
    assert o["diff"] == pytest.approx(0.2, abs=0.02) and o["gap_closed"] == pytest.approx((o["t1_mean"] - o["t0_mean"]) / (1 - o["t0_mean"]))


def test_tiers_from_rank_intervals():
    from bitter_lesson.study2.analysis.scorecard import add_tiers
    r = pd.DataFrame({"model": list("abcde"), "rank": [1, 2, 3, 4, 5], "rank_lo": [1, 1, 2, 4, 4],
                      "rank_hi": [2, 3, 4, 5, 5]})
    assert add_tiers(r)["tier"].tolist() == [1, 1, 1, 2, 2]   # c reaches rank 2, the leader's upper rank


def test_score_per_cost_and_frontier():
    from bitter_lesson.study2.analysis.scorecard import value
    card = pd.DataFrame({"model": ["a", "b", "c", "d"], "overall": [0.6, 0.55, 0.4, 0.6]})
    cost = pd.DataFrame({"model": ["a", "b", "c", "d"], "cost_per_image": [0.05, 0.01, 0.03, 0.07]})
    v = value(card, cost).set_index("model")
    assert v.loc["b", "skill_per_dollar"] == pytest.approx(55)
    assert v["on_frontier"].to_dict() == {"a": True, "b": True, "c": False, "d": False}


def test_open_weight_references():
    from bitter_lesson.study2.models import REFS
    assert set(REFS) == {"klein", "kontext_dev"} and BY_TAG["kontext"].gen == "T0"  # Pro stays the T0 model
    for t in REFS:
        assert BY_TAG[t].weights and BY_TAG[t].provider == "fal"
    b = body(BY_TAG["kontext_dev"], "p", "data:image/png;base64,AAA", "16:9", 7)
    assert b["resolution_mode"] == "16:9" and b["output_format"] == "png" and "image_url" in b and b["seed"] == 7
    b = body(BY_TAG["klein"], "p", "data:image/png;base64,AAA", "4:3", 7)
    assert b["enable_prompt_expansion"] is False and b["image_size"] == {"width": 1184, "height": 880}


def test_routes_rule_and_twins():
    from bitter_lesson.study2.calibration import CAPS, documented_choice, route_check
    from bitter_lesson.study2.models import ROUTE_TWIN
    import pandas as pd
    assert set(CAPS) == set(ROUTE_TWIN) | set(ROUTE_TWIN.values())
    # documented rule: PNG, then no prompt rewriting, then seed, then OpenRouter
    assert documented_choice("nb3") == "nb3" and documented_choice("gpt26s") == "gpt26s"
    assert BY_TAG["gpt26s"].provider == "openrouter" and BY_TAG["gpt26s_fal"].provider == "fal"
    assert all(documented_choice(t) == t for t in ROUTE_TWIN)  # the manifest already holds the documented choice
    # pre-flight: the chosen route fails on format, the twin passes -> swap
    rows = [{"model": "nb3", "returned_format": "jpeg"}] * 5 + [{"model": "nb3_or", "returned_format": "png"}] * 5
    r = route_check(pd.DataFrame(rows))["nb3"]
    assert r["chosen"] == "nb3_or" and r["swap"]
    # both fail -> the gate fails (calibrate_files stops; nothing is chosen silently)
    rows = [{"model": "flux31", "returned_format": None}] * 3 + [{"model": "flux31_or", "returned_format": None}] * 3
    r = route_check(pd.DataFrame(rows))["flux31"]
    assert r["chosen"] is None and r["gate"] == "fail"


def test_openrouter_bench_key_preferred(tmp_path, monkeypatch):
    from bitter_lesson.study2.providers import load_keys
    for k in ("OPENROUTER_BENCH_KEY", "OPENROUTER_API_KEY", "FAL_KEY"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / "e"
    env.write_text("OPENROUTER_API_KEY=general\nOPENROUTER_BENCH_KEY=bench\nFAL_KEY=f\n")
    k = load_keys(env)
    assert k["OPENROUTER_API_KEY"] == "bench" and k["openrouter_key_name"] == "OPENROUTER_BENCH_KEY"


def test_h1_degenerate_panel_does_not_hold():
    import pandas as pd
    from bitter_lesson.study2.analysis import stats as S
    rows = [{"study": s, "image_id": f"{s}{i}", "unit": f"{s}{i}", "model": m, "y": 0.0}
            for s in ("a", "b", "c", "d", "e") for i in range(5) for m in ("nb3", "m1", "m2")]
    r = S.h1_maxt(pd.DataFrame(rows), models=["nb3", "m1", "m2"], anchor="nb3", n_boot=100)
    assert r["holds"] is False and not (r["p"] < 0.05)


def test_release_labels_and_replay_tree(tmp_path, monkeypatch):
    """The release parses §9.4 labels, and its replay tree holds only the frozen items plus what scoring reads."""
    import json as _json
    from bitter_lesson.study2 import config as C
    from bitter_lesson.study2 import release as R
    from bitter_lesson.study2 import selector
    from bitter_lesson.study2.pool import item_dir
    assert R.parse_label("exp1/wheat/img 1/base") == ("exp1", "wheat", "img 1", "base")
    assert R.parse_label("exp1/wheat/UQ_new/a.png/base") == ("exp1", "wheat", "UQ_new/a.png", "base")
    from bitter_lesson.study2.index import item_uid
    assert item_uid("wheat", "UQ_new/a.png").startswith("wheat-") and "/" not in item_uid("wheat", "UQ_new/a.png")
    assert R.parse_label("illustrative/wheat_awns/wheat/x7") == ("illustrative/wheat_awns", "wheat", "x7", "base")
    for k, v in {"ROOT": tmp_path, "DATA": tmp_path / "data/study2", "PREPARED": tmp_path / "data/study2/prepared",
                 "SELECTION": tmp_path / "data/study2/selection_v1.1.json", "RUNS": tmp_path / "runs/study2",
                 "PREREG": tmp_path / "prereg"}.items():
        monkeypatch.setattr(C, k, v)
    for iid in ("keep", "stray"):
        d = item_dir("wheat", iid)
        d.mkdir(parents=True)
        (d / "item.json").write_text(_json.dumps({"image_id": iid}))
        (d / "input.png").write_bytes(b"png")
    C.SELECTION.write_text("{}")
    (C.RUNS / "calls" / "nb3" / "ab").mkdir(parents=True)
    (C.RUNS / "calls" / "nb3" / "ab" / "x.json").write_text("{}")
    C.PREREG.mkdir()
    (C.PREREG / "validity.json").write_text("{}")
    monkeypatch.setattr(selector, "load_selection", lambda: {"studies": {}})
    monkeypatch.setattr(R, "release_set", lambda sel: {("wheat", "keep", "base"): "benchmark"})
    out = tmp_path / "release"
    r = R.replay(out)
    rel = lambda p: r / p.relative_to(tmp_path)  # noqa: E731
    assert (rel(item_dir("wheat", "keep")) / "input.png").is_file()
    assert not rel(item_dir("wheat", "stray")).exists()
    assert (r / "data/study2/selection_v1.1.json").is_file() and (r / "prereg/validity.json").is_file()
    assert (r / "runs/study2/calls/nb3/ab/x.json").is_file()


def test_colonies_use_the_agar_demo_by_default():
    """CHANGELOG 44: the registered colony pool is the AGAR public demo, whatever else is on disk."""
    from bitter_lesson.study2 import config as C
    from bitter_lesson.study2.studies.microbe_uav import Colonies
    assert C.AGAR_USE_DEMO and "colonies" not in C.RELEASE_WITHHOLD_INPUTS  # CHANGELOG 68: released, CC BY-NC 2.0 (75)
    a = Colonies(root=C.ROOT)  # an existing directory must not switch the pool to a "full" set
    assert a.use_demo and a._root() == Colonies.DEMO


def test_stored_bench_key_file_used(tmp_path, monkeypatch):
    from bitter_lesson.study2 import config as C
    from bitter_lesson.study2.providers import load_keys
    for k in ("OPENROUTER_BENCH_KEY", "OPENROUTER_API_KEY", "FAL_KEY"):
        monkeypatch.delenv(k, raising=False)
    f = tmp_path / "agenticforge-openrouter"
    f.write_text("stored\n")
    monkeypatch.setattr(C, "BENCH_KEY_FILE", f)
    env = tmp_path / "e"
    env.write_text("OPENROUTER_API_KEY=general\nFAL_KEY=f\n")
    k = load_keys(env)
    assert k["OPENROUTER_API_KEY"] == "stored" and k["openrouter_key_name"] == "agenticforge-openrouter"


def test_sparse_correct_map_is_not_empty():
    """CHANGELOG 46: a correct map of a sparse target (0.03 % of pixels) is valid, not 'empty'."""
    from bitter_lesson.study2.validity import classify
    f = {"top_colour_share": 0.9996, "palette_fit": 1.0, "palette_pure": 1.0, "flat": 0.999, "input_corr": 0.04,
         "n_colours_95": 1}
    assert classify(f, 3.4e-4, task="binary") == "valid"
    assert classify(f, 0.0, task="binary") == "empty"


def test_figures_refuse_text_too_small_to_print(tmp_path):
    """Figures are drawn at printed size; save() stops on small text or a figure wider than the page (CHANGELOG 70)."""
    from bitter_lesson.study2.analysis import figures as F
    for width, size, ok in ((F.TEXT_W, F.MIN_PT, True), (F.TEXT_W, F.MIN_PT - 1, False), (F.TEXT_W + 2, 9, False)):
        fig = F.plt.figure(figsize=(width, 1))
        fig.text(0.5, 0.5, "label", fontsize=size)
        if ok:
            F.save(fig, tmp_path / "f.png")
        else:
            with pytest.raises(ValueError):
                F.save(fig, tmp_path / "f.png")


def test_corrected_anatomy_prompt_and_pilot_text():
    from bitter_lesson.study2 import prompts as P
    from bitter_lesson.study2 import runner as R
    text, sha, version = P.build("anatomy")
    old, old_sha, old_version = P.build("anatomy", registered=True)
    assert text == (C.ROOT / "prereg" / "anatomy_corrected_prompt.txt").read_text() and (version, old_version) == (2, 1)
    assert "leave every cell wall" in text and "wall" not in old
    frozen = json.loads((C.ROOT / "prereg" / "MANIFEST.json").read_text())["prompts"]
    assert old_sha == frozen["anatomy"]["sha256"]
    # no other registered text changed
    assert all(P.build(k)[1] == v["sha256"] for k, v in frozen.items() if k != "anatomy")
    j = lambda e: R.Job(e, "anatomy", "x", "base", "nb3")  # noqa: E731
    assert R._prompt_for(j("exp1")) == text and R._prompt_for(j("preflight")) == old


def test_separate_instances_get_different_colours():
    from bitter_lesson.study2.roundtrip import colour_instances
    inst = np.zeros((40, 60), np.int32)
    for k in range(6):                                      # six cells, none touching
        inst[5:35, 2 + 10 * k:9 + 10 * k] = k + 1
    out = colour_instances(inst)
    assert len({tuple(out[20, 5 + 10 * k]) for k in range(6)}) == 6
    inst[5:35, 9:12] = 1                                    # now 1 and 2 touch
    out = colour_instances(inst)
    assert tuple(out[20, 5]) != tuple(out[20, 15])
