"""The packaging: records match the frozen study, hold no secrets, and the comparison notices a difference."""
import gzip
import importlib.util
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("reproduce", ROOT / "scripts" / "reproduce.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def test_records_match_the_published_tables():
    calls = [c["record"] for c in R.records("calls") if c["store"] == "calls"]
    t = pd.read_csv(ROOT / "results" / "study2" / "calls.csv", low_memory=False)
    assert {c["cache_key"] for c in calls} == set(t["cache_key"]) and len(calls) == len(t)
    out = {c["returned"]["sha256"] for c in calls if c.get("returned")}
    assert out == set(t["output_sha256"].dropna())
    items = R.records("items")
    assert {c["input_sha256"] for c in calls if not c.get("n_example_images")} <= {i["input_sha256"] for i in items}


def test_records_hold_no_secrets_or_local_paths():
    for f in ("items", "calls"):
        text = gzip.open(ROOT / "reproduce" / "records" / f"{f}.jsonl.gz", "rt").read()
        assert not re.search(r"sk-or-|Bearer|/home/|/Users/|key_name|request_id|user_id", text)


def test_no_personal_paths_in_code():
    for p in [*(ROOT / "src" / "bitter_lesson" / "study2").rglob("*.py"), ROOT / "scripts" / "reproduce.py"]:
        assert not re.search(r"Path\.home\(\)|/home/", p.read_text()), p


def test_comparison_notices_differences(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    d = pd.DataFrame({"model": ["x", "y"], "iou": [0.5, 0.25], "output_file": ["p", "q"]})
    d.to_csv(a, index=False)
    d.assign(output_file="elsewhere", iou=d["iou"] + 1e-13).to_csv(b, index=False)
    assert R.same_table(a, b) == ""
    d.assign(iou=[0.5, 0.2501]).to_csv(b, index=False)
    assert R.same_table(a, b) == "column iou"
    p, q = tmp_path / "a.json", tmp_path / "b.json"
    p.write_text(json.dumps({"x": [1, {"y": 0.1}]}))
    q.write_text(json.dumps({"x": [1, {"y": 0.2}]}))
    assert R.same_table(p, p) == "" and "x/1/y" in R.same_table(p, q)


def test_every_figure_of_the_paper_has_code():
    from bitter_lesson.study2.analysis.paper_figures import FIGURES
    want = json.loads((ROOT / "results" / "study2" / "figures.json").read_text())
    assert set(want) == set(FIGURES) and len(FIGURES) == 16
    parts = [ROOT / "manuscript-study2" / f for f in ("main.tex", "supplement.tex")]
    if all(p.is_file() for p in parts):
        used = [re.findall(r"\\fig(?:wide)?\{([\w]+)\.png\}", p.read_text()) for p in parts]
        want = [[v[0] for n, v in FIGURES.items() if n.startswith("figure_S") == s] for s in (False, True)]
        assert used == want                                      # same pictures, in the order of the paper and supplement
