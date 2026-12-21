"""Build the blind by-eye check page (design §6.2): one item per screen, the prepared input beside the model
output, labelled only by eye id. Writes output/study2/calibration/eye_page/ (index.html, img/, items.json).
The page saves each judgement (map / not_map, error type, note) and exports prereg/eye_check.csv rows.

    uv run python scripts/30_eye_check_page.py
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from bitter_lesson.study2 import config as C
from bitter_lesson.study2.calibration import CAL_OUT

MAX_SIDE = 1600


def find_call(model, study, iid, arm, draw):
    d = C.RUNS / "calls" / model
    for h in d.rglob("*.json"):
        rec = json.loads(h.read_text())
        if rec.get("label", "").endswith(f"/{study}/{iid}/{arm}") and rec.get("draw", 1) == draw:
            return rec, h.with_suffix(".out")
    return None, None


def input_index(studies):
    idx = {}
    for s in studies:
        for p in (C.DATA / "prepared" / s).rglob("input.png"):
            idx[hashlib.sha256(p.read_bytes()).hexdigest()] = p
    return idx


def shrink(img):
    h, w = img.shape[:2]
    f = MAX_SIDE / max(h, w)
    return cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else img


def main():
    key = pd.read_csv(CAL_OUT / "eye_check_key.csv", dtype={"eye_id": str})
    out = CAL_OUT / "eye_page"
    (out / "img").mkdir(parents=True, exist_ok=True)
    idx = input_index(sorted(key["study"].unique()))
    items = []
    for r in key.itertuples():
        rec, outp = find_call(r.model, r.study, r.image_id, r.arm if isinstance(r.arm, str) else "base", int(r.draw))
        item = {"id": r.eye_id, "input": None, "output": None}
        src = idx.get(rec.get("input_sha256")) if rec else None
        if src is None:  # fall back to the prepared folder named after the image
            cand = C.DATA / "prepared" / r.study / str(r.image_id).replace("/", "_") / r.arm / "input.png"
            src = cand if cand.is_file() else None
        if src is not None:
            img = shrink(cv2.imread(str(src), cv2.IMREAD_COLOR))
            cv2.imwrite(str(out / "img" / f"{r.eye_id}_in.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            item["input"] = f"img/{r.eye_id}_in.jpg"
        if outp is not None and outp.is_file():
            img = cv2.imdecode(np.frombuffer(outp.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                cv2.imwrite(str(out / "img" / f"{r.eye_id}_out.png"), shrink(img), [cv2.IMWRITE_PNG_COMPRESSION, 9])
                item["output"] = f"img/{r.eye_id}_out.png"
        items.append(item)
        print(r.eye_id, "input" if item["input"] else "NO INPUT", "output" if item["output"] else "NO OUTPUT")
    (out / "items.json").write_text(json.dumps(items, indent=0))
    page = (Path(__file__).parent / "eye_check_page.html").read_text()
    (out / "index.html").write_text(page.replace("/*ITEMS*/[]", json.dumps(items)))
    print("wrote", out / "index.html")


if __name__ == "__main__":
    main()
