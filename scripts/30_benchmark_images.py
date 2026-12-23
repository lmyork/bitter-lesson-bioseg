"""Package of every image sent to a model: the 100 main images (positions 1-10 of each study, which every current model
saw) and, under extra/, those used only in the pilot or the finer-label examples. With references, source licences and
citations. Reads release/v1 (run `scripts/28_study2.py pipeline finish` first); writes release/benchmark-images-v1.zip.

    uv run python scripts/30_benchmark_images.py"""
import csv
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from bitter_lesson.study2 import config as C
from bitter_lesson.study2.evaluate import slice_ref
from bitter_lesson.study2.pool import item_dir, load_prepared
from bitter_lesson.study2.prepare import Mapping
from bitter_lesson.study2.release import SOURCES, _safe, _write_label, legend
from bitter_lesson.study2.roundtrip import oracle_bytes
from bitter_lesson.study2.selector import load_selection

NAME = "benchmark-images-v1"
OUT = C.ROOT / "release" / NAME
CITE = {"wheat": ("wheatdata", "wheat"), "rosettes": ("aleddata", "bell2019"), "cells": ("celldata", "stomata"),
        "lesions": ("lesiondata", "disease"), "anatomy": ("anatomydata", "anatomy"), "prmi": ("prmidata", "prmi"),
        "veins": ("veindata", "leafveincnn"), "colonies": ("agardata", "agar"), "scs": ("scsdata",),
        "fungal": ("fungaldata",)}
URL = {"CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
       "CC BY-NC 4.0": "https://creativecommons.org/licenses/by-nc/4.0/",
       "CC BY-NC 2.0": "https://creativecommons.org/licenses/by-nc/2.0/",
       "CC0 1.0": "https://creativecommons.org/publicdomain/zero/1.0/"}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def extras() -> pd.DataFrame:
    """Images sent to a model outside the main 100, and what each was used for."""
    o = pd.read_csv(C.ROOT / "release" / "v1" / "outputs.csv", low_memory=False)
    key = ["study", "image_id"]
    main_set = set(map(tuple, o.loc[o["experiment"] == "exp1", key].values))
    o = o[[t not in main_set for t in map(tuple, o[key].values)]]
    use = {}
    for k, i, e in o[key + ["experiment"]].values:
        use.setdefault((k, i), set()).add("finer-label examples" if e.startswith("illustrative") else "pilot")
    ex = json.loads((C.DATA / "illustrative_plan.json").read_text())["colony"]["example"]
    use.setdefault(("colonies", ex), set()).add("worked example shown in a prompt")
    return pd.DataFrame([{"study": k, "image_id": i, "used_for": "; ".join(sorted(u))} for (k, i), u in sorted(use.items())])


def add(base: str, k: str, iid: str, num: int) -> tuple[dict, list]:
    """Write one image and its references under OUT/base; return its table row and overview tiles."""
    d = {x: OUT / base / x / k for x in ("images", "references", "references_colour")}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    rec, ref, png = load_prepared(k, iid, "base")
    assert sha(png) == rec["input_sha256"], (k, iid)
    stem = f"{num:02d}_{_safe(iid).removesuffix('.png').removesuffix('.jpg')}"
    m = Mapping.from_dict(rec["mapping"])
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    (d["images"] / f"{stem}.png").write_bytes(png)
    sref = slice_ref(ref, m, tuple(rec["native_hw"]))
    if "boxes" in ref:
        f = d["references"] / f"{stem}.json"
        sp = ref.get("species")
        f.write_text(json.dumps({"format": "x y w h in native pixels", "boxes": np.asarray(ref["boxes"]).tolist(),
                                 "species": None if sp is None else np.asarray(sp).tolist()}))
        sref = dict(sref, hw=(m.ref_h, m.ref_w))
    else:
        f = d["references"] / f"{stem}.png"
        _write_label(f, ref["labels"])
    if "roi" in ref:
        _write_label(d["references"] / f"{stem}_roi.png", ref["roi"])
    col = oracle_bytes(k, sref, m, (img.shape[1], img.shape[0]))
    (d["references_colour"] / f"{stem}.png").write_bytes(col)
    ci = cv2.imdecode(np.frombuffer(col, np.uint8), cv2.IMREAD_COLOR)
    assert ci.shape == img.shape, (k, stem, ci.shape, img.shape)
    src, title = SOURCES[k], next(s.title for s in C.STUDIES if s.key == k)
    row = {"set": "extra" if base else "main", "study": k, "study_name": title, "position": "" if base else num,
           "image_id": iid, "image": str((d["images"] / f"{stem}.png").relative_to(OUT)),
           "reference": str(f.relative_to(OUT)),
           "reference_colour": str((d["references_colour"] / f"{stem}.png").relative_to(OUT)),
           "used_for": "benchmark", "width": img.shape[1], "height": img.shape[0], "native_w": rec["native_hw"][1],
           "native_h": rec["native_hw"][0], "crop": json.dumps(rec.get("crop")), "mapping": json.dumps(rec["mapping"]),
           "source": src[0], "licence": src[1], "licence_url": URL[src[1]], "source_url": src[2], "sha256": sha(png)}
    return row, [_tile(img), _tile(ci)]


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    sel = load_selection()["studies"]
    rows, tiles = [], []
    for s in C.STUDIES:
        got = [add("", s.key, r["image_id"], r["pos"])
               for r in sorted((r for r in sel[s.key]["sequence"] if r["pos"] <= 10), key=lambda r: r["pos"])]
        assert len(got) == 10, s.key
        rows += [g[0] for g in got]
        tiles += [np.hstack([g[1][n] for g in got]) for n in (0, 1)]
    cv2.imwrite(str(OUT / "overview.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    seen, got = {}, []
    ex = extras()
    for k, iid, use in ex[["study", "image_id", "used_for"]].values:
        seen[k] = seen.get(k, 0) + 1
        row, t = add("extra", k, iid, seen[k])
        got.append((dict(row, used_for=use), t))
        if "worked example" in use:                       # the label map sent with it
            shutil.copy(item_dir(k, iid) / "example_map.png",
                        OUT / "extra" / "references_colour" / k / f"{Path(row['image']).stem}_as_sent.png")
    rows += [g[0] for g in got]
    pad = [np.full_like(got[0][1][0], 255)] * (-len(got) % 10)
    tiles = [np.hstack(([g[1][n] for g in got] + pad)[i:i + 10]) for i in range(0, len(got), 10) for n in (0, 1)]
    cv2.imwrite(str(OUT / "extra" / "overview.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    assert len(rows) == len({(r["study"], r["image_id"]) for r in rows}) == 100 + len(ex) == 120
    with open(OUT / "images.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "legend.json").write_text(json.dumps(legend(), indent=1))
    bib = (C.ROOT / "manuscript-study2" / "references.bib").read_text()
    ent = {e: re.search(r"@\w+\{" + e + r",.*?\n\}\n", bib, re.S).group(0) for v in CITE.values() for e in v}
    (OUT / "CITATIONS.bib").write_text("\n".join(ent.values()))
    (OUT / "LICENSES.md").write_text(licences(ent))
    (OUT / "README.md").write_text(README)
    files = sorted(p for p in OUT.rglob("*") if p.is_file())
    (OUT / "SHA256SUMS").write_text("".join(f"{sha(p.read_bytes())}  {p.relative_to(OUT)}\n" for p in files))
    z = OUT.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(p for p in OUT.rglob("*") if p.is_file()):
            zf.write(p, f"{NAME}/{p.relative_to(OUT)}")
    print(z, round(z.stat().st_size / 1e6, 1), "MB", len(rows), "images")


def _tile(img: np.ndarray, side: int = 200) -> np.ndarray:
    f = side / max(img.shape[:2])
    t = cv2.resize(img, (round(img.shape[1] * f), round(img.shape[0] * f)), interpolation=cv2.INTER_AREA)
    o = np.full((side + 6, side + 6, 3), 255, np.uint8)
    o[3:3 + t.shape[0], 3:3 + t.shape[1]] = t
    return o


def _field(e: str, k: str) -> str:
    m = re.search(rf"^  {k} = \{{(.*?)\}},?$", e, re.M)
    t = m.group(1) if m else ""
    for a, b in (("{\\l}", "ł"), ("{\\'\\i}", "í"), ("\\'{e}", "é"), ("\\^{i}", "î"), ("\\_", "_"), ("{", ""), ("}", "")):
        t = t.replace(a, b)
    return t


def licences(ent: dict) -> str:
    out = ["# Source licences and citations\n",
           "Each image and its reference keep the licence of their source. Cite the sources you use "
           "(`CITATIONS.bib`).\n",
           "**Changes made to every image:** cropped by a fixed rule where needed, padded with grey, resized to a "
           "1024-pixel long side and saved as PNG. References are converted to one label format. No source endorses "
           "this package.\n"]
    for s in C.STUDIES:
        name, lic, url = SOURCES[s.key]
        out.append(f"## {s.title} (`{s.key}`)\n\n- Source: {name}, {url}\n- Licence: [{lic}]({URL[lic]})")
        for e in CITE[s.key]:
            x = ent[e]
            link = _field(x, "doi")
            out.append(f"- Cite: {_field(x, 'author').replace(' and ', '; ')} ({_field(x, 'year') or 'n.d.'}). {_field(x, 'title')}."
                       + (f" https://doi.org/{link}" if link else f" {_field(x, 'url')}"))
        if s.key == "colonies":
            out.append("- Images by NeuroSYS, used with their agreement.")
        out.append("")
    return "\n".join(out)


README = """# 120 plant and microbe images with reference segmentations

The images used in "General image generators are learning to segment plants and microbes, but unevenly across tasks"
(Larry M. York), from ten public datasets:

- **100 main images**, ten per dataset. Every current model in the paper was run on these, and all benchmark results
  come from them.
- **20 extra images** in `extra/`, used only in the pilot or for the examples of finer labels. Do not mix them into
  benchmark scores.

- `overview.jpg`: every image above its reference, one pair of rows per study
- `images/<study>/`: the exact PNG each model received
- `references_colour/<study>/`: the reference as a colour map, aligned pixel for pixel with the image
- `references/<study>/`: the reference as numbers, at the source crop's native resolution. PNG class index or
  instance id; colony boxes as JSON; `_roi.png` marks the scored region where the dataset defines one
- `extra/`: the 20 extra images, laid out the same way. `*_as_sent.png` is the label map sent with the one plate that
  was a worked example in a prompt
- `images.csv`: one row per image: main or extra, use, files, source, licence, crop, and how the reference maps onto the image
- `legend.json`: class numbers and colours
- `LICENSES.md`, `CITATIONS.bib`: licence and citation of each source
- `SHA256SUMS`: checksums

## Licence

This is a collection: **each image keeps its source's licence** (`LICENSES.md`). Seven sources are CC BY 4.0, one is
CC0. Disease lesions (`lesions`, CC BY-NC 4.0) and colony counting (`colonies`, CC BY-NC 2.0) may not be used
commercially, so neither may the package as a whole. For commercial use, leave out those two folders, here and in
`extra/`.

If you use the images, cite the original datasets as well as this collection.
"""

if __name__ == "__main__":
    main()
