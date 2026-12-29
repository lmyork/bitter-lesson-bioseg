"""Explanatory pictures for the three Zenodo records and the GitHub page, from the stored photos and outputs.

    .venv/bin/python scripts/34_infographics.py          # needs the release folders, the call cache and google-chrome

Examples follow fixed rules, never picked by eye: the overview shows each study's fifth-best image of ten for Nano Banana 3
(as Fig. 1 of the paper); the comparison shows the paired image with the median mean score over the current models (Fig. S3).
Pictures for the code record and GitHub use only CC BY and CC0 sources, so not the lesion and bacterial colony images."""

import base64
import html
import io
import subprocess
import tempfile
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image

from bitter_lesson.study2 import config as C
from bitter_lesson.study2.analysis.gallery import _input_and_reference
from bitter_lesson.study2.models import BY_TAG

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "release" / "v1"
ZEN, DOCS = ROOT / "release" / "infographics", ROOT / "docs" / "images"
NAME = {"wheat": "Wheat organs", "rosettes": "Rosette leaves", "cells": "Epidermal cells", "lesions": "Disease lesions",
        "anatomy": "Root anatomy", "prmi": "Soil roots", "veins": "Leaf veins", "colonies": "Bacterial colonies",
        "scs": "Soybean canopy", "fungal": "Fungal colonies"}
SOURCE = {"wheat": "GWFSS, CC BY 4.0", "rosettes": "ALED, CC BY 4.0", "cells": "StomataQuant, CC BY 4.0",
          "lesions": "PlantSeg, CC BY-NC 4.0", "anatomy": "Qian et al., CC BY 4.0", "prmi": "PRMI, CC0",
          "veins": "LeafVeinCNN, CC BY 4.0", "colonies": "AGAR, NeuroSYS, CC BY-NC 2.0", "scs": "SCS, CC BY 4.0",
          "fungal": "MV003, CC BY 4.0"}
DOI = {"images": "10.5281/zenodo.25576531", "outputs": "10.5281/zenodo.25576541", "code": "10.5281/zenodo.25764602"}

o = pd.read_csv(ROOT / "results/study2/outputs.csv", dtype={"image_id": str}, low_memory=False)
o = o[o["experiment"].isin(["exp1", "exp2"]) & (o["draw"] == 1) & (o["arm"] == "base")]


def uri(bgr, px=420) -> str:
    h, w = bgr.shape[:2]
    s = min(h, w)                                                   # centre square
    a = bgr[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    a = cv2.resize(a, (px, px), interpolation=cv2.INTER_AREA)
    b = io.BytesIO()
    Image.fromarray(a[..., ::-1]).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def output(model, study, iid):
    r = o[(o["model"] == model) & (o["study"] == study) & (o["image_id"] == iid)].iloc[0]
    return cv2.imread(str(OUTPUTS / r["output_file"]), cv2.IMREAD_COLOR), float(r["primary_score"])


def typical(study) -> str:
    d = o[(o["model"] == "nb3") & (o["study"] == study) & (o["experiment"] == "exp1")]
    return d.sort_values("primary_score", ascending=False)["image_id"].iloc[4]


def median_paired(study) -> str:
    d = o[(o["study"] == study) & (o["experiment"] == "exp1") & (o["pos"] <= 5)]
    return d.groupby("image_id")["primary_score"].mean().sort_values().index[2]


CSS = """*{box-sizing:border-box;margin:0}body{width:1600px;font-family:'Liberation Sans',Arial,sans-serif;color:#16202b;background:#fff;padding:44px 52px 36px}
h1{font-size:50px;line-height:1.1;letter-spacing:-.6px;max-width:1400px}.sub{font-size:25px;line-height:1.38;color:#4b5866;margin:14px 0 28px;max-width:1440px}
.g{display:grid;gap:18px}.c img{width:100%;display:block;border-radius:6px}.two{display:grid;grid-template-columns:1fr 1fr;gap:5px}
.n{font-size:22px;font-weight:700;margin:0 0 7px}.s{font-size:15.5px;color:#5d6975;margin-top:6px}
.h{font-size:20px;font-weight:700;text-align:center;align-self:end;line-height:1.25}.h span{font-weight:400;color:#5d6975;display:block;font-size:17px}
.row{font-size:22px;font-weight:700;align-self:center}.sc{text-align:center;font-size:18px;color:#38434e;margin-top:4px}
.f{display:grid;gap:22px;margin-top:28px}.b{background:#eef3f8;border-radius:12px;padding:20px 24px;font-size:20px;line-height:1.45}.b b.t{display:block;font-size:22px;margin-bottom:6px}
.k{font-family:'Liberation Mono',monospace;font-size:18.5px;font-weight:700}.l{margin-top:22px;font-size:18.5px;line-height:1.55;color:#38434e;border-top:2px solid #d5dde5;padding-top:16px}.l b{color:#16202b}
.big{font-size:54px;font-weight:700;color:#1b64be;line-height:1;letter-spacing:-1px}.a{font-size:46px;color:#1b64be;align-self:center;text-align:center;font-weight:700}
.p{background:#16202b;color:#fff;border-radius:10px;padding:22px;font-size:21px;line-height:1.42;height:100%;display:flex;flex-direction:column;justify-content:center}"""


def links(me) -> str:
    t = {"images": "Images and references", "outputs": "Model outputs", "code": "Code and tables"}
    parts = [f"<span style='white-space:nowrap'><b>{t[k]}{' (this record)' if k == me else ''}</b> doi.org/{v}</span>" for k, v in DOI.items()]
    return ("<div class=l>" + " &nbsp;|&nbsp; ".join(parts) + "<br><b>Browse every image and score</b> phenotyper.com/biosegbench &nbsp;|&nbsp; "
            "<b>GitHub</b> github.com/lmyork/bitter-lesson-bioseg &nbsp;|&nbsp; <b>Registration</b> osf.io/a372c"
            "<br><b>Paper</b> Larry M. York, “The Bitter Lesson Is Pretty Sweet: General-purpose AI image generators for zero-shot plant and "
            "microbe image segmentation”, bioRxiv preprint</div>")


def shot(body, path) -> None:
    page = f"<!doctype html><meta charset=utf-8><style>{CSS}</style><body>{body}</body>"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        f, p = Path(t) / "p.html", Path(t) / "p.png"
        f.write_text(page)
        subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1.5",
                        "--window-size=1600,2400", f"--user-data-dir={t}/u", f"--screenshot={p}", f.as_uri()], check=True, capture_output=True)
        im = Image.open(p).convert("RGB")
        a = 255 - cv2.cvtColor(__import__("numpy").array(im), cv2.COLOR_RGB2GRAY)
        im.crop((0, 0, im.width, int(a.any(1).nonzero()[0].max()) + 54)).save(path, optimize=True)
    print(path, Image.open(path).size, path.stat().st_size // 1024, "kB")


def pair_cells(studies) -> str:
    out = ""
    for k in studies:
        a, b = _input_and_reference(k, typical(k))
        out += (f"<div class=c><div class=n>{NAME[k]}</div><div class=two><img src='{uri(a)}'><img src='{uri(b)}'></div>"
                f"<div class=s>{html.escape(SOURCE[k])}</div></div>")
    return out


def compare(studies, models, titles) -> str:
    n = len(models)
    out = f"<div class=g style='grid-template-columns:150px repeat({n + 2},1fr);gap:12px 14px'><div></div><div class=h>Photo</div><div class=h>Reference map</div>"
    out += "".join(f"<div class=h>{BY_TAG[m].name}<span>{t}</span></div>" for m, t in zip(models, titles))
    for k in studies:
        i = median_paired(k)
        a, b = _input_and_reference(k, i)
        out += f"<div class=row>{NAME[k]}</div>" + "".join(f"<div class=c><img src='{uri(x)}'><div class=sc>&nbsp;</div></div>" for x in (a, b))
        for m in models:
            x, s = output(m, k, i)
            out += f"<div class=c><img src='{uri(x)}'><div class=sc>score {s:.2f}</div></div>"
    return out + "</div>"


def main() -> None:
    order = ("wheat", "scs", "lesions", "rosettes", "cells", "veins", "anatomy", "prmi", "colonies", "fungal")
    shot("<h1>100 plant and microbe photos, each with a reference map</h1><p class=sub>Ten photos from each of ten public datasets, from microscope "
         "sections to drone images. Each comes with a colour-coded reference map made from the dataset's own annotations, ready for testing any segmentation method.</p>"
         f"<div class=g style='grid-template-columns:repeat(5,1fr)'>{pair_cells(order)}</div>"
         "<div class=f style='grid-template-columns:1fr 1.25fr 1fr'><div class=b><b class=t>One zip to download</b><span class=k>benchmark-images-v1.zip</span><br>255 MB. Start with README.md, "
         "then images.csv, which lists every photo, its source and its licence.</div><div class=b><b class=t>What is inside</b>100 main photos (PNG), reference maps in colour and as numbers, "
         "20 extra photos, 60 zoomed or noisy versions, and 80 photos from an earlier study.</div><div class=b><b class=t>Licence</b>Each photo keeps its source's licence. The collection as a whole is for "
         "non-commercial, academic use. Please cite the original datasets.</div></div>" + links("images"), ZEN / "A_overview_benchmark_images.png")
    models, when = ("nb1", "nb3", "gpt2", "gpt26s"), ("Google, August 2025", "Google, December 2026", "OpenAI, April 2026", "OpenAI, November 2026")
    shot("<h1>What 17 AI image generators drew</h1><p class=sub>Each model got a photo and a written prompt asking it to segment the image, with no examples and no training by us, and had to "
         "return a colour-coded map. This record keeps all 2,356 answers exactly as they came back. Four of the 17 models are shown here. Leaves and cells may take any colours; only the shapes count.</p>"
         + compare(("rosettes", "scs", "cells", "wheat"), models, when) +
         "<p class=s style='font-size:17px;margin-top:10px'>1 is perfect. For each dataset, the photo shown is the middle one of five by average score over the current models. A map can look right and still score low: GPT Image 2 drew the rosette slightly out of place, and most of its cells do not match the outlines of the reference. "
         "Photos: ALED, SCS, StomataQuant and GWFSS, all CC BY 4.0.</p>"
         "<div class=f style='grid-template-columns:1fr 1.25fr 1fr'><div class=b><b class=t>One zip to download</b><span class=k>model-outputs-v1.zip</span><br>2.2 GB. Start with README.md, then outputs.csv, one row per answer.</div>"
         "<div class=b><b class=t>What is inside</b>Every raw output, sorted by model and dataset, with its settings, cost and scores, the prompts, and the outputs of an earlier prompt that we replaced.</div>"
         "<div class=b><b class=t>Licence</b>The collection as a whole is for non-commercial, academic use, because some outputs reproduce photos from non-commercial datasets.</div></div>" + links("outputs"),
         ZEN / "A_overview_model_outputs.png")
    k = "scs"
    i = typical(k)
    a, b = _input_and_reference(k, i)
    x, s = output("nb3", k, i)
    flow = ("<div class=g style='grid-template-columns:1fr 34px 1fr 34px 1fr 34px 1fr;gap:10px'>"
            f"<div class=c><div class=n>1. A photo</div><img src='{uri(a)}'></div><div class=a>+</div>"
            "<div style='display:flex;flex-direction:column'><div class=n>2. A written prompt</div><div class=p>“Paint every soybean canopy pixel pure RGB 255, 0, 255; everything else is background…”</div></div><div class=a>→</div>"
            f"<div class=c><div class=n>3. The model's map</div><img src='{uri(x)}'></div><div class=a>→</div>"
            f"<div class=c><div class=n>4. Scored: {s:.2f} of 1</div><img src='{uri(b)}'></div></div>"
            "<p class=s style='font-size:17px;margin-top:10px'>The map (Nano Banana 3) is compared with the reference map on the right, pixel by pixel. Photo: SCS, CC BY 4.0. A typical result: this model's fifth-best of ten.</p>")
    stats = ("<div class=f style='grid-template-columns:repeat(4,1fr)'>" + "".join(f"<div class=b><div class=big>{n}</div>{t}</div>" for n, t in (
        ("17", "image generators from 10 labs"), ("10", "plant and microbe datasets"), ("2,357", "recorded calls, every output kept"),
        ("0.24 → 0.55", "mean score, from the earliest to the current models of five labs"))) + "</div>")
    shot("<h1>Can AI image generators measure plants and microbes?</h1><p class=sub>The code and result tables of a pre-registered benchmark. General image generators were asked, in words, "
         "to paint the answer.</p>" + flow + stats +
         "<div class=f style='grid-template-columns:1.1fr 1.6fr'><div class=b><b class=t>One zip to download</b><span class=k>bitter-lesson-bioseg-1.0.0.zip</span><br>10 MB. The same files as release v1.0.0 on GitHub. "
         "Start with README.md. Code is MIT, tables are CC BY 4.0.</div><div class=b><b class=t>Three ways to repeat it</b><span class=k>make reproduce-tables</span> &nbsp;all statistics and charts, free<br>"
         "<span class=k>make reproduce-scores</span> &nbsp;scores every stored output again, free<br><span class=k>make run-model</span> &nbsp;tests a model with your own API key</div></div>" + links("code"),
         ZEN / "A_overview_code_and_tables.png")
    # GitHub page: no footer, CC BY and CC0 photos only
    shot(flow, DOCS / "how-it-works.png")
    shot(compare(("rosettes", "scs", "cells", "fungal"), models, when), DOCS / "earliest-and-current.png")
    shot(f"<div class=g style='grid-template-columns:repeat(4,1fr)'>{pair_cells([k for k in order if k not in ('lesions', 'colonies')])}</div>", DOCS / "datasets.png")


if __name__ == "__main__":
    main()
