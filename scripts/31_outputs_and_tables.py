"""The other two archives, from release/v1 (run `scripts/28_study2.py pipeline finish` first):

  release/model-outputs-v1.zip   every raw model output, with an index, licences and checksums
  results/study2/                tables of calls, outputs, scores and analyses, kept with the code

    uv run python scripts/31_outputs_and_tables.py"""
import csv
import hashlib
import importlib.util
import json
import re
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from bitter_lesson.study2 import config as C
from bitter_lesson.study2.release import EXT, _safe, parse_label

V1 = C.ROOT / "release" / "v1"
NAME = "model-outputs-v1"
RES = C.ROOT / "results" / "study2"
spec = importlib.util.spec_from_file_location("benchmark_images", Path(__file__).with_name("30_benchmark_images.py"))
MI = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MI)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def replaced() -> list[tuple[Path, dict]]:
    """Root anatomy outputs of the registered prompt, under readable names."""
    out = []
    for rp in sorted((C.RUNS / "replaced_calls").rglob("*.json")):
        rec = json.loads(rp.read_text())
        exp, study, iid, arm = parse_label(rec["label"])
        fmt = (rec.get("returned") or {}).get("format")
        src = rp.with_suffix(".out")
        if not (src.is_file() and fmt):
            continue
        name = (f"replaced_root_anatomy/{rec['model']}/{_safe(iid)}__{arm}__d{rec.get('draw', 1)}"
                f"__{rec['cache_key'][:8]}.{EXT[fmt]}")
        out.append((src, {"output_file": name, "experiment": exp, "model": rec["model"], "study": study,
                          "image_id": iid, "arm": arm, "draw": rec.get("draw"), "prompt_sha256": rec["prompt_sha256"],
                          "input_sha256": rec["input_sha256"], "output_sha256": rec["returned"]["sha256"]}))
    return out


def preliminary() -> tuple[dict, dict]:
    """Files and tables of the preliminary study's 110 calls."""
    c = pd.read_csv(C.ROOT / "results" / "preliminary" / "calls.csv")
    req = json.loads((C.ROOT / "preprint_stats" / "report" / "requests.json").read_text())
    assert len(c) == 110 and set(c["sha256"]) == set(req)
    files, sums = {}, {}
    names = []
    for p, h in zip(c["path"], c["sha256"]):
        assert sha(C.ROOT / p) == h, p
        names.append("preliminary/" + p.removeprefix("output/"))
        files[names[-1]], sums[names[-1]] = C.ROOT / p, h
    t = c.drop(columns=["path"])
    t.insert(0, "output_file", names)
    text = {"preliminary/calls.csv": t.to_csv(index=False),
            "preliminary/scores.csv": (C.ROOT / "results" / "preliminary" / "images.csv").read_text(),
            "preliminary/requests.json": json.dumps(req, indent=1)}
    return files | {"_sums": sums}, text


def outputs_zip() -> None:
    o = pd.read_csv(V1 / "outputs.csv", low_memory=False)
    rep = replaced()
    files = {f: V1 / f for f in o["output_file"].dropna() if f}
    on_disk = {str(p.relative_to(V1)) for p in (V1 / "outputs").rglob("*") if p.is_file()}
    assert set(files) == on_disk, (len(files), len(on_disk), sorted(set(files) ^ on_disk)[:5])
    want = dict(zip(o["output_file"], o["output_sha256"]))
    sums = {}
    for f, p in files.items():
        sums[f] = sha(p)
        assert sums[f] == want[f], f
    for p, r in rep:
        sums[r["output_file"]] = sha(p)
        assert sums[r["output_file"]] == r["output_sha256"], r["output_file"]
        files[r["output_file"]] = p
    pre, pre_text = preliminary()
    sums |= pre.pop("_sums")
    bib = (C.ROOT / "manuscript-study2" / "references.bib").read_text()
    ent = {e: re.search(r"@\w+\{" + e + r",.*?\n\}\n", bib, re.S).group(0) 
           for v in [*MI.CITE.values(), ("populusdata", "lagergren2023")] for e in v}
    lic = MI.licences(ent).split("## ", 1)[1]
    text = {
        "README.md": README.format(n=len(files) - len(rep), r=len(rep), m=o.loc[o.output_file.notna(), "model"].nunique()),
        "LICENSES.md": LIC + "## " + lic,
        "CITATIONS.bib": "\n".join(ent.values()),
        "outputs.csv": (V1 / "outputs.csv").read_text(),
        "legend.json": (V1 / "legend.json").read_text(),
        "replaced_root_anatomy.csv": pd.DataFrame([r for _, r in rep]).to_csv(index=False),
        "GPL-2.0.txt": MI.GPL.read_text(), **pre_text}
    for p in sorted((V1 / "prompts").glob("*.txt")):
        text[f"prompts/{p.name}"] = p.read_text()
    sums |= {k: hashlib.sha256(v.encode()).hexdigest() for k, v in text.items()}
    text["SHA256SUMS"] = "".join(f"{h}  {f}\n" for f, h in sorted(sums.items()))
    n_out = len(files) - len(rep)
    files |= pre
    z = C.ROOT / "release" / f"{NAME}.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for k, v in text.items():
            zf.writestr(f"{NAME}/{k}", v, zipfile.ZIP_DEFLATED)
        for f, p in sorted(files.items()):
            zf.write(p, f"{NAME}/{f}", zipfile.ZIP_STORED)     # already compressed images
    print(z, f"{z.stat().st_size / 1e9:.2f} GB", n_out, "outputs +", len(rep), "replaced +", len(pre), "preliminary")


def tables() -> None:
    shutil.rmtree(RES, ignore_errors=True)
    RES.mkdir(parents=True)
    for f in ("items.csv", "calls.csv", "outputs.csv", "legend.json", "retries.jsonl"):
        shutil.copy(V1 / f, RES / f)
    for d in ("scores", "anchors", "analysis", "checks", "roundtrip", "prompts"):
        for p in sorted((V1 / d).iterdir()):
            if p.suffix in (".csv", ".json", ".txt"):
                (RES / d).mkdir(exist_ok=True)
                shutil.copy(p, RES / d / p.name)
    (RES / "calibration").mkdir()            # small files the paper's numbers and the output table read
    for f in ("eye_agreement.json", "eye_check_key.csv", "eye_check_dev_key.csv", "prompt_bias.csv"):
        shutil.copy(C.OUT / "calibration" / f, RES / "calibration" / f)
    shutil.copytree(C.OUT / "paper", RES / "paper")
    from bitter_lesson.study2.analysis import paper_figures
    paper_figures.build()
    paper_figures.record()
    (RES / "README.md").write_text(RES_README)
    print(RES, f"{sum(p.stat().st_size for p in RES.rglob('*') if p.is_file()) / 1e6:.1f} MB")


LIC = """# Licence

**Shared for non-commercial, academic purposes.**

The model outputs are released under CC BY 4.0, with one exception: outputs for the disease lesion (`lesions`) and
colony counting (`colonies`) studies can reproduce the source photograph, so they stay under that photograph's
non-commercial licence; this includes `plantseg_disease` in `preliminary/`. The set as a whole may therefore not be used
commercially. Outputs for the *Populus* scans (`populus_veins` in `preliminary/`) are GPL-2.0, like the scans.

Other outputs can also reproduce a source photograph; credit its authors as listed below.

"""

README = """# Raw outputs of image generation models asked to segment plant and microbe images for the bitter lesson

> **Shared for non-commercial, academic purposes.** This collection as a whole may not be used commercially. Outputs in
> the `colonies` folders (made from AGAR plates, by NeuroSYS, CC BY-NC 2.0) and the `lesions` and `plantseg_disease`
> folders (made from PlantSeg images, CC BY-NC 4.0) can reproduce the source photograph and stay non-commercial.
> See `LICENSES.md`.

{n} raw outputs of {m} model and provider combinations, from "The Bitter Lesson Is Pretty Sweet: General-purpose AI image generators
for zero-shot plant and microbe image segmentation" (Larry M. York). Each model was sent an image and a prompt and asked to draw a
colour-coded label map. Files are the bytes the provider returned, unmodified.

- `outputs/<model>/<study>/<image>__<arm>__d<draw>__<key>.<ext>`: the outputs
- `outputs.csv`: one row per call that counts: file, checksum, model, provider, settings, cost, validity and scores.
  Calls that failed have an error and no file
- `replaced_root_anatomy/`, `replaced_root_anatomy.csv`: {r} root anatomy outputs from the first prompt, which did not
  say that cell walls are background. They are not used in the results
- `preliminary/`: 110 outputs of Nano Banana 3 from the earlier preliminary study, with their calls, exact requests and
  scores. They are not used in the benchmark results
- `prompts/`: the prompt for each study
- `legend.json`: class numbers and colours
- `LICENSES.md`, `CITATIONS.bib`: licence, and credit for the source images
- `SHA256SUMS`: checksums

A model name ending in `_or` or `_fal` is the same model through a second provider, used only in the pilot. The arm
`base` is the standard image; the others are the zoom, stretch and noise experiments.

The input images and references are a separate data set ("Plant and microbe images with reference segmentations from
ten public datasets for the bitter lesson", https://doi.org/10.5281/zenodo.25576531), matched by `study` and `image_id`. The code and all other tables are a third archive.
"""

RES_README = """# Study 2 results

Tables behind the paper, written by `scripts/31_outputs_and_tables.py`. The images with their references, and the raw
model outputs, are two separate archives; `study` and `image_id` match across all three.

- `items.csv`: every image and arm, with source, licence, crop, mapping and checksums. The `*_file` columns are paths in
  the full local release that `pipeline finish` builds. The image archive holds the 120
  images that were sent to a model; the others were selected but never used
- `calls.csv`: every call: model, provider, endpoint, settings, seed, cost, time, error
- `outputs.csv`: one row per call, with validity, scores and skill. `output_file` is the path in the output archive
- `scores/`, `anchors/`: scores per experiment; ceilings and floors
- `analysis/`: scorecard, hypothesis tests and exploratory analyses (`results.json`, `exploratory.json`)
- `checks/`, `roundtrip/`: checks of the scoring
- `prompts/`, `legend.json`: prompts, and class numbers and colours
- `retries.jsonl`: retried calls and why
- `calibration/`: the check of the validity rule by eye
- `paper/`: every number and table of the paper, as LaTeX; `figures.json`: hashes of its figures

Tables: CC BY 4.0. Code: MIT.
"""

if __name__ == "__main__":
    tables()
    outputs_zip()
