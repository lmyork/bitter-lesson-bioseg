# The Bitter Lesson Is Pretty Sweet

Code, tests and result tables for *The Bitter Lesson Is Pretty Sweet: General-purpose AI image generators
for zero-shot plant and microbe image segmentation* (Larry M. York): a pre-registered benchmark of 17 image generators
on ten plant and microbe datasets.

**[Website](https://phenotyper.com/biosegbench/)** (every image and score) ·
**[Preprint](https://doi.org/10.64898/2026.12.29.777195)** (bioRxiv; the link works once it is posted) ·
**[Images](https://doi.org/10.5281/zenodo.25576531)** ·
**[Model outputs](https://doi.org/10.5281/zenodo.25576541)** ·
**[Archived code](https://doi.org/10.5281/zenodo.25764602)** ·
**[Registration](https://osf.io/a372c)**

![A drone photo of soybean and a written prompt go to an image generator, which returns a map that is scored against the reference](docs/images/how-it-works.png)

## What we found

- **Fast progress.** Across five labs, the mean score rose from 0.24 for the earliest model to 0.55 for the current one, on
  a scale where 1 is perfect agreement with human annotations.
- **Uneven progress.** Rosette leaves, bacterial colonies and epidermal cells work best. Disease lesions, root anatomy and soil roots remain hard.
- **Not a replacement for trained models.** On the same images, models built for root anatomy, leaf veins and fungal
  colonies scored higher than the best generator.

![Photos, reference maps and the maps drawn by an early and a current model from Google and OpenAI](docs/images/earliest-and-current.png)

The scores are out of 1. The photo shown for each dataset is the middle one of five by average score over the current models.
Photos: ALED, SCS, StomataQuant and MV003, all CC BY 4.0; the
[image archive](https://doi.org/10.5281/zenodo.25576531) cites the sources.

![Overall skill of 17 models against their release month](docs/images/progress.png)

Each point is a model. Skill is 0 for the best constant answer, such as an empty map, and 1 for a perfect map. Lines join the earliest and the current model of a lab.

## The images

Ten photos from each of ten public datasets, each with a reference map. Eight are shown; the disease lesions and bacterial
colonies are in the [image archive](https://doi.org/10.5281/zenodo.25576531) under non-commercial licences.

![Example photos and reference maps from eight datasets](docs/images/datasets.png)

## Reproduce it

Start wherever suits you. Only the last option needs API keys or costs money.

| Start from | Command | Needs | You get |
|---|---|---|---|
| **Result tables** | `make reproduce-tables` | nothing else | every statistic, number and table in the paper, and the nine charts |
| **Raw model outputs** | `make reproduce-scores` | 2.5 GB download | every output scored again against its reference, then all of the above and every figure |
| **Images and prompts** | `make run-model MODEL=nb3 YES=1` | API keys, a few dollars | new outputs from a model of your choice, scored and set beside the paper |

The first two are checked against the published results and say which files agree. The third repeats the experiment
rather than reproducing it: hosted models change, are retired, and answer a little differently each time.

### Set up

Python 3.12 or later, on Linux or macOS. (The paper used Python 3.14.)

```bash
git clone https://github.com/lmyork/bitter-lesson-bioseg.git
cd bitter-lesson-bioseg
make env
```

Everything is written to `reproduction/`, so the published results in `results/` are never overwritten.

### 1. From the result tables

```bash
make figures            # the nine charts only: under a minute
make reproduce-tables   # all statistics as well: about 17 minutes on 8 cores
```

### 2. From the raw model outputs

```bash
make reproduce-scores   # about 35 minutes on 8 cores
make figures-all        # every figure, from the published scores, without scoring again
```

This downloads the [images and references](https://doi.org/10.5281/zenodo.25576531) and the
[model outputs](https://doi.org/10.5281/zenodo.25576541) and checks them. If you already have both zips, add
`ARCHIVES=/path/to/folder`.

### 3. From the images and prompts

Put your own keys in `.env`:

```bash
cp .env.example .env    # then fill in OPENROUTER_API_KEY and FAL_KEY
make run-model MODEL=nb3          # prints the estimated cost and stops
make run-model MODEL=nb3 YES=1    # makes the calls, scores them and compares them with the paper
```

Keys come from [OpenRouter](https://openrouter.ai) and [fal](https://fal.ai); you need only the one that serves your
model. Finished calls are kept, so an interrupted run carries on without paying twice.

| Images | Through fal | Through OpenRouter |
|---|---|---|
| 100 | `nb3` `seedream55` `flux31` `qwen3` `klein` `kontext_dev` | `gpt26s` `mai27` `grok2` `muse2` `minimax3` `hy35` |
| 50 (earliest models) | `nb1` `seedream4` `kontext` `qwen1` | `gpt2` |

`make run-all YES=1` repeats every call in the paper, which cost us $94. Spending stops at $110 in total
(`BUDGET_CAP_USD` in `src/bitter_lesson/study2/config.py`).

To test **a new model**, add a line to `src/bitter_lesson/study2/models.py`. The prompts are in
[`results/study2/prompts/`](results/study2/prompts/).

### What is not recomputed

- **The authors' own masks** for leaf veins and fungal colonies (`published_masks.csv`) come from the source datasets, so
  their scores are carried over. So are those of the root anatomy authors' trained model
  (`published_anatomy.csv`), which `reproduce/root_anatomy_model.sh` runs again on a CPU.
- **From the tables alone**, a few values measured on the images are carried over too; the command lists them.
  `make reproduce-scores` recomputes them.
- **Drawing the sample again** from the ten source datasets uses the code in `src/bitter_lesson/study2/studies/`. Some
  sources must be downloaded by hand. The images it chose are in the Zenodo archive.

## Figures

Files are named as in the paper, in the `figures/` folder of each run under `reproduction/`. The code is in
`src/bitter_lesson/study2/analysis/`.

| Figure | Shows | Code | From |
|---|---|---|---|
| 1 | Typical result per dataset | `gallery.py` `overview` | images |
| 2 | Skill against release date | `exploratory.py` `fig_progress` | tables |
| 3 | How outputs fail | `gallery.py` `failures` | images |
| 4 | Score per model and dataset | `figures.py` `heatmap` | tables |
| 5, S9 | Finer labels | `gallery.py` `beyond_chosen`, `beyond_labels` | images |
| S1 | Earliest and current model per lab | `figures.py` `emergence` | tables |
| S2 | Change per lab and dataset | `exploratory.py` `fig_paired` | tables |
| S3 | Earliest and current models, on the images | `gallery.py` `what_changed` | images |
| S4, S5 | Colour separation; target fineness | `figures.py` `forest` | tables |
| S6 | Scorecard | `figures.py` `scorecard_fig` | tables |
| S7 | Zoom and noise | `figures.py` `paired` | tables |
| S8 | Skill against cost | `figures.py` `value_fig` | tables |
| S10 | What strict overlap does not show | `gallery.py` `strict_overlap` | images |
| S11 | Preliminary study | `paper_figures.py` `preliminary` | images |

Examples picked by eye are listed by file name in the code and described that way in the paper.

## What is where

| Folder | Contents |
|---|---|
| [`results/study2/`](results/study2/README.md) | tables of every call, output, score and analysis |
| `src/bitter_lesson/study2/` | the benchmark: prompts, models, scoring, statistics, figures |
| `scripts/` | commands; `reproduce.py` and `28_study2.py` are the ones to use |
| `tests/study2/` | tests: `make test` |
| `reproduce/` | package versions, checksums of the archives, and the record of every image and call |
| `prereg/` | the [registration](https://osf.io/a372c) and [every change since](prereg/CHANGELOG.md) |
| `data/study2/` | which images were drawn, and from what |
| `docs/` | the [registered study design](docs/study-design-v1.1.md) (the earlier plans and reviews it mentions are not kept here); the [preliminary study](docs/preliminary-study.md) of one model on seven datasets |
| [`AGENTS.md`](AGENTS.md) | instructions for AI coding agents working in this repository |
| `audit/` | which source images belong to the same plant or plot |

## Cite

Use the "Cite this repository" button on GitHub, or [`CITATION.cff`](CITATION.cff).

| Archive | DOI |
|---|---|
| Code and result tables (this repository, v1.0.0) | [10.5281/zenodo.25764602](https://doi.org/10.5281/zenodo.25764602) |
| Images and references | [10.5281/zenodo.25576531](https://doi.org/10.5281/zenodo.25576531) |
| Raw model outputs | [10.5281/zenodo.25576541](https://doi.org/10.5281/zenodo.25576541) |

## Licence

Code is MIT and tables are CC BY 4.0. Images keep the licences of their sources.

> **The image and model output archives are shared for non-commercial, academic purposes.** The AGAR colony plates
> (NeuroSYS, CC BY-NC 2.0) and the PlantSeg lesion images (CC BY-NC 4.0) may not be used commercially, and neither may
> model outputs made from them.
