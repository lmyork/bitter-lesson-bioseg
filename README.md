# The Bitter Lesson Is Pretty Sweet

Code, tests and result tables for *The Bitter Lesson Is Pretty Sweet: General-purpose AI image generators
for zero-shot plant and microbe image segmentation* (Larry M. York): a pre-registered benchmark of 17 image generators
on ten plant and microbe datasets.

| What | Where |
|---|---|
| Result tables (every call, output and score) | [`results/study2/`](results/study2/README.md) |
| Benchmark code and tests | `src/bitter_lesson/study2/`, `tests/study2/` |
| Pre-registration and every change since | [OSF](https://osf.io/a372c), [`prereg/CHANGELOG.md`](prereg/CHANGELOG.md) |
| Paper source | `manuscript-study2/` |
| Images with references | [10.5281/zenodo.25576531](https://doi.org/10.5281/zenodo.25576531) |
| Raw model outputs | [10.5281/zenodo.25576541](https://doi.org/10.5281/zenodo.25576541) |

Run the tests with `uv run pytest tests/study2 -q`. The `Makefile` lists the benchmark steps. Scoring from
scratch also needs the source datasets, which the code downloads or links to.

Code is MIT and tables are CC BY 4.0. Images keep the licences of their sources.

> **The image and model output archives are shared for non-commercial, academic purposes.** The AGAR colony plates
> (NeuroSYS, CC BY-NC 2.0) and the PlantSeg lesion images (CC BY-NC 4.0) may not be used commercially, and neither may
> model outputs made from them.

---

# Preliminary study: one model on seven plant datasets

This earlier work is summarised in the paper's supplement ([`results/preliminary/`](results/preliminary/README.md)). The
rest of this page describes it.

A reproducible, **7-domain multi-scale benchmark** (`n = 68` held-out test images spanning micrometer plant-cell microscopy to meter-scale field canopies) evaluating general-purpose frontier image generation (`google/gemini-nano-banana-3`)—both **zero-shot** and **2-shot**—against published specialist supervised baselines (**U-Net**, **SegFormer**, **DeepLabV3+**, **SAN**, **SegNeXt**, **Edge-CNN**).

Everything is driven from a single machine-readable registry ([`datasets.xml`](datasets.xml)), a standalone OpenRouter client with **zero embedded secrets** ([`src/bitter_lesson/openrouter_client.py`](src/bitter_lesson/openrouter_client.py)), and eight reproducible CLI stages (`download -> prepare -> run -> analyze -> figures -> report -> hard-cases -> round3`).

---

## Repository Structure

```text
bitter-lesson-bioseg/
├── datasets.xml                   # Authoritative registry: URLs, DOIs, licenses, palettes, prompts, baselines
├── pyproject.toml                 # Installable Python package definition (src layout)
├── requirements.txt               # Core dependencies (numpy, opencv-python, scipy, pillow, matplotlib)
├── .env.example                   # Template for OPENROUTER_API_KEY (never commit .env or API keys)
├── src/bitter_lesson/
│   ├── registry.py                # Stdlib XML parser for datasets.xml
│   ├── openrouter_client.py       # Standalone OpenRouter multimodal image-gen client + telemetry caching
│   ├── metrics.py                 # Palette decoder, Hungarian/BestDice instance evaluator, BF5, IoU/Dice
│   └── datasets/                  # 7 dataset adapters + shared HTTP-Range remote ZIP streamer
├── scripts/
│   ├── 01_download_datasets.py    # Stage 1: Fetch raw image/mask slices from Zenodo / Hugging Face / local ORNL
│   ├── 02_prepare_nanobanana.py   # Stage 2: Extract crops, palettes, relative manifests, sanity sheets
│   ├── 03_run_nanobanana.py       # Stage 3: Query OpenRouter (or run --cache-only offline) -> output/<id>/
│   ├── 04_analyze_results.py      # Stage 4: Aggregate all 7 datasets -> master_summary.json, quadrant_summary & CSVs
│   ├── 05_generate_paper_figures.py # Stage 5: Render main Figs 1–3 + Supplemental Figs S1–S7 from cached runs
│   ├── 06_build_html_report.py      # Stage 6: Build standalone publication HTML report -> output/report/
│   ├── 07_run_hard_case_strategies.py # Stage 7: Targeted rescue strategies on the hardest case per study -> fig4
│   └── 08_run_round3_rescues.py     # Stage 8: Round 3 semantic/overlay rescues for cell_03 & prmi_04_cotton -> fig5
├── data/
│   ├── raw/<dataset_id>/          # Downloaded raw source files (gitignored)
│   └── prepared/<dataset_id>/     # Portable manifests (tracked) + prepared images & GT masks
└── output/
    ├── <dataset_id>/              # results.json, metrics_table.csv (tracked) + raw/decoded masks & .telem.json
    ├── hard_cases/                # results.json, summary.csv (tracked) + cached rescue tiles/masks (gitignored)
    ├── figures/                   # Sanity sheets, paper/fig{1..4}.png & supplemental/S{1..7}.png (gitignored)
    ├── report/                    # Standalone self-contained HTML preprint report (gitignored)
    └── analysis/                  # master_summary.json, quadrant_summary.{json,csv}, domain_summary.csv, all_68_images.csv
```

---

## Datasets & Citations

All 7 benchmarks focus on plant biological phenomics and must cite the original authors and data repositories listed below (all metadata is also recorded in [`datasets.xml`](datasets.xml)):

| # | Dataset ID | Biological Scale & Task | `n` Test (+2-Shot Ex.) | License | Source / DOI |
|---:|---|---|---:|---|---|
| 1 | `populus_veins` | Flatbed `Populus trichocarpa` leaves (cm-scale semantic veins + blade) | `8` *(2)* | ORNL Public | [arXiv:2301.10351](https://arxiv.org/abs/2301.10351) · Dataset [`10.13139/ORNLNCCS/1908723`](https://doi.org/10.13139/ORNLNCCS/1908723) |
| 2 | `wheat_gwfss` | Field wheat canopy organs (`GWFSS v1.0`, 4 classes: head, stem, leaf, bg) | `10` *(2)* | `cc-by-4.0` | [`10.1016/j.plaphe.2025.100084`](https://doi.org/10.1016/j.plaphe.2025.100084) · [`GlobalWheat/GWFSS_v1.0`](https://huggingface.co/datasets/GlobalWheat/GWFSS_v1.0) |
| 3 | `arabidopsis_aled` | Arabidopsis rosettes (`ALED` `PSI_Tray032` leaf instances + counts) | `10` *(2)* | `cc-by-4.0` | [`10.5281/zenodo.168158`](https://doi.org/10.5281/zenodo.168158) |
| 4 | `plant_cells` | Leaf epidermal pavement cells & stomata (`StomataQuant` `S2` microscopy) | `10` *(2)* | `cc-by-4.0` | [`10.1093/jpe/rtag063`](https://doi.org/10.1093/jpe/rtag063) · [`10.5281/zenodo.18934358`](https://doi.org/10.5281/zenodo.18934358) |
| 5 | `plantseg_disease` | Wild crop disease lesions (`PlantSeg`, 10 crop-disease pairs) | `10` *(2)* | `cc-by-nc-4.0` | [arXiv:2409.04038](https://arxiv.org/abs/2409.04038) · [`10.5281/zenodo.17719108`](https://doi.org/10.5281/zenodo.17719108) |
| 6 | `root_anatomy` | Pearl Millet & Sorghum root cross-sections (9 histological classes) | `10` *(2)* | `cc-by-4.0` | `PMC13043615` · [`10.5281/zenodo.17726414`](https://doi.org/10.5281/zenodo.17726414) |
| 7 | `roots_prmi` | Belowground minirhizotron soil roots (`PRMI`, 6 crop species) | `10` *(2)* | `cc-zero` | [arXiv:2201.08002](https://arxiv.org/abs/2201.08002) · [`10.5061/dryad.2v6wwpzp4`](https://doi.org/10.5061/dryad.2v6wwpzp4) / [Zenodo 5974905](https://zenodo.org/records/5974905) |

### Full Reference Citations

1. **Populus Leaf Venation:** Lagergren J, Pavicic M, Chhetri HB, York LM, Hyatt PD, Kainer D, Rutter EM, Flores K, Bailey-Bale J, Klein M, Taylor G, Jacobson D, Streich J (2023). *Few-Shot Learning Enables Population-Scale Analysis of Leaf Traits in Populus trichocarpa*. Plant Phenomics / arXiv:2301.10351. Dataset DOI: [`10.13139/ORNLNCCS/1908723`](https://doi.org/10.13139/ORNLNCCS/1908723); Code DOI: [`10.11578/dc.20230321.1`](https://doi.org/10.11578/dc.20230321.1).
2. **GWFSS Wheat Canopy Organs:** Wang S, et al. (2025). *The Global Wheat Full Semantic Organ Segmentation (GWFSS) Dataset*. Plant Phenomics. DOI: [`10.1016/j.plaphe.2025.100084`](https://doi.org/10.1016/j.plaphe.2025.100084); Dataset: `GlobalWheat/GWFSS_v1.0`.
3. **ALED Arabidopsis Rosettes:** Bell J, Dee HM (2016/2019). *Aberystwyth Leaf Evaluation Dataset* (`PSI_Tray031` / `PSI_Tray032`). Zenodo DOI: [`10.5281/zenodo.168158`](https://doi.org/10.5281/zenodo.168158).
4. **StomataQuant Epidermal Cells:** Liu M, Ren Z, Wei J, Zhang H, Li Y, Wang G, et al. (2026). *Integrating Automated Detection and Segmentation for Quantitative Analysis of Stomata and Pavement Cells using StomataQuant*. Journal of Plant Ecology. DOI: [`10.1093/jpe/rtag063`](https://doi.org/10.1093/jpe/rtag063); Dataset DOI: [`10.5281/zenodo.18934358`](https://doi.org/10.5281/zenodo.18934358).
5. **PlantSeg Wild Diseases:** Wei T, Chen Z, Yu X, Chapman S, Melloy P, Huang Z (2024). *PlantSeg: A Large-Scale In-the-Wild Dataset for Plant Disease Segmentation*. Scientific Data / arXiv:2409.04038. Dataset DOI: [`10.5281/zenodo.17719108`](https://doi.org/10.5281/zenodo.17719108).
6. **Root Cross-Section Anatomy:** Qian Y, Kok YE, Janes G, Nakombo-Gbassault P, Atkinson B, Atkinson JA, et al. (2025). *Root Segmentation Beyond Species Boundaries: A Generalizable Framework for Anatomical Analysis*. Plant Phenomics (`PMC13043615`). Dataset DOI: [`10.5281/zenodo.17726414`](https://doi.org/10.5281/zenodo.17726414).
7. **PRMI Soil Roots:** Xu W, Yu G, Cui Y, Gloaguen R, Zare A, Bonnette J, et al. (2022). *PRMI: A Dataset of Minirhizotron Images for Diverse Plant Root Study*. AAAI / arXiv:2201.08002. Dryad DOI: [`10.5061/dryad.2v6wwpzp4`](https://doi.org/10.5061/dryad.2v6wwpzp4) / Zenodo `5974905`.

---

## Reproducing the Benchmark

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Copy `.env.example` to `.env` (gitignored) and add your OpenRouter key when running live inference:

```bash
cp .env.example .env
# Edit .env to set OPENROUTER_API_KEY=... (or export OPENROUTER_API_KEY in your shell)
```

> **Security note:** API keys are never stored in the repository or written into telemetry artifacts. Running with `--cache-only` requires no API key at all.

### 2. Eight-Stage Pipeline

```bash
# Stage 1: Download selective raw test + exemplar slices from Zenodo / Hugging Face
# (Downloads only needed images via HTTP Range requests rather than multi-GB full zips.
#  For populus_veins, pass --populus-source-dir <path> after downloading ORNL DOI 10.13139/ORNLNCCS/1908723.)
python scripts/01_download_datasets.py --dataset all

# Stage 2: Crop/standardize images & masks for Nano Banana + write relative manifests & sanity sheets
python scripts/02_prepare_nanobanana.py --dataset all

# Stage 3a (Live API): Query OpenRouter and write masks + telemetry + scores to output/<id>/
python scripts/03_run_nanobanana.py --dataset all --model google/gemini-nano-banana-3

# Stage 3b (Offline verification at $0.00 cost): Re-decode & verify existing cached predictions
python scripts/03_run_nanobanana.py --dataset all --cache-only

# Stage 4: Aggregate all 7 benchmarks + 4-quadrant driver stats -> output/analysis/
python scripts/04_analyze_results.py

# Stage 5: Render main headline/synthesis/quadrant figures + Supplemental S1–S7 -> output/figures/
python scripts/05_generate_paper_figures.py

# Stage 6: Build standalone publication HTML report -> output/report/bitter_lesson_report.html
python scripts/06_build_html_report.py

# Stage 7: Evaluate targeted prompt/tiling rescues on the hardest case per study (--cache-only for offline)
python scripts/07_run_hard_case_strategies.py --cache-only

# Stage 8: Round 3 rescues for Round 2 regressions (cell_03 & prmi_04_cotton, --cache-only for offline)
python scripts/08_run_round3_rescues.py --cache-only
```

Every CLI stage also accepts a single dataset ID or comma-separated subset (e.g. `--dataset wheat_gwfss,roots_prmi`) and `--dry-run`.

---

## Summary of Benchmarked Results (`google/gemini-nano-banana-3`)

Sourced from `output/analysis/domain_summary.csv` and per-domain `output/<id>/results.json` (`n = 68` zero-shot test images; `$2.76` logged zero-shot spend / `~$0.041` per 1K image):

| # | Domain (`n`) | Primary 0-Shot Score | Boundary / Silhouette Metric | Downstream Trait Correlation | 2-Shot Target Subset Δ | Published Supervised / OOD Reference |
|---:|---|---|---|---|---|---|
| 1 | `populus_veins` (`8`) | Vein IoU `0.4861` *(2×2 tiled `0.5164`)* | Vein `BF5` `0.8734` *(Dice `0.6529`)* | Leaf IoU `0.9537` | `+0.0191` VAL IoU | VeinGrower / U-Net VAL `0.623` |
| 2 | `wheat_gwfss` (`10`) | Pooled Head IoU `0.7039` *(4-Cls mIoU `0.5658`)* | Head `BF5` `0.9132` *(Dice `0.8314`)* | Head area `r = 0.8993` | `+0.0336` pooled Head IoU | SegFormer OOD `0.6611` Head / In-Domain `0.8285` |
| 3 | `arabidopsis_aled` (`10`) | Rosette `SBD` `0.8428` | Foreground `FBD` `0.9671` | Leaf count `r = 0.9764` *(`|DiC|=1.00`)* | `-0.0090` SBD *(`|DiC| 1.67→1.33`)* | Bell & Dee Edge-CNN `0.58–0.71` SBD |
| 4 | `plant_cells` (`10`) | Cell `SBD` `0.7141` *(`F1@0.50` `0.7346`)* | Foreground `FBD` `0.9423` | Cell count `r = 0.7278` | `-0.0835` SBD | LeafNet/PlantSeg/Cellpose/StomataQuant `0.75–0.90` |
| 5 | `plantseg_disease` (`10`) | Macro Lesion IoU `0.6799` *(Pooled `0.6561`)* | Lesion `BF5` `0.9025` *(F1 `0.7955`)* | Severity `r = 0.7899` | `+0.0414` pooled IoU *(Carrot `+0.1465`)* | SegNeXt-L `0.4452` *(115-class dataset mIoU)* |
| 6 | `root_anatomy` (`10`) | Pooled 9-Cls mIoU `0.3708` *(Macro `0.3586`)* | ClosedRoot `0.9352` · LumAcc `0.7752` | Stele `r = 0.9197` · Aer `r = 0.8442` | `-0.0685` mIoU | Two-Stage U-Net In-Domain `0.592–0.613` / OOD `0.288` |
| 7 | `roots_prmi` (`10`) | Pooled Root IoU `0.5244` *(Macro `0.4800`)* | Root `BF5` `0.8481` *(Pooled F1 `0.6880`)* | Root area `r = 0.9465` | `+0.0670` pooled IoU | PRMI U-Net 8-subcollection mean `0.3449` IoU |

---

## Quantitative Resolution × Contrast 4-Quadrant Drivers (`n = 68`)

Stratifying every zero-shot test image by ground-truth target width on the model's output grid (`width_out_px >= 15.0 px`) and local foreground-vs-ring CIELAB perceptual contrast (`local_lab_de >= 38.0`), generated offline by [`scripts/04_analyze_results.py`](scripts/04_analyze_results.py) and saved to [`output/analysis/quadrant_summary.json`](output/analysis/quadrant_summary.json):

- **Resolution scaling:** `width_out_px` Spearman `ρ = +0.6571` (`p = 1.16e-09`), `log10(width)` Pearson `r = +0.6951` (`R² = 0.4832`); well-resolved macro targets (`n = 42`, mean `0.735`) significantly exceed fine sub-resolution targets (`n = 26`, mean `0.425`; Mann-Whitney `U = 1029.0`, `p = 5.68e-10`).
- **Contrast & 4-quadrant split:** Local CIELAB `ΔE` Spearman `ρ = +0.4781` (`p = 3.74e-05`); Kruskal-Wallis across `Q1–Q4`: `H = 39.658` (`p = 1.26e-08`).

| Quadrant | `n` | Median Width | Median `ΔE` | Primary Mean ± SD | Secondary / Boundary Mean ± SD | Domain Breakdown |
|---|---:|---:|---:|---:|---:|---|
| `Q1_Macro_HighContrast` (`w >= 15 px, ΔE >= 38`) | `28` | `33.22 px` | `61.61` | `0.768 ± 0.134` | `0.942 ± 0.063` | Wheat (`9`), Arabidopsis (`10`), Plant Cells (`3`), PlantSeg (`5`), PRMI (`1`) |
| `Q2_Macro_SubtleContrast` (`w >= 15 px, ΔE < 38`) | `14` | `32.25 px` | `25.34` | `0.668 ± 0.142` | `0.908 ± 0.083` | Wheat (`1`), Plant Cells (`7`), PlantSeg (`5`), PRMI (`1`) |
| `Q3_Fine_HighContrast` (`w < 15 px, ΔE >= 38`) | `6` | `5.06 px` | `55.46` | `0.450 ± 0.087` | `0.969 ± 0.028` | Root Anatomy (`4`), PRMI (`2`) |
| `Q4_Fine_LowContrast` (`w < 15 px, ΔE < 38`) | `20` | `2.83 px` | `17.68` | `0.417 ± 0.127` | `0.858 ± 0.110` | Populus (`8`), Root Anatomy (`6`), PRMI (`6`) |

Causal intervention check: splitting a 2K `Populus` scan (`C_1_14_18_bot`) into `2×2` overlapping zoomed quadrants increases effective vein width and raises Vein IoU by **`+9.6 pp`** (`0.4208 -> 0.5164`).

---

## Targeted Hard-Case Rescue Strategies (`16` API Calls, `$0.7847`)

Evaluated by [`scripts/07_run_hard_case_strategies.py`](scripts/07_run_hard_case_strategies.py) on the lowest-scoring zero-shot sample in each study ([`output/hard_cases/summary.csv`](output/hard_cases/summary.csv)):

| Study | Hardest Image | Strategy | Baseline | Strategy | Delta | Spend |
|---|---|---|---:|---:|---:|---:|
| `populus_veins` | `C_1_14_18_bot` | `4×1` vertical strips (`2K`) + CLAHE + closed-areole | `0.4208` | **`0.5216`** | **`+0.1008`** | `$0.2232` |
| `wheat_gwfss` | `gwfss_0200` | 5-class awn decoy prompt (`#FF00FF -> non-head`) | `0.4626` | **`0.6499`** | **`+0.1873`** | `$0.0404` |
| `arabidopsis_aled` | `aled_04_d31` | Adaptive rosette zoom (`1.27×`) + meristem prompt | `0.7091` | **`0.7908`** | **`+0.0817`** | `$0.0404` |
| `plant_cells` | `cell_03` | `2K` + stomata unification & lobe continuity prompt | `0.6020` | `0.4598` | `-0.1422` | `$0.0561` |
| `plantseg_disease` | `pseg_03_basil` | 4-class pathology decomposition (`Yellow ∪ Red`) | `0.3934` | **`0.4827`** | **`+0.0893`** | `$0.0391` |
| `root_anatomy` | `root_10_sorghum_123` | `2×2` quadrants (`2K`) + hollow-lumen wall schema | `0.2926` | **`0.3263`** | **`+0.0337`** | `$0.2307` |
| `roots_prmi` | `prmi_04_cotton` | Magenta anchor frame + `2×2` CLAHE + crack decoy | `0.1912` | `0.1526` | `-0.0386` | `$0.1548` |

### Round 3 Rescues for Round 2 Regressions (`2` API Calls, `$0.1123`)

Evaluated by [`scripts/08_run_round3_rescues.py`](scripts/08_run_round3_rescues.py) ([`round3_summary.csv`](output/hard_cases/round3_summary.csv)):

| Study | Image | Round 3 Strategy | R1 (0-Shot) | R2 (Regr.) | R3 (Fixed) | Δ vs R1 | Key Diagnostics | Spend |
|---|---|---|---:|---:|---:|---:|---|---:|
| `plant_cells` | `cell_03` | 3-class wall/pavement/unified-stoma (`2K`) + CC | `0.6020` | `0.4598` | **`0.7553`** | **`+0.1533`** | `46` vs `45` GT cells (`F1@0.5 0.8352`) | `$0.0570` |
| `roots_prmi` | `prmi_04_cotton` | In-place `#FF00FF` root overlay (`2K`) + phase reg. | `0.1912` | `0.1526` | **`0.2568`** | **`+0.0656`** | `0.971` soil corr (`BF5 0.8342`) | `$0.0553` |
