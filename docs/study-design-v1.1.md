# Study 2, final design v1.1 (for review, 2026-12-18; updated 2026-12-20)

Status: **final plan for review, pre-freeze.** The whole study, from the frozen selection to the scorecard, website, data release and preprint, runs from one run book (§16) once the pilot is approved and keys are in place. No model has been called under this design. All ten pools are built and the selector has been dry-run on them (§3.2). The changes made while implementing it are items 1–34 of `prereg/CHANGELOG.md`; the decisions taken on 2026-12-19 are items 26–34.

**Remaining before the freeze** (§14): the LeafVeinCNN test-leaf list, the pilot, validity calibration, and the simulations rerun on the frozen selection.

**Before the first call**, it is frozen, registered on OSF (a timestamped registration, not a Registered Report) and tagged in the repository.

**Record of earlier versions and reviews:**
- earlier plans, including v1.0: `docs/archive/` (index in `docs/archive/README.md`);
- reviews of v1.0 by DeepSeek, Sol and Neon: `docs/design-review/review-v1.0-*.md`, synthesised in `docs/design-review/synthesis-v1.0.md`;
- earlier reviews of the v2 plan: `docs/design-review/review-gpt.md` and `review-gemini.md`.

§13 maps every review concern to its resolution.

**Pre-registered code.** The design is implemented in full, in advance, by the `bitter_lesson.study2` package. The table below maps each part of the design to the file that carries it out.
- Registration is the code plus this document: `prereg/README.md`. Run everything with `scripts/28_study2.py`.
- Choices this document left open are listed in `prereg/CHANGELOG.md` under "Pre-freeze specifications", and so are any departures from its wording. That file is part of the registration.
- After the freeze, every change to a registered file gets a dated entry there, and `prereg verify` checks that it has one.

| Design section | Code (`src/bitter_lesson/study2/`) | Tests (`tests/study2/`) |
|---|---|---|
| §2 studies, §3.1 eligibility, units, exclusions | `studies/plant.py`, `studies/microbe_uav.py`, `studies/base.py`, `pool.py` | (run on real pools: `check`) |
| §2.1 colony counting | `studies/microbe_uav.py` (AGAR), `decode.py` (`colony_components`), `scoring.py` (`colony_scores`), `roundtrip.py` (ellipse oracle), `checks.py` (`colony_oracle_report`) | `test_pipeline.py` |
| §3.2 balanced draw, prefixes, reserves, near-duplicates, freeze | `selector.py` | `test_design.py` |
| §4 models, routing, settings, prices | `models.py` | `test_design.py` |
| §4.4 cache key, seeds, retries, ledger, call log | `providers.py` | `test_design.py` |
| §4.4 scheduling, budget stop; §6.4–6.5 draws, pilot | `runner.py` | — |
| §5.1–5.2 input bytes, crops, pad then resize | `prepare.py`, crops in `studies/` | `test_pipeline.py` |
| §5.3 reading outputs, decoding, round-trip references | `readout.py`, `decode.py`, `evaluate.py`, `roundtrip.py` | `test_pipeline.py` |
| §6.1 prompts | `prompts.py` | — |
| §6.2 validity | `validity.py` | `test_design.py` |
| §2 and §6.3 scores (primary, trait, tolerant F1, boundary F1, shift-corrected, invented structure) | `scoring.py` | `test_pipeline.py` |
| §8.2 image metrics | `image_metrics.py` | `test_pipeline.py` |
| §9 zoom arms, noise challenge, stretch arm | `manipulations.py` | `test_design.py` |
| §9.4 finer label sets, merge-back scoring, one-shot example | `illustrative.py` | `test_design.py` |
| §7–9 confirmatory families, sensitivity analyses | `analysis/stats.py`, `analysis/hypotheses.py` | `test_design.py` |
| §7.4 benchmark scorecard (floors, ceilings, headline scores, paired comparisons, generations) | `benchmark.py`, `analysis/scorecard.py` | `test_design.py`, `test_pipeline.py` |
| §14.1 item 6 simulations | `analysis/simulate.py`, `checks.py` | — |
| §11 figures | `analysis/figures.py` | — |
| §4.3 routes; §6.2 calibration; §10 pilot prices | `calibration.py` (writes `prereg/routes.json`, `pilot_prices.json`, `validity.json`) | `test_design.py` |
| §11 image figures (1, 4, 7) | `analysis/gallery.py` | — |
| §16 run book | `pipeline.py`, `Makefile`, `reproduce/` | — |
| §16.2 website | `site.py` → `site/` | — |
| §16.3 data release | `release.py` → `release/v1/` | — |
| §16.4 preprint | `paper.py`, `manuscript-study2/` | — |
| Registration record | `prereg.py`, `prereg/` | — |

**Changes from v1.0:**
- **Studies:**
  - colony counting replaces Stover;
  - pool sizes are corrected to test splits.
- **Hypotheses:**
  - H1 is a formal simultaneous test;
  - H3 tests two predictors, with a tolerant-F1 co-primary sensitivity.
- **Experiment 3b:**
  - the colour stretch (H5) is replaced by a noise-based separation challenge (H5′);
  - zoom is redesigned as a 2× zoom at matched context.
- **Pipeline:**
  - PNG input bytes sent verbatim;
  - alpha read;
  - pad before resize;
  - the grey border is handled in the prompt;
  - the cell crop is image-only;
  - draw-specific seeds on every endpoint that supports them.
- **Sampling and budget:**
  - a selector dry-run before the freeze;
  - stage 2 reframed as a funded expansion;
  - a cross-provider check;
  - the budget is rebalanced.

---

## 0. Premise, goals and why it matters

**Premise.** Measuring plants and microbes from images has meant building one pipeline per imaging setup: annotate images, train a model, validate it, and start again when the camera, species or label set changes. General image generators can now take an image and a sentence and paint a colour-coded label map. If that ability is broad and dependable, one general system can do the first-pass segmentation for very different setups, which is Sutton's bitter lesson applied to phenotyping. Paper 1 showed one model (Nano Banana 3) doing this across seven plant domains, with characteristic failures (lost fine connections, over-segmented cells). This study asks whether the ability is **general** (ten labs), **new** (earliest against current model per lab), and **what limits it** (fineness and colour separation, with two causal tests), and turns the answer into a **standing benchmark** that later models can be scored on, on the same scale.

**Why it can matter:**
1. **For plant and microbial scientists:** which of their tasks a general model can do today, how well, at what cost per image, and where to expect failure (thin structures, low colour contrast), with remedies that follow from the causal tests (zoom or tile).
2. **For the science of these models:** a pre-registered, multi-lab measurement of an ability that appeared without being trained for, on scientific images rather than everyday photos, separating the ability from any one model's quirks.
3. **For the field:** a re-runnable benchmark on a common skill scale, with every input, reference and raw model output released (rare for closed API models), so progress can be tracked across generations for under $1 per image per model set.
4. **For evaluation practice:** a template for testing closed, hosted, changing systems fairly and reproducibly: fixed input bytes, documented routes, seeds, a cost ledger, calibration before the freeze, and a public change log.
5. **For developers:** concrete requests (lossless output, label modes, pixel alignment, seeds and version IDs; §12).

**Goals and where each is met:**

| Goal | Where |
|---|---|
| Standalone: from source datasets to every statistic, figure and table with no manual analysis step | `bitter_lesson.study2`; run book §16; `make rescore` re-derives everything from stored outputs |
| Written and registered in advance; every later change logged | `prereg/`; `CHANGELOG.md`; phase D refuses to run with unlogged changes; deviations table generated for the paper |
| The plan points to the registered code | code table above |
| Colony counting on the AGAR public demo (decided 2026-12-20) | `studies/microbe_uav.py`, `config.AGAR_USE_DEMO` (§2.1) |
| Breadth, emergence, limits | §7–9 |
| A benchmark with headline scores, an overall score and cost | §7.4 |
| Comparable over time; local copies of open models | §7.5, §4.5, `reproduce/download_weights.sh` |
| Website, standardised data release, reproducibility scripts, preprint | §16 |
| Within budget, using the new OpenRouter key where it serves the benchmark | §4.3, §10 |

---

## 1. Intent and claim

**One-sentence claim:** general image generators from many labs have only recently become able to
segment plant and microbial images across a wide range of tasks. This paper measures how broad that
ability is, shows it is new, identifies what still limits it, and sets up a benchmark to track it.

| Part | Question | Evidence |
|---|---|---|
| **Breadth** (Experiment 1) | How many kinds of task can current models do with one frozen protocol? | 10 current models from 10 labs on 10 studies (H1) |
| **Emergence** (Experiment 2) | Is the ability new? | The earliest available model from 5 labs against their current model (H2) |
| **What limits it** (Experiment 3) | Which image properties make a task hard, and do they cause the difficulty? | Meta-analysis across studies (H3); matched-context zoom (H4); separation challenge (H5′) |

The Discussion turns these into recommendations: for users (zoom or tile thin structures; expect
failure where target and background overlap in colour), for developers (lossless output, label modes,
alignment), and for the field (contributed unpublished images; a benchmark with rounds).

**What the paper does not claim:**
- that generalists beat specialists in general (comparisons with specialists are descriptive, and only on the same images);
- an exact date when the ability appeared. The comparison is between historically available and current hosted systems, each with its own provider, codec and grid;
- dataset-level performance. Samples are balanced to span variation, so task means describe the frozen benchmark set;
- that the images are unseen. "Zero-shot" means "prompted only".

---

## 2. Studies (10 × 10)

Each study keeps its native primary metric and adds a trait metric. One image is drawn per independent unit, from the **test split** where the source defines one.

| # | Study | Source (licence) | Imaging | Task type | Primary metric | Trait | Unit | Strata for balancing | Eligible test pool |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Wheat organs | GWFSS (CC BY) | field close-up | 4-class semantic | 4-class mIoU | head area bias | plot or source photo | institution (10) | 716 units (labelled set; no test split); 494 eligible (200 have no head pixels, 12 are paper-1 units, 10 have undefined image metrics) |
| 2 | Rosette leaves | ALED | top-view tray | instance | SBD | leaf count error | pot | growth stage | 40 pots in 2 trays (Tray031, Tray032); 29 eligible after paper-1 exclusions |
| 3 | Epidermal cells | StomataQuant S2 | microscope | instance | instance F1 at IoU ≥ 0.5 | cell count error | specimen | contributor (≤ 3 in 20, ≤ 2 in 10) | 37 specimens, 9 contributors; 27 eligible, 15 drawn (shortfall accepted, CHANGELOG 32, 35) |
| 4 | Leaf lesions | PlantSeg | web photos | binary | lesion IoU | lesion area bias | source URL (test-only) | host × disease | 1,277 eligible URLs, 114 diseases (233 on both sides of the split excluded) |
| 5 | Root anatomy | Zenodo 17726414 | microscope section | 9-class semantic | 9-class mIoU | aerenchyma area bias | section (duplicates merged) | species | 45 sections; 35 eligible |
| 6 | Soil roots | PRMI | minirhizotron | binary | root IoU | root area bias | tube × season, `has_root` | species / collection | 47 eligible tube-seasons, 5 crops |
| 7 | Leaf veins | LeafVeinCNN (Zenodo 4008614, CC BY) | cleared-leaf scan | thin network | vein IoU in the traced region | vein density bias | tree | site collection (10) | 668 eligible trees; restricted to the CNN's test leaves if the list arrives before the freeze (§15) |
| 8 | **Colony counting (CFU)** | **AGAR public demo**, countable plates (27 in the pool; CC BY-NC; §2.1) | plate photo | detection / count | **detection F1** | count bias and MAE | plate | 4 culture strata (§2.1), then colony-count tertile | countable plates (5–80 colonies), after audit; fallback: the public demo, 27 eligible, 20 drawn (CHANGELOG 36) |
| 9 | Soybean canopy (UAV) | SCS (Zenodo 22233849) | UAV plot | binary | canopy IoU | canopy cover bias | plot | trial (VS, RS, WI, SHD) | 180 test plots; 172 eligible |
| 10 | Fungal colonies | MicroVision-MV003 (Zenodo 18611664, CC BY) | plate, transmission | binary | colony IoU (boundary F1 alongside) | colony area bias | plate | strain × nitrogen (6 cells), then growth stage | 30 plates; 23 eligible (7 used in pilots or development), 20 drawn (CHANGELOG 33, 35) |

**One mIoU convention** (studies 1 and 5):
- background is included;
- a class absent from both prediction and reference is excluded for that image;
- a class present in only one of them scores 0.

**Pool counts** are after every exclusion in §3.1 and the technical eligibility rules; the full drop lists are in `data/study2/pools/*_dropped.json`. One study cannot fill 20 positions (cells, 15). It fills positions 1–10, so no confirmatory test is affected (§3.2).

**Common secondary scores:**
- **Single-target studies** (4, 6, 7, 9, 10, and wheat heads): target IoU and tolerant F1 at 3 output px.
- **Every study:** a shift-corrected score (best shift within ±40 px).
- **Roots and veins:** an invented-structure measure.

**Why these 10:**
- **Six kept from paper 1** (1–6): continuity, plus the instance and multi-class task types, which are part of the breadth claim.
- **Four new:**
  - **LeafVeinCNN:** fresh trees from the 10 site collections in the release. It replaces Populus, whose 8 leaves were all used in development; Populus moves to the supplement.
  - **Colony counting:** the most common microbiology image assay.
  - **SCS:** the UAV study.
  - **MV003:** the plant/soil microbial study. *Fusarium graminearum*, a wheat pathogen, and *Linnemannia elongata*, a root-associated soil fungus, in a strain × nitrogen design with a U-Net specialist.
- Colony counting (bacterial colonies) and MV003 (fungal growth area) are different measurements on similar plates.
- **Stover is removed** from round 1. It had the weakest independence (no site or date) and overlapped SCS. It remains a round-2 candidate.
- The rejected candidates are listed in the archived v0.4 and in `docs/design-review/synthesis-v1.0.md`.

### 2.1 Colony counting: dataset and scoring

**Decision (2026-12-20, CHANGELOG 44):** the study uses the **AGAR public demo** (`AGAR_representative`) as its pool, the first declared fallback below. The full set is not used in v1, even if it arrives before the freeze, so the selection does not depend on when a download completes (`config.AGAR_USE_DEMO`). What this means for the claims: the 27 pool plates were picked by the dataset authors as representative of AGAR's four subsets, not sampled, so the colony results describe this curated set; the plates are public, so models may have seen them; and the decoder and the ellipse oracle were built on their reference boxes (never on a model output). The full set (about 18,000 photos) is a candidate for a later version (§7.5).


- **Dataset:** AGAR (Majchrowska et al. 2021): about 18,000 plate photos, 5 microbes, box annotations by microbiologists, labelled countable, uncountable or empty. It includes *Bacillus subtilis*, a soil bacterium.
- **Mixed cultures:**
  - AGAR includes mixed plates: pairs of *S. aureus*, *P. aeruginosa*, *E. coli* and *C. albicans*, plus single cultures. Every box carries its species.
  - **Culture strata** (balanced first in the draw, §3.2):
    1. *B. subtilis* single culture (soil bacterium; in AGAR it appears only in single cultures);
    2. mixed plates containing *P. aeruginosa* (soil- and root-associated);
    3. other mixed plates;
    4. other single cultures.
  - Every prefix covers the strata: positions 1–4 hold one plate from each, so the T0 set (1–5) and stage 1 (1–10, 2–3 per stratum) always include *Bacillus* and mixed plates.
  - **In the benchmark,** every plate, mixed or single, uses the same prompt: all colonies are painted in one colour. The benchmark therefore scores **finding the right colonies and the total count**, not telling types apart.
  - Telling colony types apart on mixed plates is shown in the illustrative section (§9.4), not scored in the benchmark.
  - The proportion of mixed plates in the countable subset is confirmed in the audit.
  - ADBC is single-species per image.
- **How to describe the organisms:**
  - *B. subtilis* is a typical soil and rhizosphere bacterium.
  - *P. aeruginosa* is common in soil and water, colonises roots and is an opportunistic plant pathogen.
  - *E. coli* reaches soil and crops mainly through faecal contamination; it is a food-safety indicator, not a soil organism.
  - *S. aureus* and *C. albicans* are human-associated.

  The paper describes the study as general colony counting, including two soil-associated species. It does not call it a soil task.
- **No plant- or soil-specific CFU dataset with annotations was found.**
- **Before adoption, the audit must confirm:**
  - the licence (CC BY-NC) allows this use;
  - photos can be grouped by plate (one per plate);
  - a defined test split exists, or a held-out set can be defined at plate level;
  - the boxes are complete on countable plates.
- **Fallbacks, in order (CHANGELOG 36):**
  1. **the public demo as the pool,** if the full set is not available at the freeze (registration or licence not granted). The pool is the 30 countable demo plates minus the three §9.4 colony-type plates, which become the used (development) units: 27 plates (strata 6 / 3 / 6 / 12; aspects 1:1 and 3:4). The draw, unit rule, scoring and prompt are unchanged. The paper states that the plates were picked by the dataset authors as representative, not sampled, so the colony results describe this curated set; that the decoder and oracle were built on their reference boxes without any model output; and that anyone can download them. The study keeps its place in every analysis;
  2. ADBC (Sci. Data 2023; 369 phone photos, veterinary species, boxes, Figshare);
  3. the Zenodo colony set (CC BY, split defined).
- **Preferred alternative, if available before the freeze:** about 15 of the author's own soil-dilution or plant-associated plates, annotated with colony points. They would be unpublished and contamination-free.
- **Prompt:** a binary palette. Each colony is a separate filled magenta blob (RGB 255, 0, 255) on black, and touching colonies are kept apart. It is zero-shot, like every study: no example image. An example-image (one-shot) variant appears only in §9.4.
- **Decoding:** nearest palette, then connected components with **4-connectivity** (so a 1 px black gap separates touching colonies), with a minimum area of 4 px on the 1024 grid. The vivid-instance decoder is **not** used.
- **Unit and counting rules:**
  - The plate is AGAR's `sample_id`.
  - A plate is countable if `colonies_number` ≠ −1 and its non-contaminant boxes number exactly `colonies_number` (box completeness).
  - AGAR's `colonies_number` leaves out contaminant colonies, but the class-agnostic prompt asks for every colony. Contaminant boxes are therefore counted, including in the 5–80 range.
  - **The 40 public demo plates** (`AGAR_representative`; 10 from each of AGAR's four subsets: bright, dark, vague and lower-resolution; 30 countable) were chosen by the dataset authors to represent the set. They were used to build and test the decoder and the ellipse oracle on their reference boxes. No model has been shown any plate in the pool; three ineligible plates (more than 80 colonies) were sent to NB3 as an exploratory check of the prompt (CHANGELOG 37). With the full set, they are development and §9.4 material and are excluded from the pool.
  - **Split:** if the full download carries split lists (`*test*.txt`), the pool is the test split; otherwise it is every countable plate except the demo plates, and the paper states that AGAR defines no split.
- **Scoring:**
  - **primary: detection F1**, which credits only colonies that are found in the right place. Matching is one-to-one and maximum-cardinality: a predicted component matches a reference box if its centroid lies inside the box, so a correct total built from misses plus false colonies is not rewarded;
  - **trait: total count**, as signed count bias and count MAE per plate, plus relative count error. This is the number a microbiologist reports;
  - errors reported by reference count;
  - empty predictions on non-empty plates score F1 = 0.
- **Round-trip reference (oracle check):**
  - draw a filled ellipse inscribed in each reference box, in the reference colours, with a 1 px black gap;
  - send this through each model's output grid and the same decoder;
  - the resulting detection F1 is that plate's best achievable score;
  - it shows how many touching colonies merge at that grid. This also validates the decoder: F1 must be 1 at native resolution.
  - **Result on the 30 countable demo plates:** F1 = 1.000 at native resolution and on the 1 MP grid; mean 0.999 (minimum 0.981) on the 0.59 MP grid.
- **Box quality (descriptive):** the IoU between each matched component's bounding box and its reference box, reported as localisation quality.
- **Excluded from** the mask-based Experiment 3 analyses (H3, H4, H5′), because the references are boxes.

---

## 3. Sampling: balanced, random, independent

### 3.1 Principles

1. **One image per independent unit.** The image within a unit is chosen at random with the seed, subject only to technical rules fixed in advance (mask present, separable pot, countable plate).
2. **Eligible pool:**
   - test split only, where the source defines one;
   - excludes every unit used in paper 1, any pilot (7-case screens, SCS 10-lab examples, new-set NB3 examples) or development. "Development" includes any image sent to a model in exploratory work outside this repository; an audit of every earlier session found four such MV003 plates (CHANGELOG 33);
   - excludes units on both sides of a source split.

   Before drawing, the whole pool is compared with the development images and across splits, and confirmed repeats are grouped.
3. **Balance, then randomise.** The draw spreads units over the recorded biological strata and two image properties: `thick_p10` and `bhatt` (§8.2).
   - The properties are computed on the **prepared reference**, after the §5.2 crop and before any call. `bhatt` is measured on the 1024 grid; `thick_p10` is measured on the reference at native resolution and converted to 1024-grid pixels (CHANGELOG 31), so fine structures are not limited to whole-pixel values.
   - The colony-counting study balances on its 4 culture strata (§2.1), then on the tertile of reference colony count.
4. **Selection never uses a model output.**

### 3.2 The draw: one balanced sequence per study

For each study, with seed 20261218 plus the study number:

1. **Pool:** one randomly chosen image per eligible unit. Each image gets its predictor cell: the tertile of `thick_p10` × the tertile of `bhatt` (9 cells).
2. **Reserves first:** 3 replacement reserves, at random.
   **Development (pilot) units come from units already used** (paper 1, earlier pilots, development; CHANGELOG 35), which are excluded from the benchmark anyway, so the pilot spends no benchmark unit. Each study takes one used unit with its sequence's most frequent aspect ratio, at random with the study's seed + 1. Then, for §4.4, any aspect in any sequence that no development unit has gets one more unit, from the study with the most sequence images at that aspect: a used unit if it has one, else an undrawn pool unit, which then never enters the benchmark. Only a study with no eligible used unit would draw its development unit from the pool, before the reserves (none does). **Dry run:** 11 development units, all already used (one per study, plus SCS_SHD_007 for 9:16), covering all five aspects.
3. **Sequence of 20**, drawn without replacement. At each step:
   - keep only candidates that break no cap (for example, contributor ≤ 3);
   - among those, choose the biological stratum with the fewest picks;
   - then the predictor cell with the fewest picks;
   - then pick one at random.
4. **Prefixes define the stages:**

| Positions | n | Used for |
|---|---|---|
| 1–20 | 20 | frozen benchmark set |
| **1–10 (stage 1)** | 10 | Experiment 1, all T1 models; H1, H3 |
| 1–5 | 5 | Experiment 2 (T0); H2 |
| 3 from positions 1–10, lower half of `thick_p10` | 3 | zoom parents (H4) |
| 3 from positions 1–10, upper half of `bhatt` | 3 | separation-challenge parents (H5′) |
| 11–20 | 10 | stage 2: a **funded expansion cohort** (§3.3) |

5. **Shortfall:** take all eligible units in drawn order and report n. Never fill with repeats.
6. **Near-duplicate check** on the 20 plus reserves (perceptual hash plus embedding similarity, reviewed by eye). A confirmed duplicate is replaced by the first reserve in the same stratum, using a deterministic rule frozen in advance.
7. **Dry run before the freeze.** Run the selector on the real pools and publish the achieved balance at 5, 10 and 20 (strata and cells covered, caps). Sparse cells and ties are documented.

   **Result (2026-12-19, `data/study2/selection_dryrun.json`; plot in S8):**

   | Study | Pool | Drawn | Strata in positions 1–10 | Predictor cells in 1–10 (of 9) |
   |---|---|---|---|---|
   | Wheat | 494 | 20 | 10 institutions, one each | 9 |
   | Rosettes | 29 | 20 | 3 growth stages | 7 |
   | Cells | 27 | **15** | 9 contributors, ≤ 2 each | 6 |
   | Lesions | 1,277 | 20 | 10 diseases | 9 |
   | Anatomy | 35 | 20 | 2 species, 5 + 5 | 8 |
   | PRMI | 47 | 20 | 5 crops, 2 each | 8 |
   | Veins | 668 | 20 | 10 site collections | 9 |
   | Colony counting (demo fallback) | 27 | 20 | 4 culture strata | count tertiles |
   | SCS | 172 | 20 | 4 trials | 8 |
   | Fungal | 23 | 20 | 6 strain × nitrogen cells | 7 |

   - **Shortfall** (rule 5): cells is limited by its contributor cap (one contributor holds 14 of 27 specimens; CHANGELOG 32) and draws 15. The cap is not relaxed and no excluded unit is restored. Fungal fills all 20 since development units come from used plates (CHANGELOG 35).
   - **Coverage:** tertile balancing spreads each study across its 9 cells but keeps the sample inside the middle of long-tailed ranges (the first 10 images span 10–42% of the pool's range in the large pools). The estimand is stated accordingly (§8.3).
   - **Near-duplicates:** the flagged pairs (two SCS plot pairs, MV003 plates 3 and 8) were checked by eye and are different units; they stay.
   - The colony-counting row is drawn from the public demo (§2.1, CHANGELOG 36, 44).
8. **Freeze** `selection_v1.1.json`, recording:
   - pools;
   - tertile cut points;
   - stratum, cell and position for each unit;
   - reserves;
   - seeds;
   - `units.py` version;
   - image and mask SHA-256.

### 3.3 Stage 2

Positions 11–20 are a funded expansion cohort, run for the T1 models only if funds are added (about $39).
- It is not triggered by observed results.
- H2 stays on positions 1–5.
- Where a study fell short (cells 11–15), stage 2 runs the positions that exist.
- The paper states which stage produced each number.

### 3.4 Independence by study

| Study | Unit identifier | Confidence | Action and sensitivity grouping |
|---|---|---|---|
| Wheat | plot or source for 7 of 10 institutions | partial | ≤ 2 images per institution without IDs; paper-1 picks mapped to file names by thumbnail matching (CHANGELOG 29); duplicate RRES copies merged into one plot; sensitivity clustered by institution |
| Rosettes | pot, inferred from each tray's grid; 2 trays (cluster = tray) | inferred | one date per pot; touching plants excluded by a rule fixed in advance; the pots of paper 1's test plants (Tray032) and in-context exemplars (Tray031) are excluded |
| Cells | specimen, inferred from file prefixes | inferred | contributor cap; sensitivity clustered by contributor |
| Lesions | source URL | proxy | near-duplicate check; sensitivity clustered by host × disease |
| Anatomy | section; plant unknown | weak | duplicates merged; sensitivity clustered by species |
| PRMI | tube × season | good | one image per tube-season |
| Veins | tree | good | one leaf per tree; the CNN's test leaves used if confirmed (§15); sensitivity clustered by site |
| Colony counting | plate | to audit | one photo per plate; sensitivity clustered by species |
| SCS | plot | partial | the authors are asked for trial, location, year, genotype and GSD; sensitivity clustered by trial group |
| Fungal plates | plate | good | one day per plate; day assigned by seed, independent of plate; pilot and development plates excluded (CHANGELOG 33) |

Intervals are reported both at the unit level and with the sensitivity clustering, along with the design effects. Unit tables for the new studies go in `audit/independence/`, and gaps in `docs/metadata-issues.md`.

---

## 4. Models and routing

### 4.1 Current generation (T1)

| Lab | Model | Provider and endpoint | Key settings | Output in pilots | $/call |
|---|---|---|---|---|---|
| Google | Nano Banana 3 (anchor) | fal `google/nano-banana-3/edit` | `resolution` 1K, `aspect_ratio`, png | PNG | 0.064 |
| OpenAI | GPT Image 2.6 Sunburst | OpenRouter `openai/gpt-image-2.6-sunburst` (§4.3) | `aspect_ratio`, `quality` high, png, `background` opaque | PNG | 0.062 |
| ByteDance | Seedream 5.5 | fal `bytedance/seedream/v5.5/edit` | `image_size`, png, seed | PNG | 0.03 |
| Black Forest Labs | FLUX 3.1 | fal `blackforestlabs/flux-3.1/edit-image` | `aspect_ratio`, `resolution` 1k, png, prompt expansion off, seed if accepted | PNG | 0.03 |
| Alibaba | Qwen Image 3 (anchor) | fal `alibaba/qwen-image-3/edit` | `image_size`, png, prompt expansion off, seed | PNG | 0.03 |
| Microsoft | MAI Image 2.7 | OpenRouter `/api/v1/images` | `aspect_ratio`, `resolution` 1K, png, `background` opaque, `quality` high, seed | PNG | 0.041 |
| xAI | Grok Imagine Image 2.0 | OpenRouter `/api/v1/images` | as MAI, without `quality` | **JPEG despite request** | 0.071 |
| Meta | Muse Image 2 | OpenRouter `/api/v1/images` | as MAI | PNG, smaller grid | 0.010 |
| MiniMax | MiniMax H3 | OpenRouter `/api/v1/images` | as MAI | PNG | 0.028 |
| Tencent | HY-Image 3.5 (preview) | OpenRouter `/api/v1/images` | as MAI | PNG, smaller grid | 0.024 |

### 4.2 Earliest available generation (T0)

| Lab | Model (release) | Provider and endpoint | Output | Prompt expansion | $/call |
|---|---|---|---|---|---|
| Google | Nano Banana 1 (Aug 2025) | fal `fal-ai/nano-banana/edit` | PNG | none offered | 0.039 |
| OpenAI | GPT Image 2 (Apr 2026)* | OpenRouter `openai/gpt-image-2` (§4.3) | PNG | none offered | 0.19 |
| ByteDance | Seedream 4 (Sep 2025) | fal `fal-ai/bytedance/seedream/v4/edit` | **JPEG only** | cannot be disabled | 0.03 |
| Black Forest Labs | FLUX.1 Kontext Pro (May 2025) | fal `fal-ai/flux-pro/kontext` | PNG | `enhance_prompt` false | 0.04 |
| Alibaba | Qwen-Image-Edit (Aug 2025) | fal `fal-ai/qwen-image-edit` | PNG | to confirm in pre-flight | 0.03 |

\*OpenAI's earlier models are shut down, so its T0 model is about eight months later than the other labs'. This is stated wherever T0 appears.

### 4.3 Routing decisions

- **The estimand is the hosted system:** model, provider, output grid, codec and any prompt rewriting together.
- **Route rule (CHANGELOG 42).** OpenRouter is used wherever it serves the benchmark as well as fal. For every model offered by both, the route is chosen on what each route can be asked for, never on scores, in this order: (1) PNG output can be requested; (2) prompt rewriting can be switched off, where the model rewrites; (3) a seed can be set; (4) on a tie, OpenRouter (the dedicated benchmark key). Applied to the providers' parameter lists (checked 2026-12-20; `calibration.CAPS`):

  | Model | fal | OpenRouter | Route |
  |---|---|---|---|
  | Nano Banana 3 | PNG | no format setting (returned JPEG in pilots) | fal |
  | GPT Image 2.6 Sunburst | PNG, high | PNG, high | **OpenRouter** (tie) |
  | Seedream 5.5 | PNG, seed | PNG, no seed | fal |
  | FLUX 3.1 | PNG, rewriting off, seed | PNG, no rewriting switch, no seed | fal |
  | Qwen Image 3 | PNG, rewriting off, seed | no format setting, no rewriting switch | fal |
  | Nano Banana 1 | PNG | no format setting | fal |
  | GPT Image 2 | PNG, high | PNG, high | **OpenRouter** (tie) |
  | FLUX 3 Image Klein | PNG, rewriting off, seed | PNG, no rewriting switch, seed | fal |
  | MAI, Grok, Muse, MiniMax, HY | — | only route | OpenRouter |
  | Seedream 4, FLUX.1 Kontext Pro, Qwen-Image-Edit, Kontext [dev] | only route | — | fal |

- **Route check in pre-flight.** Each of these models also runs on its other route (its "twin", `models.ROUTE_TWIN`): NB3 and GPT Image 2.6 on all development units (the cross-provider check, whose provider difference is reported), the other six on one development unit of wheat, cells and veins. A chosen route that returns PNG on fewer than 90% of its pre-flight calls, or succeeds on fewer than 90%, is swapped for its twin if the twin passes. The result is written to `prereg/routes.json` before the freeze; a swap keeps the model's name and generation.
- **Keys.** OpenRouter calls use the dedicated benchmark key (stored by the author as `agenticforge-openrouter`, mode 600 outside the repositories, or `OPENROUTER_BENCH_KEY`; $75 of credit with a $70 key limit, so the ledger caps OpenRouter at $70) and fall back to the general key; fal calls use the existing fal key. Keys are read from the environment at run time and never written or logged; the call log records only which key name was used.
- **Declared format deviations:**
  - Grok (JPEG despite the PNG request) and Seedream 4 (JPEG only);
  - a JPEG-rescored sensitivity: actual T1 PNG outputs re-encoded as 4:2:0 JPEG and decoded;
  - an H2 sensitivity without ByteDance.
- **Rejected settings** are dropped for that model only and logged (Grok rejects `quality`).
- **HY-Image 3.5 is a preview.** Its version string is logged on every call; a change splits the calls by version.

### 4.4 API correctness

**Pre-flight (the pilot, §6.5), for every model:**
1. One call per development unit (§3.2 step 2: one already-used unit per study, plus one per aspect ratio no other development unit covers), so every aspect ratio used by the benchmark appears among these calls.
2. Check the returned bytes:
   - the magic number (PNG, JPEG or WebP);
   - channels and alpha;
   - width and height against the request;
   - the media type.
3. Confirm the settings were accepted, and that the version string and cost are returned.
4. Seeds:
   - a fixed-seed repeat, where seeds are supported, confirms reproducibility;
   - a different-seed call confirms that draws vary.
5. Confirm the model neither crops nor keeps the grey padding.

**Per call:**
- **Cache key:** model, endpoint, input SHA-256, prompt SHA-256, settings and draw number.
- **Seed:** draw-specific where supported. The fixed `seed: 1` in the current code is removed.
- **Logged:**
  - request ID and timestamp;
  - endpoint and version;
  - every setting sent and dropped;
  - returned format, channels, size, bytes and SHA-256;
  - cost and latency;
  - returned text.
- **Retries:** at most 2, transport errors only (timeouts, 429, 5xx). A content refusal is a result.
- **Scheduling:** models interleaved in randomised image blocks within one 48-hour window. The second draws run last; they measure repeatability, and cannot separate drift from run-to-run spread, so they are not used as drift sentinels (CHANGELOG 43).
- **Spending:** one ledger across both providers, counting calls in flight. A spending cap is set on each provider. If the ledger reaches the cap mid-window, the run stops at the end of the current block and the shortfall is reported.

**The runner is verified end to end on offline fixtures before the paid pilot:**
- oracle labels;
- JPEG round-trips;
- 1-px translations;
- alpha;
- wrong aspect ratios;
- grey-border handling.

### 4.5 Open-weight references

Two open-weight models are added as references (CHANGELOG 41). They are run now through fal like the rest, and their weights are archived locally at a pinned revision, so the same models can be re-run later on any GPU, after hosted endpoints have changed or closed (§7.5).

| Lab | Model (release) | Size | Provider and endpoint | Key settings | Weights | $/call |
|---|---|---|---|---|---|---|
| Black Forest Labs | FLUX 3 Image Klein (Oct 2026) | 5.6B | fal `blackforestlabs/flux-3/klein/edit-image` | `image_size` w×h, png, prompt expansion off, seed | `black-forest-labs/flux-3-image-klein` | 0.009 |
| Black Forest Labs | FLUX.1 Kontext [dev] (Jun 2025) | 12B | fal `fal-ai/flux-kontext/dev` | `resolution_mode` = the requested aspect, png, seed; steps and guidance at their defaults | `black-forest-labs/FLUX.1-Kontext-dev` | 0.025 |

- **Role:** they run on the stage-1 images (experiment `refs`) and the development units, and join the scorecard (§7.4) only. They are not in H1–H5′, the T0–T1 pairs or the T1 index.
- **Kontext Pro stays the T0 model** for Black Forest Labs. [dev] is a smaller, distilled open version, so replacing Pro would mix generation with product tier in H2.
- Qwen-Image-Edit (T0) also has open weights (`Qwen/Qwen-Image-Edit`) and is archived the same way. At 0.07 overall skill in the paper-1 preview it is too close to the floor to serve as a reference alone; Klein is expected to land mid-scale.
- Both licences are BFL's non-commercial licence, which covers this research use. Download needs the author's Hugging Face login and acceptance of the licence; about 54 GB for the two (diffusers files only).
- No local runs are planned now: the local machine has no CUDA GPU. Hosted and local runs of the same weights are expected to differ in sampler details, so a later local run is first compared with the hosted outputs on the development units.

---

## 5. Fair scaling and cropping

### 5.1 What every model receives

- **The same input bytes:** a lossless 8-bit sRGB PNG, built once per image, checksummed and sent verbatim. The current encoder sends JPEG quality 96 and is replaced. The pilots used JPEG inputs, which is stated in S3.
- **The same prompt** for the task type.
- **The same request settings:** the same aspect ratio and 1K tier; PNG, opaque background and high quality where offered; prompt rewriting off where possible.
- **No reference information in any input.**
  - Crops come from the image, or from a region the dataset defines independently of the target (the LeafVeinCNN traced square).
  - No exemplar images are used.

### 5.2 Preparing the input

1. **Study crop**, applied once for all models:
   - **Wheat, colony counting, fungal plates (1504 px transmission frame), lesions, PRMI, SCS:** none.
   - **Rosettes:** the pot square from each tray's grid (two trays, CHANGELOG 28).
   - **Cells:** a fixed-size window chosen by an image-only rule: the window with the highest local intensity variance, with ties broken by seed. The paper-1 crop used the polygons.
   - **Anatomy:** the section bounding box from an Otsu threshold on the image, plus a 5% margin. It is tested on every eligible image before the freeze.
   - **Veins:** the dataset's traced-region square, declared as a dataset-defined region.
2. **Pad** to the nearest of 1:1, 4:3, 3:4, 16:9 and 9:16 with neutral grey (128, 128, 128).
3. **Resize** the padded canvas so its long side is 1024 px (area interpolation down, bicubic up). Pad offsets and the inverse mapping are stored exactly.
4. **Request** that aspect at 1K. Each model returns its own grid (about 0.59 MP for Muse and HY at 16:9, about 1 MP for the others). Grid sizes are reported per model.

### 5.3 Reading the output

1. **Read with alpha.** If alpha is present, composite onto black. Check the magic bytes.
2. **Aspect fidelity.** If the returned aspect differs from the request by more than 1%, the full frame is stretched to the canvas and the case is flagged. Reframing or cropping is also flagged. Each model's aspect-compliance rate is reported, with an aspect-compliant-only sensitivity.
3. **Unpad, then run the quality checks and decode** at the reference resolution:
   - nearest palette colour;
   - centred nearest-neighbour resampling;
   - the instance decoder for rosettes and cells, with its thresholds fixed and tested on synthetic labels drawn in non-NB3 palettes at every model's grid (S1);
   - connected components for colony counting.
4. **Round-trip reference for each image × model:** the reference is sent through the model's grid and back. It is reported as a pipeline reference, not a strict upper bound. Ceiling-adjusted scores are shown alongside.
5. **Tolerances** (tolerant F1, boundary) are set in output pixels of the 1024 grid and converted to reference pixels for each image.

---

## 6. Protocol

### 6.1 Prompts

- **One template per task type:** binary, multi-class, instance, thin network and colony counting.
- **Written from the annotation rules,** with no model-specific wording.
- **Each template states:**
  - every class and its exact RGB colour;
  - a black opaque background;
  - flat colours only;
  - keep the geometry (no cropping, reframing or added content);
  - the grey border is padding and must be painted black.
- **Dataset definitions:** where they matter (lesion, canopy, wheat head including awns), the template states the dataset's definition.
- **One target colour for two-class studies:** magenta (RGB 255, 0, 255), which no plant, soil, agar or stain in these images has naturally (CHANGELOG 30). Multi-class and instance palettes are listed in `prompts.py`. Every prompt's SHA-256 is recorded at the freeze.
- **NB3-tuned prompts from paper 1 are not reused.**
- **Revision:** one technical revision per template is allowed. It applies only if the template fails to deliver a readable palette image for at least half the models. No revision is made for accuracy, and no model gets its own version.
- **Publication:** all candidates and pilot outputs are published (S2).

### 6.2 Output validity

An output is **invalid** if it is:
- a refusal or error;
- empty or single-colour (except where an empty map is a correct answer, such as a plate with no colonies, defined per task);
- the photo returned: nearly the input (grey-level correlation ≥ 0.90) **and** mostly off the palette (< 50% pure palette pixels); or a near-copy (correlation ≥ 0.97) that is not almost entirely pure palette colours in at most a label map's number of colours (CHANGELOG 48);
- photo-like texture, an edited photo or an invented scene: not flat (< 60% flat pixels) **and** many colours (more than 30 colour bins cover 95% of pixels). For the instance studies, which need a colour per object, flatness alone decides;
- a photo left behind: more than 4% of the output, away from its own colour edges, still carries photo texture (a photo with colour painted on or tinted in; CHANGELOG 52).

Each criterion needs both parts because each part alone is normal in real label maps (CHANGELOG 39): a perfect map of bright objects on a dark background correlates highly with the input; correct maps of thin roots and veins are not flat; anti-aliased edges between many classes add colours. **Wrong shades never make an output invalid**: the map is decoded to the nearest palette colour and the fault shows in the scorecard's pure-colours score (§7.4). Everything else is scored, and a poor map simply scores low.

**How validity is used (CHANGELOG 55).** Validity is descriptive. Every output that holds an image is scored as decoded; only refusals, errors and frames with no content score 0. The rule feeds the "follows the format" score (§7.4), the coding and purity scores (outputs it rejects score 0 there), the count of failure types per model, and a pre-registered sensitivity analysis (`gated`) in which outputs it rejects score 0 on the primary score, the v1.1 design before this change. Reason: on held-out pilot outputs the rule agreed with a blind expert judgement on 84% (development set 88%); the disagreements are borderline cases (shaded maps, photos with the mask applied) on which a yes/no call would swing a score between 0 and its decoded value. A poor or impure map is penalised by the accuracy and purity scores instead. Returning the input unchanged earns about 0.04 skill on average (0 on fungal, SCS and veins; most on PRMI, where bright roots on dark soil decode as root), and this is stated with the results.

**Calibration:**
- the thresholds are calibrated on perfect labels (every selected image's perfect answer on the standard 1024 grid as well as at native resolution), flat label maps in the wrong shades (all must be valid) and synthetic photo-like controls (all must be invalid). With the v1.1 rule, 5 of 10 dry-run anatomy perfect answers at 1024 and clean wrong-shade maps from HY, MiniMax and Muse on the paper-1 wheat image were invalid (CHANGELOG 38, 39); with the current rule all 90 dry-run perfect answers are valid;
- it is also checked on the paper-1 model-comparison outputs (125 outputs from 18 models; not benchmark images), where 4 outputs are invalid, all the input returned: Nano Banana 1 on wheat and lesions, FLUX.1 Kontext on veins, Qwen-Image-Edit on anatomy. The 14 outputs inspected by eye (wheat, anatomy, roots, veins) were classed as a person would; the rest are checked by eye at calibration;
- it is checked on the pilot outputs. The thresholds are fitted on perfect answers and synthetic controls only, never on pilot outputs, so every pilot output is held out; the blind by-eye check below measures agreement on them;
- it is then frozen: `calibration.py` writes the thresholds to `prereg/validity.json`, which `validity.py` reads, so no code changes after the pilot. Every valid control must be accepted and at most 1% of the photo-like controls; `flat_min` is the midpoint of the widest range that does so with the fewest controls accepted; otherwise calibration stops (no silent fallback). Exact separation is not required, because a few recoloured or blurred photos of flat images match real maps on every feature (CHANGELOG 48);
- **blind by-eye check:** the pilot is re-scored with the calibrated thresholds in a fresh process, then every output the rule calls invalid, every output within 0.05 of the flatness threshold and a seeded 10% of the valid ones are shuffled onto paginated contact sheets (`output/study2/calibration/eye_check_*.png`) labelled only by an id. Each id is judged *map* or *not map* in `prereg/eye_check.csv` without seeing the rule's call (the key is in `eye_check_key.csv`). Since CHANGELOG 51–53 the check has a development round (`prereg/eye_check_dev.csv`, 48 outputs, used to design the "photo left behind" test) and a held-out test round (`prereg/eye_check.csv`, 43 outputs not seen before, ids F000–F042), judged one at a time with the input beside the output. Phase C refuses to freeze unless every id is judged; agreement is reported, not gated, because the rule no longer decides scores (CHANGELOG 55). The summary goes in `prereg/eye_check.md`, and every disagreement is logged in the CHANGELOG before the freeze.

Two sensitivity analyses are reported: gated (outputs the rule rejects score 0) and valid-only (they are dropped).

### 6.3 Alignment and invented structure

- **Shift-corrected score** (best shift within ±40 px): secondary.
- **Invented structure** (roots, veins): the share of predicted length or area farther than the tolerance from any reference structure.

### 6.4 Draws

- One draw per image; **first draws are used for inference**.
- **Second draws** on 10 stage-1 images (position 1 of every study), every T1 model except Grok: a new seed, at the end of the window. They estimate **repeatability**: the change between two draws of the same model on the same image (mean absolute change, correlation, agreement on validity). Reduced from 16 images for budget (CHANGELOG 43).
- **Seed check (pilot):** on one development unit, every seeded model is called again with draw 1's seed (draw 1001) and with a new seed (draw 2). Identical bytes or scores mean the seed fixes the output; the result is reported per model and decides nothing.

### 6.5 Pilot (format gate)

- **Units:** the 11 development units of §3.2 step 2: already-used images (paper 1, earlier pilots, development), one per study plus one for the 9:16 aspect, never in the test set. Calibrating on them costs no benchmark unit and adds no exposure.
- **Models:** all 17 (T1, T0 and the two references), plus the route and cross-provider check and the seed check (§6.4).
- **Checks:** pre-flight (§4.4), validity calibration, and the template revision rule.
- **Prompt bias check:** the templates were developed with Nano Banana 3, which may favour it. The pilot records, per model, whether it uses the requested palette at least once (the share of pure palette pixels > 0.5 on at least one unit). A model that never does is reported as a prompt-compatibility limitation, not a skill result. The bias is stated in the paper's limits.
- **Not used to choose anything for accuracy.**

### 6.6 Comparison safeguards

| Threat | Safeguard |
|---|---|
| Different images | Every model runs on every image of its experiment; comparisons are paired per unit. |
| Prompts favour one model | Model-agnostic templates; no per-model tuning; one technical revision rule. |
| Format or provider limits the score | PNG input and output where offered; deviations declared; JPEG-rescored sensitivity; cross-provider check; per-model round-trip references. |
| Different output grids | Scoring at reference resolution; tolerances in output-grid units; grids reported. |
| Drift | One 48-hour window; interleaving; version logging; phase D within days of the pilot. |
| Draw luck | 10 second draws; repeatability reported; distinct seeds; seed check in the pilot. |
| Hidden failures | Transport-only retries; refusals = 0, other outputs scored as decoded, failure types counted (§6.2); every attempt logged. |
| Misalignment confused with recognition | Shift-corrected secondary score. |
| Pixel metrics hide biology | A trait metric per study; invented structure; tolerant F1. |
| Analysis after results | Analysis code run on simulated outputs before the freeze; Holm within each family; deviations listed. |
| Hand-picked figures | Examples chosen by rule (the median image per study by T1 mean). |
| Scoring changes | Versioned scoring code; archived outputs rescored under any new version. |
| Contamination | Stated as a limit. Newer datasets (MV003, SCS, LeafVeinCNN sites) and own plates if available. A hidden contributed set from round 2. |
| Development exposure | Paper-1, pilot and development units excluded; earlier sessions audited for any image sent to a model (CHANGELOG 33). |

---

## 7. Experiments 1 and 2: breadth and emergence

**Headline index (per model):** the overall skill of the benchmark scorecard (§7.4), an equal-weight mean over studies with a 95% cluster-bootstrap interval. The mean of the raw primary scores (the v1.1 index) is kept as a sensitivity analysis. The results lead with per-study profiles, not the index.

**Confirmatory family A** (Holm across H1 and H2, familywise α = 0.05; first draws; every output scored as decoded, refusals 0; gated sensitivity reported, §6.2):

- **H1 (breadth across labs; stage 1).**
  - For each non-Google T1 model *m* and study *s*, compute the paired difference Δ*ms* = mean(*y*ₘ) − 0.8 × mean(*y*NB3) over the study's units.
  - Compute simultaneous one-sided 97.5% lower bounds for all 90 Δ*ms* (max-t cluster bootstrap, resampling units within studies with all models kept together).
  - H1 holds if at least 2 models have a lower bound > 0 on at least 5 studies (the sets of studies may differ).
  - The type I error is checked by simulation with the real sampler before the freeze.
  - Each study's absolute score is reported beside it, so parity can be judged against useful performance.
- **H2 (emergence; positions 1–5).**
  - The mean paired difference T1 − T0, with equal weights for the 5 labs and 10 studies (50 images), is greater than 0.
  - Cluster bootstrap over units within study, keeping both time points paired.
  - Lab effects and leave-one-lab-out results are reported.

**Sensitivity:**
- without OpenAI;
- without ByteDance;
- valid outputs only;
- JPEG-rescored;
- with the coarser clustering (§3.4).

**Descriptive:**
- every model × study with its interval and round-trip reference;
- score against release date;
- invalid rate by type;
- format and aspect compliance;
- shift-corrected score and invented structure;
- trait bias;
- draw variation;
- specialists on the same images (PRMI, anatomy, the LeafVeinCNN CNN, the MV003 U-Net). A specialist is compared only on images outside its training set; where that cannot be confirmed (LeafVeinCNN without the test-leaf list), the comparison is flagged as possibly favouring the specialist.

### 7.4 Benchmark scorecard (descriptive)

The paper is the detailed analysis; the scorecard is the benchmark's summary, built so that later models can be scored on the same scale. It is descriptive: H1–H5′ are unchanged. Added before the freeze and before any benchmark call (CHANGELOG 38).

**Scale.** Raw primary scores are not comparable across studies: an answer that paints the whole image as foreground already scores 0.39 IoU on average on the dry-run SCS canopy images, 0.39 on veins and 0.26 on fungal plates, while a perfect answer on the 1024 grid reaches only 0.91 mIoU on anatomy and 0.92 SBD on rosettes. Each image therefore gets a floor and a ceiling that depend on the image alone, never on the models tested (`benchmark.py`):
- **floor:** the best constant answer (every pixel one class; for colonies, no colony or one colony covering the plate), scored by the same code;
- **ceiling:** the perfect answer painted on the standard 1024 grid for the image's aspect, PNG, read back, decoded and scored by the same code as a model output. If the validity rule rejects the perfect answer, the decoded score is used and the image is flagged (§6.2).

The ceiling is an **oracle rendering** on the 1024 grid, not an upper bound on what any output could score; the share of outputs above it is reported.

**Skill** = (score − floor) / (ceiling − floor), clipped to [0, 1]: 0 is no better than a constant answer, 1 is as good as a perfect answer on the 1024 grid. Skill is undefined (left out) where ceiling − floor < 0.05; the dry run has none. The share of outputs above the ceiling (before clipping) is reported. Refusals score 0; every other output is scored as decoded (§6.2).

**Seven headline numbers per model** (`analysis/scorecard.py`), each the equal-weight mean over the studies where it is defined of the study's mean over first-draw images, with a 95% cluster-bootstrap interval:

| Score | Per output | Studies |
|---|---|---|
| **Overall skill** | skill on the primary score | 10 |
| **Follows the format** | share of outputs **fully compliant**: an image came back; it is a label map (§6.2); the requested aspect ratio; the grey padding painted black (≥ 90% near-black), where there is padding. Each check is also reported on its own | 10 |
| **Codes every pixel** | share of content pixels within RGB 60 of an allowed colour, over the ceiling | 10 |
| **Pure colours** | share of content pixels within RGB 16 of an allowed colour (rosettes, cells: near-black, or a vivid colour with no step to its neighbours), over the ceiling | 10 |
| **Finds the foreground** | skill on the mean of the foreground IoU and the background IoU. A constant answer cannot score high unless one class nearly fills the image (dry-run floors 0.25–0.49, against 0.72–0.89 for foreground IoU alone on wheat and cells) | 9 (not colonies) |
| **Stays aligned** | conditional: among valid outputs only, reported with its n; share not misaligned. Misaligned = the best translation (within ±40 px) is more than 3 px of the 1024 grid **and** recovers at least 0.05 skill. On a poor map the best shift is often large but meaningless (Grok on the paper-1 roots image: 40 px, +0.004); on thin structures a small shift matters (Nano Banana 3 on the same image: 4.5 px, +0.15). Judged on valid outputs whose shift-corrected skill is at least 0.2 | 10 |
| **Counts objects** | aggregate count accuracy on the skill scale, max(0, 1 − \|count error\| / reference count); it does not check where each object is (the primary score does) | rosettes, cells, colonies |

**Score per cost.** For each model:
- **cost per image**: the mean settled cost of its first-draw calls from the ledger, retries included (provider-reported where given, else the price list);
- **skill per dollar**: overall skill divided by the cost per image;
- **the cost-skill frontier**: the models no other model beats on both, meaning none is at least as cheap and more skilful, or cheaper and at least as skilful.

These are point estimates, reported beside the scores; cost enters neither the scores nor the tiers, list prices change often, and skill per dollar is shown in the downloads and the value figure rather than as a ranking. Figure: skill (with interval) against cost per image on a log axis, with the frontier (`bench_value.png`).

**Model differences** use the pairing (every model sees the same images):
- every pair of models: the mean paired difference in overall skill with a 95% interval, and the win rate (share of images where one beats the other, ties half);
- rank intervals: 95% bootstrap intervals of each model's rank, resampling images within studies for all models together;
- **tiers:** the best remaining model leads a tier, and every remaining model whose rank interval reaches the leader's upper rank joins it. The leaderboard is presented by tier, with ranks and intervals; models in one tier are not separated by the benchmark.

On simulated outputs (10 images per study, per-model study means spread 0.15), paired differences of about 0.03 in overall skill were separated; 27 of the 45 T1 pairs had intervals excluding 0.

**Improvement over time:**
- per lab, T1 − T0 on the paired positions 1–5 images for every headline score, with a 95% interval, and the share of the remaining gap closed, (T1 − T0) / (1 − T0);
- overall skill against release date;
- later models are scored on the frozen images with the published code, anchors and prompts, so their numbers sit on the same scale. Every image comes from a public dataset, so later models may have seen them; a contamination check needs the hidden, unpublished set planned for round 2 (§12 item 6), scored with the same anchors and scorecard.

**Preview on existing outputs (no calls).** The scorecard was applied to the paper-1 model comparison: one median image for each of 7 paper-1 datasets, 18 models (`output/study2/preview_paper1/`). Those images are excluded from every pool, and the prompts were developed with Nano Banana 3, so the preview is exploratory. Overall skill: Nano Banana 3 0.63, Muse 0.61, MiniMax 0.56, GPT Image 2.6 Sunburst 0.54, HY 0.52, Seedream 5.5 0.48 (tier 1); Qwen 3, MAI, FLUX 3.1, Grok, and three earliest-generation models (tier 2); Qwen-Image-Edit and FLUX.1 Kontext (tier 3). Tiers here resample the 7 images, not images within studies. **Score per cost** in the preview uses the cost observed on the route the benchmark uses where known (Nano Banana 3 on fal, 14 calls; MAI, Grok, Muse, MiniMax and HY on OpenRouter, 7 calls each) and the list price otherwise. Skill per dollar per image: Muse 61, HY 22, MiniMax 20, Seedream 5.5 16, Nano Banana 3 12, GPT Image 2.6 Sunburst 9, Grok 4. Muse ($0.010) and Nano Banana 3 ($0.053) form the frontier: Muse is within 0.02 of Nano Banana 3 in tier 1 at a fifth of the price.

**Checks, not rankings.** In the paper-1 preview, follows the format, codes every pixel, pure colours, stays aligned and counts objects are near 1 for the best models (format 1.00 for 12 of 15 models; alignment 1.00 for 4). They separate models that fail from those that follow the instructions, not the leading models from each other, and are presented that way. The room left is in overall skill and finds the foreground (best 0.63 and 0.54 in the preview), and within those, in the many-class, thin and small-target studies (best skill 0.30 on anatomy, 0.48 on wheat).

**Outputs:** `output/study2/analysis/scorecard.csv`, `ranks.csv`, `pairwise.csv`, `generations.csv`, `bench_scores.csv` (per output), and the figures `bench_scorecard.png` and `bench_generations.png`. Anchors are built with `anchors <experiment>` (no model calls).

### 7.5 Maintaining the benchmark (later versions)

Decided now so that later versions cannot choose their changes to favour particular models.
- **Frozen versions.** Each version fixes its images, prompts, code and anchors, and is never edited. Any change to them is a new version, and every score is reported with its version.
- **A fixed core.** The v1 stage-1 images are the core of every later version, which reports its core score beside its full score. The core score is the long-run comparable number.
- **Raw outputs kept.** Every raw output, request body and ledger entry is kept. A metric or validity change in a later version is applied by re-scoring all stored outputs, so earlier models are never left on an old scale.
- **Reference models.** The open-weight references (§4.5) and Qwen-Image-Edit are re-run on each new version, from the archived weights where hosting has changed. Their scores link the versions: a drop on new images shows how much harder those images are. Exact model IDs and call dates are logged for every model, and an API model re-run on the core set measures drift.
- **Difficulty modelling.** Once several versions exist, an item-response model (image difficulty and model ability fitted together) puts scores from different image sets on one scale, using the core images and references as the link.
- **Retirement.** A study where the best model's overall skill exceeds 0.95 moves to a legacy group: still scored and reported, but out of the next version's headline. Harder studies replace it.
- **Contamination.** Every v1 image is public. Each new version adds a hidden set (§12 item 6), refreshed by version; a model scoring much higher on the public images than on the hidden ones is flagged. Retired hidden images may be released.

---

## 8. Experiment 3a: what predicts difficulty (meta-analysis)

### 8.1 Basis (exploratory; those images are excluded from the test pools)

From paper 1's 68 NB3 images and 8 SCS plots, pooled within-study ρ was:

| Metric | ρ | I² |
|---|---|---|
| boundary per area | −0.46 | 0% |
| `thick_p10` | +0.44 | 28% |
| `bhatt` | +0.54 | 58% |

With a 3 px tolerance, about 70% of the thickness effect on IoU disappeared. Details are in `docs/archive/study-design-v0.4.md` and scripts 25–27.

### 8.2 Image metrics

The metrics are computed on the prepared reference by `src/bitter_lesson/study2/image_metrics.py` (called from `pool.py`) at the frozen tag. Lengths are in output pixels of the 1024 grid.

- **Confirmatory predictors:**
  - **`thick_p10`:** 10th-percentile local thickness (Hildebrand & Rüegsegger 1997), measured on the reference at native resolution and converted to 1024-grid px by the image's content scale (CHANGELOG 31).
  - **`bhatt`:** the Bhattacharyya distance between Gaussian fits to the true CIELAB values of the target and a 10 px ring of non-target pixels. For instance and multi-class tasks, the ring excludes other target instances and classes.
- **Reported:** boundary per area, median thickness, CIEDE2000, Fisher separation, CNR, `fg_pct`, component size, edge ratio, RMS contrast, colourfulness, entropy, sharpness.
- **Target by study:**

  | Study | Target |
  |---|---|
  | Wheat | heads |
  | Rosettes, cells | instance interiors |
  | Lesions | lesion |
  | Anatomy | the union of tissue classes |
  | PRMI | root |
  | Veins | vein |
  | SCS | canopy |
  | MV003 | colony |

### 8.3 Hypotheses (confirmatory family B, Holm across two)

**Scope and score:** 9 studies (colony counting is excluded), stage-1 images. The image score is the mean over the 10 T1 models of the study's primary metric.

- **H3a.** The pooled within-study Spearman ρ between `thick_p10` and score is greater than 0.
- **H3b.** The pooled within-study ρ between `bhatt` and score is greater than 0.

**Method:**
- Fisher z, pooled by REML;
- Hartung–Knapp–Sidik–Jonkman intervals, truncated so they are never narrower than the REML interval;
- a fixed rule for ties, constant scores and |ρ| = 1, with ρ clipped at ±0.97.

**Estimand:** the association within the balanced benchmark sample. Balancing on the predictors widens their range and inflates |ρ|. The inflation is simulated with the real sampler and reported. The dry run shows the balanced sample stays inside the middle of long-tailed predictor ranges (§3.2), so the result is not extrapolated to the extremes.

**Co-primary sensitivity:** the same meta-analysis on tolerant F1 (single-target studies), so that a thinness effect cannot be only IoU's geometry.

**Also reported:**
- τ², I² and prediction intervals (read cautiously with 9 studies);
- leave-one-study-out;
- per model;
- partial ρ controlling for `fg_pct` (`analysis/stats.py: partial_spearman_z`);
- boundary per area as a descriptive third predictor (`results.json: family_B.perim_per_area`).

**Exploratory:** meta-regression on task type (thin network, region, instance), imaging, and metric type.

---

## 9. Experiment 3b: do scale and separation cause the difficulty?

**Models:** the 9 T1 models without Grok (its JPEG output adds noise to a scale test). Each parent's untouched image is already run in stage 1.

### 9.1 Zoom at matched context (H4)

- **Studies:** wheat (heads), lesions, anatomy, PRMI, veins, SCS and MV003. That is 7 studies × 3 parents = **21 parents**, from the lower half of `thick_p10`.
- **The crop:**
  - a square crop with a side of ½ the shorter side of the prepared parent canvas;
  - centred by an image-only rule: the window with the highest local variance, ties broken by seed. No reference is used.
  - a crop that turns out to hold no target pixel is excluded from H4 (an empty map is its correct answer), still run and reported. In the frozen selection that is one PRMI parent (switchgrass T523), so H4 has 20 parents (CHANGELOG 47).
- **Two new arms, with identical content and context:**
  - **(a) 1×:** the crop placed at native scale in the centre of a grey canvas;
  - **(b) 2×:** the same crop scaled to fill the canvas.
- **Scoring:** both arms on the crop region, mapped back to reference coordinates. The achieved scale on the output grid is measured and reported.
- **H4:** the target score is higher in (b) than in (a) (paired difference > 0).
- **Score used:** target IoU for single-target studies; head IoU for wheat; 9-class mIoU on the crop for anatomy.
- **Descriptive:**
  - the workflow contrast (stage-1 full frame against arm b);
  - registration diagnostics (shift, tolerant F1 against IoU gain), in place of the earlier H4r.

### 9.2 Separation challenge (H5′)

- **Studies:** the same as zoom without anatomy (multi-class), so 6 studies × 3 parents = **18 parents**, from the upper half of `bhatt`.
- **The transform:**
  - add i.i.d. isotropic Gaussian noise in CIELAB to every pixel, convert to sRGB and clip;
  - the same transform everywhere, with no spatial or directional information;
  - the reference sets only the dose.
- **The dose:** per parent, before any call, chosen so the realised `bhatt` falls to 50% of the parent's. The class means and ΔE between means stay fixed. The realised `bhatt`, ΔE and clipped share are logged.
- **H5′:** the target score is lower under the challenge than for the parent (paired difference < 0).
- **Interpretation:**
  - noise adds σ²I to both class covariances, so overlap rises while the means stay fixed;
  - a drop means sensitivity to overlap, not to mean colour difference;
  - the test also bears on robustness to image noise, which is stated.

### 9.3 Family C and analysis

- **Family:** H4 and H5′, Holm across two.
- **Primary analysis:**
  - the model-averaged paired difference per parent, averaged within study and then across studies with equal weights;
  - a one-sided test by cluster bootstrap over parents within studies.
- **Secondary:** a mixed model, score ~ treated + (1 + treated | study) + (1 + treated | model) + (1 | parent), fitted by REML. Satterthwaite df are not available in the Python stack, so it is tested with t on (number of studies − 1) df (CHANGELOG, pre-freeze item 1).
- **Reported:** effects per study and per model.

**Power (planning):** with about 20 parents averaged over 9 models, 80% power needs a standardised effect of about d = 0.65 for a single test at one-sided α = 0.025. Between-study variation in the effect lowers this, so power is simulated before the freeze. Prior evidence is single images only.

**Dose attainment (decided before any call):** the noise dose is attained for a parent if the realised `bhatt` is within 3% of the target and at most 5% of pixels are clipped (`NOISE_TOL`, `NOISE_CLIP_MAX_PCT`); both are written with the arm before any call. The primary H5′ test keeps every parent; a sensitivity drops parents whose dose was missed, and the counts are reported. Because noise can also hide edges and fine structure directly, and clipping can move class means, H5′ is described as **robustness to noise that lowers measured separation**, not as the effect of separation alone.

**Optional dissociation arm:** run only if, after the pilot prices replace the list prices, the contingency left after paying for the arm (about $5.7) is still at least $3. It is a linear stretch along the target–background axis (×2) on the 18 separation parents. It raises ΔE while holding `bhatt` fixed. It is descriptive, and decided before any test call.

---

### 9.4 Beyond the benchmark: finer label sets than the datasets annotate (illustrative)

A short section shows what a prompted model can do that a model trained on a fixed label set cannot: change the label set with a sentence. A trained segmenter outputs only the classes it was annotated with; asking for awns apart from the spike, or lateral apart from main roots, means new annotation and retraining. The section is **illustrative**: no hypotheses, no rankings, and no claims beyond the examples shown. It is implemented in `illustrative.py`, run with `illustrative prepare | plan | run | score`.

**Origin, stated in the paper:** exploratory calls on 13 December 2026, before this design was frozen, had NB3 colour lateral roots apart from main roots in rhizobox images and split MV003 colonies into plug, dense body and sparse margin. Those plates are excluded from the benchmark (CHANGELOG 33).

**Variants** (zero-shot unless stated; prompts in `illustrative.py`, hashes recorded at the freeze):

| Variant | Source study | Classes asked for | Merge back to the dataset's classes |
|---|---|---|---|
| Wheat awns | wheat | spike body, awns, stem, leaf | spike body + awns → head (4-class mIoU) |
| Root orders | PRMI | main roots, lateral roots | main + lateral → root (root IoU) |
| Lesion and tissue | lesions | lesion, healthy plant tissue | lesion → lesion; tissue → background (lesion IoU) |
| Plate zones | fungal | outside, rim, agar, sparse margin, dense body, plug | margin + body + plug → colony (colony IoU) |
| Colony types | colony counting | colonies of one kind red, the other blue | all colonies → detection F1; plus type agreement |
| Colony types, one-shot | colony counting | as above, with one example plate and its label map | as above |

**Merge-back scoring** makes the finer maps checkable without new annotation:
- the refined output is decoded with its own palette, its classes merged onto the dataset's classes, and the merged map scored against the existing reference exactly as in the benchmark;
- the **merge-back gap** is the merged score minus the standard prompt's score on the same image and model. A gap near 0 means the finer split cost nothing at the level that can be checked; it does not show the finer boundaries are right;
- the finer classes themselves are reported as area shares and shown beside the inputs;
- **colony types** are scored directly, because AGAR boxes carry the species: type agreement on matched colonies, under the better of the two colour-to-species assignments (the prompt cannot name the species).

**Images, fixed in advance and never from the benchmark sequence:**
- plant and fungal variants: the study's first development unit (an already-used image, §3.2) and its first reserve still unused after the freeze (2 per variant);
- colony types: two mixed-culture plates from the public AGAR demo (development material, excluded from the pool) as queries, and a third as the one-shot example, drawn with seed 20265218. The example's label map draws a filled ellipse in each box, in its species colour.

**Models:** NB3 only (reduced from NB3 plus two other T1 models for budget; CHANGELOG 43). The code keeps the rule for adding the two non-Google T1 models with the highest stage-1 index (`N_MODELS_EXTRA`) if funds are added. The standard prompt is also run on the same images where the pre-flight has not already run it.

**One-shot:** the only prompt in the study with an example image. The example follows the image to label in the request; the T0 single-image endpoints cannot take it and are not used here.

**Wording in the paper:** "examples of possible future directions", with the selection rule and every output shown.

**Budget:** about 18 paid calls (6 variants × 2 images, plus the standard prompt on the 6 images the pre-flight did not cover) ≈ $1.

## 10. Budget ($100 cap)

Prices per image: $0.39 for all 10 T1 models; $0.319 without Grok; $0.33 for the 5 T0 models. These are list prices, checked against earlier calls: provider-reported costs for MAI, Grok, Muse, MiniMax and HY on OpenRouter (7 calls each, within 3% of the list price) and Nano Banana 3 on fal (14 calls, mean $0.053 against the $0.064 listed); one call or none for the rest. The pilot means replace them in `models.py` before Experiment 1, and the budget is recomputed. Any fal model that reports no cost is checked against the fal account's billing after the pilot.

| Part | Images | Models | Cost |
|---|---|---|---|
| Pre-flight: 11 development units | 11 | 17 | $8.3 |
| Route and cross-provider check (8 twins, §4.3) | 11 / 3 | 8 | $2.4 |
| Open-weight references (Klein, Kontext [dev]; §4.5) | 100 | 2 | $3.4 |
| Experiment 1, stage 1 | 100 | 10 T1 | $39.0 |
| Experiment 2 | 50 | 5 T0 | $16.5 |
| Experiment 3b: zoom (21 parents × 2 arms) | 42 | 9 T1 | $13.4 |
| Experiment 3b: separation challenge | 18 | 9 T1 | $5.7 |
| Seed check (pilot; §6.4) | 1 | seeded models × 2 | $0.9 |
| Second draws | 10 | 9 T1 | $3.2 |
| Illustrative section (§9.4; ~18 calls) | 12 | NB3 | $1.0 |
| **Subtotal** | | | **$93.8** |
| Contingency (retries, one template revision, pre-flight extras) | | | $6.2 |
| **Cap** | | | **$100** |

**Fallbacks if prices rise, decided before any test call, in this order:**
1. no illustrative section (−$1.0);
2. second draws on 6 images (−$1.3);
3. T0 on positions 1–4 for **all** labs (−$3.3);
4. 2 zoom parents per study (−$4.5).

The dissociation arm is not in the budget, so dropping it saves nothing; it runs only under its own rule (§9.3).

**By provider** (estimate): OpenRouter about $52 (the five OpenRouter-only models, both GPT models and the twins), within the dedicated key's $70 limit; fal about $43 (with §9.4), within its $50 cap (raised from $45 after the pilot, CHANGELOG 49) (`config.PROVIDER_CAPS_USD`). The ledger enforces the $100 total and both provider caps and stops a run before it would exceed them. The pilot (phase B) costs about $12; phase D about $82. A $6 contingency (6%) is still thin: raising the total cap by $10–20 is the author's decision and would be logged before the freeze.

Stage 2 (about $39) needs added funds. The OpenRouter key has about $22 of headroom, so stage 2 could be funded by raising the total cap; that is the author's decision, not part of this registration.

---

## 11. How the paper reports it

**Working title:** *Image generators have only just learned to segment plants and microbes: breadth, emergence and limits across ten labs*

| Section | Content |
|---|---|
| Introduction | The bitter-lesson argument; paper 1; is it general, is it new, what limits it? |
| Benchmark | Studies, sampling, protocol, safeguards, time points |
| Result 1: breadth | Per-study profiles; H1; the benchmark scorecard (§7.4), leaderboard by tier |
| Result 2: emergence | T0 → T1 per lab; H2; T0 failure types |
| Result 3: limits | Meta-analysis (H3); zoom (H4); separation challenge (H5′); invented structure, misalignment, trait bias |
| Beyond the benchmark | Illustrative examples (§9.4): finer label sets than the datasets annotate (awns, root orders, plate zones, colony types), scored by merge-back; one-shot prompting. Future directions, not results |
| Discussion | What changed; what a plant or microbial scientist can use now; recommendations (§12); limits |
| Methods | Everything needed to rerun round 1 |

**Figures:**
1. **Overview:** one input and its reference per study; the pipeline; the model timeline.
2. **Model × study heat map,** with intervals and round-trip references.
3. **Emergence:** a slope chart per lab, at release dates.
4. **What changed:** T0 and T1 per lab on the median image per study.
5. **Forest plots** for H3a and H3b, IoU and tolerant F1.
6. **Zoom and separation:** paired differences per study and model.
7. **Failure modes.**
8. **Beyond the benchmark (§9.4):** input, standard output and refined output for each variant, with the merge-back gap.

**Tables:**
1. Studies.
2. Models (provider, endpoint, settings, format, $/call).
3. Per-study scores with invalid rates.
4. The benchmark scorecard (§7.4): seven headline scores per model, with intervals and rank intervals.
5. Meta-analysis.
6. Deviations.

**Supplement:**
- **S1:** pipeline checks (round-trip references, JPEG handicap, decoder tests, validity calibration, aspect fidelity, cross-provider check).
- **S2:** templates and the pilot log.
- **S3:** earlier pilots, noting their JPEG inputs.
- **S4:** per-image scores and archived outputs.
- **S5:** Populus veins.
- **S6:** sensitivity analyses.
- **S7:** a summary of paper 1.
- **S8:** image metrics and the selector's achieved balance (dry-run and frozen), including the thickness × contrast spread of each study's draw.
- **S9:** the development-exposure audit (CHANGELOG 33) and the paper-1 image mapping (CHANGELOG 29).

**Reporting rules:**
- every number has an interval;
- invalid rates sit beside scores;
- nothing is dropped;
- every deviation is listed.

---

## 12. Recommendations (planned Discussion)

1. **Generalists vs specialists.** A conclusive comparison needs:
   - the same images;
   - several strong specialists;
   - large random samples;
   - a non-inferiority margin stated in advance;
   - trait agreement;
   - matched labelling effort;
   - unpublished images;
   - cost and time.
2. **Annotation pipelines:** draft → automatic checks → expert correction → local specialist. Generated maps are never used as references without review.
3. **An agentic track:** a fixed procedure, no references at test time, a call budget, and comparison with single calls.
4. **Requests to developers:**
   - lossless output;
   - label modes;
   - pixel alignment;
   - native resolution;
   - no invented content;
   - seeds, version IDs and a prompt-rewrite switch;
   - archived access to retired versions;
   - training-data transparency.

   Task-specific modes are discussed if NB3 leads.
5. **From Experiment 3:**
   - zoom or tile thin structures (H4);
   - expect failure where target and background overlap in colour (H3b, H5′);
   - read thin-structure IoU alongside tolerant F1.

   Any enhancement recommendation is stated only for image-only methods.
6. **Contributing images:** a few annotated, unpublished images with unit IDs from many laboratories, including plant- and soil-associated microbial plates. They form the hidden set from round 2.

---

## 13. Review concerns and resolutions

### 13.1 Reviews of the v2 plan (GPT, Gemini)

| Concern | Resolution |
|---|---|
| Width confounded with source; IoU geometry | Part 2 dropped. Within-study meta-analysis with a tolerant-F1 co-primary sensitivity; zoom at matched context. |
| NB3-tuned prompts, decoders, transparency | Model-agnostic templates; opaque RGB PNG; alpha composited; decoder tested in non-NB3 palettes. |
| Populus dev-exposed | Supplement; LeafVeinCNN replaces it. |
| Duplicate draws; fixed seeds | 16 second draws; draw-specific seeds; full-request cache key. |
| Units, metadata gaps, oracle crops | One image per unit; confidence and sensitivity clustering; image-only crops for anatomy, cells and zoom. |
| Format-gate survivorship; aspect distortion | All models kept; every output scored as decoded (gated sensitivity); compliance rates; aspect flag and sensitivity. |
| Metric inconsistency; trait blindness | Fixed primary metric per study; one mIoU convention; a trait per study; no cross-metric averaging except the labelled index. |
| Multiple comparisons | Families A, B and C, Holm within each. |
| Contamination | Stated; newer data; own plates if possible; hidden set in round 2. |
| Drift | Window, interleaving, sentinels, version logs. |
| OpenCV Lab | True CIELAB and CIEDE2000. |

### 13.2 Reviews of v1.0 (DeepSeek, Sol, Neon; `synthesis-v1.0.md`)

| Concern | Resolution |
|---|---|
| H1 not a test | Max-t simultaneous lower bounds, with an absolute reference (§7). |
| H5 stretch cannot change `bhatt` | Replaced by the noise separation challenge (H5′); the stretch is an optional descriptive arm. |
| Zoom confounds scale, context and blur; 4× too strong | Matched-context 2× zoom with an image-only crop centre (§9.1). |
| Ceiling in median parents | Lower-half `thick_p10` parents for zoom; upper-half `bhatt` parents for the challenge (degrading direction). |
| JPEG input bytes; alpha dropped; resize before pad; grey border | Fixed (§5). |
| Pool sizes used all splits | Test splits only (§2). |
| Cell crop used the reference | Image-only rule (§5.2). |
| Collinear H3 predictors; IoU coupling | Two predictors; tolerant-F1 co-primary sensitivity; estimand stated; inflation simulated. |
| Predictors before crops | Computed on prepared references (§3.1). |
| Proxy units | Sensitivity clustering and design effects (§3.4). |
| Greedy prefixes | Dry run; caps in the draw; achieved balance published. |
| Provider and format confounds | Cross-provider check; JPEG-rescored and no-ByteDance sensitivities. |
| Stage 2 unfunded trigger | Funded expansion only. |
| T0 cut broke pairing | Any cut applies to all labs. |
| Thin contingency; unbudgeted pre-flight | Pre-flight budgeted; contingency $6.2 (6%) after CHANGELOG 43, with ordered fallbacks (§10). |
| CFU question | MIPRO rejected (semantic masks, repeated plates). AGAR public demo (decided 2026-12-20), replacing Stover; detection F1 with count traits; own plates preferred if available. |
| Weak LMM with 7–8 studies | Paired bootstrap primary; LMM with model slopes secondary; power simulated. |

### 13.3 Checks while implementing the design (2026-12-19)

| Issue found | Resolution |
|---|---|
| Paper-1 wheat images never matched (the API had re-encoded them) | Matched by thumbnail; all 12 units excluded (CHANGELOG 29) |
| Duplicate RRES wheat photos in different units | Unit rule fixed; 14 duplicate pairs → 0 (CHANGELOG 29) |
| PRMI masks read as all root (alpha channel) | Colour channels only (CHANGELOG 26) |
| Rosette pool too small for 20 plus reserves | Second annotated tray added (CHANGELOG 28) |
| Fineness limited to whole-pixel values | Measured at native resolution (CHANGELOG 31) |
| Red and green targets could match natural colours | One magenta target for two-class studies (CHANGELOG 30) |
| Cells contributor imbalance | Cap kept; shortfall accepted, n = 15 (CHANGELOG 32, 35) |
| MV003 plates used in exploratory calls elsewhere | Audit of every earlier session; 4 plates excluded; n = 19 (CHANGELOG 33) |
| §9.4 outputs could only be shown, not checked | Merge-back scoring, coded and tested in advance (CHANGELOG 34) |

---

## 14. Before the first call

### 14.1 Freeze checklist

1. `selection_v1.1.json`, with the selector's dry-run report.
2. Unit tables for the new studies in `audit/independence/`, and the development-exposure audit (S9).
3. Frozen templates, decoders, validity rule, metrics and image metrics, with tests passing:
   - synthetic labels through the full pipeline;
   - non-NB3 palettes;
   - zoom-crop mapping;
   - the noise dose reaching its target `bhatt`;
   - no mask information in any input.
4. A model manifest with endpoints, settings, seeds, retries and caps.
5. The pilot run and logged.
6. Analysis code for H1–H5′ and the figures, run on simulated outputs, including the H1 size simulation, the H3 inflation simulation and the Experiment 3b power simulation.
7. A repository tag, then OSF registration.

### 14.2 Work to do

| Item | Status |
|---|---|
| Centred resizing; legacy scores reproduce | done |
| Exploratory image metrics, common scores, meta-analysis | done |
| Pools for all ten studies (downloads, no API cost) | done; colony counting uses the AGAR public demo (CHANGELOG 36, 44) |
| Development units from already-used images | done (`pool.py: build_used`, `selector.py: choose_dev`; CHANGELOG 35) |
| Selector (§3.2) and dry run on all pools | done (`selector.py`; §3.2 result table) |
| Paper-1, pilot and development exclusions; exposure audit | done (CHANGELOG 29, 33) |
| AGAR demo audit (plate grouping, box completeness, countable range) | done for the 30 countable demo plates (oracle F1 = 1 at native resolution); licence for redistributing the demo images in the release: asked of the AGAR maintainers; if not confirmed, the release carries the colony references, outputs and scores with links and SHA-256 of the demo images instead of the images |
| LeafVeinCNN download; tree IDs; CNN test leaves | done except the test-leaf list (§15) |
| Input preparation (§5.2) and PNG sending | done (`prepare.py`, `providers.py`) |
| Output reading (§5.3) and per-model round-trip references | done (`readout.py`, `roundtrip.py`); per-model grids are taken from the pilot |
| Seeds, cache key, spending ledger | done (`providers.py`) |
| Validity rule calibration | code done (`validity.py`); calibration needs the pilot outputs |
| Instance decoder tests; colony connected-component decoder | done (`decode.py`, tests) |
| Zoom and noise-challenge code with tests | done (`manipulations.py`, tests) |
| §9.4 variants, merge-back scoring, one-shot requests | done (`illustrative.py`, tests); colony plates prepared |
| Analysis code and simulations | done (`analysis/`, `checks.py`); simulations to rerun on the frozen selection |
| Benchmark scorecard (§7.4) | done (`benchmark.py`, `analysis/scorecard.py`, tests; run on simulated outputs); anchors to build on the frozen selection |
| Open-weight references (§4.5): endpoints and settings | done (`models.py`, `runner.py: refs`, tests); settings confirmed in pre-flight |
| Archive the open weights at a pinned revision (Klein, Kontext [dev], Qwen-Image-Edit) | needs the author's Hugging Face login and licence acceptance |
| Route rule, twins, dedicated OpenRouter key (§4.3) | done (`models.py`, `calibration.py`, `providers.py`, tests) |
| Pilot calibration to registered files (§6.2, §10) | done (`calibration.py`); runs in phase B |
| Run book, website, data release, preprint build, image figures (§16, §11) | done (`pipeline.py`, `site.py`, `release.py`, `paper.py`, `analysis/gallery.py`, `Makefile`, `reproduce/`); tested on simulated outputs and two studies' prepared items |
| Emails: SCS authors (metadata), LeafVeinCNN authors (test leaves), AGAR maintainers (company use) | to send |

## 15. Open decisions

1. ~~The colony-counting dataset~~ **Decided 2026-12-20:** the AGAR public demo (27 plates; §2.1, CHANGELOG 44).
2. **LeafVeinCNN test leaves:** if the authors' list arrives before the freeze, the veins pool is restricted to it; otherwise every leaf is eligible, which does not affect the generalist models (zero-shot), and the CNN comparison is flagged (§7).
3. Whether to run the optional dissociation arm: decided by its rule after the pilot prices (§9.3).
4. **Code licence** for the repository (proposed: MIT; outputs, scores and tables CC BY 4.0; images keep their sources' licences).
5. **Whether to raise the total cap** to fund stage 2 (about $39) from the OpenRouter key's headroom.

**Decided on 2026-12-20:** OpenRouter wherever it serves the benchmark as well as fal, by the route rule (§4.3); open-weight references Klein and Kontext [dev], with Kontext Pro kept as T0 (§4.5); the maintenance rules (§7.5); a standardised data release, website, reproducibility scripts and an auto-generated preprint (§16).

**Decided on 2026-12-19:** cells runs with its shortfall (15 images; CHANGELOG 32, 35); four more fungal plates are excluded as development (CHANGELOG 33); §9.4 uses merge-back scoring (CHANGELOG 34); development units come from already-used images, so fungal fills 20 (CHANGELOG 35); the AGAR public demo is the first colony-counting fallback (CHANGELOG 36).

---

## 16. Run book and products

### 16.1 Run book

The study runs from one command in four phases (`pipeline.py`; `make` targets in brackets). Each phase checks that the one before it is complete; phases that spend money need `--yes` (`YES=1`); every model call is cached by content, so a rerun after a stop pays only for calls not yet made; the ledger stops any run before it exceeds the total or a provider cap. `pipeline status` (`make status`) reports progress and money spent.

| Step | What happens | Who | Cost |
|---|---|---|---|
| 0 | `select` (colonies from the AGAR public demo), review the dry run, `freeze-selection` | Claude runs and reviews; author approves | — |
| A (`make offline`) | zoom/noise arms; offline checks (native round trips score 1); simulations on the frozen selection; anchors | Claude | — |
| B (`make pilot YES=1`) | pre-flight (17 models × 11 development units), the route and cross-provider check and the seed check; every pilot job checked complete; scoring; calibration: routes (stops if both routes of a model fail), pilot prices, strict validity thresholds; re-scoring in a fresh process; blind by-eye sheets and prompt-bias table | Claude, with the author's go-ahead and keys | ≈ $12 |
| By-eye check | every sheet id judged *map* / *not map* in `prereg/eye_check.csv`; summary in `prereg/eye_check.md`; disagreements logged | the author, or Claude with the author reviewing | — |
| C (`make freeze`) | refuses unless the calibration files exist and every eye-check id is judged; `prereg freeze` (manifest of every registered file, prompts, selection, calibration files, job list and input hashes); refuses to tag until the registered files are committed (the author approves the commit); git tag `study2-v1.1-prereg` | Claude | — |
| Registration | upload the manifest, this document and the tag to OSF; write the registration URL to `prereg/OSF.txt` | **author** (nobody else can register) | — |
| D (`make benchmark YES=1`) | refuses unless `prereg verify` passes (no unlogged change to registered files, jobs or inputs); Experiments 1, 2 and 3b, references, second draws; every job checked complete before any analysis; §9.4 (NB3); scoring (and the JPEG rescore) in fresh processes; round trips; anchors; every analysis and figure; website; data release with its replay tree; preprint numbers and PDF | Claude | ≈ $82 |
| Upload | push the repository; publish the website; deposit `release/v1/` on Zenodo (DOI); post the preprint | **author** approves each (outward-facing) | — |

Phase D should start within a few days of phase B, since hosted models change; version strings (including HY's preview version) are logged on every call.

### 16.2 Website (`site.py` → `site/`)

A static site with no server or external scripts: the leaderboard (tier as a sortable column; the seven headline scores with 95% intervals, rank intervals, alignment n, cost per image), what each score's 0 and 1 mean, the benchmark and paper figures, the studies, downloads of every table, and how to score a new model. Built from the analysis outputs; a simulated build goes to `site-preview/` and carries a SIMULATED banner.

### 16.3 Standardised data release (`release.py` → `release/v1/`)

One folder for Zenodo or a Hugging Face dataset: the exact input PNG of every item and arm; references at native resolution in one format (8-bit class index or 16-bit instance id PNG; colony boxes as JSON; scored regions as PNG); every raw model output, unmodified; `calls.csv` with everything sent and returned for every call (no keys); `items.csv` with units, clusters, strata, positions, source, licence, the mapping to the sent canvas and SHA-256 of every file; all scores, anchors, analyses, checks, round trips, figures and calibration files; the selection, design document, CHANGELOG, eye check and ledger; the prompts; a class and colour legend (`legend.json`); colony boxes with their species; a `replay/` tree with exactly the files scoring reads; a datasheet (`README.md`), `LICENSES.md`, `CITATION.cff` and `MANIFEST.sha256`. All ten sources permit redistribution with attribution (CC BY 4.0: GWFSS, ALED, StomataQuant, anatomy, LeafVeinCNN, SCS, MV003; CC0: PRMI; CC BY-NC 4.0: PlantSeg, AGAR), so the release is non-commercial as a whole (`CITATION.cff` says CC-BY-NC-4.0 when either is included). Only the frozen items are released (every image an experiment sends, the reserves and the §9.4 plates), never other prepared files.

### 16.4 Preprint (`paper.py`, `manuscript-study2/`)

`main.tex` is the first draft. No result is typed into it: every number is a macro in `numbers.tex`, and the scorecard, model and deviations tables are generated (`table_*.tex`), so `paper` rebuilds the PDF with the real numbers after phase D. The Discussion is written after the results. A simulated build is watermarked and written to `main-simulated.pdf`; the build fails loudly if LaTeX does not compile.

### 16.5 Reproducibility

- `make env` recreates the environment from `reproduce/requirements-lock.txt` (Python 3.14; exact package versions).
- `make rescore` re-derives every score (including the JPEG re-score, the pilot, seed check and §9.4), round trip, anchor, analysis, figure, the website and the preprint from the stored outputs without any model call. `make rescore-release REL=release/v1/replay` runs the same steps on the released replay tree; this is the check a reader runs on the data release.
- `make test` runs the test suite; `make preview` rebuilds the website and preprint from simulated outputs.
- `make weights` archives the open-weight references and Qwen-Image-Edit at pinned revisions (`reproduce/weights.lock`; needs the `hf` command, the author's Hugging Face login and licence acceptance; about 112 GB, or 54 GB with `SKIP_QWEN=1`).
- Model calls are not reproducible in general (hosted models change and several do not take seeds); the release therefore contains every output, and re-scoring is the reproducibility claim.

## 17. Known gaps and risks (2026-12-20)

| # | Gap or risk | Handling |
|---|---|---|
| 1 | The selection is not frozen | step 0; colonies come from the AGAR public demo (decided) |
| 2 | The OSF registration can only be done by the author | phase C stops until `prereg/OSF.txt` exists |
| 3 | Money | done 2026-12-20: OpenRouter key stored and checked ($70 limit, unused); author confirmed fal is funded; ledger caps $70 / $50 / $100 total as backstop |
| 4 | Several OpenRouter-only models ignore seeds | the pilot seed check reports which seeds fix outputs; the second draws measure repeatability; every output is released |
| 5 | Model drift or retirement between pilot and benchmark | run phase D within days of phase B; version strings logged; a retired model's route twin is used under the route rule and logged |
| 6 | Contingency is $6.2 (6%) | pre-declared fallbacks (§10); the ledger stops before the cap; the author may raise the cap before the freeze |
| 7 | Non-commercial sources (PlantSeg, AGAR); PlantSeg images originate on the web; the AGAR demo zip carries no licence file | release marked non-commercial; sources credited; PlantSeg's licence is the dataset authors'; AGAR demo images released only if the maintainers confirm, otherwise links and SHA-256 |
| 7b | The colony study is a curated, public set of 27 plates | stated wherever colony results appear; the full AGAR set is a candidate for a later version |
| 8 | Provider terms for publishing outputs | each provider's terms on publishing outputs are checked before the Zenodo deposit; any output that cannot be published is replaced by its scores and SHA-256 |
| 9 | No repository remote or code licence yet | author decides (§15 item 4); everything is ready to push |
| 10 | By-eye validity check is a judgement | done on a pre-defined set (invalid or borderline outputs), recorded before the freeze, disagreements logged |
| 11 | Specialist comparisons are descriptive; LeafVeinCNN test-leaf list pending | flagged in the paper (§7, §15 item 2) |
| 12 | The hidden set for contamination (§7.5, §12 item 6) does not exist yet | round 2; the paper states that every v1 image is public |
| 13 | The preprint Discussion, author details, competing interests and two citations (AGAR paper, paper 1 identifier) | written after the results |
| 14 | `tectonic` is only in a temporary folder | install it permanently before phase D, or compile the PDF elsewhere |
| 15 | Stage 2 unfunded | §15 item 5 |
| 16 | The prompts were developed with Nano Banana 3 | prompt-bias table from the pilot; stated in the limits |
| 17 | Provider-side changes during phase D (rejected settings, new defaults) | a setting a provider rejects is dropped once, recorded in `runs/study2/dropped_settings.json` and in each call record, and reported per model |
| 18 | Failed calls | settled at $0 unless the provider reports a charge; transient failures are retried, never cached |

