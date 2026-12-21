# Study 2, final design v1.0 (for review, 2026-12-18)

Status: **final draft for review.** Nothing has been run under this design. After review it is frozen,
registered on OSF (timestamped; not a Registered Report, so no wait for reviewers) and tagged in the
repository. Earlier plans are in `docs/archive/` (index in `docs/archive/README.md`). The two
independent reviews are in `docs/design-review/`. §13 maps every concern they raised to how this design handles it.

---

## 1. Intent and claim

**One-sentence claim:** general image generators from many labs have only recently become able to
segment plant and microbial images across a wide range of tasks. This paper measures how broad that
ability is, shows it is new, identifies what still limits it, and sets up a benchmark to track it.

The three parts of the paper and the evidence for each:

| Part | Question | Evidence |
|---|---|---|
| **Breadth** (Experiment 1) | How many kinds of task can current models do with one frozen protocol? | 10 current models from 10 labs on 10 studies (H1) |
| **Emergence** (Experiment 2) | Is the ability new? | The earliest available model from 5 labs against their current model (H2) |
| **What limits it** (Experiment 3) | Which image properties make a task hard, and do they cause the difficulty? | Meta-analysis of image metrics across studies (H3); zoom and separability tests (H4, H5) |

The Discussion turns these into recommendations: for users (zoom or tile thin structures; expect
failure where target and background colours overlap), for developers (lossless output, label modes,
alignment), and for the field (contributed unpublished images; a benchmark with rounds).

**What the paper does not claim:**
- that generalists beat specialists in general (comparisons with specialists are descriptive, and only where the test split matches);
- an exact date when the ability appeared;
- dataset-level performance. Samples are selected to span variation, so task means describe the frozen benchmark set, not the whole dataset;
- that the images are unseen. Public test images may be in training data, so "zero-shot" means "prompted only".

---

## 2. Studies (10)

Each study keeps its native primary metric and adds a trait metric. One image is drawn per independent biological unit.

| # | Study | Source (licence) | Imaging | Task type | Primary metric | Trait | Unit | Strata for balancing | Eligible pool (approx.) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Wheat organs | GWFSS (CC BY) | field close-up | 4-class semantic | 4-class mIoU incl. background (zero union scores 0) | head area bias | plot or source photo | institution (10) | ~736 |
| 2 | Rosette leaves | ALED | top-view trays | instance | SBD | leaf count error | pot (inferred from tray grid) | tray × growth stage | ~31 pots |
| 3 | Epidermal cells | StomataQuant S2 | microscope | instance | instance F1 at IoU ≥ 0.5 (Hungarian) | cell count error | specimen | contributor (≤ 3 per contributor in 20) | ~27 specimens |
| 4 | Leaf lesions | PlantSeg | web photos | binary | lesion IoU | lesion area bias | source URL (test-only URLs) | host species × disease | ~1,300 |
| 5 | Root anatomy | Zenodo 17726414 | microscope section | 9-class semantic | 9-class mIoU incl. background (zero unions omitted) | aerenchyma area bias | section (duplicates merged) | species | ~120 |
| 6 | Soil roots | PRMI | minirhizotron | binary | root IoU | root area bias | tube × season, `has_root` | species / collection | ~250 |
| 7 | Leaf veins | LeafVeinCNN (Zenodo 4008614, CC BY) | cleared leaf scan | binary (thin network) | vein IoU in the traced region | vein density bias | tree | site (11) | ~500 leaves |
| 8 | Field residue | Stover v1 (CC BY, 2026) | handheld nadir | 3-class semantic | 3-class mIoU (soil, canopy, residue) | residue cover bias | file-number block of 50 (proxy; see §3.4) | none recorded | 5,000 images |
| 9 | Soybean canopy (UAV) | SCS (Zenodo 22233849) | UAV plot | binary | canopy IoU | canopy cover bias | plot | trial (VS, RS, WI, SHD) | 180 test plots |
| 10 | Fungal colonies | MicroVision-MV003 (Zenodo 18611664, CC BY, 2026) | plate, transmission | binary | colony IoU (boundary F1 alongside) | colony area bias | plate | strain × nitrogen (6 cells) × growth stage | 30 plates |

**Common secondary scores:**
- **Single-target studies** (all except 2, 3 and 5): target IoU and tolerant F1 at 3 output px. Tolerant F1 separates small misregistration from missed structure.
- **Every study:** a shift-corrected score (best shift within ±40 px) and an invented-structure measure for roots and veins.

**Why these 10, and what was left out:**
- **Kept from paper 1:** wheat, rosettes, cells, lesions, anatomy and PRMI. They give continuity and the instance and multi-class task types, which are part of the breadth claim.
- **Populus veins moves to the supplement.** All 8 leaves were used in development. LeafVeinCNN replaces it with fresh trees from 11 sites.
- **New studies, and what each adds:**
  - Stover is new data from 2026, so contamination risk is lower. Separating residue from soil is a real colour and texture problem, and residue cover is the trait practitioners use.
  - SCS is the UAV study.
  - MV003 is the microbial study. It has a balanced design (strain × nitrogen × day) and a U-Net specialist.
- **Not chosen:**
  - VegAnn: older (2023), and the task overlaps SCS and Stover.
  - MaizeMask: 3 fields only.
  - PhenoBench and WeedsGalore: one field each.
  - MIPRO: no specialist, and it overlaps the fungal plates.
  - MyceliumSeg: too easy.
  - AMFinder: tile labels, not pixel masks.

  Full screening is in `docs/archive/study-design-v0.4.md`.

---

## 3. Sampling: random, balanced, independent

### 3.1 Principles

1. **One image per independent unit** (tree, plot, pot, specimen, source URL, section, tube, plate). The image within a unit is chosen at random with the seed, subject only to technical rules fixed in advance (mask present, separable pot).
2. **Eligible pool:**
   - drawn only from each source's test split where one exists;
   - excludes every unit used in paper 1, in any pilot (the 7-case model screens, the SCS 10-lab examples, the new-set NB3 examples), in prompt development, or in the reserved development units;
   - excludes units on both sides of a source split (PlantSeg URLs shared with training, anatomy re-crops).
3. **Balance, then randomise.** The draw spreads units across:
   - the recorded biological factors (strata in §2);
   - two image properties measured on the reference before any call: the 10th-percentile local thickness and the target–background Bhattacharyya separability (§8.2). These are the properties Experiment 3 needs to vary.

   Within those constraints every choice is random.
4. **Selection never uses a model output.**

### 3.2 The draw: one balanced sequence per study

For each study, with seed 20261218 plus the study number:

1. Build the pool: one randomly chosen image per eligible unit. Compute each image's predictor cell, the tertile of `thick_p10` × the tertile of `bhatt` within the pool (9 cells).
2. Draw **reserves first**: 1 development unit for the pilot (§6.5) and 3 replacement reserves.
3. Draw a **sequence of 20** without replacement. At each step, among the remaining units choose those whose biological stratum has the fewest picks so far, then among those, the predictor cell with the fewest picks, then pick one at random.
4. Because every prefix of the sequence is balanced, the stages are the prefixes:

| Stage | Units | Used for |
|---|---|---|
| Sequence positions 1–20 | 20 | the frozen benchmark set (all drawn now) |
| **Stage 1: positions 1–10** | 10 | Experiment 1 with all 10 current models; H1, H3 |
| Positions 1–5 | 5 | Experiment 2 (T0 models); H2 |
| 3 of positions 1–10 nearest the study median (rank distance on `thick_p10` and `bhatt`) | 3 | parents for the zoom and separability tests; H4, H5 (8 studies, §9) |
| Stage 2: positions 11–20 | 10 | run only under the rule in §3.3 |

5. **Shortfall:** if a study has fewer than 20 eligible units (fungal plates have 30, so this is unlikely), take all of them in drawn order and report n. Never fill with repeats.
6. **Near-duplicate check** on the 20 plus the reserves (perceptual hash plus embedding similarity, reviewed by eye). Confirmed duplicates are merged and the stratum is redrawn from the reserves, before any call.
7. **Freeze** `selection_v1.0.json`, recording:
   - pool sizes and tertile cut points;
   - stratum and cell of each unit;
   - sequence position;
   - seeds;
   - `units.py` version;
   - image and mask SHA-256.

### 3.3 Stage 2 rule (fixed before stage 1)

Run positions 11–20 for the current models if either condition holds:
- any study's H1 interval, or the pooled H2 interval, is wider than ±0.10;
- reviewers ask for it.

The rule depends on precision, not on the direction of results. The sample is fixed in advance, so the rule can change only how many images are scored, not which. Stage 2 costs about $39 and is **outside the $100 budget**: it runs only if funds are added. The paper states which stage produced each number.

### 3.4 Independence by study (what is known, what is assumed)

| Study | Unit identifier | Confidence | Action |
|---|---|---|---|
| Wheat | plot or source from file names for 7 of 10 institutions; none for Arvalis, CIMMYT, UQ | partial | ≤ 2 images per institution without IDs; map paper-1 picks to file names first |
| Rosettes | pot inferred from the tray grid (Tray031, Tray032) | inferred | one date per pot; plants that touch excluded by a separability rule fixed in advance |
| Cells | contributor and specimen from file-name prefixes | inferred | ≤ 3 per contributor in 20 (≤ 2 in stage 1) |
| Lesions | source URL | proxy | test-only URLs; the near-duplicate check catches reposts |
| Anatomy | section; plant unknown | weak | duplicates and re-crops merged; species balanced |
| PRMI | tube × season in file names | good | one image per tube-season |
| Veins | tree (and canopy position) from the site files | good, to confirm | one leaf per tree; check which leaves were in the CNN's training set |
| Stover | none (EXIF stripped, no site or date) | unknown | block of 50 consecutive file numbers as a proxy unit; ask the authors for site, date and crop per image and for the test IDs |
| SCS | plot; no trial metadata beyond the group | partial | test split only; ask the Arkansas authors for trial, location, year, date, genotype and GSD per plot |
| Fungal plates | plate | good | one day per plate, balanced over early, middle and late growth |

Unit tables for the four new studies are added to `audit/independence/` and rebuilt by `units.py`. Every metadata gap is logged in `docs/metadata-issues.md`.

---

## 4. Models and routing

All calls use one frozen protocol in one 48-hour window. The provider for each model is chosen for lossless output and is fixed in the model manifest.

### 4.1 Current generation (T1): Experiments 1 and 3

| Lab | Model | Provider and endpoint | Key settings | Output observed in pilots | $/call |
|---|---|---|---|---|---|
| Google | Nano Banana 3 (anchor) | fal `google/nano-banana-3/edit` | `resolution` 1K, `aspect_ratio`, `output_format` png | PNG, RGB | 0.064 |
| OpenAI | GPT Image 2.6 Sunburst | fal `openai/gpt-image-2.6/sunburst/edit` | `image_size` w×h, `quality` high, png | PNG, RGB | 0.062 |
| ByteDance | Seedream 5.5 | fal `bytedance/seedream/v5.5/edit` | `image_size` w×h, png | PNG, RGB | 0.03 |
| Black Forest Labs | FLUX 3.1 | fal `blackforestlabs/flux-3.1/edit-image` | `aspect_ratio`, `resolution` 1k, png, `enable_prompt_expansion` false | PNG, RGB | 0.03 |
| Alibaba | Qwen Image 3 (open weights, anchor) | fal `alibaba/qwen-image-3/edit` | `image_size`, png, prompt expansion off, `seed` | PNG, RGB | 0.03 |
| Microsoft | MAI Image 2.7 | OpenRouter `/api/v1/images`, `microsoft/mai-image-2.7` | `aspect_ratio`, `resolution` 1K, `output_format` png, `background` opaque, `quality` high, `seed` | PNG, RGB | 0.041 |
| xAI | Grok Imagine Image 2.0 | OpenRouter, `x-ai/grok-imagine-image-2.0` | as MAI, without `quality` (rejected) | **JPEG for 14 of 15 calls despite the PNG request** | 0.071 |
| Meta | Muse Image 2 | OpenRouter, `meta/muse-image-2` | as MAI | PNG, RGB; smaller grid (1024 × 576 at 16:9) | 0.010 |
| MiniMax | MiniMax H3 | OpenRouter, `minimax/minimax-h3-image` | as MAI | PNG, RGB | 0.028 |
| Tencent | HY-Image 3.5 (preview) | OpenRouter, `tencent/hy-image-v3.5-preview` | as MAI | PNG, RGB; smaller grid | 0.024 |

### 4.2 Earliest available generation (T0): Experiment 2

| Lab | Model (release) | Provider and endpoint | Output | $/call |
|---|---|---|---|---|
| Google | Nano Banana 1 (Aug 2025) | fal `fal-ai/nano-banana/edit` | PNG | 0.039 |
| OpenAI | GPT Image 2 (Apr 2026)* | fal `openai/gpt-image-2/edit` | PNG | 0.19 |
| ByteDance | Seedream 4 (Sep 2025) | fal `fal-ai/bytedance/seedream/v4/edit` | **JPEG only; no prompt-expansion switch** | 0.03 |
| Black Forest Labs | FLUX.1 Kontext Pro (May 2025) | fal `fal-ai/flux-pro/kontext`, `enhance_prompt` false | PNG | 0.04 |
| Alibaba | Qwen-Image-Edit (Aug 2025) | fal `fal-ai/qwen-image-edit` | PNG | 0.03 |

\*OpenAI's earlier image models have been shut down, so its T0 model is about eight months later than the other labs'. This is stated wherever T0 appears, H2 is repeated without OpenAI, and every model is plotted at its own release date.

Microsoft, xAI, Meta, MiniMax and Tencent have no earlier image model available, so they appear only at T1.

### 4.3 Routing decisions and why

- **NB3 goes through fal, not OpenRouter.** On OpenRouter the opaque route returned JPEG, and PNG came back only with a transparent background. That would make NB3's protocol differ from every other model's. fal returns RGB PNG with `output_format` png.
- **The other four original labs go through fal**, which is the route tested in the 7-case pilots and the SCS pilot. GPT Image 2.6 also works on OpenRouter for $0.006 less, but switching would add an untested route.
- **The five labs without fal endpoints go through OpenRouter's `/api/v1/images`.** That is the only route that honours `output_format: png` for them.
- **Declared format deviations:** Grok (JPEG despite request) and Seedream 4 (JPEG only). They are listed in Table 2, and their chroma-subsampling handicap on thin structures is quantified offline in S1 (round-trip of the references through 4:2:0 JPEG).
- **Settings a model rejects are dropped for that model only and logged:** FLUX on OpenRouter rejects `seed` and `background` (not used, since FLUX goes through fal); Grok rejects `quality`.
- **HY-Image 3.5 is a preview.** Its version string is logged on every call. If it changes during the window, the calls are split by version and reported separately.

### 4.4 API correctness: pre-flight and per-call checks

**Pre-flight (part of the pilot, §6.5), for every model:**
1. One call per study on the development unit, covering every aspect ratio used (§5.2).
2. Read the returned bytes, not the file name:
   - check the magic number (PNG, JPEG or WebP);
   - check channels and alpha;
   - check width and height against the request;
   - check the returned media type.
3. Confirm that the settings were accepted: no silent drop, and the version string and cost are returned.
4. Run the same call twice with different seeds where seeds are supported, and confirm the outputs differ (no cache hit or fixed seed).

**Per call:**
1. **Cache key:** model, endpoint, input SHA-256, prompt SHA-256, settings and draw number. A cached result is used only if every field matches.
2. **Seed:** draw-specific (draw 1 and draw 2 differ) where the endpoint supports seeds. This fixes the earlier hard-coded `seed: 1` on OpenRouter and for Qwen. Where seeds are unsupported, this is logged.
3. **Logged:**
   - request ID and timestamp;
   - endpoint and version string;
   - every setting sent, and those dropped;
   - returned format, channels, alpha and size;
   - file bytes and SHA-256;
   - cost;
   - latency;
   - any text returned (revised prompt or refusal).
4. **Retries:** at most 2, only for transport errors (timeouts, 429, 5xx). A content refusal is a result.
5. **Scheduling:** models are interleaved in randomised image blocks. The second draws (§6.4) run at the end of the window and double as drift sentinels.

---

## 5. Fair scaling and cropping

### 5.1 What every model receives

- **The same input bytes for every model:**
  - a lossless 8-bit sRGB PNG, built once per image and checksummed;
  - prepared by the fixed steps in §5.2.
- **The same request settings:**
  - the same prompt for the task type;
  - the same aspect ratio and the 1K output tier;
  - PNG output, opaque background and high quality wherever these are offered;
  - prompt rewriting off wherever possible.
- **No reference information in the input.**
  - Crops come from the image or from a region the dataset defines independently of the target, such as the traced-region square in LeafVeinCNN.
  - No exemplar images are used.

### 5.2 Preparing the input

1. **Study crop**, applied once and identically for all models:

   | Study | Crop rule |
   |---|---|
   | Wheat, Stover, fungal plates | none; the dataset frame (fungal plates: the 1504 px transmission frame) |
   | Rosettes | pot square from the tray grid |
   | Cells | a fixed-size window at a seeded random position, with the reference mask covering at least 50% of the window. The paper-1 crop used the polygons and is replaced. The coverage rule uses the reference only to exclude unannotated areas, and is applied before any call. |
   | Lesions, PRMI, SCS | none |
   | Anatomy | the section's bounding box from an Otsu threshold on the image, plus a 5% margin. The paper-1 crop used the reference mask and is replaced. |
   | Veins | the dataset's traced-region square |

2. **Size:** resize so the long side is 1024 px (area interpolation down, bicubic up). This makes every request the same size. It changes paper 1's protocol, in which small inputs were sent at native size, so paper-1 scores are not compared directly. The anchors (NB3, Qwen 3) are rerun.
3. **Aspect:** pad to the nearest of 1:1, 4:3, 3:4, 16:9 and 9:16 with neutral grey (128, 128, 128). Padding is never scored. Grey replaces the earlier black or white pads, which matched palette colours.
4. **Request:** the padded aspect at 1K. Each model returns its own grid, between about 0.59 MP (Muse, HY at 16:9) and 1 MP.

### 5.3 Reading the output

1. **Alpha:** if present, composite onto black (the background colour). The alpha channel is preserved on cache and live reads, so it cannot be lost by accident.
2. **Aspect fidelity:**
   - Some models returned a different aspect from the one requested in pilots (Qwen 3 and Qwen-Image-Edit at 3:4 2K; Kontext at 3:2). These are re-tested at 1K in pre-flight.
   - If the returned aspect differs from the request by more than 1%, the full output frame is stretched to the padded input frame, the case is flagged, and the aspect-fidelity rate is reported for each model.
3. **Unpad, then decode** to class labels at the **reference resolution**:
   - nearest palette colour;
   - centred nearest-neighbour resampling (`BL_LABEL_RESAMPLE=centred`);
   - instance decoder for instance tasks, with its thresholds fixed and its merges quantified on perfect synthetic labels (S1).
4. **Scoring:** always at the reference resolution, so models with different output grids are scored on the same grid.
5. **Round-trip ceiling for each image × model:** the reference is sent through that model's actual output grid and back, and the score it would get if perfect is reported. Smaller grids (Muse, HY) have lower ceilings, which is shown, not hidden. Ceiling-adjusted scores are reported alongside.
6. **Scale-dependent metrics** (tolerant F1 radius, boundary tolerance) are set in **output pixels of a 1024 px grid** and converted to reference pixels for each image, so they mean the same physical tolerance for every model.

---

## 6. Protocol

### 6.1 Prompts

- **One template per task type** (binary, multi-class semantic, instance, thin network), written from each dataset's annotation rules, with no model-specific wording.
- **Each template states:**
  - every class and its exact RGB colour;
  - a black opaque background;
  - flat colours only (no shading, texture or outlines);
  - keep the image's geometry (no cropping, reframing or adding content).
- **NB3-tuned prompts from paper 1 are not reused.**
- **For lesions and canopy/residue,** the prompt states the dataset's definition (what counts as lesion, canopy or residue), because definitions differ between datasets.
- **Revision rule:**
  - templates are checked once in the pilot for technical delivery only: a readable image with an attempt at the palette;
  - a template may be revised once, and only if it fails technically for at least half the models;
  - no revision is made for accuracy, and no model gets its own version;
  - all candidates and pilot outputs are published (S2).

### 6.2 Output validity

An output is **invalid** if it is:
- a refusal or error;
- an empty or single-colour image;
- the photo returned or edited (photo detection uses texture and the number of distinct flat colours, not palette match alone, so a clean drawing with an extra class stays valid);
- an invented scene.

Invalid outputs **score 0** and are counted by type. The rule is calibrated on perfect labels, on synthetic photo-like controls and on the existing pilot outputs, then frozen before any test call. Valid-only scores appear as a sensitivity analysis.

### 6.3 Alignment and invented structure

- **Alignment:** the standard score is primary. A shift-corrected score (best shift within ±40 px) is secondary, so misalignment (GPT Image 2 drew correct roots shifted about 37 px) is reported separately from recognition.
- **Invented structure** (roots, veins): the share of predicted length or area farther than the tolerance from any reference structure.

### 6.4 Draws

- One draw per image.
- A second draw on a random 20 of the stage-1 T1 images (seeded, 2 per study), run at the end of the window. It estimates draw-to-draw variation and detects drift.
- Draws are averaged within the image before analysis.

### 6.5 Pilot (format gate)

- **Units:** the 1 reserved development unit per study, which is never in the test set.
- **Models:** all 15.
- **Checks:** pre-flight (§4.4), the validity rule and the template revision rule (§6.1).
- **Not used for:** choosing models, tasks or settings for accuracy.

### 6.6 Comparison safeguards

| Threat | Safeguard |
|---|---|
| Models see different images | Every model runs on every image of its experiment; comparisons are paired per unit. |
| Prompts favour one model | Model-agnostic templates from annotation rules; no per-model tuning; a single technical revision rule. |
| Output format, not the model, limits the score | PNG where offered; deviations declared; JPEG handicap quantified offline; round-trip ceiling per model. |
| Different output grids | Scoring at reference resolution; per-model ceilings; tolerances in output-pixel units. |
| Time or provider drift | One 48-hour window; interleaved blocks; sentinels at the end; version strings logged. |
| Lucky or unlucky draws | 20 second draws; draw variance reported; distinct seeds. |
| Retries hide failures | Transport-only retries, at most 2; every attempt logged. |
| Dropping failures inflates means | Invalid = 0, reported by type beside each score. |
| Misalignment confused with recognition | Shift-corrected score as secondary. |
| Pixel metrics hide biological errors | A trait metric per study; invented structure; boundary and tolerant F1. |
| Analysis chosen after the results | Analysis code run on simulated outputs before the freeze; Holm within each family; deviations listed. |
| Hand-picked figures | Example images chosen by rule (the median image of each study by T1 mean score). |
| Scoring changes between rounds | Versioned scoring code; archived outputs rescored under any new version, with old scores kept. |
| Training-data contamination | Stated as a limit. New datasets (Stover, MV003, SCS) lower the risk. A hidden contributed set starts in round 2. |

---

## 7. Experiments 1 and 2: breadth and emergence

**Headline benchmark score (per model):**
- the mean over the 10 studies of each study's mean primary score, with studies weighted equally;
- reported with a 95% cluster-bootstrap interval (units resampled within studies) and in ceiling-adjusted form.

Ranks are given with bootstrap intervals. Models whose intervals overlap are not separated.

**Confirmatory family A** (Holm across two, familywise α = 0.05; draws averaged within unit; invalid = 0):

- **H1 (breadth across labs, T1, stage 1).** At least two non-Google T1 models reach at least 80% of NB3's mean primary score on at least 5 of the 10 studies. Comparisons are paired per unit, with cluster-bootstrap intervals.
- **H2 (emergence, positions 1–5).** The mean paired difference T1 − T0, pooled over the 5 labs and 10 studies (50 images), is greater than 0. Cluster bootstrap over units, with lab as a fixed effect.

**Sensitivity:** without OpenAI; valid outputs only; by lab and by study.

**Descriptive:**
- every model × study with its interval and ceiling;
- score against release date;
- invalid rate by type;
- format and aspect compliance;
- shift-corrected score and invented structure;
- trait bias;
- draw-to-draw variation;
- specialists where the split matches (PRMI, anatomy, LeafVeinCNN's CNN, the MV003 U-Net, the Stover U-Net if the test IDs are released).

---

## 8. Experiment 3a: what predicts difficulty (meta-analysis)

### 8.1 Basis (exploratory, from data not reused as evidence)

The basis is paper 1's 68 NB3 images and the 8 SCS plots: 8 studies, n = 8–10 each. Pooled within-study Spearman ρ, with random effects:

| Metric | ρ | I² |
|---|---|---|
| boundary per area | −0.46 | 0% |
| `thick_p10` | +0.44 | 28% |
| Bhattacharyya separability | +0.54 | 58% |

With a 3 px tolerance, about 70% of the thickness effect on IoU disappears. Thin structures are mostly found but misregistered. Details are in `docs/archive/study-design-v0.4.md` (sections dated 2026-12-18) and the scripts `25_image_metrics.py`, `26_common_scores.py` and `27_meta_analysis.py`. All those images are excluded from the test pools (§3.1).

### 8.2 Image metrics

The metrics are computed on the reference before any call, by `scripts/25_image_metrics.py` at the frozen tag. Lengths are in output pixels of a 1024 px grid.

| Role | Metrics |
|---|---|
| Confirmatory predictors | `perim_per_area` (boundary density), `thick_p10` (10th-percentile local thickness, Hildebrand & Rüegsegger 1997), `bhatt` (Bhattacharyya distance between Gaussian fits to the true CIELAB values of the target and a 10 px ring around it) |
| Reported | `thick_med`, CIEDE2000 ΔE, Fisher separation, contrast-to-noise in L*, `fg_pct`, component size, edge ratio, RMS contrast, colourfulness, entropy, sharpness |

The target for the metrics is the scored class: head (wheat), residue (Stover), lesion, root, vein, canopy, colony, tissue regions (anatomy), and instance interiors (rosettes, cells).

### 8.3 Hypotheses (confirmatory family B, Holm across three)

The image score is the mean over the 10 T1 models of the study's native primary metric, on stage-1 images.

- **H3a.** The pooled within-study ρ between boundary per area and score is less than 0.
- **H3b.** The pooled within-study ρ between `thick_p10` and score is greater than 0.
- **H3c.** The pooled within-study ρ between `bhatt` and score is greater than 0.

**Analysis:**
- Fisher z with variance 1.06/(n − 3), pooled with REML random effects and Hartung–Knapp–Sidik–Jonkman intervals, one-sided p;
- τ², I² and prediction intervals reported;
- robustness checks:
  - leave-one-study-out;
  - partial ρ controlling for `fg_pct`;
  - per model;
  - a three-level model (image within study, crossed with model).

**Exploratory:**
- meta-regression of heterogeneity on task type (thin network, region, instance), imaging (field, UAV, microscope, scanner, plate) and metric type;
- between-study (ecological) slopes, reported with that label.

---

## 9. Experiment 3b: do thinness and separability cause the difficulty?

### 9.1 Design

- **Parents:** 3 per study from the stage-1 images (§3.2), in the 8 studies with semantic or binary outputs. Rosettes and cells are excluded, because cutting instances at the core boundary makes their metrics ill-defined. That gives 24 parents.
- **Models:** the 10 T1 models.
- **Comparison:** each manipulation has one treated level against the untouched parent, which is already run in stage 1.

**Zoom 4×:**
- **The crop:**
  - a square crop with a side of ¼ of the parent's shorter side;
  - centred on a seeded random target pixel, chosen so the window holds at least 5% target;
  - prepared like any input (§5.2), so features are 4× as thick on the output grid.
- **Scored core:** both the parent and the zoomed output are scored only on the crop region, mapped back to parent coordinates. The scored content is identical; only scale and context differ.
- **Context check:** on 8 parents (the first 8 by seed), the same crop at 1× scale, padded back to the full frame with neutral grey. It separates scale from loss of context. It is reported, not tested.

**Separability ×2 (a global colour transform, so no mask information leaks):**
- **The colour map:**
  - in CIELAB, let *d* be the unit vector from the ring mean to the target mean, and *c* their midpoint;
  - every pixel becomes *x′* = *x* + (*s* − 1)·((*x* − *c*)·*d*)·*d* with *s* = 2, which stretches only the component along *d*;
  - the result is converted back to sRGB and clipped to gamut.
- **Clipping limit:** if more than 10% of pixels clip, *s* = 1.5 is used for that parent, logged before any call.
- **Realised separability:** `bhatt` and ΔE2000 are recomputed and reported.

### 9.2 Hypotheses (confirmatory family C, Holm across two)

- **H4 (zoom).** Target IoU on the core is higher at 4× than at 1× (paired difference > 0).
- **H5 (separability).** The primary score is higher at *s* = 2 than at *s* = 1 (paired difference > 0).
- **H4r** (tested only if H4 holds). The zoom gain is larger for IoU than for tolerant F1, meaning thinness acts mostly through registration.

**Analysis:** a linear mixed model, score ~ treated + (1 + treated | study) + (1 | parent) + (1 | model), with a one-sided test of treated and Satterthwaite df. A cluster bootstrap over parents of the model-mean paired difference is the check. H4r adds a score-type × treated interaction. Effects are also reported per study, per model and for the context check.

**Power (planning):**
- 24 parents, each averaged over 10 models, give 80% power for a standardised effect of about d = 0.6 (one-sided α = 0.025).
- The only prior evidence is single images from paper 1: 2×2 tiling took a vein image from 0.42 to 0.52 IoU. d ≈ 0.6 is a planning target, not a prediction.
- These two treatments are also practical recommendations (zoom or tile; enhance colour along the target–background axis), so the direction of the result is useful either way.

---

## 10. Budget ($100 cap)

Prices are the pilot means: all 10 T1 models together cost $0.39 per image, and all 5 T0 models together cost $0.33.

| Part | Images | Models | Cost |
|---|---|---|---|
| Pilot (format gate): 1 development unit per study | 10 | 15 | $7.2 |
| Experiment 1, stage 1: 10 studies × 10 | 100 | 10 T1 | $39.0 |
| Experiment 2: positions 1–5 per study | 50 | 5 T0 | $16.5 |
| Experiment 3b: 24 zoom + 24 separability + 8 context | 56 | 10 T1 | $21.8 |
| Second draws and drift sentinels | 20 | 10 T1 | $7.8 |
| **Subtotal** | | | **$92.3** |
| Contingency (transport retries, one template revision) | | | $7.7 |
| **Cap (spending limit set on both providers)** | | | **$100** |

**Not in the budget:** stage 2 (positions 11–20, about $39), which runs only under §3.3 and only with extra funds.

**Fallbacks if prices rise during pre-flight,** applied in this order and decided before any test call:
1. drop the context check (−$3);
2. 15 second draws instead of 20 (−$2);
3. Grok out of Experiment 3b (−$4);
4. GPT Image 2 on 30 of the 50 T0 images (−$4).

---

## 11. How the paper reports it

**Working title:** *Image generators have only just learned to segment plants: breadth, emergence and limits across ten labs*

| Section | Content |
|---|---|
| Introduction | The bitter-lesson argument; paper 1's result for NB3; three questions: is it general, is it new, what limits it? |
| Benchmark | Studies, sampling, frozen protocol, scoring safeguards, time points |
| Result 1: breadth | Leaderboard and study profile; H1 |
| Result 2: emergence | T0 → T1 per lab; H2; what T0 failures look like |
| Result 3: limits | Meta-analysis (H3); zoom and separability (H4, H5); invented structure, misalignment, trait bias |
| Discussion | What changed; what a plant scientist can use now; recommendations (§12); limits |
| Methods | Everything needed to rerun round 1 |

**Figures:**
1. **Overview:** one input and its reference per study; the pipeline; the model timeline.
2. **Leaderboard:** a model × study heat map with intervals and ceilings, and the headline score.
3. **Emergence:** a slope chart from T0 to T1 per lab, at release dates.
4. **What changed, by eye:** T0 and T1 per lab on the median image per study.
5. **What predicts difficulty:** a forest plot of within-study ρ by study, with the pooled estimate and prediction interval for each predictor.
6. **Causal tests:** paired zoom and separability differences per study and model, with IoU against tolerant F1.
7. **How models fail:** invalid types, misalignment, invented structure.

**Tables:**
1. Studies.
2. Models (lab, version, release, time point, provider, endpoint, settings, output format, $/call).
3. Leaderboard with invalid rates.
4. Meta-analysis.
5. Deviations.

**Supplement:**
- **S1:** pipeline checks: round-trip ceilings per model grid, the JPEG handicap, decoder merges on synthetic labels, validity calibration, aspect fidelity.
- **S2:** templates and the pilot log.
- **S3:** earlier pilots (7-case screens, SCS 10-lab examples).
- **S4:** per-image scores and archived outputs.
- **S5:** Populus veins, descriptive.
- **S6:** sensitivity analyses.
- **S7:** paper 1 summary.
- **S8:** image metrics for every image.

**Reporting rules:**
- every number has an interval;
- every model's invalid rate sits beside its score;
- no result is dropped;
- every deviation is listed.

---

## 12. Recommendations (planned Discussion)

These are carried from v0.4 §9 and are unchanged except where noted.

1. **Generalists vs specialists.** A conclusive comparison needs:
   - the same images;
   - more than one strong specialist;
   - whole splits or large random samples;
   - a non-inferiority margin stated in advance;
   - trait agreement (Bland–Altman);
   - matched labelling effort (learning curves);
   - unpublished images;
   - cost and time.
2. **Generalists in annotation pipelines:** draft → automatic checks (validity, alignment, palette, connectivity, disagreement between draws) → expert correction → local specialist. Never use generated maps as references without review, because models invent structure.
3. **Agentic workflows** as a separate track: a fixed procedure, no references at test time, a call budget, and comparison with single-call results.
4. **Requests to developers:**
   - lossless output;
   - exact flat colours or label modes;
   - pixel alignment;
   - native resolution;
   - no invented content;
   - seeds, version IDs and a prompt-rewrite switch;
   - archived access to retired versions;
   - training-data transparency.

   Task-specific modes (NB3 `segment` and `dense-perception`) are discussed if NB3 leads.
5. **New from Experiment 3:** concrete preprocessing advice (zoom or tile thin structures; colour enhancement along the target–background axis), if H4 or H5 hold. Thin-structure scores should be read alongside tolerant F1.
6. **Contributing images:** a few annotated, unpublished images with plant, tube or plot IDs from many laboratories. These form the hidden set from round 2.

---

## 13. Review concerns and how this design handles them

| Concern (source) | Resolution |
|---|---|
| Width confounded with source; IoU drops mechanically with width (both reviews) | Part 2 dropped. Width and contrast are now tested within studies (meta-analysis) and by manipulation (zoom, separability). Tolerant F1 sits beside IoU, so geometry is separated from recognition (H4r). |
| NB3-tuned prompts, decoders and transparency bias (both) | Model-agnostic templates; no per-model tuning; opaque RGB PNG for all; alpha composited if returned; decoder thresholds fixed and tested on synthetic labels. |
| Populus veins dev-exposed, only 8 trees (both) | Moved to the supplement; LeafVeinCNN (fresh trees, 11 sites) replaces it. |
| Duplicate draws waste budget; Qwen seed fixed at 1 (Gemini) | One draw plus a 20-image second draw; draw-specific seeds; cache keyed by request and draw. |
| Units, metadata gaps, oracle crops (both) | One image per unit; unit confidence table (§3.4); anatomy and cell crops no longer use references; gaps logged; authors asked. |
| Format-gate survivorship; aspect distortions (Gemini) | All registered models kept; invalid = 0; compliance and aspect-fidelity rates reported; stretch-and-flag rule. |
| Metric inconsistency; trait blindness (both) | One native primary metric per study, fixed as listed (wheat 4-class mIoU incl. background, anatomy 9-class, cells Hungarian F1 ≥ 0.5, etc.); a trait metric per study; never averaging unlike metrics except in the equally weighted headline, which is labelled. |
| Multiple comparisons (both) | Three confirmatory families (A: H1–H2; B: H3a–c; C: H4–H5), each Holm-corrected; everything else descriptive. |
| Contamination (both) | Stated as a limit; "prompted only"; new 2026 datasets; hidden contributed set from round 2. |
| Drift and endpoint changes (both) | 48-hour window, interleaving, sentinels, version logging, provider fixed per model. |
| OpenCV 8-bit Lab is not standard (Gemini) | CIEDE2000 and true CIELAB (Bhattacharyya on true Lab); the old proxy is kept only for continuity. |
| Pre-registration checklist (both) | §14. |
| Small n per task (both) | Breadth chosen over depth (10 × 10). Paired comparisons; the meta-analysis pools across studies. The stage-2 rule adds precision if funds allow. |
| Choose models by budget and lab coverage before testing (GPT) | The set is fixed: the newest per lab for 10 labs; the earliest available per lab for the 5 labs that have one. Pilot scores were already visible, and this is disclosed. |

---

## 14. Before the first call (freeze checklist)

1. `selection_v1.0.json`, recording:
   - pools and units;
   - strata and predictor cells;
   - sequence positions;
   - reserves;
   - seeds;
   - `units.py` version;
   - checksums;
   - the near-duplicate log.
2. Unit tables for wheat (paper-1 picks mapped to file names), LeafVeinCNN, Stover, SCS and MV003 in `audit/independence/`.
3. Frozen templates, decoders, validity rule, metrics and image-metric code, with tests passing:
   - synthetic labels through the full pipeline;
   - the colour transform is the identity at *s* = 1;
   - zoom cores map back exactly;
   - no mask information enters any input.
4. A model manifest (§4) with endpoints, settings, seeds, the retry rule and spending caps set on both providers.
5. The pilot (§6.5) run and logged.
6. Analysis code for H1–H5, the headline score and all figures, run once on simulated outputs.
7. Tag the repository, then register on OSF with this document, the selection file and the manifest.

### Work to do before the freeze

| Item | Status |
|---|---|
| Centred resizing; legacy scores reproduce | done |
| Image metrics, common scores, meta-analysis code | done (exploratory versions) |
| Selection script (balanced sequence, §3.2) | to do |
| Input preparation (§5.2: crop rules, 1024 long side, grey pad, aspect set) | to do |
| Output reading (§5.3: magic bytes, alpha, aspect flag, per-model ceilings) | to do |
| Draw-specific seeds; cache key by request and draw; remove fixed seeds | to do |
| Validity rule calibrated | to do |
| Anatomy image-only crop; cells random-window crop | to do |
| Zoom and separability code with tests | to do |
| LeafVeinCNN: download the site files; find the CNN's test leaves; tree IDs | to do |
| Emails to the SCS and Stover authors (per-image metadata, test IDs) | to do (sampling proceeds with the proxies if no reply) |
| Analysis code on simulated outputs | to do |

## 15. Decisions for the reviewer of this version

1. The 10 studies (§2), in particular LeafVeinCNN in place of Populus, and MV003 as the single microbial study.
2. Balancing on both biological strata and the two image predictors (§3.2), with prefix stages.
3. fal for NB3 and the four original labs; OpenRouter for the other five (§4.3).
4. The 1024 px long-side input rule and grey padding (§5.2).
5. Experiment 3b limited to 8 studies × 3 parents with one treated level each (§9).
6. The H1 threshold: at least 2 non-Google models at ≥ 80% of NB3 on ≥ 5 of 10 studies.
