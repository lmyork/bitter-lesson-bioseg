# Study 2 design v0.4: a benchmark with two time points (draft, 2026-12-17)

Status: proposal. Nothing has been run under this design. It replaces v0.3
(`docs/study-design-v0.3.md`), which keeps the pilot record and cost options. Earlier records are in
v0.2 (`docs/study-design-v0.2.md`): reviews, round-trip ceiling, resize check and version pilots.

Changes from v0.3:

- n = 20 per task;
- the paper is written as round 1 of a benchmark that already has two time points;
- a reporting plan (figures, tables, headline score) and a paper outline are added.

## 1. The story

**One-sentence claim:** in about eighteen months, general image generators from five labs went from
being unable to segment plant images to producing usable segmentations, and this paper sets up a
benchmark to track that.

Three findings carry it:

1. **It is general now.** The newest model from each of five labs segments seven plant tasks with one frozen protocol. NB3 leads, but other labs are close on several tasks (H1).
2. **It is new.** The oldest model still available from each lab mostly cannot do the task. These models edit the photo, invent a different plant, return a blank image or refuse (H2). The change shows up for every lab, not one company.
3. **What still goes wrong.** Even the best models make specific errors:
   - thin roots and veins;
   - invented structure (several newest models add roots that are not in the image);
   - misalignment;
   - biased traits, such as counts and areas.

   These errors are what future rounds should track.

**What the paper does not claim:**
- that these models beat specialist models in general (they are compared only where the test split matches);
- an exact date when the ability appeared;
- performance on whole datasets.

## 2. The benchmark and its two time points

**Time points are defined by model generation, not by when we ran them.** All models are run in the
same 48-hour window with the same frozen code. Each model is placed in time by its release date.

| Time point | Label in the paper | Models (release) |
|---|---|---|
| T0 | earliest available generation | Kontext Pro (May 2025), NB1 (Aug 2025), Qwen-Image-Edit (Aug 2025), Seedream 4 (Sep 2025), GPT Image 2 (Apr 2026)* |
| T1 | current generation | Qwen Image 3 (Jul 2026), Seedream 5.5 (Nov 2026), GPT Image 2.6 Sunburst (Nov 2026), NB3 (Dec 2026), FLUX 3.1 (Dec 2026) |

\*OpenAI's earlier models have been shut down, so OpenAI's T0 model is about eight months later than the other labs'.
- This is stated wherever T0 is described.
- A sensitivity analysis repeats H2 without OpenAI.
- Figures plot every model at its own release date, so the difference is visible.

**Future rounds add time points.** Each round, about every six months:
- runs the newest model from each lab on the frozen test set;
- reruns two anchors (NB3, and Qwen Image 3 run locally) to detect any drift in the scoring or in the hosted models;
- adds a hidden contributed set from round 2.

A closed model that has been retired cannot be rerun, so every output from every round is archived
with its request date. That archive, not the ability to rerun, is what makes the record permanent.

**What is frozen in benchmark v1.0:**
- the test images, references and checksums;
- the task cards (task, classes, colours, metric, trait);
- the prompt templates;
- the decoding and scoring code, with its version tag;
- the validity rule;
- the headline score.

A new round may add models. It may not change any of these without a new major version, in which
case all archived outputs are rescored.

## 3. Tasks and sample (n = 20)

| Task | Primary metric | Trait | Unit | Fresh units |
|---|---|---|---|---|
| Wheat organs (GWFSS) | 4-class mIoU | head area bias | plot/photo | ~736 |
| Rosette leaves (ALED) | SBD | leaf count error | pot | ~31 |
| Epidermal cells | instance F1 at IoU 0.5 | cell count error | specimen, ≤3 per contributor | ~27; contributor spread must allow 20 (check first; if not, take every eligible specimen and report n) |
| Leaf lesions (PlantSeg) | lesion IoU | lesion area bias | source photo, test-only URLs | ~1,300 |
| Root anatomy | 9-class mIoU | aerenchyma area bias | section, duplicates merged | ~122 |
| Soil roots (PRMI) | root IoU, boundary F1 alongside | root area bias | tube, one image each, `has_root` only | ~250 |
| Veins (Populus) | vein IoU | vein density bias | leaf, all 8 | 0 fresh: reported, not in the headline |

- **Sample size:** 6 × 20 + 8 = 128 images.
- **Pilot:** 2 reserved development units per task (14 images), not part of the test set.
- **Selection:** fresh units only, drawn with a fixed seed and written to `selection_v1.0.json` with checksums before any call.
- **Expected precision:** at n = 20 the 95% interval on a task mean is about ±0.02 to ±0.08, depending on the task's spread (SD 0.05–0.19). Paired differences are tighter.

### Sampling and independence

Plant images are clustered: one plant photographed on many dates, one tube imaged at many depths and
seasons, one microscope series with many fields. Random file draws over-represent some plants and
leak between splits. The first paper's audit (`audit/independence/README.md`) found repeats within
its 68 images:
- two rosette crops from one pot;
- root pairs from one tube and season;
- two cell images from one series;
- two anatomy test sections that copy training sections;
- 206 PlantSeg test images sharing a source URL with training images.

Round 1 follows the frozen selection rules v1.0 from that audit:

1. **One image per independent unit:** tree, plot or photo, pot, specimen, source URL, section, tube. Unit and cluster tables are in `audit/independence/*_units.csv`, rebuilt by `units.py`.
2. **Eligible pool:**
   - drawn only from each source's test split;
   - excluding every unit used in the first paper, in prompt development, in demonstrations or in the hidden set;
   - excluding units on both sides of a source split (for example, PlantSeg URLs shared with training, and anatomy duplicates).
3. **Reserve first.** The 2 pilot units per task are drawn with the same procedure and removed before the test draw.
4. **Stratify by cluster** (institution, contributor, collection, disease class, species) and spread draws evenly, at most 3 per contributor for cells.
5. **Draw without replacement** with a recorded seed. The image within a unit is chosen at random, subject only to technical rules stated in advance (for example, a separable pot, or a mask present).
6. **Shortfall:** if fewer than 20 units qualify, take them all and report the smaller n. Never fill with repeats.
7. **Near-duplicate check** on the drawn set (perceptual hash plus embedding similarity, reviewed by eye). Confirmed duplicates are merged and that stratum is redrawn.
8. **Freeze** the list, seeds, `units.py` version and checksums in `selection_v1.0.json` before any call. Never replace a drawn image because of a model result.
9. **No reference information reaches a model.** Crops come from the image alone (for anatomy, a fixed rule set in advance), and no exemplars are used.
10. **Wheat:** the first paper's picks are mapped to file names before drawing, so they can be excluded.

## 4. Models

| Lab | T1, current | $/image | T0, earliest available | $/image |
|---|---|---|---|---|
| Google | Nano Banana 3, anchor | 0.076 (fal); 0.041 on OpenRouter if PNG works there | Nano Banana 1 | 0.04 |
| OpenAI | GPT Image 2.6 Sunburst | 0.062 | GPT Image 2 | 0.19 |
| ByteDance | Seedream 5.5 | 0.03 | Seedream 4 (JPEG only; prompt rewriting cannot be turned off) | 0.03 |
| Black Forest Labs | FLUX 3.1 | 0.03 | FLUX.1 Kontext Pro | 0.04 |
| Alibaba | Qwen Image 3 Edit, open weights, anchor | ~0.02 | Qwen-Image-Edit, open weights | ~0.03 |

**Not included:**
- NB Pro (author's decision);
- the in-between versions (NB2, NB2.1, GPT 2.5);
- SAM 3 (reported only as a negative result from development).
- **Task-specific modes,** such as NB3's `segment` and `dense-perception` endpoints on fal (Dec 2026). The benchmark uses each lab's general image-editing model with the same prompts, because that is what all five labs offer and what most users reach. These modes are discussed in section 9.4b, not tested.

## 5. Cost (n = 20)

There are 128 test images per model. With a 2nd draw on a random 20%, that is 154 calls, plus 14
pilot calls: 168 calls per model.

| Group | $/image | Cost |
|---|---|---|
| T1, five current models | 0.22 | $37 |
| T0, five earliest models | 0.34 | $56 |
| **Total** | | **$93** |
| With 10% contingency | | **$102** |

- Running NB3 through OpenRouter's PNG route would save about $6.
- Set the spending cap at $110.

## 6. Protocol

The prompts, output settings, decoding and running rules are unchanged from v0.3, with these
settled:

- **Resizing:** centred resizing (`BL_LABEL_RESAMPLE=centred`) everywhere. Every image is reported with its round-trip ceiling.
- **Output validity:** an output is *invalid* if it is a refusal, an error, an empty or single-colour image, or a returned or edited photo. Invalid outputs score 0 and are counted by type.
  - Photo detection uses texture and the number of distinct flat colours, not palette match alone, so a clean drawing with an extra class (Qwen 3's lesion map) stays valid.
  - The rule is set on perfect labels plus synthetic photo-like controls, checked against the pilot outputs, and then frozen.
- **Alignment:** the standard score is primary. A shift-corrected score (best shift within ±40 px) is secondary, so misalignment, as with GPT Image 2, is shown separately from recognition.
- **Invented structure:** for roots and veins, false-positive structure is reported as the share of predicted length or area farther than a tolerance from any reference structure.

### Comparison safeguards

These rules make the comparisons fair and repeatable.

| Threat | Safeguard |
|---|---|
| Models see different images | Every model runs on every test image; all comparisons are paired per unit. |
| Prompts favour one model | One template per task type with no model-specific wording. The same development budget for every model, on reserved units, with a fixed stopping rule. The first paper's prompts were tuned on NB3 and are not reused. |
| Time or provider drift | All calls in one 48-hour window, with models interleaved in random image blocks. Sentinel images are repeated at the end, and endpoint, version string, request ID and time are logged. |
| Lucky or unlucky draws | 1 draw per image and a 2nd on a random 20%. Draw-to-draw variation is reported for every model. Fixed seeds where the endpoint allows them; the cache is keyed by request and draw. |
| Retries hide failures | At most 2 retries, only for transport errors (timeouts, 5xx). A content refusal is a result, not a retry. Every attempt is logged. |
| Dropping failures inflates means | Invalid outputs score 0 and are reported by type next to each score. |
| Output format, not the model, limits the score | PNG requested from every model that allows it; deviations (Seedream 4 is JPEG only) are listed. The chroma-subsampling effect is quantified in S1. |
| Scoring geometry limits the score | Centred resizing; a per-image round-trip ceiling; ceiling-adjusted scores alongside. |
| Misalignment confused with recognition | A shift-corrected score is reported as secondary. |
| Pixel metrics hide biological errors | Trait bias (counts, areas, density), invented structure, and boundary F1 for thin structures. |
| Analysis chosen after seeing results | Analysis code written and run on simulated outputs before the freeze. Holm across H1 and H2. Every deviation listed. |
| Hand-picked figures | Example images chosen by rule (the median image of each task by T1 headline score), not by eye. |
| Scoring changes between rounds | Scoring code is versioned. Archived outputs are rescored under any new version, with the old scores kept. |
| Training-data contamination | Public test images may have been in a model's training data. This is stated as a limit; the hidden contributed set from round 2 addresses it. |

## 7. Analysis

**Headline benchmark score (per model):** the mean over the six drawn tasks of each task's mean
primary score. Tasks are equally weighted, and veins are excluded. It is reported with a 95%
cluster-bootstrap interval, resampling units within tasks.

A ceiling-adjusted version (score divided by the round-trip ceiling) is reported alongside.

**Ranks** are given with bootstrap intervals. Models whose intervals overlap are not separated.

**Confirmatory (Holm across two, familywise 0.05; draws averaged within unit first; invalid = 0):**

- **H1 (across labs, T1).** At least two non-Google T1 models reach at least 80% of NB3's mean primary score on at least three of the six drawn tasks. Comparisons are paired per unit, with cluster bootstrap intervals.
- **H2 (emergence).** The mean paired difference T1 − T0, pooled over the five labs and six tasks, is greater than 0. It uses a cluster bootstrap over units with lab as a fixed effect.

  **Sensitivity analyses:**
  - without OpenAI;
  - with valid outputs only;
  - by lab and by task.

**Descriptive:**
- every model × task, with its interval and ceiling;
- score against release date;
- invalid rate by type;
- shift-corrected score;
- invented structure;
- trait bias (counts, areas);
- draw-to-draw variation;
- comparison with specialist models on matching splits (PRMI, anatomy, veins; ALED with caveats).

## 8. How the paper reports it

Working title: *Image generators have only just learned to segment plants: a benchmark with two
time points*

**Main text**

| Section | Content |
|---|---|
| Introduction | The bitter-lesson argument; the first paper's result for NB3; two open questions: is it one model or general, and is it new? The benchmark as the way to keep answering. |
| Benchmark | Tasks, sampling, frozen protocol, the scoring safeguards (ceiling, validity, centred resizing), and the time points. Short; details in Methods. |
| Result 1: current generation | Leaderboard and task profile. H1. Where other labs match or beat NB3. |
| Result 2: emergence | T0 → T1 for every lab. H2. What the T0 failures look like. |
| Result 3: what still goes wrong | Thin structures, invented roots, misalignment, trait bias, and specialist comparison where it is fair. |
| Discussion | What eighteen months changed; what a plant scientist can use now; limits. Then the recommendations in section 9: generalists vs specialists, annotation pipelines, agentic workflows, requests to model developers, and how to contribute images. |
| Methods | Everything needed to rerun round 1. |

**Figures**

1. **Benchmark overview.** The seven tasks (one input with its reference each), the pipeline (prompt → model → decode → score, with the validity check and ceiling), and the time line of models by release date.
2. **Current-generation leaderboard.** A model × task heat map of mean score, each cell with its interval, the ceiling marked, and the headline score with its interval on the side.
3. **Emergence.** A slope chart per lab from T0 to T1 on the headline score, with lines at each model's release date. Small panels by task below.
4. **What changed, by eye.** One image per task (rows); T0 and T1 for each lab (columns). This extends the pilot figure.
5. **How models fail.** Stacked bars of invalid types per model (refusal, photo edit, blank, invented scene), with misalignment and invented-structure rates beside them.

**Tables**

1. Tasks: source, unit, n, metric, trait, ceiling.
2. Models: lab, version, release date, time point, endpoint, settings, cost per image.
3. Leaderboard: headline and per-task scores with intervals, and the invalid rate.

**Supplement**

- **S1:** pipeline checks (round-trip ceiling, resize fix, PNG vs JPEG, validity rule calibration, reproduction of the first paper's scores).
- **S2:** prompt templates, the prompt-development log, and the first paper's prompt interventions (awn class, merged lesion colours, tighter rosette crop, tiling, contrast bands for veins, wall maps for cells, transparent background giving PNG). This is the evidence base for the agentic recommendations.
- **S3:** pilot results (7-image screen of all models, including in-between versions, NB2.1 and GPT Flare).
- **S4:** per-image scores and links to every archived output.
- **S5:** veins, as a descriptive set.
- **S6:** sensitivity analyses for H1 and H2.
- **S7:** a summary of the first paper and how this study builds on it.

**Reporting rules:**
- Every number in the text has an interval.
- Every model's invalid rate is shown next to its score.
- No result is dropped. Any deviation from this design is listed in a table.

## 9. Recommendations (planned Discussion content)

The Discussion closes with recommendations. Each is stated as what a future study would need to do,
so that the paper is useful beyond its own numbers.

### 9.1 Making conclusive statements about generalists and specialists

This paper compares with specialists only where the test split matches, and only descriptively. A
conclusive comparison needs:

1. **The same images.** Run the specialist on exactly the images the generalists see, from the specialist's own test split, rather than quoting a published mean over a different sample. Use released weights, or retrain with the published recipe.
2. **More than one specialist.** At least one current strong baseline per task (for example nnU-Net or a fine-tuned foundation segmenter) alongside the published model, so the comparison is not against a weak baseline.
3. **Whole splits, or a large random sample, for the headline comparison.** Use the cheaper routes for the generalist (for example NB3 through OpenRouter at ~$0.04 per image).
4. **A margin stated in advance.** For example, non-inferiority within 0.05 IoU or within a stated trait error. Report the paired difference with its interval, not two separate means.
5. **Trait agreement, not only pixels:**
   - Bland–Altman bias and limits for counts, areas, lengths and density;
   - checks for invented structure.
6. **Matched effort.** The fairer question is how many labelled images a generalist is worth. Train the specialist on 0, 10, 50, 200 and all labels, and find where its learning curve crosses the generalist.
7. **Contamination control.** Unpublished images contributed by other laboratories, which no model could have trained on.
8. **Cost and time** per image for both, including the specialist's training and annotation.

### 9.2 Generalists inside annotation pipelines

The most likely near-term use is drafting labels, not replacing specialists. A pipeline:

1. **Draft.** The generalist produces a label map, using two draws or two models where affordable.
2. **Check automatically:**
   - the validity rule (photo, blank, refusal);
   - the alignment shift;
   - the palette share;
   - connectivity and component counts for networks;
   - disagreement between draws or models, as a map of uncertainty.
3. **Correct.** An expert corrects what changes the trait (a missing vein link, a merged leaf, an invented root), guided by the uncertainty map, not every pixel.
4. **Train.** A local specialist is trained on the corrected labels (RootPainter-style), and that specialist does the high-throughput measurement.
5. **Measure the benefit:**
   - correction time against annotation from scratch;
   - the accuracy of specialists trained on corrected drafts against fully manual labels.

The first paper measured only the quality of the drafts. Never use generated maps as references
without review: the newest models invent roots.

### 9.3 Agentic reasoning and analysis

Single-call results are a lower bound. In the first paper, changes chosen after looking at failures
improved most hard cases (S2):
- giving awns their own colour raised wheat-head IoU from 0.46 to 0.65;
- merging lesion colours raised lesion IoU from 0.39 to 0.48;
- a tighter rosette crop raised SBD from 0.71 to 0.79;
- contrast bands for veins raised vein IoU from 0.42 to 0.52;
- wall maps for cells raised F1 from 0.56 to 0.84.

The largest gain came from analysing the output format. Asking for a transparent background made
the model return PNG, which was worth +0.10 vein IoU, and the cause was traced to JPEG chroma
subsampling (S1).

An agent could do this systematically:
1. inspect the output with the automatic checks above;
2. diagnose the failure (thin structure lost, misaligned, merged instances, wrong representation);
3. choose a change (crop or tile, an extra class, walls instead of fills, higher resolution, a different format);
4. re-request, then stitch and score.

To count as evidence, an agentic method must be:
- a fixed procedure frozen before testing, developed only on development units;
- unable to see references at test time;
- run with a stated budget of calls;
- compared with the single-call result on the same images, with every step logged.

Future rounds can run an **agentic track** beside the single-call track, reporting score, calls and
cost.

### 9.4 Requests to model developers

Small changes to how image models return outputs would make them far more useful for scientific
segmentation:

1. **Lossless output.** Offer PNG, or at least JPEG with full-resolution colour (4:4:4). In our test, standard 4:2:0 JPEG cut recall on 1–2 px veins from 0.72 to 0.53.
2. **Exact, flat colours.** A "label mode" that draws the requested RGB values exactly, with no anti-aliasing, gradients, shading or texture at boundaries. Ideally it returns class indices directly as a single-channel image, with instance IDs for instance tasks.
3. **Pixel alignment.** Keep the geometry of the input: no recomposition, cropping, shifting or reframing. GPT Image 2 drew correct roots shifted by about 37 px.
4. **Native resolution.** Return outputs at the input size or an exact multiple, and support large inputs without silent downscaling.
5. **No invented content.** An option to forbid adding structures that are not in the image, and to mark uncertain regions as unknown rather than inventing them.
6. **Reproducibility:**
   - fixed seeds;
   - immutable version identifiers;
   - the ability to turn off prompt rewriting, and to see the prompt actually used;
   - per-call metadata (version, seed, size, cost).
7. **Stable access for research:**
   - published deprecation dates;
   - archived access to retired versions, so benchmarks can be re-scored. GPT Image 1 was shut down within months of its successors.
8. **Training-data transparency** about public benchmark datasets, so contamination can be judged.

### 9.4b Task-specific modes and the value of more choices (include if NB3 leads)

Include this subsection if the results show NB3 ahead. Some developers now offer modes built for
perception alongside the general model. Google released two with NB3:
- `segment` returns each named object as a transparent PNG at its original position;
- `dense-perception` returns a lossless PNG instance map, aligned pixel for pixel with the input, with flat colours for one target category.

These already meet several of the requests in 9.4. We kept to the general models because every lab
offers one, the same prompts can be used for each, and they are what most users reach. A lead for NB3
therefore says nothing about these modes, and they may do better still.

The point for developers: give users more choices of how a perception output is returned, not just a
general image edit. The options are:
- a label or instance mode;
- per-class masks;
- lossless output;
- guaranteed alignment.

Each lowers the barrier for scientific use. The point for the benchmark: a later round could add a
**task-specific track** next to the single-call and agentic tracks, reporting each lab's best
available mode.

### 9.5 Contributing to the benchmark

The paper repeats the first paper's call for unpublished annotated images. Each contribution needs:
- the plant, tube or specimen identifier;
- the imaging date;
- the annotation protocol.

A few images from many laboratories test generalisation better than many images from one, and form
the hidden set from round 2.

## 10. Pipeline status before the freeze

| Item | Status |
|---|---|
| Centred resizing as a switch; legacy scores reproduce (125/125) | done |
| PNG output for every model that allows it; one-call test of NB3 through OpenRouter | partly done: OpenRouter's `/api/v1/images` route returns PNG with `output_format: png` (Qwen Image 3 tested, $0.033). GPT, Seedream, FLUX, Qwen, MAI, Grok, Muse, MiniMax and HY need this route; NB1 and NB3 use chat completions. The format test for the rest is blocked by the platform key's $20 spending limit. |
| Validity rule (texture and flat colours), calibrated and checked on pilot outputs | to do |
| Fixed seeds per draw; cache keyed by request and draw | to do |
| Output-size rule for images larger than the output grid | to do |
| Image-only anatomy crop | to do |
| Shift-corrected score and invented-structure measure | to do |
| Cells: check that the contributor spread allows n = 20 | to do |
| Analysis code for the headline score, H1, H2 and the figures, run on simulated data | to do |

## 11. Before the first call (pre-registration)

1. `selection_v1.0.json` with units, seeds, reserves and checksums.
2. Frozen templates, decoders, validity rule and metrics, with tests passing.
3. Model manifest: endpoints, settings, seeds, freeze date, retry rule, spending cap of $110.
4. Analysis code, run once on simulated outputs. Tag the repository and archive the protocol with a date.

## 12. Open decisions

1. Anatomy crop: centre crop or thresholded section.
2. ~~Whether to add the zoom test~~: replaced by the mechanism addendum (`docs/prereg-mechanism-v1.0-draft.md`): zoom and separability manipulations in all 10 studies, about $94.
3. Hidden contributed set: start in round 2 (recommended) or wait.

## Appendix: pilot of more labs via OpenRouter (2026-12-17)

Same 7 median cases and prompts, one draw each, through OpenRouter `/api/v1/images` with `output_format: png`.
Scores are relative to NB3, whose outputs here are the JPEG files from the first paper.

| Model | Lab | Mean vs NB3 | $/image | Format |
|---|---|---|---|---|
| Muse Image 2 (16 Dec 2026) | Meta | 0.96 | 0.010 | PNG |
| MiniMax H3 | MiniMax | 0.90 | 0.028 | PNG |
| HY-Image 3.5 (preview) | Tencent | 0.80 | 0.024 | PNG |
| MAI-Image 2.7 | Microsoft | 0.64 | 0.041 | PNG |
| Grok Imagine Image 2.0 | xAI | 0.52 | 0.073 | PNG and JPEG mixed, despite the PNG request |

- **Muse Image 2** is the only model besides NB3 that segments soil roots (0.57 against NB3's 0.54).
- **Palette share on wheat** is only 40–50% for Muse, MiniMax and HY, so the output-validity rule matters for them.
- **On this route,** the GPT, Seedream and FLUX models, and NB1 through chat completions, all returned PNG. Costs per image: NB1 $0.039, GPT 2.6 Sunburst $0.056, GPT 2 $0.20, Seedream 5.5 $0.028.
- **Settings some models reject:**
  - FLUX 3.1: `seed` and `background`;
  - Grok: `quality`.

  These are dropped for those models only, and recorded.
- **Decision pending:** whether to add Meta and MiniMax (and Tencent) to Experiment 1 as current-generation models. They have no earlier versions available, so they would not join Experiment 2. Cost is about $2–5 each at n = 20.

### NB3 output format test on OpenRouter (2026-12-17)

| Route | Format returned | Vein IoU (C_1_8_1_bot) | Root IoU (prmi_05_peanut) | $/image |
|---|---|---|---|---|
| OpenRouter `/api/v1/images`, `output_format: png`, opaque | JPEG q100, 4:2:0 (PNG request ignored) | 0.509 | 0.498 | 0.070 (veins), 0.045 (roots) |
| OpenRouter `/api/v1/images`, `background: transparent` | PNG RGBA | 0.559 | – | 0.130 |
| fal `google/nano-banana-3/edit`, `output_format: png` (earlier test) | PNG | 0.545 | – | 0.076 (veins) |
| First paper (OpenRouter chat, JPEG) | JPEG q100, 4:2:0 | 0.475 | 0.536 | 0.041 average |

**Recommendation for NB3 (needs author approval): run it through fal with `output_format: png`.**
- That route keeps the opaque-black protocol shared by every model and gives lossless output.
- It is cheaper than the transparent route on OpenRouter.
- OpenRouter's opaque route still returns 4:2:0 JPEG, which loses thin structure.

Cost at n = 20: about $13 for NB3 (168 calls at $0.076 or less).

## Proposed changes (2026-12-17, awaiting decisions)

### Staged sample: draw 20, run 10 first

- For every task, draw 20 units now, with the existing rules and seed, and put them in a random order recorded in `selection_v1.0.json`.
- **Stage 1** runs units 1–10 for every model. **Stage 2**, if run, adds units 11–20. Nothing outside the pre-drawn 20 is ever used.
- **The rule for running stage 2 is set before stage 1 and does not depend on which direction results go.** Run stage 2 if:
  - any primary interval (H1 per task, or H2 pooled) is wider than ±0.10;
  - or reviewers ask for it.

  The paper reports which stage produced each number, and that the design was staged.
- **Why this is defensible:** the final sample is fixed before any result, so the stopping decision cannot change which images are scored, only how many. A rule based on precision (interval width), not on p-values, avoids most of the problem with optional stopping.

### Three new image sets (proposed)

| Set | Source | What it is | Units | Built-in specialist | Issues to check |
|---|---|---|---|---|---|
| Leaf veins (replaces Populus) | LeafVeinCNN, Xu et al. 2020, Zenodo 4008614, CC-BY 4.0 | Cleared leaves of tropical trees from GEM plots in 11 sites. Each leaf has a hand-traced vein network in a ~600 × 600 px square region (`seg` inside `roi`). | Tree × canopy position; ~44 leaves per site, ~500 in all | Yes: the CNN predictions (`cnn`) for the same leaves | Download size about 1–1.6 GB per site; find the paper's test leaves; send the region crop only |
| Fungal colonies (author's data) | MicroVision-MV003, ORNL (`~/fungal_nitrogen_images_ORNL_2026.zip`) | Two strains (FG, LE) × three nitrogen levels × 5 replicate plates, imaged daily for 12 days, overhead and transmission | 30 plates (one image per plate) | Yes: U-Net predictions (`predicted_masks`) | Reference masks are 2656 × 3984 while the images are 1504 × 1504 crops, so the mapping between them must be found; masks look inverted; is it published or unpublished? |
| Third set (to choose) | e.g. DeepBacs (bacteria, Zenodo, masks) or a plant–microbe set | Microbial microscopy, instance masks | Depends on the set | Some include StarDist or U-Net models | To be screened |

**Veins:** Populus moves to the supplement as a descriptive set.

### Sampling principle: use known factors to maximise diversity (all sets)

Where a dataset records genotype, species, treatment, site, date or instrument, the draw should
cover those factors deliberately, not leave them to chance:

1. **Stratify on the recorded factors first:** one unit from each factor combination (for example, strain × nitrogen level). Then add replicates within cells, spread evenly, until the target n is reached.
2. **Still one image per independent unit** (plate, plant, tube, tree), with the image within the unit chosen at random. Spread time points (for example, early, middle and late growth) across units.
3. **Record each image's factor levels** in `selection_v1.0.json`, so results can be broken down by genotype or treatment, and trait errors checked for bias by treatment.
4. **This is the part of the design most likely to decide whether the paper is defensible.** It gets a dedicated review before the freeze: an independent review by other models plus the author, dataset by dataset.

**Fungal plates (MicroVision-MV003, Zenodo 18611664, CC-BY 4.0, published 2026-02-11, not in a paper):**
- *Fusarium graminearum* (FG) and *Linnemannia elongata* (LE) × N-1, N-10, N-100 gives 6 cells, each with 5 replicate plates imaged daily for 12 days.
- Stage 1 (10 plates): one plate from each of the 6 cells, plus 4 replicates spread over the cells.
- Stage 2 brings the total to 20.
- The day for each plate is drawn at random within early, middle and late growth, balanced across cells.
- Open: map the 2656 × 3984 reference masks onto the 1504 × 1504 images, check whether the masks are inverted, and choose the imaging mode (overhead or transmission; the U-Net predictions are for transmission).

### Candidate microbial and plant–microbe sets (screened 2026-12-17)

| Candidate | What it is | Labels | Size | Notes |
|---|---|---|---|---|
| AMFinder training data (Evangelisti et al. 2021, Zenodo 5118948, CC-BY 4.0) | Ink-stained *N. benthamiana* roots colonised by arbuscular mycorrhizal fungi | Tile-level classes: colonised, not colonised, background (CNN1); arbuscules, vesicles, hyphae, hyphopodia (CNN2) | ~90 large images (17–280 MB JPEG) | Plant colonisation, scored as a tile-grid map, not pixel masks. AMFinder (U-Net-style CNNs, GUI) is the built-in specialist. |
| MyceliumSeg (Sci. Data 2025, Zenodo 15224240) | Mycelium hyphae on plates, 4 species, several culture conditions, full growth cycle | Pixel masks with precise edges | ~20,000 images, 56.5 GB | The hyphae task, with species and condition factors. Needs selective download. |
| Bacterial colony segmentation (MIPRO, Zenodo 20178469) | Agar plates, 8 bacterial strains | Manual masks verified by a microbiologist | 111 images | A CFU or colony task. Alternatives: MicrobIA haemolysis (235 masks), AGAR (boxes, good for counts only). |
| Smartphone inhibition-zone repo (GitHub) | Disk-diffusion plates | YOLO-seg polygons | 78 photos from 31 plates | Small community set. SIRscan (Dryad, 225 plates) has zone diameters only (an AI-measured trait, no masks). No public spot-on-lawn set was found. |
| DeepBacs (Zenodo) | Bacterial cells, microscopy | Instance masks | Tens of images per species | A cell-counting task, overlaps with epidermal cells. |

### NB3 examples on the candidate new sets (2026-12-17, exploratory)

`scripts/22_new_sets_examples.py`: 3 images per set, chosen by hand to span factors. NB3 on fal with
PNG output, one draw each, centred resizing, first-draft prompts. Results are in
`output/new_sets/results.json` and `examples_grid.png`. Total cost $1.09.

| Set | NB3 | Built-in specialist on the same images | Comment |
|---|---|---|---|
| Fungal plates (MV003, transmission) | IoU 0.93, 0.90, 0.93 | U-Net 0.94, 0.96, 0.88 | Matches the specialist. Masks map with a fixed crop offset of (1188, 684). |
| Bacterial colonies (MIPRO test) | colony IoU 0.88, 0.93, 0.95; 4-class mIoU 0.82–0.96 | none released | Merged colonies, the dish rim and small colonies are handled well. |
| MyceliumSeg | IoU 0.98, 0.97, 0.96 | (paper reports U-Net etc. >0.84 accuracy) | Too easy at IoU, with a dark background and one colony. Use boundary F1 if kept. |
| AMFinder roots (tile labels) | colonised-tile F1 0.83, 0.57, 0.47; root-tile F1 0.71–0.77 | AMFinder predictions are in the zip, not yet scored | NB3 marks fungal structures as red specks inside green roots, so majority voting per tile under-calls colonisation. The tile rule (a share threshold) must be set in advance, not tuned on these. |
| LeafVeinCNN | vein IoU in the traced region 0.53, 0.89, 0.72 | CNN 0.75, 0.86, 0.79 | Close to the specialist; above it on one leaf. Extra error comes from drawing veins too thick and from invented veinlet tips. Check whether these leaves were in the CNN's training set. |

**Reading:**
- The microbial plate tasks (fungal colonies, bacterial colonies, mycelium) are easy for NB3, at the level of the specialist. That is a useful positive result but leaves little room to separate models. Boundary F1 and trait error (colony area, count) should be primary there.
- The AMF colonisation and vein sets are harder and more discriminating.

### Field and UAV candidates downloaded (2026-12-17)

In `data/raw/new_sets/stover/` and `data/raw/new_sets/hf/`. Not yet run through any model. Sample views:
`output/new_sets/stover_peek.png`, `output/new_sets/hf_peek.png`.

| Set | What | Labels | Units and factors | Specialist | Verdict |
|---|---|---|---|---|---|
| **Stover v1** (K-State, Agronomy J. 2026, CC BY) | 5,000 handheld downward photos of 1 m² of field, 1024 px | Pixel: soil / green canopy / residue. Labels revised 10 Dec 2026. | No crop, site or date metadata; EXIF stripped. Independence unknown, so ask the authors for site and date. | U-Net v1.0 (ONNX, public), test mIoU 0.943; the test split list is not published | **Strong.** Residue vs soil is a real colour and texture problem, the data is new (low contamination risk) and has a specialist. Ask the authors for the test IDs and per-image site, date and crop. |
| **PhenoBench** (AgML HF copy) | UAV images of sugar beet field, 1024 px | Pixel: soil / crop / weed / partial plants, plus leaf instances in the original | Date and plot in the file name. 1 of 13 shards checked: 1 date, 8 plots. | Public benchmark baselines; the official test labels are hidden, so use val | **Strong** for crop-vs-weed from the air. Small targets. |
| **VegAnn** (Sci. Data 2023) | 3,775 multi-crop images, 512 px, many systems including UAV and handheld | Pixel: vegetation / background | The original Zenodo zip has a CSV of species, system, orientation and site; the HF copy dropped it | Published baselines | **Strong** for vegetation cover across 26 crops. Use the Zenodo copy for the metadata. Older (2023), so a higher contamination risk. |
| UAV-SaSeg Spartina (2026) | 358 UAV tiles, 1024 px, one tidal flat | Binary, coarse polygons | Tiles from one orthomosaic, so close to 1 independent unit | Paper models | Weak: coarse outline masks, one site. |
| Woody plant encroachment (2025) | 2,124 UAV tiles of 256 px, 10 plots | 3 shrub species + background | 10 plots | Paper models | Weak: tiles too small and blurry; the species classes need expert eyes. |
| Sorghum panicles / wheat spikes / corn ears (2026, 22 GB) | 9,523 smartphone field images, 4032 × 3024 | Binary organ mask (SAM2 + manual correction) | Date, genotype group and individual in the file name | none | Possible organ task with genotype factors. The masks are model-assisted. Only 1 of 44 shards was downloaded. |

The HF copy of Stover is gated (login and accepting terms). The identical GitHub release is open and was used here.

### VegAnn in detail (2026-12-17)

- **Source:** the original Zenodo copy (record 7636408) is in `data/raw/new_sets/vegann/`. It has 3,775 images of 512 px, binary masks (0/255) and `VegAnn_dataset.csv`.
- **Factors in the CSV:**
  - System: handheld 1437, DHP 948, IoT 570, phone 541, phenomobile 225, UAV only 13.
  - Orientation: nadir, 45° or DHP.
  - 26 species, with wheat 1291 and mixed 708.
  - Owner (8 groups), latitude and longitude (220 sites), date (2015–2021).
  - Five predefined train / validation / test splits.
- **Units:** split 1 has a test set of 486 images from 91 sites and 110 site-date units, so 20 independent units is easy.
- **Stratified draw:** one image per site-date unit, round-robin over species × system, seed 20261217. It gave 17 species and 4 systems from 5 owners. Saved as `output/new_sets/vegann_draw20.json` and `.png`.
- **Not really a UAV set:** only 13 images come from UAVs.
- **Label rule to resolve before prompting:**
  - Senescent and dry plant material counts as vegetation: a NEON grassland image of brown straw is labelled almost entirely as plant, and maize tassels are labelled.
  - Detached litter and residue on the soil look mostly unlabelled.
  - The prompt must state this definition ("all standing plant material, green or dry; not soil, stones or loose litter"). Otherwise models will be scored against a rule they were not told.
  - Check the paper's annotation guide for the exact definition.
- **Overlap with Stover:** both are cover tasks. VegAnn covers breadth (many crops, cameras and sites). Stover covers the residue-vs-soil distinction. Take one, or both if the plant-cover tasks are under-represented.

### More UAV candidates (2026-12-17)

**Downloaded: Soybean Canopy Segmentation (SCS)** (Zenodo 22233849, 8 Dec 2026, CC BY), in `data/raw/new_sets/scs/`. Sample view: `output/new_sets/scs_peek.png`.

- **Contents:** 1,200 plot images clipped from UAV orthomosaics of Arkansas soybean breeding trials, with binary masks (soybean canopy = 255).
- **Groups:** vegetative 447, reproductive 425, weed-infested 170, self-shadowed 158.
- **Split:** a defined test split of 180 plots (VS 74, RS 63, WI 21, SHD 22). The 360 counted earlier was image plus mask files. Splits are a random draw over all plots, not split by trial.
- **For:**
  - Plots of a breeding trial are natural independent units (one genotype each).
  - The four condition groups are ready-made strata.
  - Very new, so a low contamination risk.
  - In the weed-infested group, **weeds are not labelled**, so it is a real crop-vs-weed test from the air.
- **Against:**
  - Images are small (about 300 × 600 px) and rotated, with black corners.
  - Masks are somewhat generous blobs around the rows rather than leaf-exact.
  - No genotype, trial or date per plot in the file names, so ask the authors whether plots in the test split come from different trials and dates.
  - Vegetative plots on bare soil are probably easy.

**Checked, not downloaded:**

| Set | Status |
|---|---|
| WeedsGalore (maize, multispectral + RGB, 2025) | Data at github.com/GFZ/weedsgalore; maize + 4 weed classes, semantic and instance, several dates, 2.5 mm GSD. Worth getting. |
| PhenoBench (sugar beet) | Already have 1 of 13 shards. The full set is about 5.7 GB. Crop / weed / partial plus leaf instances. |
| Tobacco crop-weed UAV (Zenodo 17350352, 2025) | 840 tiles of 256 px, 3 classes, two-expert labels, defined test split. Tiles too small. |
| Vineyard groundcover (Zenodo 17701564, 2025) | 24 large images, 9 botanist-labelled classes (plant families). Too few units, but a hard task. |
| Urban garden ground cover (Zenodo 18757882, 2026) | 24 orthomosaics from 5 gardens, 8 classes; the authors say the masks are not validated pixel by pixel. |
| Maize water stress and rust (Zenodo 20332029, 2026) | Multispectral patches with 5 classes. Stress classes are not visible in RGB alone, so it does not fit. |
| BAWSeg barley weeds | IEEE DataPort; subscription needed. |
| LeafInst poplar leaves (arXiv 2603.03616) | No public data statement found. |
| Cabbage UAV instance set (2024) | 458 images in COCO format; an older candidate for counting plants. |

**Recommendation for a UAV task:** SCS (one plot per genotype, condition strata, new) as the primary choice, with PhenoBench or WeedsGalore as the crop-vs-weed alternative with finer labels.

### PhenoBench and WeedsGalore in detail (2026-12-17)

Downloaded from the official sources to `data/raw/new_sets/phenobench/` (v1.1.0, 7.6 GB, md5 checked) and
`data/raw/new_sets/weedsgalore/` (dataset 0.4 GB plus the authors' DeepLabv3+ checkpoints). Sample view:
`output/new_sets/wg_pb_peek.png`.

| | PhenoBench | WeedsGalore |
|---|---|---|
| Crop, place | Sugar beet, one field (Bonn), 2020 | Maize, one field (Germany), 2023 |
| Images | 1024 px RGB crops; train 1407, val 772, test 693 (test labels hidden) | 600 px crops; 156 total (train 104, val 26, test 26); 5 bands stored as separate PNGs (R, G, B, RE, NIR) |
| Labels | soil / crop / weed / partial crop / partial weed, plus plant and leaf instances and visibility | soil / maize / 4 weed species (semantic and instance) |
| Dates | 3 (05-15, 05-26, 06-05) | 4 (05-25 to 06-15) |
| **Independent units** | **Weak.** The file-name suffix is the source UAV frame: val has only **12 source frames** (3 dates) and train 21, each cut into 33–88 overlapping crops. | **Weak.** 144 tile positions in one field; 12 positions repeat across dates. Test is only 26 tiles. |
| Difficulty | Crop is easy. Weeds are 0.1–1.5% of pixels and very small, and the "partial" classes are a definitional trap. | Seedling maize plus tiny weeds; weeds make up most of the plant pixels. Species-level weed classes are very hard. |
| Specialist | Public baselines (val) | DeepLabv3+ checkpoints for RGB and MSI, test split defined |
| Licence | CC BY-SA 4.0 | CC BY 4.0 |

**Reading:**
- Both are excellent as labels but weak as samples: each is one field, a few dates and few source frames. 20 images would be about 12 frames × 3 dates (PhenoBench) or 26 tiles of one field (WeedsGalore). Report them as "one field" tasks, or sample one crop per source frame and accept n ≈ 12–33.
- For a crop-vs-weed task, collapse the classes to crop / weed / soil. Merge the partial classes into crop and weed. Do not ask for weed species.
- WeedsGalore gives a matched specialist (its RGB checkpoint) on a defined test split. That is the stronger comparison, although it covers only 26 tiles.
- SCS (many plots from breeding trials) remains the better sample for independence. PhenoBench and WeedsGalore are better for the precision of crop-vs-weed labels.

### SCS chosen as the UAV task: 10-lab examples (2026-12-18)

`scripts/23_scs_examples.py`.
- **Cases:** 2 test-split plots per condition, drawn with seed 20261218.
- **Models:** the newest from each lab, one draw each.
- **Input:** upscaled to a 1024 px long side and padded to 16:9.
- **Prompt:** soybean canopy green; soil, weeds, shadow and corners black.
- **Outputs:** `output/new_sets/scs/results.json` and `examples_grid.png`.
- **Cost:** about $2.66 ($1.70 fal, $0.97 OpenRouter).

| Model | Mean IoU (8 plots) | Model | Mean IoU |
|---|---|---|---|
| NB3 | 0.82 | HY 3.5 | 0.76 |
| MiniMax H3 | 0.79 | Muse 2 | 0.74 |
| GPT 2.6S | 0.77 | Seedream 5.5 | 0.68 |
| Qwen 3 | 0.68 | MAI 2.7 | 0.64 |
| Grok 2.0 | 0.61 | FLUX 3.1 | 0.52 |

**Observations:**
- **Weed-infested and self-shadowed plots separate the models;** vegetative plots on bare soil do not (most models 0.83–0.90). Weeds between rows are sometimes painted as crop (Qwen on WI_141, IoU 0.28).
- **Gross failures:**
  - Grok painted the whole SHD_061 plot green (0.17).
  - Muse and HY filled the inter-row soil on SHD_007 (0.25 and 0.30).
  - Muse painted a full-height band on RS_249.

  These are failures to follow the prompt, not boundary error.
- **Speckled holes come mostly from output format, not from the reference** (checked on the raw outputs, `output/new_sets/scs/raw_outputs.png`):
  - Seedream and FLUX keep the photographic leaf texture inside the rows instead of flat green. Their dark leaf pixels decode to black, which leaves speckled holes.
  - Muse and FLUX use a darker green.
  - The SCS envelope masks (gaps between leaves included) add a smaller share.
  - Pre-specify the response: keep nearest-palette decoding and report the palette and validity checks, plus a supplementary "any green-dominant pixel" decode. Do not tune the rule on these results.
  - For the envelope part, either say in the prompt "fill the whole canopy of each row, including small gaps between leaves", or report boundary F1 or canopy-cover error alongside IoU.
- The ranking is broadly like the plant tasks, with NB3 ahead and MiniMax, GPT and HY close.

**SCS provenance (from the Zenodo record, 2026-12-18):**
- **Source:** "multiple soybean breeding trials" of the Arkansas Soybean Breeding Program (University of Arkansas).
- **Not in the release:** the number of trials, locations, years, flight dates, genotypes and ground resolution are not given, and there is no per-plot metadata.
- **Companion paper:** "Zero-Shot Agricultural Segmentation with SAM 3: Evaluating Performance Across Crops, Canopies, and Field Conditions" (Computers and Electronics in Agriculture, accepted). The linked code repository (github.com/pspawar71/AgriSAM3) is not public yet.
- **Consequences:**
  - Independence and stratification beyond the 4 condition groups cannot be checked from the release.
  - Plots from one trial and one flight share soil, light and camera, so they are not fully independent even if the genotypes differ.
  - Ask the authors for a per-plot table: trial, location, year, flight date, genotype, range/row and GSD.
  - The paper's SAM 3 scores give a published zero-shot baseline on the same test split.

### Maize and switchgrass search (2026-12-18)

- **Switchgrass:** no public image set with segmentation masks found. The switchgrass UAV studies (biomass and lignin indices; the ORNL/OSTI "Sustainability Trait Modeling" dataset 1862866) release traits, not masks. PRMI has switchgrass minirhizotron roots only. If switchgrass is wanted, it would have to be contributed images, for example from ORNL field trials, annotated by us.
- **Maize, downloaded: MaizeMask v1.0** (Zenodo 23058644, 1 Oct 2026, CC BY), in `data/raw/new_sets/maizemask/`. Sample view: `output/new_sets/maizemask_peek.png`.
  - **Contents:** 332 UAV RGB tiles of 640 px from **3 fields** (D1–D3), at 2 flight heights (5 m and 10 m), cut from **82 source images** in 29 spatial groups.
  - **Labels:** COCO masks, leaf-exact, for maize plants (instances; `maize-u` marks ambiguous or edge fragments) and weed-cover regions.
  - **Splits:** leave-one-field-out (the primary protocol) and a spatially guarded split.
  - **For:** new, careful masks, field / height / source metadata, and seedling maize with fine leaves (a harder boundary task than SCS).
  - **Against:**
    - Only 3 fields; no genotype, date or coordinates (deliberately anonymised).
    - Weeds are sparse (0–3% of pixels), and weedy ground cover in D1 appears only partly labelled. Use **maize vs everything else** as the task, not a weed class.
  - **Sampling:** about 7 per field, at most one tile per source image, balanced over heights. Units are 82 source images nested in 3 fields, so report results as "3 fields".
- **Other maize found, not suitable:**
  - UAV water stress and rust (multispectral classes).
  - The INRAE synthetic crop-weed set (synthetic).
  - The Minnesota 501-inbred canopy-cover UAV data: DRUM has DEMs and traits, with no released masks found.
  - The Nebraska maize-diversity-panel UAV data on CyVerse: masks are automatic (thresholded).
  - EgoMaize: ground-level, not UAV.

## New sets on the width × contrast quadrant (2026-12-18)

Screen: `scripts/24_screen_new_sets.py` → `output/analysis/new_sets_quadrant_screen.csv`. Same measures as the earlier screens (median 2×EDT width at an assumed 1024 px output; OpenCV-Lab distance to a 21 px ring; cut-offs 15 px and 38, exploratory). Seeded sample of 40 images per set (seed 20261218), no model calls. Q1 large/high, Q2 large/low, Q3 fine/high, Q4 fine/low.

| Set | n | Q1 | Q2 | Q3 | Q4 | skip | width median | contrast median |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| SCS soybean (UAV) | 40 | 14 | 19 | 3 | 4 | 0 | 26.4 | 36.6 |
| MaizeMask maize (UAV) | 40 | 3 | 2 | 6 | 29 | 0 | 11.5 | 25.1 |
| WeedsGalore maize (UAV) | 40 | 0 | 0 | 0 | 39 | 1 | 6.8 | 22.4 |
| WeedsGalore weeds (UAV) | 40 | 0 | 1 | 0 | 39 | 0 | 4.8 | 17.4 |
| PhenoBench sugar beet | 40 | 12 | 9 | 2 | 17 | 0 | 15.7 | 31.7 |
| PhenoBench weeds | 40 | 0 | 0 | 17 | 21 | 2 | 4.0 | 34.1 |
| Stover canopy | 40 | 2 | 1 | 11 | 10 | 16 (no canopy) | 4.0 | 41.3 |
| Stover residue | 40 | 7 | 13 | 13 | 5 | 2 | 16.4 | 44.0 |
| VegAnn vegetation | 40 | 29 | 7 | 2 | 1 | 1 | 53.4 | 60.6 |
| ORNL fungal colony | 40 | 4 | 36 | 0 | 0 | 0 | 199.0 | 24.1 |
| MIPRO bacterial colonies | 40 | 0 | 26 | 0 | 10 | 4 | 21.3 | 11.9 |
| MyceliumSeg hyphae (mask = colony) | 40 | 39 | 1 | 0 | 0 | 0 | 111.0 | 78.8 |
| LeafVeinCNN veins | 3 | 0 | 0 | 3 | 0 | 0 | 8.8 | 81.3 |

Reading:
- The original 68-image benchmark had only 6 fine/high (Q3) images. The new sets that add Q3 are Stover residue (13/40) and canopy (11/40), PhenoBench weeds (17/40), MaizeMask (6/40) and LeafVeinCNN (3/3). Q4 (fine/low) is now well filled by MaizeMask and WeedsGalore.
- Fine in the field sets means **small objects** (seedlings, weed patches, residue fragments; median foreground 0.4–10 %), not thin filaments. Only LeafVeinCNN gives thin, high-contrast lines, the case the hypothesis was written about. So the field sets fill the cell but test a different kind of "fine"; report the object type with the quadrant.
- Independence of Q3 units is weak: PhenoBench is one field (3 dates); MaizeMask Q3 come from one field (D2), 4 of 6 near a threshold; Stover has no site/date grouping; LeafVeinCNN is 3 leaves.
- The microbial sets sit in large/low (Q2): fungal and bacterial colonies are big blobs on similar-coloured agar. MyceliumSeg masks cover the whole colony, not hyphae, so it is large/high.
- Widths assume a 1024 px output; SCS (≈616 px) and MaizeMask (640 px) are upscaled, so their widths in native pixels are smaller.

## Image-level metrics and what predicts score (2026-12-18)

Analysis moves from dataset quadrants to continuous per-image metrics. `scripts/25_image_metrics.py` → `output/analysis/image_metrics.csv` (533 images: 68 zero-shot benchmark images with NB3 scores, 8 SCS plots with mean IoU of 10 models, 457 unscored new-set images) and figures `output/figures/metrics_{pca_biplot,pairs,correlation,vs_score}.png`. Lengths are in output pixels.

Metrics:
- **Fineness and size:**
  - `thick_med` and `thick_p10`: local thickness (Hildebrand & Rüegsegger 1997), the diameter of the largest inscribed disc. Tested on strips of known width.
  - `comp_area_med`, `fg_pct`, and `perim_per_area` (boundary density).
- **Contrast between target and a 10 px ring around it:**
  - `de2000`: CIEDE2000 on true CIELAB, checked against Sharma et al. (2005).
  - `cnr_L` (ΔL\*/σ of the ring), `fisher` (separation along the mean-difference direction), `bhatt` (Bhattacharyya distance of Gaussian Lab fits; accounts for texture overlap), and `edge_ratio` (gradient at the boundary relative to elsewhere).
- **Whole image:** `rms_contrast`, `entropy_L`, `colorfulness` (Hasler–Süsstrunk), and `sharpness` (Laplacian variance at output scale).

Findings:
- **Old measures:** the old width ranks images the same way as local thickness (ρ 0.99), but it is about 2–3× smaller. The old 15 px cut-off corresponds to roughly 30–45 px of true thickness. The old OpenCV-Lab contrast tracks ΔE2000 (ρ 0.88).
- **Fineness and contrast are nearly independent** across images (ρ 0.06), so they can enter a model as separate predictors.
- **PCA:**
  - PC1 (37%): size and thickness against boundary density.
  - PC2 (20%): image texture (RMS contrast, entropy, sharpness).
  - Contrast measures load on PC3 and PC4.
  - Images cluster by dataset, so dataset must be a random effect, and associations should be read within sets.
- **Score association (exploratory; n = 8–10 per set, |ρ| ≳ 0.63 for p < 0.05):**
  - Pooled within-set ranks: `bhatt` +0.46, `perim_per_area` −0.43, `thick_p10` +0.39, `fisher` +0.38, `cnr_L` +0.29, `thick_med` +0.28, `de2000` +0.25.
  - Distribution separability and boundary density predict score better than a mean colour difference.
  - Which predictor matters depends on the set:
    - Contrast: wheat (cnr_L +0.87), root anatomy (+0.82), lesions (bhatt +0.95).
    - Thinness and boundary density: PRMI (perim −0.73), veins (thick_med +0.74), SCS (thick_p10 +0.93).
    - Arabidopsis is the odd one out (thick_med −0.81, instance task).
- **The real test is Experiment 1**, with 10 models × 20 images per task. Plan: a mixed model of score on standardised log-thickness, boundary density, a separability measure (bhatt or fisher) and ΔE2000, with random effects for task/dataset and image, and model × metric interactions. Pick 3–5 predictors in advance from this correlation structure, to avoid fishing among 15.

## Common scores and the within/between check (2026-12-18)

`scripts/26_common_scores.py` → `output/analysis/common_scores.csv`, `output/figures/within_between.png`. It rescored cached outputs offline (centred resampling). The images are the 68 benchmark NB3 zero-shot images plus 8 SCS plots, scored with nb3fal so the model family matches.

Scores:
- **`fg_iou`:** target-foreground IoU. It reproduces the published scores (ρ 0.95–1.00; the veins value is on the ROI crop).
- **`tol_f1`:** foreground F1 with a 3 output-px tolerance.
- **`bf`:** boundary F1 on label edges, 3 output px.

Slopes are per log10 unit of each metric. "Within" is the slope inside a dataset; "between" is the slope across dataset means.

| Score (sets) | Thickness: within / between | Separability (bhatt): within / between | Fisher: within / between |
|---|---|---|---|
| fg_iou (5 binary/semantic sets) | +0.19 / +0.14 | +0.37 / +0.36 | +0.22 / +0.42 |
| tol_f1 (same 5) | +0.06 / +0.04 | +0.25 / +0.22 | +0.15 / +0.26 |
| bf (all 8 sets) | −0.19 / +0.02 | +0.16 / +0.37 | +0.12 / +0.39 |

Findings:
- **Separability (Bhattacharyya) is the robust predictor.** It is positive under every score, and the within and between slopes agree for fg_iou and tol_f1. Cross-study comparison is supported for it.
- **The thinness effect is mostly misregistration.** With a 3 px tolerance the thickness slope falls by about 70% (0.19 → 0.06). Thin targets lose IoU mainly through small shifts, not missed structure. Report IoU and tolerant F1 together, and treat the gap between them as a measured quantity (registration penalty).
- **Boundary F1 is not a neutral common score.** For structures thinner than about twice the tolerance, both edges fall within tolerance, so it rewards thinness (within slope −0.19). It also scores large irregular blobs low (lesions bf 0.35 vs IoU 0.72). It cannot be the cross-task primary score.
- **No common score exists for instance and multi-class tasks.** Foreground IoU is near trivial for cells and rosettes. This is a further reason to keep those tasks out of the pooled analysis, or to analyse them separately.
- **Implications for the 100-image design:**
  - Primary score: target fg_iou plus tol_f1, binary or one-target tasks only.
  - Main predictor: separability (bhatt).
  - Thinness: tested as a registration effect (IoU − tol_f1). The zoom series is the direct test.
  - Select images to spread bhatt and thickness within each task.

## Meta-analytic framing (2026-12-18)

Treat each dataset as a study. Pool only the **within-study** effect (Spearman ρ of image metric vs that study's native score, Fisher z, random effects). Native metrics (SBD, mIoU, IoU) then need no common scale, and instance tasks can stay. `scripts/27_meta_analysis.py` → `output/analysis/meta_analysis.csv`. Data: 8 studies, NB3, n = 8–10 each.

| Metric | Pooled ρ [95% CI] | p | I² |
|---|---|--:|--:|
| boundary per area | −0.46 [−0.65, −0.21] | 0.001 | 0% |
| thickness p10 | +0.44 [+0.14, +0.66] | 0.005 | 28% |
| Bhattacharyya separability | +0.54 [+0.17, +0.78] | 0.006 | 58% |
| Fisher separation | +0.51 [+0.17, +0.74] | 0.005 | 48% |
| thickness median | +0.27 [−0.16, +0.62] | 0.21 | 59% |
| ΔE2000 | +0.24 [−0.07, +0.51] | 0.13 | 22% |

- **Boundary density is the most consistent predictor across studies** (I² 0%).
- **Separability is strong but heterogeneous.** It matters for lesions, anatomy, wheat and SCS, and not for veins, cells or rosettes. That heterogeneity is a result in itself: explain it with a moderator meta-regression (task type, imaging modality).
- **What the meta-analysis does not answer:** whether whole datasets are harder because they are thinner. That is a between-study (ecological) question, with only k studies as data points and confounding by task, metric and annotation. Address it with meta-regression on study-level moderators, reported as exploratory.
- **Design consequence:** power comes mainly from the number of studies (k). Within-study SE for ρ at n = 10 is about 0.39. Aim for 10 studies × 10 images, with images selected to spread the predictors within each study. With 10 models, fit one meta-analysis per model or a three-level model (image within study, crossed with model).

## Whole-study budget at $100 (2026-12-18, proposed)

The story has three parts:
1. **Breadth:** current models (T1) on 10 tasks.
2. **Emergence:** the earliest model per lab (T0) against T1.
3. **What still limits them:** the image-level meta-analysis, plus the zoom and separability tests (`docs/prereg-mechanism-v1.0-draft.md`).

Prices per call are measured in the pilots:
- **T1, all 10 models:** about $0.37 per image. NB3 is about $0.04–0.06 and Grok $0.071; Muse costs $0.010.
- **T0, 5 labs:** about $0.34 per image, of which GPT Image 2 is $0.20.

| Part | Images | Models | Cost |
|---|---|---|---|
| T1 benchmark: 10 tasks × 10 (stratified) | 100 | 10 T1 | $37 |
| T0 emergence: 5 per task, a seeded subset of the 100 | 50 | 5 T0 | $17 |
| Zoom 4× and separability ×2: 30 parents (3 per task, parents are in the 100) | 60 | 10 T1 | $22 |
| Zoom context check (¼ crop at 1×): 15 parents | 15 | 10 T1 | $6 |
| Second draws: random 20 of the T1 images | 20 | 10 T1 | $7 |
| **Subtotal** | | | **$89** |
| Contingency (pilot reruns, transport retries) | | | $11 |
| **Cap** | | | **$100** |

Changes from the earlier plan (n = 20 per task, T0 on all images):
- **T0 on half the images.** T0 models mostly fail, so 50 paired images per lab are enough to show the change. A paired difference near 0.5 IoU needs only a few dozen.
- **Breadth over depth for T1:** 10 images per task, selected to span the predictors. Per-task means have an SE of about 0.06, which is enough for between-model contrasts, which are paired.
- **The mechanism meta-analysis (H3) costs nothing extra.** It uses the T1 benchmark images.

**Levers if prices move:**
- Drop the context check: −$6.
- Run the manipulations without Grok: −$4.
- Second draws on 10 images instead of 20: −$4.
- GPT Image 2 on 30 images instead of 50: −$4.
