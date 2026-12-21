# Pre-registration addendum: what makes an image hard (draft v1.0, 2026-12-18)

Status: draft for freezing. No model has been called under this protocol. It extends Study 2
(`docs/study-design-v0.4.md`, Experiment 1) and uses the same models, prompts, decoders, validity rule,
centred resizing, logging, retry rule and spending controls. Where this document is silent, v0.4 applies.

## 1. Questions

1. **Observational.** Within a task, which image properties predict how well current generalist image
   models segment an image, and are the effects consistent across tasks?
2. **Causal.** Do two of those properties cause the difference?
   - **Feature scale on the output grid** (thinness), tested by zooming.
   - **Target–background colour separability**, tested by a global colour transform.

## 2. Basis for the hypotheses (exploratory, not reused as evidence)

These come from the 68 NB3 zero-shot images of paper 1 and the 8 SCS plots, with 8 studies and n = 8–10 each
(`scripts/25_image_metrics.py`, `26_common_scores.py`, `27_meta_analysis.py`; design doc sections dated
2026-12-18). Pooled within-study Spearman ρ, random effects:

| Metric | ρ | I² |
|---|---|---|
| boundary per area | −0.46 | 0% |
| thickness p10 | +0.44 | 28% |
| Bhattacharyya separability | +0.54 | 58% |

With a 3 px tolerance, about 70% of the thickness effect on IoU disappears. This suggests that thin
structures are mostly found but misregistered.

Those images were used to form the hypotheses. Where a task's pool allows, they are **excluded** from the
confirmatory sample (§4.3).

## 3. Hypotheses (confirmatory)

Directions are one-sided as stated. H3a–c are tested with Holm correction across the three
(familywise α = 0.05), and so are H4–H5. These two families are separate from H1–H2 in v0.4.

- **H3a.** Within-study ρ between boundary per area and score, pooled by random-effects meta-analysis, is < 0.
- **H3b.** Pooled within-study ρ between thickness p10 and score is > 0.
- **H3c.** Pooled within-study ρ between Bhattacharyya separability and score is > 0.
- **H4 (zoom).** On the fixed scored core, target IoU at 4× zoom is higher than at 1× (paired difference > 0).
- **H4r (registration; tested only if H4 holds).** The 4× − 1× gain is larger for IoU than for tolerant F1 (3 output px).
- **H5 (separability).** Score at separability scale *s* = 2 is higher than at *s* = 1 (paired difference > 0).

Each manipulation has one treated level against the untouched image. This tests whether the effect exists
and its direction, not its dose–response shape. Both treatments are practical preprocessing steps a user
could apply (zooming or tiling, and colour enhancement along the target–background axis), so a positive
result is also a usable recommendation.

**Estimated, not tested:**
- heterogeneity (τ², I²) for each predictor;
- per-model meta-analyses;
- moderator meta-regression on task type (thin-line / region / instance), imaging (field, microscope, scanner) and native metric type;
- the zoom and separability effects per task and per model.

## 4. Sample

### 4.1 Studies (10 tasks; each keeps its native primary metric)

| # | Study | Native metric | Target used for the image metrics |
|---|---|---|---|
| 1 | PRMI soil roots | root IoU | root mask |
| 2 | Leaf veins (Populus; LeafVeinCNN if access is confirmed) | vein IoU in ROI | vein mask |
| 3 | Wheat organs (GWFSS) | head IoU | head mask |
| 4 | Wild lesions (PlantSeg) | lesion IoU | lesion mask |
| 5 | Root cross-section anatomy | 9-class mIoU | tissue regions (interior) |
| 6 | Stover residue | residue IoU | residue mask |
| 7 | SCS soybean canopy (UAV) | canopy IoU | canopy mask |
| 8 | PhenoBench weeds (or MaizeMask maize, see §9) | weed IoU | weed mask |
| 9 | VegAnn vegetation | vegetation IoU | vegetation mask |
| 10 | Microbial: MIPRO colonies or ORNL fungal colonies (see §9) | colony IoU | colony mask |

Arabidopsis rosettes and epidermal cells are not in the mechanism sample. Their images barely vary on the
predictors (thickness span 0.13–0.17 log10). They remain in Experiment 1 if v0.4 keeps them.

### 4.2 Image metrics (computed on the reference only, before any call)

The metrics come from `scripts/25_image_metrics.py` at the version tagged at the freeze. Lengths are in
output pixels at each model's requested output size.

| Role | Metrics |
|---|---|
| Confirmatory predictors | `perim_per_area`, `thick_p10`, `bhatt` |
| Reported | `thick_med`, `de2000`, `fisher`, `cnr_L`, `fg_pct`, `comp_area_med`, `edge_ratio`, `rms_contrast`, `colorfulness`, `entropy_L`, `sharpness` |

**Definitions:**
- *Local thickness:* Hildebrand & Rüegsegger (1997).
- *Separability:* the Bhattacharyya distance between Gaussian fits to the true CIELAB values of the target and of a ring around it, 10 output px wide.
- *ΔE:* CIEDE2000.

### 4.3 Selection (n = 10 per study)

1. **Eligible pool.** Use the task's test split if it has one. Otherwise use the pool defined in v0.4. Remove empty or full masks and the hypothesis-generating images.
2. **Independence.** At most one image per source unit: plot, tube, plant, photo or specimen. Where grouping is unknown (Stover), use at most one image per file-number block of 50.
3. **Stratification.**
   - Split the pool into tertiles of `thick_p10` and of `bhatt` within the study, giving 9 cells.
   - Draw 1 image per cell with seed 20261218. Draw a 10th image from the whole remaining pool.
   - If a cell is empty, draw from the nearest cell by rank distance.
   - Selection uses reference masks only, never model outputs.
4. **Reserves.** 3 per study, drawn the same way. A reserve replaces an image only for a data defect found before any call, such as a corrupt file or a mask–image mismatch, and only for the same cell.
5. **Two-shot examples** (if v0.4 uses them) come from outside the selected and reserve images.

`selection_mechanism_v1.0.json` records the following, and is frozen before the first call:
- the pool sizes;
- the tertile cut points;
- the cell of each image;
- the seeds;
- the checksums.

Because the sample is stratified, per-study mean scores do not estimate dataset means. This addendum
makes no claim about dataset means.

### 4.4 Manipulation parents

In each study, the 3 images nearest the study's median `thick_p10` and median `bhatt` (rank distance) are
the parents for both manipulations, giving 30 parents in all. If images tie, choose by seed. The unmanipulated level is the selected image
itself, so it is not called twice.

## 5. Manipulations

### 5.1 Zoom (feature scale)

- **Levels.** The parent (1×) and a square crop with a side of ¼ of the parent's shorter side (4×).
  - The crop is resized to the parent's input size, so features are 4× as thick on the output grid.
  - The crop is centred on a seeded random target pixel, chosen so that the window holds at least 5% target.
- **Scored core.** Every level is scored **only on the region of the ¼ crop**: the zoomed output is mapped back to parent coordinates. The scored content is the same at every level; only scale and surrounding context change.
- **Context check.** One more input shows the ¼ crop at 1× scale, padded back to the full frame with neutral grey. It separates scale from loss of context. It is reported, not tested.
- **Instance and multi-class tasks.** The native metric is computed on the core. For anatomy, the crop is of the section, not the background.

### 5.2 Separability (global colour transform)

- **No mask leak.** A local edit at the mask edge would show the model where the annotation boundary is. Instead, every pixel of the image gets the same colour map.
- **The colour map.**
  - In CIELAB, let *d* be the unit vector from the ring mean to the target mean, and *c* the midpoint of the two means.
  - Each pixel becomes *x′* = *x* + (*s* − 1)·((*x* − *c*)·*d*)·*d*.
  - This scales only the component along *d* by *s*, leaving the orthogonal colour and texture unchanged.
  - The result is converted back to sRGB and clipped to gamut. The share of clipped pixels is logged.
- **Levels.** *s* = 1 (the parent) and *s* = 2.
- **Realised levels.** `bhatt` and ΔE2000 are recomputed after the transform. The slope is also reported against the realised `bhatt`.
- **Exclusion.** If more than 10% of pixels clip at *s* = 2, use *s* = 1.5 for that parent. This is logged before any call and analysed with the rest.

### 5.3 Sizes

| Part | Images per model |
|---|---|
| Stratified sample: 10 studies × 10 (includes the 1× parents; shared with Experiment 1) | 100 |
| Zoom 4×: 30 parents | 30 |
| Separability *s* = 2: 30 parents | 30 |
| Zoom context check (¼ crop at 1×): 15 parents, the first 15 by seed | 15 |

Second draws follow the whole-study budget: a random 20 of the T1 benchmark images.

## 6. Models and cost

- **Models.** The 10 current (T1) models, the newest from each lab, as in v0.4 and the SCS pilot:
  - NB3 (fal), GPT Image 2.6 Sunburst, Seedream 5.5, FLUX 3.1 and Qwen Image 3;
  - MAI Image 2.7, Grok Image 2, Muse 2, MiniMax Image 3 and HY 3.5.
- **T0 models** are not run on the manipulations.
- **Cost.** The manipulations cost about $28 (75 inputs × about $0.37 for 10 models). The full budget is in v0.4, "Whole-study budget at $100": the whole study, including T0 and the T1 benchmark, is capped at **$100**.

## 7. Scores

- **Native primary metric** for every study (H3).
- **Single-target studies** (all except anatomy) also get target-foreground IoU and tolerant F1 at 3 output px (H4, H4r, H5).
- **Invalid outputs** follow v0.4: they score 0 and are counted by type. Sensitivity analyses use valid outputs only.
- **Draws** are averaged within image before analysis.
- **Model aggregation.** The image score for H3 is the mean over the 10 models. Per-model results are secondary.

## 8. Analysis (code written and run on simulated outputs before the freeze)

**H3.** For each study, compute the Spearman ρ between the predictor and the model-mean image score (n = 10).
- Transform with Fisher z, variance 1.06/(n − 3).
- Pool with a REML random-effects model, with Hartung–Knapp–Sidik–Jonkman 95% intervals and one-sided p.
- Report τ², I² and a prediction interval.
- Robustness checks:
  - leave-one-study-out;
  - partial ρ controlling for `fg_pct`;
  - per model;
  - a three-level model with image in study, crossed with model.

**H4 / H5.** Fit a linear mixed model on paired scores:
- score ~ treated + (1 + treated | study) + (1 | parent) + (1 | model), where treated = 0 for the parent and 1 for the manipulated image.
- Test the one-sided fixed effect of treated with Satterthwaite df.
- As a check, report a cluster bootstrap over parents of the mean paired difference, averaged over models.

**H4r.** The same model on IoU and tolerant F1 stacked, with a score-type × treated interaction (one-sided, IoU gain larger).

**Power (planning).** The unit is the parent (30), with each parent's difference averaged over 10 models.
A one-sided paired test at α = 0.025 (Holm, first step) has 80% power for a standardised effect of about
d = 0.55. In paper 1, 2×2 tiling (a 2× zoom) raised vein IoU on one image from 0.42 to 0.52, and a prompt change
(contrast bands) gave a similar gain. These are single images, so effect sizes are uncertain. An effect of
d ≈ 0.55 is the planning target, not a prediction.

**Reported, not tested:**
- slopes per task and per model;
- the ¼-at-1× context check;
- slopes against the realised separability.

**Deviations:** any deviation from this document is listed with its reason in the paper.

## 9. Registration and publication

- **Registration.** Register on OSF (or AsPredicted) before the first call: a timestamped, immediate registration, not a Registered Report, so it waits for no reviewers. Include this document, the selection file, the code tag and the model manifest.
- **Publishing the substudy on its own.** The manipulation substudy can stand alone as a short paper ("Does zooming or colour enhancement help generalist image models segment plant images? A pre-registered intervention across 10 tasks and 10 models"). The registration names it as a separately reportable part, so publishing it first is not selective reporting. H3 is reported with the full benchmark.

## 10. To settle before the freeze

1. **Study 8:** PhenoBench weeds (thin and separable, but one field) or MaizeMask maize (3 fields, leaf-exact masks).
2. **Study 10:** MIPRO bacterial colonies (wide spread on both predictors) or ORNL fungal colonies (own data; thick only).
3. **Veins:** whether LeafVeinCNN images can be added, which needs its train/test split checked.
4. **Shared images:** confirm that the 100 stratified images are also the Experiment 1 sample for these tasks. Otherwise the costs add.
5. **Implementation:** the manipulation code and the selection script, with tests (crop geometry maps back exactly; the colour map is identity at *s* = 1; no mask information enters the input).
