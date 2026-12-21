# Study 2 design v0.2: benchmark v1.0, round 1 (draft for review, 2026-12-17)

Status: proposal. No model has been called under this design. It revises section 0 of
`docs/study-plan-v2.md` after two independent reviews (`docs/design-review/review-gpt.md`,
`docs/design-review/review-gemini.md`) and an offline check of the vein PNG result
(`scripts/19_jpeg_reencode.py`). Section 10 of the plan (benchmark across rounds) still applies.

## Aim

Show what current image generators can do on plant images, across labs, with one frozen protocol.
Test a small number of pre-registered claims. Report everything else as description. This paper is
round 1 of a benchmark that will be rerun.

## What changed from v0.1, and why

| Change | Source | Reason |
|---|---|---|
| Opaque black background with PNG output for all models; no transparency | Gemini; offline check | The vein gain came from chroma subsampling in JPEG, not from transparency (re-encoding the PNGs as q100 4:2:0 JPEG removed the whole gain; 4:4:4 lost nothing). Other models return RGB only, so requiring alpha would penalise them. |
| Root width compared within DeepRootLab, contrast within PRMI | both | Comparing PRMI with DeepRootLab confounds width with camera, soil, species and contrast. |
| Thick/high-contrast root cell dropped | both | Only ~12 units, mostly papaya. |
| Boundary F1 reported with IoU for roots | both | IoU falls with width by geometry alone (1-px shift control, rho = 0.937). |
| Veins become a descriptive set (n = 8), not a test | both | Only 8 annotated trees exist and all were used in development. |
| New model-agnostic prompts, piloted on reserved units for all models equally | both | Current prompts were tuned on NB3. |
| 1 draw per image, a 2nd draw on a random 20% | Gemini | Draw noise (~0.01) is far below image-to-image spread (0.05–0.19), so more units buy more precision than repeat draws. The 20% subset still measures draw noise for every model. |
| n = 15 units per task and per root cell (20 if the budget allows) | both | n = 10 gives 95% intervals of about ±0.12 on the noisier tasks. |
| Fixed seeds per draw; cache keyed by request and draw | both | Script 15 fixes Qwen's seed at 1 and caches by image only, so repeat draws would be copies. |
| Unparseable output scores 0; compliance reported separately | both | Dropping failures inflates means. |
| Three confirmatory hypotheses with Holm correction; the rest descriptive | both | Many models × tasks otherwise make too many comparisons. |

## Design

### Part 1: breadth across labs

| Task | Primary metric | Trait metric | Units drawn | Fresh units available |
|---|---|---|---|---|
| Wheat organs (GWFSS) | 4-class mIoU | head area bias | 15 plots/photos | ~736 (map dev picks to file names first) |
| Rosette leaves (ALED) | SBD | leaf count error | 15 pots | 40 pots in 2 trays; ~9 used in development |
| Epidermal cells | instance F1 at IoU 0.5 | cell count error | 15 specimens, ≤3 per contributor | ~37 specimens; 10 used |
| Leaf lesions (PlantSeg) | lesion IoU | lesion area bias | 15 source photos, test-only URLs | 1,520 test URLs minus 206 shared with train |
| Root anatomy | 9-class mIoU | aerenchyma area bias | 15 sections, duplicates merged | ~122 units |
| Veins (Populus) | vein IoU | vein density bias | all 8, descriptive only | 0 fresh |

Anatomy crop: the published study cropped to the reference tissue box. Round 1 uses a crop derived
from the image alone (for example a fixed centre crop or simple thresholding of the section), so no
reference information reaches the model.

### Part 2: what makes roots hard

| Comparison | Source | Groups | Units per group |
|---|---|---|---|
| Contrast, thin roots | PRMI | thin/high (74 tubes) vs thin/low (180) | 15–20 |
| Width, low contrast | DeepRootLab | thick/low (75 pipes) vs thin/low (62) | 15–20 |
| Zoom (intervention) | PRMI thin/low | same 10 images at 1× and as a 2× crop | 10 pairs |

Units: one image per tube or pipe, no unit in both groups, matched within source on year or
acquisition and on the other property (width or contrast). Root area fraction checked for balance.
The zoom test changes only feature width on the output grid, for the same image, so it is the one
causal test of width.

Strata use the existing screen (encoded OpenCV Lab distance, cut 38; width on a 1024 grid, cut 15),
frozen before any call. CIE ΔE is reported as well. Neither cut is a biological limit.

### Models (all via fal, PNG output, newest version on the freeze date)

| Model | Lab | Role | Est. $/call |
|---|---|---|---|
| Nano Banana 3 | Google | primary, anchor across rounds | 0.06–0.11 on fal (verify) |
| Nano Banana 2.1 | Google | generation trend (descriptive) | 0.05–0.10 (verify) |
| GPT Image 2.6 Sunburst | OpenAI | other lab | 0.062 measured (balance difference, 7 calls, 2026-12-17) |
| Seedream 5.5 | ByteDance | other lab | 0.03 |
| FLUX 3.1 | Black Forest Labs | other lab | 0.03 |
| Qwen Image 3 Edit | Alibaba | open weights; anchor across rounds | 0.01 |

Variant choice: Sunburst, not Flare. fal describes Sunburst as the tighter-control editing variant;
on the 7 median cases it scored 0.88 of NB3 vs 0.62 for Flare (one draw, NB3-tuned prompts;
`output/model_comparison/results_gpt26s.json`). Flare cost was estimated at ~$0.07/call from fal's
token pricing.

SAM 3: development-phase negative result only. NB Pro: not included.

### Protocol

- One prompt template per task type (semantic, instance, binary), written from each dataset's
  annotation rules, with a class list, colours, opaque black background, and no model-specific
  wording. Prompt expansion and rewriting off where a model allows it.
- Pilot: 2 reserved units per task, run on all models equally. Fixes are allowed only to the template
  and only before the freeze; all pilot outputs are published.
- Output: PNG at the input aspect ratio, about 1K on the long side (2K only where set in advance per
  task). Record the returned format, size, channels and checksum.
- Decoding: nearest palette colour, then the existing task decoders, frozen. Tested first on perfect
  synthetic labels passed through resizing and padding.
- Format compliance (readable PNG, correct aspect ratio, palette share, alignment shift) is reported
  as a result. It never excludes an output or a model.
- Running: all calls within 48 hours, models interleaved in random image blocks, with request ID,
  time, endpoint, version string and cost logged per call. A few sentinel images are repeated at the
  end to detect drift.

## Confirmatory hypotheses (Holm across three, familywise 0.05)

Draws are averaged within each unit and model first. Failed outputs score 0.

- **H1 (across labs).** At least two non-Google models reach at least 80% of NB3's mean primary score
  on at least three of the five Part 1 tasks with fresh units. Paired per unit, cluster bootstrap 95%
  intervals. Negative if fewer than two models do.
- **H2 (contrast).** In PRMI thin roots, NB3 scores higher on high-contrast than low-contrast images
  (root IoU; boundary F1 reported alongside). One-sided paired test on matched pairs.
- **H3 (width).** In DeepRootLab low-contrast roots, NB3 scores higher on thick than thin roots, on
  both root IoU and boundary F1. If the effect appears on IoU but not on boundary F1, it is read as
  geometry rather than recognition.

Descriptive: every model × task with 95% intervals, the NB2.1 → NB3 change, the zoom pairs, trait
errors (counts, areas), compliance rates, draw-to-draw variation.

## Size and cost

About 83 Part 1 images + 60–80 Part 2 images + 20 zoom crops ≈ 165–185 images. At 1.2 draws that
is about 200–220 calls per model, plus a pilot of about 12 calls per model.

| Models | Est. cost |
|---|---|
| NB3, NB2.1, Seedream, FLUX, Qwen | ≈ $45–65 |
| + GPT Image 2.6 | ≈ $70–95 |

Prices for GPT Image 2.6 and for Google models on fal must be confirmed before the freeze.

## Before the first call (pre-registration)

1. `selection_v1.0.json`: units, seeds, matching, reserves, image and mask checksums, near-duplicate
   log. Map the wheat development picks to file names first.
2. Prompt templates, decoders and metrics, frozen, with the synthetic-label test passing.
3. Model manifest: endpoints, settings, seeds, freeze date, retry rule, spending cap.
4. Analysis code for H1–H3, bootstrap seed, missing-output rule. Tag the repository and archive the
   protocol with a date (OSF or similar).

## Open decisions for the author

1. Include GPT Image 2.6 (adds ~$25–30 and OpenAI coverage)?
2. n = 15 or 20 per root group?
3. Include NB2 stable as a third Google point for the time axis (~$15)?
4. Anatomy crop: centre crop or thresholded section?
5. Wait for contributed hidden images before round 1, or start the hidden set in round 2?

## Reviewer disagreements and how v0.2 resolves them

- **NB2.1.** GPT would cut it ("two family members cannot establish a trend"); Gemini keeps it with a
  test. v0.2 keeps it as descriptive, because it starts the time series the benchmark needs.
- **GPT Image 2.6.** GPT would cut it for cost; Gemini funds it by dropping universal second draws.
  v0.2 takes Gemini's draw plan and leaves the choice to the author.
- **Draws.** GPT kept 2 draws; Gemini argued for 1 plus a 20% subset. v0.2 follows Gemini, based on
  the measured draw noise.
- **Contrast scale.** Gemini wants standard CIE ΔE; GPT says freeze the existing proxy. v0.2 keeps
  the proxy for strata (already published) and reports ΔE as well.

## Round-trip ceiling results (added 2026-12-17)

`scripts/20_roundtrip_ceiling.py` sends the reference labels, drawn as a perfect output at the size
NB3 returned, through the unchanged decoding and scoring path (`output/analysis/roundtrip_ceiling.csv`).

| Dataset | NB3 | Ceiling (current decoder) | Ceiling (pixel-centred resize) | NB3, pixel-centred |
|---|---|---|---|---|
| Veins (8) | 0.486 | 0.655 | 0.931 | 0.504 |
| Soil roots | 0.480 | 0.906 | 1.000 | 0.494 |
| Lesions | 0.680 | 0.974 | 0.999 | 0.681 |
| Rosettes (SBD) | 0.843 | 0.963 | 0.964 | 0.836 |
| Cells (SBD) | 0.714 | 0.942 | 0.941 | 0.712 |
| Wheat heads | 0.726 | 1.000 | 1.000 | 0.725 |
| Anatomy | 0.359 | 1.000 | 1.000 | 0.359 |

Findings:
- The decoder's `cv2.INTER_NEAREST` samples half a pixel off-centre. On thin structures this alone
  costs a perfect output up to 35% IoU (veins) or 14% (roots). `INTER_NEAREST_EXACT` removes it.
  For NB3's actual outputs the fix adds +0.018 (veins) and +0.014 (roots), and up to +0.067 on one image.
- Two vein leaves were sent at a larger frame than NB3 returned (2372×3162 vs 1752×2336): even with
  the fix their ceiling is 0.77–0.81. This is a real resolution limit.
- The instance decoder costs 4–6% SBD on perfect drawings (cells native ceiling 0.91).
- Ceilings are measured against the prepared references. Losses from preparing them (downsizing the
  original images to 512 or 1024) are not included.

Round 1 decision: use pixel-centred resizing everywhere (chosen from the perfect-label test, not from
model outputs), report the ceiling for every image, and report model score next to its ceiling.

### Scoring-code check before new requests (2026-12-17)

- The resize rule is now one switch in `src/bitter_lesson/metrics.py`: `resize_labels()`, set by `BL_LABEL_RESAMPLE` or the `label_resample()` context manager. `"legacy"` (cv2.INTER_NEAREST) is the default, so all published numbers stay reproducible. Round 1 will set `"centred"` (INTER_NEAREST_EXACT). Every decoder and script that resized label maps now calls it, so `scripts/20` no longer patches OpenCV.
- `tests/test_resample.py` checks:
  - the default is unchanged;
  - same-size resizing is an identity;
  - a perfect 1–2 px drawing at a non-integer scale decodes back exactly only with `"centred"`;
  - uint16 instance IDs survive.
- `scripts/21_verify_rescoring.py` rescored every cached output offline, with network calls and image writes blocked. It covered all 68 published NB3 images and 57 model-comparison cases (8 models). Under `"legacy"`, 125/125 reproduce the stored scores. Scripts 19 and 20 give the same outputs as before.
- Effect of `"centred"` on real outputs:
  - **Thin structures improve:** veins by +0.018 on average (up to +0.039); roots by +0.014 (up to +0.067).
  - **Instance tasks move by small amounts in both directions,** about ±0.02 at most: rosette SBD −0.006 on average, cells ±0.02. The ceiling for instances does not change.
  - **Anatomy is unchanged,** because its output and scoring grids are the same size.
  - **Lesions and wheat** change by less than 0.01.

  The instance shifts are sampling-phase noise, not bias, so single-image differences of ≤0.02 SBD/F1 between models should not be interpreted.
- Results: `output/analysis/rescoring_check.csv`.

### Older-version pilot: GPT Image 2 and Nano Banana 1 (2026-12-17)

Same 7 median cases, same prompts, PNG output, scored with the legacy resize rule so the numbers compare directly with the earlier pilot.

| Dataset | NB3 | NB2.1 | NB2 | NB1 | GPT 2.6 Sunburst | GPT 2 |
|---|---|---|---|---|---|---|
| Veins (vein IoU) | 0.475 | 0.467 | 0.486 | 0.296 | 0.401 | 0.237 |
| Wheat (mIoU) | 0.577 | 0.409 | 0.447 | 0.113 | 0.441 | 0.441 |
| Rosettes (SBD) | 0.855 | 0.749 | 0.777 | refused (422) | 0.687 | 0.467 |
| Cells (F1@0.5) | 0.703 | 0.936 | 0.957 | 0.682 | 0.845 | 0.144 |
| Lesions (IoU) | 0.643 | 0.616 | 0.637 | 0.419 | 0.463 | 0.258 |
| Anatomy (mIoU) | 0.339 | 0.258 | 0.354 | 0.206 | 0.330 | 0.136 |
| Soil roots (IoU) | 0.536 | 0.454 | 0.333 | 0.170 | 0.455 | 0.002 |
| Mean relative to NB3 | 1.00 | 0.92 | 0.96 | 0.48 (0.56 excluding the refusal) | 0.88 | 0.40 |

- **NB1** (`fal-ai/nano-banana/edit`, Aug 2025):
  - It has no resolution setting and returns about 1K images.
  - It often recolours the photo instead of replacing it with a label map. Wheat came back as the photo with blue stems painted in, and cells as a stylised photo.
  - It refused the rosette image with a 422 "did not generate the expected output" error.
  - Balance change: $0.36 for 7 requests.
- **GPT Image 2** (`openai/gpt-image-2/edit`, Apr 2026):
  - Its drawings are clean label maps, but it does not keep the input geometry.
  - On the soil-root image it drew the right roots, shifted by (18, 32) px. A shift-corrected IoU would add 0.41, while 2.6 Sunburst would gain only 0.02.
  - Balance change: $1.36 for 7 requests, about $0.19 each, three times the cost of 2.6 Sunburst.
- **Reading:** Both companies' models improve a great deal with version. For OpenAI, most of the gain from 2 to 2.6 is in keeping the pixels in place, not in recognising the structures.

### Decision: version series for round 1 (2026-12-17)

- **Google:** NB1 (Aug 2025) → NB2 (Feb 2026) → NB3 (Dec 2026).
- **OpenAI:** GPT Image 2 (Apr 2026) → 2.5 Sunburst (Sep 2026) → 2.6 Sunburst (Nov 2026).
- **Nano Banana Pro is excluded** (user decision). The ability therefore dates only to between Aug 2025 and Feb 2026, a window of about six months. That is enough to support "the ability is new", but not a precise date.
- GPT Image 1, 1-mini and 1.5 were shut down by OpenAI between 23 Oct and 1 Dec 2026, so the OpenAI series cannot start earlier.
- **Cost on the full round-1 set (~140 images):** about $52 for NB1, NB2, GPT 2 and GPT 2.5, in addition to the main models.
- **Rules:**
  - the full set if the budget allows; otherwise a 5-per-task subset drawn with a fixed seed before any runs, the same for every version;
  - the claim is pooled (older against newer) and stated in advance;
  - refusals and invalid outputs count as failures;
  - every output is archived, because old versions get retired.

### Decision: paper structure (2026-12-17)

The paper has two main experiments, and the earlier work goes to the supplement.

1. **Experiment 1: round-1 benchmark.**
   - The current models on the sample designed above: Part 1 (about 83 images) plus Part 2 (roots, 60–80 images plus 20 zoom crops).
   - These sampled images are the benchmark test set. Full published test splits are not used, for cost reasons.
2. **Experiment 2: emergence.**
   - NB1 → NB2 → NB3 and GPT 2 → 2.5 → 2.6 Sunburst, on a subset of the Experiment 1 images: about 5 per task, drawn with a fixed seed before any runs, about 35 images.
   - The outputs of NB3 and GPT 2.6 are reused from Experiment 1, so only the older models are new calls: about $0.37 per image, about $13 in total.
   - The claim is pooled, older versions against newer, and stated in advance.
3. **Supplement:**
   - pipeline checks: round-trip ceiling, resize fix, PNG vs JPEG, output-validity rule, reproduction of old scores;
   - the 7-image model pilot;
   - the prompt-development log;
   - a summary of the first paper, which is cited rather than repeated.
