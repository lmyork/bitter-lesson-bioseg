# Main study plan (draft v0, 2026-12-17)

Status: draft for discussion. Nothing here has been run. Costs are estimates from list prices and the
per-call costs observed in the pilot work of 16–17 December 2026.

## 0. Proposed scope (added 2026-12-17)

Aim: show what is possible and make it exciting, but keep every claim pre-specified and defensible.
The study does not try to be exhaustive. It has three parts, each with one clear message.

1. **Generators across labs (breadth).** Six non-root tasks (veins, wheat organs, rosette leaves,
   epidermal cells, lesions, root anatomy), n = 10 independent units each, drawn by the v1.0 rules in
   `audit/independence/README.md`. Message: several current generators, not just one, produce usable
   maps, with a shared frozen prompt and lossless output.
2. **Root width × contrast panel (mechanism).** One organ and one imaging type, with the image
   property varied: PRMI thin/high (74 tubes available) and thin/low (180 tubes); thick/low from
   DeepRootLab (273 pairs, 79 pipes); thick/high is scarce (PRMI 9 tubes, mostly papaya, plus 3
   DeepRootLab pairs), so take what exists and report the smaller n. Ten units per cell. Message:
   where these models fail is predictable from feature width on the output grid and from contrast.
   Caveat: DeepRootLab is a different imaging setup from PRMI, so the width contrast is partly
   confounded with source; check within PRMI where the width range allows.
3. **Lossless output (practical lesson).** Already shown post hoc on veins (+0.10 IoU). In the main
   study it is fixed into the protocol rather than tested again, and reported with the development
   phase.

Models: NB3, NB2.1 (generation trend), Seedream 5.5, FLUX 3.1 and Qwen Image 3 (open weights), all
via fal with PNG output. GPT Image 2.6 and NB Pro are optional extras if the budget allows. SAM 3 is
reported only as the development-phase negative result.

Draws: 2 zero-shot draws per image per model. No two-shot arm in the main study.

Size: 100 images (60 + 40) × 2 draws = 200 calls per model, so about 1,000 calls for five models.
Estimated cost $35–50 for the five models (NB prices on fal can be 1.2–2.2× the OpenRouter price),
plus about $25 for GPT Image 2.6 and $28 for NB Pro, plus 10% for the format-gate pilot.

Still needed before any model call:
- frozen prompt template per task type (current prompts were tuned on NB3);
- `selection_v1.0.json` drawn by the rules, with near-duplicate check;
- shared metrics module (task metric + boundary F1 + measurement fidelity);
- the fal runner generalised from `scripts/15_compare_models.py`;
- budget confirmed (the fal key in the platform `.env` holds $22.26).

## 1. What the study should show

**Question.** Can general instruction-following image generators produce usable segmentation maps for
plant-science images from a text instruction alone, how does that depend on the model and on image
properties (feature width on the output grid, local contrast), and what output and protocol choices
are needed to use them reliably?

The current 68-image paper is evidence of feasibility for one model. The main study should be a
pre-specified comparison: several generators, the same images, the same prompts, the same decoding
and repeated draws.

The study is not a leaderboard against specialist models. Published specialist scores remain context,
reported only where the images and scoring match.

**Development phase as supplement.** The pilot work becomes a citable supplement ("development
phase"). It covers the original 68-image NB3 study, the model screens, the SAM 3 text-prompt failure
and the output-format findings. The main study then references it as the source of its design
decisions. Report the development phase as exploratory, including results that did not help (for
example the minimum-width prompt and the hard-edge rule).

## 2. Lessons from the development phase that fix the protocol

1. **Force lossless output.** JPEG blending hid thin structures. Requesting a transparent background
   makes NB3 return PNG on OpenRouter; fal exposes `output_format: png` directly. On seven Populus
   leaves, PNG improved vein IoU by +0.10 (95% CI +0.07 to +0.14) over JPEG, consistent on all seven
   leaves. Run-to-run variation was 0.01–0.02.
   Cause isolated offline (`scripts/19_jpeg_reencode.py`, 2026-12-17): re-encoding the same PNGs as
   JPEG q100 with 4:2:0 chroma subsampling (the API's settings) removes the whole gain (−0.102);
   q100 4:4:4 loses nothing. The cause is chroma subsampling, not the prompt.
2. **Background as transparency, not a colour.** Background becomes alpha 0, and the decoder cuts
   alpha at 128. Prompting for "no semi-transparent pixels" had no effect, and the residual ~2%
   alpha noise is harmless.
3. **Decoders must be fixed before any new outputs are seen.** The leaf-aware decoder was devised after
   seeing results; with lossless output it is unnecessary.
4. **Repeat draws.** Single draws vary by up to ±0.05 per image on JPEG; use ≥2–3 draws per image
   per model.
5. **Prompts and decoders were tuned on NB3.** A fair comparison needs a prompt template frozen
   before any model is run, used for every model. A short prompt-development step on separate images
   should be given to every model equally, or to none.
6. **Text-prompted SAM 3 does not recognise these concepts.** It returned no masks for veins, wheat
   heads, lesions, soil roots or tissue names. It is a baseline of a different kind, not a generator.

## 3. Model selection

**Inclusion rule (decide and freeze on a fixed date).** Include the newest instruction-following
image-editing model from each major lab that is available by API on that date, as long as it:
- accepts an input image plus text;
- can return a lossless image at a requested size or aspect ratio;
- passes a format gate on a small pilot set. The gate checks only that outputs are aligned and use
  the palette. It does not look at accuracy, so no model is selected for performing well.

| Role | Model (version at freeze) | Via | Est. $/call |
|---|---|---|---|
| Primary | Nano Banana 3 | fal (PNG) or OpenRouter (transparent → PNG) | 0.04–0.07 |
| Same family, trend | Nano Banana 2.1 | fal / OpenRouter | 0.04–0.06 |
| Same family, larger | Nano Banana Pro (Gemini 3 Pro Image) | OpenRouter / fal | ≈0.13–0.15 |
| Other lab | GPT Image 2.6 (OpenAI) | fal | unknown, est. 0.05–0.20 |
| Other lab | Seedream 5.5 (ByteDance) | fal | ≈0.03 |
| Other lab | FLUX 3.1 (Black Forest Labs) | fal | 0.03 |
| Open weights | Qwen Image 3 Edit (Alibaba) | fal; can also run locally | ≈0.01 |
| Optional | Muse Image 2 (Meta), MAI-Image-2.7 | fal | ≈0.01 / unknown |
| Baseline, different kind | SAM 3 with its best prompts (text + boxes or points from a separate detector or exemplars) | fal / local | 0.005/prompt |

**SAM 3.** Report text-only SAM 3 from the development phase as a documented negative result. In the
main study, either include it once with its strongest legitimate prompting as a clearly labelled
baseline, or leave it out and cite it. Do not tune it per dataset.

## 4. Datasets and image selection

- **Current seven tasks.** Keep them, but redraw images systematically (below) instead of reusing the
  hand-picked 68.
- **Quadrant fill.** Add sources that place images in the fine/high-contrast and fine/low-contrast
  cells, using the existing width and contrast screen (`docs/quadrant-*.md`):
  - DeepRootLab (438 pairs from 79 pipes, already screened);
  - ~~the PlantRootSeg partial dataset~~: excluded 2026-12-17. Its 176 peanut images come from one
    tube and its switchgrass tubes overlap PRMI (`audit/independence/README.md`);
  - one high-contrast vein source if access is granted (HALVS or LVD2021);
  - one microscopy filament or fibre source (MicReal_FluoMT or aspen fibres).
  Use 2–4 additional datasets in total.
- **Sampling.** For each dataset, take a seeded random sample from the eligible pool, stratified by
  the width × contrast quadrant computed on the reference mask at output scale. Use **n = 20** per
  dataset, or n = 10 as the minimum. Group by specimen or source image so that crops from one plant
  are not counted as independent. Keep separate example images for two-shot.
- **Freeze.** Record the sample lists, seeds and screening code before any model call.
- **Independence.** Sample biological units (plant, specimen, tube, plot), not files, without
  replacement and one image per unit. The rules, unit tables and decision log are in
  `audit/independence/README.md`; metadata gaps are tracked in `docs/metadata-issues.md`.
- **Community contributions.** The paper invites laboratories to contribute a few annotated images
  with unit IDs. Contributed sets would also strengthen the hidden test set.

## 5. Prompting, output and decoding (frozen)

- **One prompt template per task type** (semantic, instance, binary). It has a class list with
  colours, background as transparent, and boundary rules for instance tasks. It has no
  model-specific wording.
- **Output.** PNG requested on every model. Request each model's native size nearest 1K at the input
  aspect ratio, and 2K only where features demand it (decided per dataset in advance). Record the
  actual returned format, size and alpha statistics.
- **Decoding.** Alpha cut at 128, then the existing decoders, unchanged. No decoder changes after the
  freeze. A model that fails the format gate is reported as failing, not rescued.
- **Arms.** Zero-shot is primary, with 3 draws. Two-shot is secondary, with 1–2 draws and the same
  examples for all models.

## 6. Analysis (pre-specify)

- Each task keeps its own primary metric, and metrics are not pooled across tasks. As well as raw
  scores, report each model's score relative to NB3 on the same image, per task.
- Use mixed models with model × feature-width × contrast terms, image as a random effect and draws
  nested within images. Report bootstrap CIs over images.
- Report the format-gate and compliance rates as results in themselves: share of outputs that were
  lossless, aligned and on-palette.
- Set out a recommendations section for API providers (below).

## 7. Cost scenarios

Assumptions:
- 11 datasets (7 current + 4 new), 3 zero-shot draws per image, plus a two-shot arm of 1 draw per
  image.
- Per-call costs:

| Model | $/call assumed | Basis |
|---|---|---|
| NB3 | 0.05 | observed |
| NB 2.1 | 0.05 | observed |
| NB Pro | 0.14 | list price |
| GPT Image 2.6 | 0.12 | midpoint guess, unverified |
| Seedream 5.5 | 0.03 | fal list price |
| FLUX 3.1 | 0.03 | fal list price |
| Qwen Image 3 | 0.01 | fal list price |
| SAM 3 | 0.01 per image | 2 prompts at $0.005 |

The two-shot arm costs about 1.3 times zero-shot per call (more input).

| Scenario | Images | Calls per generator | Generators | Est. model cost |
|---|---|---|---|---|
| A. 10/dataset, 7 tasks, 4 generators (NB3, NB2.1, Seedream, GPT 2.6) | 70 | 280 | 4 | ≈ $75 |
| B. 10/dataset, 11 datasets, 7 generators | 110 | 440 | 7 | ≈ $205 |
| C. 20/dataset, 11 datasets, 7 generators | 220 | 880 | 7 | ≈ $410 |
| C + SAM 3 + prompt-dev pilot (+20%) | | | | ≈ $490 |

Per-generator share in C: NB Pro ≈ $130, GPT 2.6 ≈ $115 (uncertain), NB3 ≈ $47, NB2.1 ≈ $47,
Seedream ≈ $28, FLUX ≈ $28, Qwen ≈ $9. Dropping NB Pro and GPT 2.6 brings C to about $160
(B to about $80).

**Balances checked 2026-12-17:**
- fal (account behind the platform `FAL_KEY`): $22.26.
- OpenRouter: the key is capped at $20 and $19.28 is used; the account has $80 credit with $65.02
  used, leaving ≈ $15.

None of the scenarios fits the current balances. Confirm which fal account holds the larger budget.

## 8. Recommendations to API providers (draft)

- A lossless output option on every image endpoint (PNG), and a guaranteed output size equal to the
  requested size.
- Pixel-aligned editing: no recropping, rescaling or reframing of the input.
- Seeds and pinned model versions for reproducibility. Report the model version in responses.
- Optional indexed or palette output, or a returned label map, for segmentation-style use.
- Per-call cost in every response.

## 9. Open decisions

1. ~~Provider.~~ Decided 2026-12-17: fal for every model (native `output_format: png`, one provider,
   model-specific settings exposed). OpenRouter results stay in the development-phase supplement only.
   Note that NB3 cost 1.2–2.2× more per call on fal than on OpenRouter in the seven-case test, and that
   fal returns per-call cost only for Google models (others are computed from the price list).
2. n = 10 or n = 20 per dataset, and which 2–4 new datasets.
3. Whether to include NB Pro and GPT Image 2.6 (the main cost drivers).
4. SAM 3: best-effort baseline or cited negative result only.
5. Freeze date for model versions.

## 10. Benchmark design: this paper is round 1 (added 2026-12-17)

**Release timeline of candidate models** (date first listed on fal/OpenRouter, or announcement):
NB2 preview 26 Feb 2026; NB2 stable 17 Jun; Qwen Image 3 Edit 21 Jul; NB2.1 6 Oct; GPT Image 2.6
4 Nov; MiniMax H3 10 Nov; Seedream 5.5 11 Nov; MAI-Image-2.7 14 Nov; FLUX 3.1 1 Dec; NB3 8 Dec;
Muse Image 2 15 Dec. SAM 3: 19 Nov 2025. The Google series (NB2 → NB2.1 → NB3) gives a built-in
time axis in round 1: about 10 months of progress from one lab, measured on the same images.

**Fixed across rounds (versioned; a change makes a new benchmark version, not a new round):**
- Test set v1.0: drawn by the rules in `audit/independence/README.md`, with images, masks, unit IDs
  and checksums. Public part released with the paper.
- Hidden part (from contributed images, see call to action): never released, scored by us only, so
  later rounds can check for contamination (public vs hidden gap).
- Task cards: one per task, with the prompt template, class palette, output size, decoder and
  primary metric.
- Scoring code, tagged release; composite score defined in advance (task metric, boundary F1,
  measurement fidelity, format pass), each task weighted equally.

**Changes each round:**
- Model roster, chosen by the inclusion rule on a stated cutoff date: the newest image-editing model
  from each major lab available by API, plus the best open-weights model.
- Anchor models carried over from the previous round (at least NB3 and the open-weights model, run
  locally if possible) to detect drift in the same model name and to link rounds.
- Draws: same number per image as round 1.

**Records:** append-only results table (round, date, model, version string returned by the API,
endpoint, price, image, draw, all metrics, format checks), raw outputs archived with checksums.

**Cadence:** a new round every 6 months, or when a lab releases a new major model.
