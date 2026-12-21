# Study 2 design v0.3: benchmark v1.0, round 1 (draft, 2026-12-17)

Status: proposal. Nothing has been run under this design. This document replaces v0.2
(`docs/study-design-v0.2.md`), which is kept as the record of the reviews, the pilots and the pipeline
checks. Changes from v0.2:

- the root comparisons (Part 2) are dropped;
- soil roots become an ordinary task;
- every model, including the older versions, is run on the whole sample;
- the size per task is left open (10, 15 or 20), with costs for each.

## Paper structure

1. **Experiment 1: benchmark (round 1).** The current models on a sample drawn from seven tasks. This sample becomes the frozen benchmark test set.
2. **Experiment 2: emergence.** The oldest available model from each of the five labs on the same images, showing that the ability has only appeared recently. It shares the runs of Experiment 1 and is reported as its own part of the paper.
3. **Supplement:**
   - pipeline checks: round-trip ceiling, resize rule, PNG vs JPEG, output-validity rule, reproduction of the published scores;
   - the 7-image model pilot and the version examples figure;
   - the prompt-development log;
   - a summary of the first paper, which is cited rather than repeated.

The finer analysis of why roots are hard (contrast within PRMI, width within DeepRootLab, zoom) is
deferred to a later round or a separate study for cost reasons. The zoom test is an optional add-on
(below).

## Tasks

| Task | Primary metric | Trait metric | Unit | Fresh units available |
|---|---|---|---|---|
| Wheat organs (GWFSS) | 4-class mIoU | head area bias | plot/photo | ~736 (map development picks to file names first) |
| Rosette leaves (ALED) | SBD | leaf count error | pot | ~31 (40 pots minus ~9 used) |
| Epidermal cells | instance F1 at IoU 0.5 | cell count error | specimen, ≤3 per contributor | ~27 (37 minus 10 used); check contributor spread for n = 20 |
| Leaf lesions (PlantSeg) | lesion IoU | lesion area bias | source photo, test-only URLs | 1,520 test URLs minus 206 shared with train |
| Root anatomy | 9-class mIoU | aerenchyma area bias | section, duplicates merged | ~122 |
| Soil roots (PRMI) | root IoU (boundary F1 alongside) | root length or area bias | tube, one image each, `has_root` only | ~250 tubes (minus the 10 used) |
| Veins (Populus) | vein IoU | vein density bias | leaf; all 8, descriptive only | 0 fresh |

- **n per task: 10, 15 or 20**, to be chosen by the budget below. Veins are always the 8 leaves.
- **Images:** 6n + 8, so 68, 98 or 128.
- **Selection:** units are drawn with a fixed seed from fresh units only, before any call, and recorded with checksums.
- **Anatomy crop:** derived from the image alone, never from the reference.

## Models

Each of the five labs contributes its newest model (Experiment 1) and its oldest model still
available (Experiment 2). All are called through fal, with PNG output where the endpoint allows it.
The in-between versions (NB2, NB2.1, GPT 2.5) are dropped, as decided on 2026-12-17.

| Lab | Newest (Exp 1) | $/image | Oldest available (Exp 2) | $/image |
|---|---|---|---|---|
| Google | Nano Banana 3 (Dec 2026); anchor across rounds | 0.076 (fal); 0.041 on OpenRouter if its PNG route is used | Nano Banana 1 (Aug 2025) | 0.04 |
| OpenAI | GPT Image 2.6 Sunburst (Nov 2026) | 0.062 (measured) | GPT Image 2 (Apr 2026); 1, 1-mini and 1.5 are shut down | 0.19 (measured) |
| ByteDance | Seedream 5.5 (Nov 2026) | 0.03 | Seedream 4 (Sep 2025); no PNG or prompt-expansion-off option | 0.03 |
| Black Forest Labs | FLUX 3.1 (Dec 2026) | 0.03 | FLUX.1 Kontext Pro (May 2025) | 0.04 |
| Alibaba | Qwen Image 3 Edit (Jul 2026); open weights, anchor | ~0.02 | Qwen-Image-Edit (Aug 2025); open weights | 0.03 per megapixel |

- **Not included:**
  - NB Pro (author's decision);
  - the in-between versions;
  - SAM 3 (reported only as a negative result from development).
- **Archiving:** closed models are retired between rounds, so every output and its request date are kept. The Qwen models can always be rerun locally.

## Size and cost

Each model gets 1 draw per image plus a 2nd draw on a random 20% (1.2 calls per image), plus a pilot
of 2 reserved units per task (14 calls).

| n per task | Images | Calls per model | Newest five (Exp 1) | Oldest five (Exp 2) | Total | Total + 10% contingency |
|---|---|---|---|---|---|---|
| 10 | 68 | 96 | $21 | $32 | $53 | $58 |
| 15 | 98 | 132 | $29 | $44 | $73 | $80 |
| 20 | 128 | 168 | $37 | $56 | $93 | $102 |

- **Newest five:** $0.22 per image.
- **Oldest five:** $0.34 per image, of which GPT Image 2 alone is $0.19.
- **Optional zoom test:** adds about $13.
- **Possible saving:** running NB3 through OpenRouter's PNG route would save about $0.035 per image.

## Protocol

- **Prompts:**
  - one template per task type (semantic, instance, binary), written from each dataset's annotation rules;
  - class list, colours and opaque black background, with no model-specific wording;
  - prompt expansion off where a model allows it.
- **Prompt development:**
  - only on reserved development units, never test units, with the same budget for every model;
  - stop by a fixed rule, and publish the log in the supplement;
  - templates freeze before any test call.
- **Output:**
  - PNG at the input aspect ratio, about 1K on the long side;
  - images larger than the output grid (two vein leaves) are handled by a rule set in advance;
  - format, size, channels and checksum are recorded.
- **Decoding:**
  - nearest palette colour with centred resizing (`BL_LABEL_RESAMPLE=centred`), then the existing task decoders, frozen;
  - every image is reported with its round-trip ceiling;
  - a shift-corrected score is reported as a secondary measure.
- **Output validity:**
  - an output is a failure if too little of it is in the palette colours, which catches a photo returned with small edits (NB1 scored 0.42 that way);
  - the threshold is set from perfect-label tests, not from model outputs;
  - failures and refusals score 0 and are reported as compliance.
- **Running:**
  - all calls within 48 hours, with models interleaved in random image blocks;
  - fixed seeds per draw, and the cache keyed by request and draw;
  - request ID, time, endpoint, version and cost logged for every call;
  - sentinel images repeated at the end to check for drift.

## Confirmatory claims (Holm across two, familywise 0.05)

Draws are averaged within each unit and model first. Failures score 0.

- **H1 (across labs, Exp 1).** At least two non-Google newest models reach at least 80% of NB3's mean primary score on at least three of the six drawn tasks. Comparisons are paired per unit, with cluster bootstrap 95% intervals.
- **H2 (emergence, Exp 2).** Pooled across the five labs and the tasks, and paired per image, the oldest available models score lower than the newest. Each lab's difference is reported with its interval, as a description.

**Descriptive:**
- every model × task, with 95% intervals and its ceiling;
- score against release date for each lab;
- compliance and failure types: photo edits, refusals, misalignment;
- trait errors;
- draw-to-draw variation;
- comparison with specialist models where the test split matches (PRMI, anatomy, veins; ALED with caveats).

## Pipeline status before the freeze

| Item | Status |
|---|---|
| Centred resizing as a switch; old scores reproduce under legacy (125/125) | done (`scripts/21_verify_rescoring.py`, `tests/test_resample.py`) |
| PNG output for every model, including a one-call test of NB3 through OpenRouter | to do |
| Output-validity rule, with its threshold from perfect-label tests | to do |
| Fixed seeds per draw; cache keyed by request and draw (script 15) | to do |
| Output-size rule for images larger than the output grid | to do |
| Image-only anatomy crop | to do |

## Before the first call (pre-registration)

1. `selection_v1.0.json`: units, seeds, reserves, checksums of images and masks, and the near-duplicate log.
2. Frozen prompt templates, decoders and metrics, with the perfect-label tests passing.
3. Model manifest: endpoints, settings, seeds, freeze date, retry rule and spending cap.
4. Analysis code for H1 and H2, the bootstrap seed and the missing-output rule. Tag the repository and archive the protocol with a date.

## Open decisions for the author

1. n per task: 10, 15 or 20.
2. Whether to add the zoom test (~$16).
3. Anatomy crop: centre crop or thresholded section.
4. Whether to wait for contributed hidden images before round 1, or start the hidden set in round 2.

## Pilot: oldest models from ByteDance, BFL and Alibaba (2026-12-17)

Same 7 median cases and prompts, one draw each, legacy resize rule. The table shows mean primary
score relative to NB3 for the oldest and newest model of each lab.

| Lab | Oldest → newest |
|---|---|
| Google | NB1 0.48 → NB3 1.00 |
| OpenAI | GPT 2 0.40 → GPT 2.6 Sunburst 0.88 |
| ByteDance | Seedream 4 0.44 → Seedream 5.5 0.77 |
| Black Forest Labs | Kontext Pro 0.20 → FLUX 3.1 0.66 |
| Alibaba | Qwen-Image-Edit 0.20 → Qwen Image 3 0.66 |

- **Every lab improves, by 1.7× to 3.3×.** The one exception is Seedream 4 on cells (0.90, against 0.73 for 5.5).
- **Failure types among the oldest models:**
  - Kontext invented a new 12-leaf rosette with text, returned a blank image for lesions, and recoloured the photo for wheat and roots.
  - Qwen-Image-Edit returned the rosette photo almost unchanged.
  - Seedream 4 drew blocky lesion masks and flooded the soil-root image.
- **The newest models invent roots.** Seedream 5.5, FLUX 3.1 and Qwen 3 add lateral roots and fragments that are not in the image.
- **Cost (balance change, 7 requests each):** Qwen-Image-Edit $0.24, Seedream 4 $0.18, Kontext Pro $0.30.
- **Output formats:** Seedream 4 returned JPEG, as expected. Kontext matched sizes only roughly (for example 1024×768 for a 4:3 request).
- **Problem for the output-validity rule:**
  - The share of pixels in palette colours cannot be the test on its own. Qwen 3's lesion output is a clean flat drawing that adds an unrequested green "leaf" class, so only 25% of its pixels are palette colours, yet it scores 0.61.
  - The rule needs to separate photo-like outputs from clean drawings with extra colours, for example by the number of distinct flat colours and the local texture, not by palette match alone.
- Examples: `output/model_comparison/oldest_vs_newest_examples.png`.
