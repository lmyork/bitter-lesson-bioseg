# Synthesis of the v1.0 reviews (2026-12-18)

Reviews:
- `review-v1.0-deepseek.md` (DeepSeek V4.1 Flash);
- `review-v1.0-sol.md` (GPT-6.2 Sol);
- `review-v1.0-neon.md` (Gemini 4 Neon).

All three used the same brief (`brief-v1.0.md`). Claims marked *checked* were verified against the repository.

## Verdicts

All three call the design defensible and good value at $100, and all three say **not ready to freeze**. None asks for a larger budget or a different overall structure.

## Agreed by all three (adopt)

| Issue | Change |
|---|---|
| **H1 is a rule, not a test.** No null, no multiplicity control over 9 models × 10 studies, no absolute floor. | Test the paired difference Δ = model − 0.8 × NB3 per study with simultaneous one-sided lower bounds (max-t cluster bootstrap over the 90 model × study pairs). H1 holds if ≥ 2 models have Δ's lower bound > 0 on ≥ 5 studies. Report an absolute floor beside it. Validate size by simulation with the real sampler. |
| **Experiment 3b is weak as designed.** | See the zoom and H5 rows below. Use a model-averaged paired bootstrap as primary, or add (1 + treated \| model). Re-simulate power with between-study slope variance. |
| **Prefix balance is only greedy.** | Dry-run the selector on the real pools before freezing. Publish the achieved balance at 5, 10 and 20. Encode the contributor caps in the draw. |
| **Proxy units make intervals too narrow** (Stover blocks, SCS plots, wheat institutions, inferred cell specimens). | Add a cluster-bootstrap sensitivity at the coarsest grouping available (block, URL, institution, contributor, trial) and report design effects. |
| **Format and route confounds** (JPEG Grok and Seedream 4; fal vs OpenRouter). | Cross-provider check: NB3 and GPT Image 2.6 on both providers for the development units (≈ $1.2). Add JPEG-rescored sensitivity on actual T1 outputs, an H2 sensitivity without ByteDance, and logged prompt-expansion settings for all T0 models. |
| **T0 fallback 4 breaks pairing** (GPT Image 2 on fewer images). | Any T0 cut applies to the same panel for all 5 labs. |
| **Stage 2 will almost surely trigger and is unfunded.** | Reframe stage 2 as a funded expansion cohort (positions 11–20), not a precision trigger. H2 stays on positions 1–5. |

## Raised by one or two, verified or clearly right (adopt)

| Issue (who) | Check | Change |
|---|---|---|
| **H5 cannot change its own predictor** (Sol) | *Checked:* the Bhattacharyya distance between Gaussians is invariant under invertible linear transforms, so the CIELAB stretch leaves `bhatt` unchanged apart from clipping. | **Drop H5 from v1.1.** Note a future image-only enhancement test. Its $9.4 funds the matched-context zoom. |
| **Zoom confounds scale with context and blur; 4× is too much for small images** (all; Neon: SCS crops of 75 px) | Correct: ¼ of SCS's short side (≈ 320 px) is ≈ 80 px. | **Matched-context zoom:** the same crop shown (a) at 1× on a grey canvas and (b) scaled to fill the canvas. Context is identical, so only output-grid scale differs (H4). Use **2×** (½-side crop). Full frame vs zoom becomes a descriptive workflow contrast. Report the achieved scale. |
| **Parents at the median sit near the ceiling** (Neon); thin cases should be included (Sol) | Plausible (MV003 and SCS are near ceiling) | Draw parents from the **lower half** of `thick_p10` among stage-1 images. |
| **Inputs are sent as JPEG quality 96** (Neon) | *Checked:* `src/bitter_lesson/openrouter_client.py:85–104` encodes images as JPEG. Every pilot so far received JPEG inputs. | Send the prepared PNG bytes verbatim to every provider. Note in S3 that the pilots used JPEG inputs. |
| **Outputs are read without alpha** (Neon, Sol) | *Checked:* `IMREAD_COLOR` in `scripts/15_compare_models.py` | Use `IMREAD_UNCHANGED`, composite onto black, and check the magic bytes. |
| **Pad, then resize** (Neon) | Correct: resizing to 1024 first and then padding exceeds 1024 | Pad to the aspect, then resize so the canvas long side is 1024. |
| **Grey borders may be cropped or painted** (Neon) | Plausible | The template says the grey border is padding and must be painted black. Pre-flight checks for auto-cropping. Unpad before quality checks. |
| **Pool sizes in §2 used all splits** (Neon) | *Checked* (`audit/independence/summary.csv`): test split holds ALED 20 pots (1 tray), anatomy 45 sections, PRMI 60 tubes | Correct §2. Test split only. Accept a shortfall below 20 for ALED, and report it. |
| **The cell crop's 50% coverage rule uses the reference** (Sol, Neon) | Correct | Use an image-only rule (texture or variance window), or the annotated-region footprint, declared like the LeafVeinCNN `roi`. |
| **The instance decoder is tuned on NB3** (Neon, DeepSeek) | Correct (`decode_vivid_instances` constants) | Test on synthetic labels in non-NB3 palettes and at all model grids before the freeze. |
| **H3 predictors are collinear and IoU-coupled** (all) | `perim_per_area` and `thick_p10` are strongly anti-correlated | Family B tests **`thick_p10` and `bhatt`** (Holm across 2). Boundary density is reported. A tolerant-F1 meta-analysis (single-target studies) is a **co-primary sensitivity**. |
| **Predictors must be computed on the prepared inputs** (DeepSeek) | Correct | Compute after §5.2 crops, on the 1024 grid, before selection. |
| **The mIoU zero-union convention differs** between wheat and anatomy (DeepSeek) | Correct | One rule: a class absent from both prediction and reference is excluded; background is included. |
| **Balanced selection inflates within-study ρ** (DeepSeek) | Correct: range enhancement | State that H3 estimates the association in the balanced benchmark sample. Simulate the inflation and report it. |
| **Pre-flight costs are not budgeted** (Neon); the contingency is thin (all) | Correct | Budget a pre-flight line and raise the contingency to about 12%. |

## Disagreements and resolution

| Point | DeepSeek | Sol | Neon | Resolution |
|---|---|---|---|---|
| **Colony counting (CFU)** | Do not add. If forced, MIPRO in place of MV003. | Replace **Stover** with **AGAR**, if a plate-level split passes audit. Keep MV003: fungal growth area and colony counting are different measurements. | Reject MIPRO. Keep MV003 and add AGAR in round 2, *or* replace MV003 (or Stover) with AGAR. | **MIPRO is out** (*checked:* semantic masks, lawns merge colonies, median 5 components per plate, plates repeat across ages and splits). Whether to add CFU is the author's decision; options below. |
| **CFU metric** | instance F1 or mask IoU; count error as the trait | box instance F1 at IoU ≥ 0.5; count MAE and signed bias as traits | detection F1 (centroid in box); signed relative count error as the trait | If added: **detection F1** (one-to-one matching, predicted centroid inside a reference box), with **count bias and MAE** as traits. A binary palette ("each colony a separate red dot or blob"), decoded by connected components, not the vivid instance decoder. Excluded from the mask-based H3 and H4. |
| **Zoom level** | keep 4×, more parents | measure achieved scale | 2× | 2×, matched context, with achieved scale reported |
| **Grok in Experiment 3b** | — | — | drop (JPEG) | Keep Grok in Experiment 1. Drop it from 3b and from the second draws (−$5): JPEG adds noise to a scale test. |
| **H1** | formal test or descriptive | composite order-statistic p | max-t bootstrap band | max-t simultaneous band (it gives intervals as well as the decision) |

## CFU options for the author

| Option | Gain | Cost |
|---|---|---|
| **A. Replace Stover with CFU** (Sol) | Adds the most common microbiology assay. Removes the study with the weakest independence (no site or date, proxy units). Keeps your fungal plates, so two distinct microbial measurements. | Loses the residue task, which is new 2026 data and contamination-safe. Field coverage is then wheat plus SCS (UAV). |
| **B. Replace MV003 with CFU** (Neon alternative) | One microbial study, and the harder and more common one. MV003 is near ceiling (IoU about 0.93) and adds little discrimination. | Loses your fungal data and its balanced strain × nitrogen design and U-Net comparison. MV003 could stay as a supplementary showcase. |
| **C. Keep the 10; CFU in round 2** (DeepSeek, Neon) | No change to v1.0. | The common assay is missing from round 1. |

**CFU datasets** (all with box annotations; licences and splits to audit):
- **AGAR:** about 18k plates, 5 microbes, controlled imaging.
- **ADBC** (Sci. Data 2023): 369 phone photos, 24 species; boxes for 6 species; counts per image; Figshare.
- **ORE/Zenodo colony set:** about 500 images with a split, CC BY.

Prefer the one with a plate-level split and distinct plates, and prefer countable plates (5–80 colonies).

## Budget after the adopted changes (draft)

| Part | Cost |
|---|---|
| Pre-flight (10 development units × 15 models, plus the cross-provider check) | $8.4 |
| Experiment 1, stage 1 (100 × 10 T1) | $39.0 |
| Experiment 2 (50 × 5 T0) | $16.5 |
| Experiment 3b: matched-context 2× zoom, 32 parents × 2 new arms (no Grok) | $20.4 |
| Second draws (16, no Grok) | $5.1 |
| **Subtotal** | **$89.4** |
| Contingency (≈ 11%) | $10.6 |
| **Cap** | **$100** |

## Addendum: keeping a separation test (author's question, 2026-12-18)

H5 failed only because a *linear* colour stretch cannot change Gaussian overlap (`bhatt`). A separation test is still possible with a transform that changes overlap.

**Proposed H5′ (separation challenge, degrading direction):**
- **The transform:**
  - add i.i.d. Gaussian noise in CIELAB, isotropic and the same at every pixel, then convert back to sRGB;
  - the transform is not spatial and not directional, so the mask is used only to set the dose.
- **The dose:** set per parent, before any call, so that the realised `bhatt` falls to 50% of the parent's. The class means are unchanged, so ΔE between means stays fixed.
- **Why the degrading direction:** it avoids the ceiling problem. A high-scoring parent has room to fall, but not to rise.
- **Parents:** 3 per study from the **upper half** of `bhatt` among the stage-1 images (8 mask-based studies, 24 parents), separate from the zoom parents (lower half of `thick_p10`).
- **Hypothesis:** the target score falls under the challenge (paired difference < 0). It sits in family C with H4 (Holm across 2).
- **Interpretation:** the noise adds σ²I to both class covariances, so Mahalanobis separation shrinks while the means stay fixed. A drop in score shows sensitivity to overlap, not to mean colour difference. The test also bears on robustness to image noise, and the paper says so.

**Optional dissociation arm** (if pre-flight prices leave room, about $7.7): the earlier linear stretch along the target–background axis. It raises ΔE while holding `bhatt` fixed. Comparing it with the noise arm separates "absolute colour difference" from "distribution overlap".

**Rejected:**
- Partial desaturation: linear, so `bhatt` stays unchanged.
- Full greyscale: mask-free and realistic, but it removes chroma entirely and cannot hold ΔE fixed. Kept as a descriptive option for a later round.

**Budget with H5′:**

| Part | Cost |
|---|---|
| Zoom (24 parents × 2 arms × 9 models) | $15.3 |
| Separation (24 parents × 1 arm × 9 models) | $7.7 |
| Experiment 3b total | $23.0 |
| Subtotal (with the rest of the draft budget above) | $92.0 |
| Contingency | $8.0 |
