# Independent review of Study 2 design v1.0

## 1. Verdict

Defensible, unusually careful, and good value at $100. Ten labs × ten studies, with unconditional scores, per-model ceilings, paired comparisons and a pre-specified freeze, is a credible breadth measurement; Emergence and Limits are coherent additions. Register only after all §14 items are done.

Biggest threats, ranked:

1. **H1 is not a test and mixes unlike metrics.** The "≥2 models at ≥80% of NB3 on ≥5/10 studies" rule has no null distribution, no multiplicity control across nine models × ten studies, and an unstable denominator when NB3 is near zero or metric ranges differ. At n=10/study, pass/fail is noisy.
2. **Experiment 3's inference is weaker than its rhetoric.** H3 uses predictors used to balance the sample, pools correlations of unlike metrics, and H3b is partly mechanical for IoU on thin structures. Experiment 3b has 24 parents, a random-slope LMM with 8 study clusters, conditional H4r outside Holm, and manipulation confounds.
3. **Independence.** Several units are proxies (`docs/metadata-issues.md`): Stover blocks of 50, SCS plots without trial metadata, wheat institutions without plot IDs, inferred cell specimens. Unit bootstrap intervals will be too narrow if proxies correlate; population inference is disclaimed but design-based uncertainty is still needed.
4. **Format/route confounds.** JPEG-only Grok/Seedream 4 and fal (4 labs) vs OpenRouter (5 labs) remain confounded with lab/time; handicaps are quantified only on reference round-trips.
5. **Budget fragility.** A template revision would consume the whole $7.7 contingency; fallback 4 breaks OpenAI pairing.

## 2. Study selection and CFU

**Do not replace any study with CFU counting.** CFU is a count trait derived from colony instances, not a new segmentation type; MV003 already supplies the microbial-plate domain. Both plate pilots are near ceiling for NB3 (MV003 IoU 0.90–0.93; MIPRO 0.88–0.95; `docs/archive/study-design-v0.4.md`), so a second plate study adds an easy, low-discrimination domain and over-represents plates against plants. A CFU **count error** primary also breaks the equal-weight headline: it is unbounded and differently scaled from IoU/mIoU/F1/SBD.

If added anyway, the least disruptive version is **replace MV003, not a plant study, with MIPRO** (Zenodo 20178469; 111 plates, 8 strains, pixel masks, manual verification). Do not use AGAR (boxes only: no mask IoU, and box-to-mask conversion injects an arbitrary decoder) or MicrobIA (haemolysis is not CFU). MIPRO lacks a released specialist, losing MV003's balanced strain×nitrogen design and U-Net comparison. Use **instance F1 at IoU ≥ 0.5 (Hungarian)** or **colony mask IoU** as primary and **count error as trait**; make count error primary only if the question is explicitly "can models count CFU", then report it separately and exclude it from the headline. Two plate studies would occupy the same large/low-thickness corner (widening H3's plate cluster) and be easy in Experiment 3b. The instance decoder is the main risk: merged colonies, rim and tiny colonies cause split/merge errors that become count errors, so MIPRO needs S1 synthetic-label calibration and a fixed splitting rule; AGAR cannot be tested through that decoder.

## 3. Sampling (§3)

The balanced sequential draw is a defensible purposive/stratified sample: seed-fixed, one image per unit, strata + two predictors, reserves first. Prefixes are balanced only greedily; positions 1–10 cannot cover 10 wheat institutions and 9 predictor cells at once, and 1–5 are coarser. Report per-prefix balance tables; accept H2 on a less-balanced sample.

Two substantive issues:

- **Selection on H3 predictors biases the H3 estimand.** Spreading images evenly over tertiles of `thick_p10` × `bhatt` over-samples predictor extremes relative to a natural sample. Within-study Spearman ρ over ten selected images is not an estimate of the natural association, and Fisher-z variance `1.06/(n−3)` (`scripts/27_meta_analysis.py`) assumes random bivariate sampling. Either weight by inverse inclusion probability, declare H3 to estimate association in the balanced benchmark sample and simulate the bias, or draw H3 images without predictor stratification. Also, `perim_per_area` and `thick_p10` are strongly anti-correlated; Holm over H3a–c does not address collinearity.
- **Compute predictors on prepared inputs after §5.2 crops.** Cells' random window (≥50% mask coverage) changes foreground fraction and thickness; anatomy's Otsu crop does too. Freeze crops first, then compute predictors on the 1024-grid prepared reference; otherwise selection, H3 predictors and Experiment 3b parents are inconsistent.

Independence handling is disclosure, not resolved inference. Cluster bootstrap by "unit" is anti-conservative where the unit is a proxy: Stover blocks of 50 are not biological units; SCS plots lack trial metadata; wheat institutions without plot IDs and inferred cell specimens can repeat. Add block/URL/institution-clustered bootstrap sensitivity and report design effects; near-duplicate checks catch duplicates, not siblings. MV003's plate unit is sound, but "strain × nitrogen × growth stage" gives 18 strata with 30 plates and one day per plate; a 10-image prefix cannot balance 18 strata, so verify day assignment is independent of plate.

## 4. API routing, format, scaling, cropping, padding (§4–5)

- **Provider confound.** NB3 and four labs use fal; five use OpenRouter. Preprocessing, safety filters, seeds and grids may differ, confounding provider with lab. Cheap check: run overlapping models (NB3, GPT Image 2.6) on both providers for the dev units and report the difference.
- **JPEG deviations.** Grok (14/15 JPEG) and Seedream 4 (JPEG only) are declared; reference round-trip quantifies a ceiling, not the actual output handicap. For H2, T0 Seedream 4 vs T1 Seedream 5.5 confounds time with format; add a sensitivity excluding ByteDance or re-encoding T1 outputs PNG→JPEG→decode, and report JPEG-rescored sensitivity for Grok. Document T0 prompt-expansion settings for all models: noted for Seedream 4 and Kontext, not Qwen-Image-Edit.
- **Scaling/cropping.** The 1024-long-side rule, grey pad and reference-resolution decoding are fair and change paper-1 scores; rerunning anchors is right. Cells crops with ≥50% mask coverage select target-dense windows (easy, non-representative); anatomy's image-only Otsu crop is preferable but threshold-sensitive — test on every eligible image before freezing. Nearest-palette decoding without an "unknown" class maps blends to colours; tolerant F1 and S1 calibration partly cover this. Aspect stretch (>1%) should record reframing/cropping too.
- **Pre-flight coverage.** One dev-unit call per study "covering every aspect ratio used" works only if all five aspects appear among the ten dev units; verify and add a call if absent (budget allows exactly 10 dev calls/model).

## 5. Hypotheses and analysis (§7–9)

- **H1.** Replace the binary 80%/5-of-10 criterion with a formal pre-specified rule: e.g. paired per-study model−NB3 differences (relative only where NB3's mean exceeds a pre-set floor, say 0.20), lower confidence bound above a metric-specific margin, and a max-statistic/bootstrap or Holm control over the nine non-Google models. Or demote H1 to descriptive and keep H2 as family A. The equal-weight headline is a labelled summary, not a basis for ratio tests across metrics of different ranges.
- **H2.** Pooling 50 images/lab across 5 labs is reasonable; lab fixed effects and the OpenAI-excluded sensitivity are right. Confirm the bootstrap resamples units within lab and keeps time points paired. Seedream format remains a confound.
- **H3.** Pooling within-study ρ across different primary metrics (mIoU, SBD, IoU, F1) is not obviously valid: IoU's mechanical sensitivity to thinness differs from tolerant F1. Make H3 on a geometry-tolerant common score (tolerant F1/common boundary F1) co-primary or pre-specify it as the key sensitivity. The "target" for multi-class wheat and anatomy ("tissue regions") is undefined in §8.2; fix it. Spearman n=10 plus REML/HK-SJ with 10 studies gives wide intervals; do not over-interpret τ²/I².
- **H4/H5.** The LMM `(1 + treated | study)` with 8 studies is optimistic; random-slope variance and Satterthwaite df with 8 clusters are fragile. Add `(1 + treated | model)` or make a model-averaged paired bootstrap primary. H4r is conditional on H4, outside family C's Holm; include it or mark exploratory. Power d≈0.6 with 24 parents is a target; at d=0.4 power is ~40–50%. Raising to 32 parents (~$6) would help.
- **Zoom confounds.** Zoom changes feature scale, output pixels per original region and context at once; the 8-parent context check is descriptive and underpowered. The crop uses the reference mask (≥5% target), so both zoom and parent are scored on a target-enriched region; report that scope. Define crop side from the prepared padded parent (a quarter of the shorter side ≠ 4× for non-square parents after 1024 resizing).
- **Separability leakage and dose.** The CIELAB stretch uses mask-derived means/direction/midpoint; no spatial mask enters the image, which is acceptable, but the transform is reference-dependent and the target class is ambiguous for multi-class images. The 10% clipping rule makes dose vary (s=2 vs 1.5); pre-specify and report realised `bhatt` gain for every parent; test identity at s=1 and monotonicity at s=2. Clipping can alter non-target classes and traits, and the ring around thick targets may include target pixels, diluting contrast.

## 6. Budget (§10)

Sensible overall. Exp1 at $39 is the core; Exp3b at $21.8 (22%) is the most expensive secondary component. The $7.7 contingency is thin: a full re-pilot after a template revision costs $7.2. State a mid-window stop rule and retry-cost policy. Fallback 4 ("GPT Image 2 on 30 of 50 T0 images") breaks OpenAI pairing; apply the same cut to all T0 models or drop OpenAI visibly. Within $100 I would cut second draws 20→15 (−$2), keep the context check, and add 4–8 Exp3b parents (~$3–6) if prices hold. Stage 2 ($39) is unreachable at $100.

## 7. Earlier reviews (§13)

Resolved: model-agnostic prompts, alpha/format handling, Populus replacement, seed/cache fixes (pending), unit audit, CIELAB, unconditional scores, drift controls, multiplicity families. Not fully resolved:

- **Metric inconsistency.** Wheat's "zero union scores 0" vs anatomy's "zero union omitted" penalises wheat when a class is absent in both; use one convention (absent-both excluded, background included). H1's ratio and H3's pooled ρ still cross unlike metrics.
- **Width/source confound.** Part 2 is dropped and tolerant F1 is secondary, but H3b remains partly mechanical for IoU and H4r is conditional; make tolerant-F1 H3 co-primary.
- **Validity calibration/unit proxies.** Calibrating validity on pilot outputs is mildly circular; use synthetic controls and hold out pilot examples. Stover/SCS replies are optional while proxies are used; report clustered sensitivity.
- **Freeze completeness.** LeafVeinCNN CNN test leaves, tree IDs, anatomy/cell crops, decoder/zoom/separability tests and simulated-output analysis remain to do.

## 8. Top five changes before freezing

1. **Make H1 a pre-specified test or demote it to descriptive:** metric-specific/floored margins, multiplicity control over nine models, no unlike-metric ratio criterion.
2. **Fix H3 and metrics:** one mIoU zero-union convention; define target classes; compute predictors after §5.2 crops; make a geometry-tolerant score co-primary; address selected-predictor bias and collinearity.
3. **Strengthen Experiment 3b:** raise parents to ≥32; add model×treated variation or make the paired bootstrap primary; include H4r in Holm; verify dose and report context limits.
4. **Disclose format/route confounds:** cross-provider check, JPEG-rescored sensitivity on actual T1 outputs, Seedream H2 sensitivity, T0 prompt-expansion settings.
5. **Tighten sampling/independence/budget:** prefix balance at 5 and 10; proxy-cluster bootstrap; fix fallback 4 pairing; budget the template revision and cap stop rule; finish §14.
