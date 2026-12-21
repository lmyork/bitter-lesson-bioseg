# Independent review of study v2

## 1. Verdict

Fund a revised version of section 0 of `docs/study-plan-v2.md`. Showing several generators working on the same newly sampled specimens, alongside failures that matter for measurement, would be compelling. The biggest threat is attributing a difference between imaging systems to root width. Two within-source comparisons would give a defensible result about associations, while a mechanism would require an intervention.

## 2. Threats to validity, ranked

1. **Source and geometry.** Use PRMI Q3 versus Q4 for contrast among thin roots. Use DeepRootLab Q2 versus **its own Q4** for width at low contrast. I counted 75 Q2 and 62 Q4 pipes, with 58 in both, in `output/analysis/deeprootlab_screening.csv`. PRMI has 74 Q3 and 180 Q4 tube-seasons, with 51 in both. Five of nine Q1 units are papaya, which has no Q4 here (`output/analysis/prmi_screening.csv`). Drop Q1 from inference. Within each source, match distinct units by collection-year or pipe acquisition year, then minimize the difference in the other continuous predictor. Allocate units jointly without reuse. Check foreground fraction balance too. DeepRootLab medians are 4.93% versus 0.89% in Q2 versus Q4. Report residual imbalance and restrict interpretation to root-positive images.

2. **An impossible fresh sample.** All eight Populus trees entered development (`audit/independence/populus_veins_units.csv`, `scripts/16_vein_strategies.py`). Keep veins in the supplement. Map old wheat offsets to filenames before excluding development units or label wheat exploratory. Reserve hidden and demonstration units first. Check duplicates across development, reserved and new sets. Report confidence in each unit definition. URLs, inferred specimens and numbered sections cannot guarantee independent plants (`docs/metadata-issues.md`). Public holdouts may have appeared in generator training. Describe zero-shot as prompting only. Seek a small unpublished external set with permission for API use.

3. **Width partly predicts the metric by construction.** In `manuscript/main.tex`, width correlated 0.937 with IoU after shifting the reference one pixel. Repeat that control and report contour F1 and signed root area error alongside IoU. Freeze strata on the 1024-long-side proxy and encoded OpenCV Lab distance (15 and 38). Also calculate projected widths on actual unpadded grids. The equal-area sizing in `scripts/15_compare_models.py` differs from `scripts/18_screen_prmi.py`. Never reassign strata after generation. Neither cutoff is a biological limit (`docs/quadrant-screening-results.md`).

4. **Prompt and format selection.** Freezing NB3-tuned wording may preserve an advantage. Write short templates from annotation rules, disable rewriting where possible and allow no model-specific tuning. Test identical disjoint pilot inputs per task type. Gate only technical delivery of a readable PNG at allowed dimensions. Publish all candidates and failures. Measure alignment and palette compliance separately. Reference-based alignment gates select on accuracy. Use opaque black background for everyone unless all support alpha. A PNG can lack an alpha channel. If using transparency, preserve channels on both cache and live reads and apply the 128 cut in `scripts/17_transparent_background.py`. The comparison runner reads color only.

5. **Decoder and endpoint flexibility.** Test perfect synthetic labels through resizing, padding and decoding before inference. Quantify merges from the instance decoder in `src/bitter_lesson/metrics.py`. Keep its thresholds fixed. Use per-image four-class wheat mIoU including background (zero union scores zero), nine-class anatomy mIoU including background (omit zero unions), rosette SBD, Hungarian instance F1 at IoU ≥0.50 for cells, and foreground IoU for lesions and roots. This follows script 15. Table S1 in `manuscript/supplement.tex` differs for wheat and cells. Report head IoU, leaf and cell count MAE separately. Foreground Dice rewarded an all-foreground cell mask.

6. **False replication and drift.** Script 15 fixes Qwen's seed at 1 and caches by stem within model and dataset. Assign distinct draw seeds where supported and key caches by complete request plus draw ID. Interleave models in randomized image blocks. Pin revisions or timestamp aliases and repeat disjoint sentinels at the end. Report version changes separately. Choose models by published budget and lab coverage before testing. Disclose that scores in `output/model_comparison/` were already visible.

## 3. Hypotheses and primary endpoints

Average two draw scores within each unit and model. Score refusals and undecodable outputs zero after fixed transport retries. Show completion rates and conditional scores too. Apply Holm correction across three one-sided tests at familywise 0.05. A nonpositive estimate relative to the null contradicts the predicted direction. A positive estimate failing correction is inconclusive.

- **H1.** NB3 and Qwen both exceed 0.50 lesion IoU on the same photo more than half the time. Count joint successes across 20 distinct source photos. Use an exact upper-tail binomial test against 0.5 assuming independent photos with a common success probability. At the strictest Holm step, 16 of 20 suffice (p = 0.0059), while 15 fall short (p = 0.0207). This is a demonstration threshold, without a claim of agronomic adequacy.
- **H2.** NB3 mean root IoU is higher in PRMI Q3 than Q4. Test the matched pair differences against zero by one-sided paired t test.
- **H3.** NB3 mean root IoU is higher in DeepRootLab Q2 than Q4. Use the same paired test.

Show differences and 95% intervals. Resample whole matched pairs or breadth units, keeping models and draws together. Treat other model contrasts, interactions and trait analyses as exploratory. Never average unlike task metrics.

## 4. Sample size and precision

Filtering `output/analysis/all_68_images.csv` to zero-shot gives sample SDs of 0.178 for root IoU, 0.186 for lesion IoU and 0.066 for rosette SBD. At ten units the approximate 95% t half-widths are 0.127, 0.133 and 0.047. Ten supports illustrations. For independent root groups, 80% power at two-sided 5% needs a gap near 2.8 × 0.178 × √(2/n), or 0.22 at ten and 0.16 at twenty per group. Matching may help. Pilot repeats, selection, unknown pair covariance and multiplicity make these planning estimates only. Target 20 pairs per root comparison, 20 lesion photos and ten units per remaining task. Publish shortfalls after reserves.

## 5. Impact per dollar

Keep NB3, Qwen, Seedream and FLUX. Cut NB2.1, optional premium models, new SAM runs and demonstrations. Two family members cannot establish a generation trend. At section 7 rates, 140 images × two draws × $0.12 across four models costs $33.60, about $37 with 10% pilot allowance. Verify actual rates first. At a hard $35 cap drop FLUX before reducing units. Preselect a fixed number of root-free controls if funds permit and report false foreground area.

**Headline figure.** Show the same lesion, rosette and matched root examples across models beside their references. Select examples by seeded draw before inference and display draw one. Beside them plot every unit's score, mark failures and annotate leaf count errors. Readers can see both the maps and how typical they are.

## 6. Pre-registration checklist

- [ ] Date and archive one protocol, code revision, inclusion rules, pilot IDs, spending cap and fallback order.
- [ ] Log matching as an amendment to `audit/independence/README.md`. Freeze eligible pools, reserves, cluster quotas, matching algorithm, tie breaks, seeds, duplicate decisions and image/mask hashes in `selection_v1.0.json`.
- [ ] Archive prompts, input bytes, grids, palettes, decoder tests, gate thresholds, retry limits, draw schedule and drift policy.
- [ ] Freeze hypotheses, missingness rules, analysis code, interval method, multiplicity and figure selection. Log each request ID, timestamp, settings, revision, raw response, dimensions, format, alpha, checksum and cost as collected.

## 7. Disagreements

Drop the three-way mixed model and reconcile section 0 with the older three-draw and two-shot text. The +0.104 vein result changed wording, background, API settings and format together. Call it a post hoc protocol gain. Re-encoding identical PNGs to JPEG offline can illustrate compression sensitivity cheaply, without identifying the cause of the original gain.
