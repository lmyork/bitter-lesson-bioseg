# Independent Design Review: Multi-Model Plant Segmentation Study

## 1. Verdict

The scope in `docs/study-plan-v2.md` (§0) is **compelling in concept, but not yet defensible**. Showing that several labs' generators produce usable plant masks—and predicting failures from width and contrast—will excite plant scientists without overclaiming. **Two major flaws threaten validity:** (1) Part 2 confounds root width with imaging source (PRMI vs. DeepRootLab) and relies on raw IoU, which drops geometrically for thin features (`manuscript/main.tex`, 1-px shift $\rho=0.937$); and (2) the protocol locks in NB3-tuned prompts, decoders, and RGBA transparency that other fal models do not natively output. Fix both and shift duplicate-draw spend into larger independent samples to stay rigorous within $35–$100.

## 2. Threats to Validity (Ranked)

1. **Width confounded with source and IoU geometry (Part 2).** Comparing PRMI thin/low (median contrast 17.2) to DeepRootLab thick/low (median contrast 4.7; `output/analysis/prmi_screening.csv`, `output/analysis/deeprootlab_screening.csv`) conflates width, contrast, camera, soil, species, and annotation style. Raw `root_iou` also drops mechanically with width (`manuscript/main.tex`).
   *Fix:* De-confound within source. Test **contrast within PRMI** (Q3 thin/high vs. Q4 thin/low; 74 vs. 180 tubes) and **width within DeepRootLab** (Q2 thick/low vs. Q4 thin/low; 75 vs. 62 disjoint pipes). Add a causal 2× crop zoom on 10 thin roots. Pair IoU with a width-invariant metric (`boundary_f1` in `src/bitter_lesson/metrics.py` or skeleton F1).

2. **NB3 protocol bias (RGBA transparency, prompts, decoders).** `docs/study-plan-v2.md` (§0, §2) requires transparent backgrounds (`alpha=0`), but `scripts/17_transparent_background.py` tested RGBA only on NB3. In `output/model_comparison/`, `seedream55`, `flux31`, `qwen3`, and `gpt26` all returned 3-channel RGB PNGs. Asking RGB-only editors for transparency invites checkerboard or grey artifacts. Also, `datasets.xml` prompts and `decode_vivid_instances` (`src/bitter_lesson/metrics.py`, 9 hand-tuned thresholds) were tuned on NB3 JPEGs.
   *Fix:* Mandate lossless RGB PNG (`output_format="png"`) with solid `#000000` background for all models. In `output/model_comparison/results_nb3fal.json`, RGB PNG alone lifted NB3 vein IoU from 0.475 to 0.545 (`seedream55` hit 0.547). Freeze minimal, model-agnostic templates after a 2-unit/task dev pilot scored across all models.

3. **Populus veins cannot deliver $n=10$ and is dev-exposed.** `docs/study-plan-v2.md` (§0) budgets $n=10$ for six tasks, but `audit/independence/summary.csv` and `docs/metadata-issues.md` show only **8 annotated Populus scans exist**, all tuned on in `scripts/16_vein_strategies.py`.
   *Fix:* Cap Populus at $n=8$ (no hidden split) and label it a *matched-specialist replication set (dev-exposed for NB3)*, separate from the five naive tasks.

4. **Small $n$ per cell and inefficient draw spend.** At $n=10$, high-SD tasks (`wheat_gwfss`, `roots_prmi`, `plantseg_disease`; SD 0.16–0.19 in `output/analysis/all_68_images.csv`) have 95% CIs of $\pm 0.11$–$0.13$. Doubling draws on every image wastes power because between-image variance dwarfs draw variance (§4). Also, `scripts/15_compare_models.py:178` hardcodes `seed=1` for `qwen3`, duplicating repeat draws.
   *Fix:* Run 1 draw on $n=15$ units/cell plus a 2nd draw on a random 20% subset. Remove `qwen3`'s hardcoded seed and log seeds per call.

5. **Units, metadata gaps, and oracle cropping.** Treating draws or repeated frames as independent inflates $n$. `audit/independence/README.md` defines units well, but `docs/metadata-issues.md` flags missing plot IDs in 3 of 10 GWFSS institutions and unknown specimen IDs in `root_anatomy` and `plant_cells`. Also, `src/bitter_lesson/datasets/root_anatomy.py:49` crops from the GT mask box.
   *Fix:* Average draws within image first (1 image/unit); cluster bootstrap by `cluster`. Replace `root_anatomy` GT cropping with an image-derived crop (like `populus_veins.py`) or scope it as post-localization labelling.

6. **Format-gate fairness and survivorship bias.** Pilot outputs (`output/model_comparison/`) show `qwen3` distorting 3:4 veins to `1776×2048` and `flux31`/`qwen3` shifting masks 6–8 px. Dropping failing models or bad outputs inflates means.
   *Fix:* Retain all pre-registered models. Report both **format compliance rate** (valid PNG, exact aspect ratio, palette QC $\ge 85\%$, shift $\le 4$ px) and **unconditional score** across all drawn units (unparseable = 0); put compliant-only scores in supplement.

7. **Metric inconsistency and trait blindness.** `scripts/15_compare_models.py` uses `miou` (wheat) and `f1_050` (cells), while `output/analysis/all_68_images.csv` uses `head_iou` and `sbd`. Pixel overlap also hides trait errors (cell FBD 0.942 despite +35% overcounting, `manuscript/main.tex`).
   *Fix:* Freeze one primary overlap/instance metric plus one biological trait metric per task (count MAE, area bias, skeleton recall).

8. **Multiple comparisons.** Five models × six tasks + four root cells yields >60 contrasts.
   *Fix:* Limit confirmatory $p$-values to 3 pre-registered hypotheses (§3) with Holm correction; report model-by-task tables descriptively with 95% CIs.

9. **Pretraining contamination.** All seven datasets are public (2019–2026); web-scraped PlantSeg photos likely sit in training corpora.
   *Fix:* Frame claims around zero-shot *prompted mask generation*, not guaranteed unseen images. Add 10–15 unpublished contributed images if secured before freeze.

10. **Model drift and cost-driven exclusions.** Hosted fal endpoints can silently update. Dropping OpenAI (`gpt26`) solely for cost weakens the "across labs" claim.
    *Fix:* Finish all calls within 48 hours and log request IDs, timestamps, and endpoint slugs. Reallocated draw spend (§5) funds `gpt26`.

## 3. Hypotheses and Primary Endpoints

- **H1 (Cross-lab generality, Part 1):** At least two non-Google models reach $\ge 80\%$ of NB3's mean primary score (or within $-0.10$ absolute) on $\ge 3$ of 5 naive tasks, with $\ge 80\%$ format compliance.
  *Metrics:* `wheat_gwfss` = 4-class `miou` (`head_iou` secondary); `arabidopsis_aled` = `sbd`; `plant_cells` = `f1_050`; `plantseg_disease` = `lesion_iou`; `root_anatomy` = `miou_9cls`.
  *Test:* Paired difference (model $-$ NB3); 95% cluster-stratified BCa bootstrap CI.
  *Negative:* Fewer than two non-Google models pass on $\ge 3$ tasks, or compliance $< 80\%$.

- **H2 (Generation progress, Part 1):** NB3 beats NB2.1 across the 5 naive tasks.
  *Test:* Paired NB3 $-$ NB2.1 per image; two-sided Wilcoxon signed-rank test per task (Holm-corrected across 5 tasks) plus pooled standardized paired effect.
  *Negative:* Median gain $\le 0.02$ or Holm $p \ge 0.05$ (pilot `nb21` beat `nb3` on `plant_cells`: 0.936 vs. 0.703).

- **H3 (Width and contrast, Part 2):** Within PRMI thin roots, high contrast (Q3) beats low contrast (Q4); within DeepRootLab low-contrast roots, thick roots (Q2) beat thin roots (Q4) on a width-invariant metric.
  *Metrics:* `root_iou` and 5-px contour `boundary_f1` (`src/bitter_lesson/metrics.py`).
  *Test:* Mixed model per source: `score ~ group + (1 | model) + (1 | unit)`, plus continuous `log(width_out_px)` and CIELAB contrast slopes (Holm-corrected across 2 tests).
  *Negative:* Contrast slope $\le 0$ ($p \ge 0.05$) in PRMI, or width effect holds for `root_iou` but vanishes for `boundary_f1` (geometric artifact).

## 4. Sample Size

Zero-shot SDs (`output/analysis/all_68_images.csv`) form two regimes:
- **Low SD (0.05–0.09):** `root_anatomy` (0.047), `populus_veins` (0.050), `arabidopsis_aled` (0.066), `plant_cells` (0.093). At $n=10$, 95% $t$-CI half-widths are $\pm 0.036$–$0.064$.
- **High SD (0.16–0.19):** `wheat_gwfss` (0.160), `roots_prmi` (0.178), `plantseg_disease` (0.186). At $n=10$, 95% $t$-CI half-widths are $\pm 0.114$–$0.129$—too wide to separate models.

For two-sample root contrasts (80% power, $\alpha=0.05$, SD $= 0.17$), $n=10$/cell detects only $\Delta \ge 0.22$; $n=15$ detects $\Delta \approx 0.17$; $n=20$ detects $\Delta \approx 0.15$. For paired model contrasts ($\text{SD}_{\text{diff}} \approx 0.10$), $n=15$ detects $\Delta=0.078$ (vs. 0.10 at $n=10$).

**Variance insight:** In `output/vein_strategies/results.json`, PNG draw noise is tiny ($\text{mean }|\Delta| = 0.011$, $\sigma_{\text{draw}} \approx 0.009$), 5×–18× smaller than $\sigma_{\text{img}}$. For 20 calls/cell, **$(n=20, k=1)$ yields a 1.4× smaller SE than $(n=10, k=2)$** (0.034 vs. 0.048 at $\sigma_{\text{img}}=0.15$).

**Recommendation:** Use **$n=15$ units/task** in Part 1 ($n=8$ for Populus veins) and **$n=15$–$20$ units/cell** in Part 2 (4 within-source cells = 60–80 images), with **1 draw/image + a 2nd draw on a random 20% subset**.

## 5. Cut, Add, and Headline Figure

- **Cut:** (1) Universal 2nd draw (2.0× $\to$ 1.2× calls/image—saves 40% while raising power); (2) scarce Q1 root cell (9 PRMI papaya tubes + 3 DeepRootLab pipes); (3) universal alpha transparency (use RGB PNG); (4) NB Pro ($0.14/call; redundant with NB3 + NB2.1).
- **Add:** (1) **DeepRootLab Q4 (thin/low, 62 pipes)** for an unconfounded within-source width test; (2) **GPT Image 2.6**—143 images (5×15 + 8 veins + 4×15 roots) × 1.2 draws = 172 calls/model costs **~$33** for 5 base models, **~$54** with `gpt26`, and **~$60** including a 10% pilot (covering 5 labs); (3) **paired 2× crop zoom on 10 PRMI thin/low roots** (~$3 extra) for a causal width test.
- **Headline figure:** Two panels: **(A) Model × Task dot-and-95%-CI grid** (6 models × 6 tasks) with compliance bars and matched specialist markers; **(B) Root mechanism plot** showing `boundary_f1` and `root_iou` vs. width (DeepRootLab Q2/Q4 + PRMI 2× zoom arrows) and contrast (PRMI Q3/Q4), faceted by model.

## 6. Pre-Registration Checklist

1. Freeze `selection_v1.0.json`: unit IDs, paths, RNG seeds, `units.py` hash, image/mask SHA-256s, near-duplicate log.
2. Freeze `prompts_v1.0.json`: model-agnostic templates (RGB PNG, `#000000` background).
3. Freeze `metrics_v1.0.py` and `decoders_v1.0.py`: one primary + one trait metric/task, decoder constants, format-gate cutoffs.
4. Freeze model manifest: fal endpoint slugs, API args (fixing `qwen3` seed), freeze date, retry policy.
5. Run format-gate pilot on **reserved dev units only**; lock fixes before test calls.
6. Commit confirmatory analysis code (H1–H3, Holm correction, bootstrap seed, failed-call scoring) and tag `v2.0-prereg`.

## 7. Disagreements

- **Alpha transparency (§2.2) is wrong for multi-model testing.** Lossless PNG—not alpha—fixed veins (`results_nb3fal.json`). Requiring alpha handicaps RGB-only models.
- **Two draws per image (§0) wastes half the budget.** With $\sigma_{\text{img}} \gg \sigma_{\text{draw}}$, more independent units beat duplicate draws by 1.4× in precision per dollar.
- **"Six non-root tasks, $n=10$" (§0) is inconsistent.** `root_anatomy` is root tissue, and `populus_veins` has only 8 scans total—all dev-exposed.
- **Keeping the 9+3 Q1 cell while omitting DeepRootLab's 62 Q4 pipes (§0)** needlessly confounds width with source (`output/analysis/deeprootlab_screening.csv`).
- **OpenCV 8-bit Lab distance (`scripts/18_screen_prmi.py`)** invites pushback; convert to standard CIELAB $\Delta E$ before freezing the screening table.
