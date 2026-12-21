# Independent Methods Review: Study 2 Design v1.0

Reviewed `docs/study-design-v1.0.md` against `docs/archive/{study-design-v0.4,prereg-mechanism-v1.0-draft}.md`, `docs/design-review/review-{gpt,gemini}.md`, `audit/independence/summary.csv`, `scripts/{15_compare_models,22_new_sets_examples,23_scs_examples,25_image_metrics,26_common_scores,27_meta_analysis}.py`, and `src/bitter_lesson/{metrics,openrouter_client}.py`.

## 1. Verdict and Ranked Threats

**Verdict:** Conditionally defensible and unusually high impact per dollar at $100, **not yet ready to freeze**. Replacing v2's confounded cross-source root quadrants with a within-study meta-analysis plus paired causal interventions fixes the central flaw of earlier drafts; covering 10 labs (T1), 5 labs over time (T0→T1), and 10 tasks for ~$92 is remarkably lean. Five threats remain:

1. **Experiment 3b causal/power flaws (§9):** 4× zoom reduces low-res images to blurry, context-free crops (75×75 px in SCS); H5's single-axis stretch breaks multi-class tasks (`root_anatomy`); median parents cause ceiling effects; LMM power ignores between-study slope variance across 8 studies.
2. **Pipeline bugs and asymmetries (§4–5):** Inputs encode as JPEG-96 (`openrouter_client.py:99`), outputs drop alpha (`15_compare_models.py:115, 283`), fal `_wh` asks for 1.77× more pixels than OpenRouter's 1024-long-side 1K, and padding runs *after* resizing with undocumented grey borders.
3. **H1 lacks a Holm-compatible test (§7):** The 2-of-9 × 5-of-10 rule has no $p$-value, incurs order-statistic bias under naive bootstrapping, and lacks an absolute floor.
4. **Test-split contradictions and unfunded Stage 2 (§2–3):** §2's pools for ALED, Root Anatomy, and PRMI include training splits (`audit/independence/summary.csv`), contradicting §3.1/§7; §3.3's ±0.10 CI trigger will almost surely fire without funds.
5. **Collinear, registration-confounded H3 predictors (§8):** Testing both `perim_per_area` and `thick_p10` against raw IoU wastes Holm power and recaptures pixel-shift sensitivity.

## 2. Study Selection (§2) and Microbial CFU Counting

The 10 studies offer strong imaging and task breadth, and LeafVeinCNN cleanly replaces dev-exposed Populus veins.

**Replace one study with a microbial CFU counting task?** **Conditional yes—reject MIPRO and weigh the Exp 3 trade-off.**

- **Why consider it:** MicroVision-MV003 (Study 10) is a single large fungal blob per plate (median width 199 px, `study-design-v0.4.md:681`; NB3 pilot IoU 0.90–0.93, `output/new_sets/results.json`), leaving little discrimination or H4/H5 headroom. CFU counting is microbiology's ubiquitous assay and strongly tests small-object detection, crowding, and low contrast.
- **Why MIPRO fails:** Inspecting `data/raw/new_sets/mipro/` shows (a) **semantic masks only**—lawns and merged colonies form single blobs (`Paer_1`: 1 component, 66.6% area; `Ecoli_20`: 3 components, 29.6%), so CFU counts do not exist; (b) only **32 non-blank (`!= AO`) unique plates** exist across all splits; and (c) **all 10 `test.csv` plates appear in `train.csv`** at other ages. MicrobIA (~235 haemolysis plates) is similarly semantic.
- **Best CFU dataset:** **AGAR** (Majchrowska et al. 2021)—deduplicated countable subset (5–80 CFUs/plate, higher-res split, stratified by 5 species × lighting; check OSF licensing).
- **Metric and decoder:** **Never use `decode_vivid_instances` (`metrics.py:218-301`).** Its NB3-tuned constants (`min_blob_ref` 120–250 px², `min_seed_ref` 100–220 px², `close_k` 9–11 px, 3×3 erosion) erase 4–12 px colonies and merge neighbours, and 50+ colonies exceed vivid-palette capacity. Use a **binary palette** (`decode_nearest_palette`, black/red, prompting flat separated colony dots) + connected components (`min_area ≈ 4 px²` at 1024 grid). Score **Hungarian detection F1** (centroid inside GT box, or box IoU ≥ 0.3) as primary and **signed relative count error (sMAPE/bias)** as trait—raw count error alone is gameable by cancelling misses and false positives.
- **Replacement choice:** **Cleanest for v1.0:** keep MV003 so all 10 studies retain pixel-exact masks for H3/H4/H5, and add AGAR CFU as a **Round 2 counting track**. **If CFU enters v1.0:** replace **MV003** to avoid two Petri-dish tasks (or **Stover v1**—weakest independence metadata—for two microbial modalities), accepting inscribed-circle proxies in H3 and excluding AGAR from pixel-mask Exp 3b (7 studies left). Keep SCS (only UAV study) and Paper-1 tasks.

## 3. Sampling and Independence (§3)

The seeded sequential draw with fixed prefixes (20 → 10 → 5) avoids outcome bias, and balancing 3×3 tertiles of `thick_p10 × bhatt` decorrelates fineness and separability for H3 without extreme-group rank inflation. Four fixes are needed:

1. **Test-split contradiction (§2 vs §3.1):** `audit/independence/summary.csv` shows ALED `test` has **20 pots** (1 tray; ~11–15 fresh, not ~31), Root Anatomy `test` has **45 sections** (not ~120), and PRMI `test` has **60 tubes** (not ~250). Pulling from `train` invalidates §7's matched-split specialist comparisons. Enforce strict test splits (accepting ALED shortfall <20 under §3.2 #5) or drop specialist comparisons where train units enter.
2. **Greedy priority imbalance:** Strict biological-stratum priority (§3.2 #3) means studies with ≥10 strata (Wheat: 10; LeafVeinCNN: 11; PlantSeg: 114) spend all 10 Stage-1 picks on distinct strata, risking unbalanced 3×3 cells and Exp 2 (positions 1–5) covering half the strata. Dry-run the selector on actual pools pre-freeze.
3. **Generalisation:** Because predictor balancing alters the natural joint distribution, never compare Stage-1 means to *published* full-split specialist means (Stover U-Net 0.943, SCS AgriSAM3)—only paired runs on the same 10 images are valid.
4. **Independence (§3.4) and Stage 2 (§3.3):** Widen **Stover v1** from 50-file to **≥200-file blocks** (5,000 images allow 24 spaced picks). Verify **StomataQuant S2** (37 units, 9 contributors, one with 16/45 images) yields 20+4 units under `≤3/contributor`. Note **ALED**'s 2-tray clustering. Reframe **Stage 2 (§3.3)** as a funded expansion cohort: at $n=10$, Wheat/PRMI/PlantSeg already have ±0.11–0.13 CIs (`review-gemini.md:59`), so the ±0.10 trigger will almost surely fire unfunded.

## 4. API Routing, Format, Scaling, Cropping, and Padding (§4–5)

Splitting fal (5 original labs) and OpenRouter `/api/v1/images` (5 newer labs) is justified (`study-design-v0.4.md:427-440`), but six bugs remain:

1. **JPEG input bug:** `openrouter_client.py:99` encodes `is_mask=False` as **JPEG-96**, violating §5.1. Send pre-built, checksummed PNG bytes verbatim.
2. **Unequal "1K" grids (`15_compare_models.py:232-237`):** `_wh(ar, "1K")` asks fal models (GPT/Seedream/Qwen) for **1.05 MP** (`1360×768` at 16:9), whereas OpenRouter `resolution="1K"` returns **1024 long side** (`1024×576` = 0.59 MP for Muse/HY—44% fewer pixels). Standardize `_wh` to 1024 long side (or NB3's exact grid).
3. **Padding order and grey bars (§5.2):** Resizing to 1024 *before* `pad_to_aspect` (`metrics.py:82-100`) pushes the long side past 1024 (`1024×800` → `1067×800` at 4:3). **Pad first, then resize to 1024 long side.** §6.1 also omits grey `(128,128,128)` borders; editors often auto-crop letterbox bars (breaking `unpad_roi`) or leave them grey (failing QC). Instruct models to preserve framing and ignore/black-fill grey borders, verify zero auto-cropping in pre-flight, and run `unpad_roi` strictly **before** QC.
4. **Alpha, magic bytes, seeds, versions:** `FalImageClient` and `ORClient` (`15_compare_models.py:115, 138, 283, 303`) read with `IMREAD_COLOR`, dropping alpha; fal logs `"mime": null` (`output/new_sets/scs/results.json`). Use `IMREAD_UNCHANGED` + composite onto `#000000`, inspect raw magic bytes, pass draw-specific `seed` on all supporting fal endpoints (FLUX 3.1, Seedream 5.5), and confirm OpenRouter returns version strings for preview `HY-Image 3.5`.
5. **Cells crop contradicts §5.1:** §5.2 checks reference coverage (`≥50%`) while §5.1/§14 claim zero mask information enters inputs. Use an image-only Otsu/variance crop or explicitly exempt annotated-region validity alongside LeafVeinCNN's `roi`.
6. **Decoder fairness:** Test `decode_vivid_instances`'s 9 NB3-tuned constants (`metrics.py:218-301`) on darker/less-saturated synthetic palettes (Muse/FLUX on SCS) so valid non-NB3 outputs aren't erased.

## 5. Hypotheses and Analysis (§7–9)

- **Family A (H1, H2; §7):** H1 defines no Holm-compatible $p$-value, incurs selection bias if bootstrapping the 2nd-of-9 × 5th-of-10 order statistic, and lacks an absolute floor. Reformulate via paired non-inferiority differences $\Delta_{m,s} = \bar{y}_{m,s} - 0.80\,\bar{y}_{\text{NB3},s}$ (plus $\bar{y}_{m,s} \ge 0.40$) tested with a **simultaneous one-sided max-$t$ cluster-bootstrap lower band** over all 90 `(model, study)` pairs at α/2 = 0.025 (pass iff ≥2 models exceed 0 on ≥5 studies). H2 is well powered; specify the equal-weight unit-paired estimator and report lab × study sign consistency.
- **Family B (H3a–c; §8):** `perim_per_area` and `thick_p10` are collinear; test **one** fineness predictor plus `bhatt` (Holm across 2) using **truncated HKSJ** ($\max(1, q)$ scaling so CIs never narrow below REML at $\hat{\tau}^2=0$), and add a secondary **tolerant-F1** meta-analysis (7 single-target studies). Because `25_image_metrics.py:173-178` mixes neighbouring instances into `ring` for rosettes/cells/anatomy (`bhatt` $\rho \approx 0$ on rosettes/cells in `meta_analysis.csv`), pre-specify `binary/single-target vs instance/multi-class` as H3c's primary moderator.
- **Family C (H4, H4r, H5; §9):** Global CIELAB stretching leaks no spatial boundary (mechanistically valid, though §12 #5 overclaims it as a mask-free user recipe), **but** stretching along one target's axis $d$ while scoring multi-class mIoU distorts non-target classes—on `root_anatomy`, `fg` is *all tissue* (`25_image_metrics.py:174`), so $d$ stretches root-vs-slide and blows out internal tissues. **Drop `root_anatomy` from Exp 3b** (7 single-target studies) and score **target IoU** for H5. For H4, ¼-side crops produce 75×75 px patches in SCS (13.6× upscale) and ~75–125 px in PlantSeg/PRMI, confounding scale with blur and lost context; switch to **2× zoom** (½ shorter side). Pick parents from the **lower half** of `thick_p10`/`bhatt` instead of study medians (avoiding MV003/SCS ceiling effects). With 7–8 studies for `(1 + treated | study)`, Satterthwaite df drops to **~6–7** (not 23), omitting `(1 + treated | model)` risks anticonservative SEs, and 80% power at $d=0.6$ ignores $\tau_{\text{treated}}^2$; re-simulate realistically in §14 #6. Switch the 8-image context check (93.75% grey at 4×) to 2× or cut it.

## 6. Budget ($100 Cap, §10)

Unit costs match ($92.34 + $7.66 contingency), though pre-flight seed checks (§4.4 #4) are unbudgeted and 7.7% contingency is tight against fal price variance (NB3 ranged $0.046–$0.084).
- **Cut (~$12–$14):** Trim **GPT Image 2** (late Apr-2026 T0, $9.50 = 58% of Exp 2, dropped in sensitivity) to 20–30 images (−$3.80 to −$5.70); drop JPEG-bound **Grok 2.0** ($0.071/call) from Exp 3b/2nd draws while keeping it in Exp 1 (−$5.40); cut the **8-image context check** (−$3.12).
- **Add:** Reinvest ~$6–$8 for **$n=13$–$14$ on Wheat, PlantSeg, and PRMI** (SD 0.16–0.19) and lift contingency to ~13–14%.

## 7. Unresolved Earlier-Review Concerns (§13)

Five issues from `review-{gpt,gemini}.md` persist: (1) **H2** also averages unlike metrics (`review-gpt.md:29`); (2) $n=10$ leaves ±0.11–0.13 CIs on high-SD tasks behind an unfunded Stage 2 (`review-gemini.md:57-65`); (3) **H3a/H3b** still test raw IoU without tolerant F1 (`review-gpt.md:13`); (4) §2 pools for ALED/Anatomy/PRMI draw from training splits (`review-gpt.md:11`); (5) `decode_vivid_instances` remains untested on darker/less-saturated non-NB3 palettes (`review-gemini.md:12, 24`).

## 8. Top 5 Concrete Changes Before Freezing

1. **Fix Experiment 3b (§9):** Drop `root_anatomy` (7 single-target studies); score **target IoU** for H5; use **2× zoom** (½ side); select lower-half parents; add `(1 + treated | model)` and re-simulate power with nonzero $\tau_{\text{treated}}^2$.
2. **Patch input/output pipeline (§4–5):** Send lossless PNG (`openrouter_client.py:99`); read with `IMREAD_UNCHANGED` + alpha-to-black compositing (`15_compare_models.py`); pad before resizing to 1024 long side; handle grey borders in prompts and unpad before QC; equalize 1K pixel budgets and enable fal seeds.
3. **Formalize H1 and tighten Family B (§7–8):** Use a simultaneous one-sided max-$t$ cluster-bootstrap lower band on $\bar{y}_{m,s} - 0.80\,\bar{y}_{\text{NB3},s} > 0$ (plus an absolute floor) for H1; keep **one** fineness predictor + `bhatt` in Family B (Holm across 2) with **truncated HKSJ** and tolerant F1 alongside.
4. **Fix splits, independence, and Stage 2 (§2–3):** Enforce test-split pools for ALED/Anatomy/PRMI (or withdraw matched-split specialist claims); widen Stover to **≥200-file blocks**; dry-run the selector for $n=5/10$ balance and StomataQuant caps; reframe Stage 2 as a funded expansion cohort.
5. **Resolve CFU and reallocate ~$12 (§2, §10):** Reject MIPRO; keep MV003 for v1.0 (moving AGAR CFU to Round 2) or replace MV003 with countable AGAR scored by binary-mask connected-component detection F1. Trim GPT Image 2, drop Grok from Exp 3b/2nd draws, and cut the context check to fund $n=13$–$14$ on Wheat/PRMI/PlantSeg and ~13–14% contingency.
