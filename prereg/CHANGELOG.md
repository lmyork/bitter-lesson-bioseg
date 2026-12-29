# Change log (append-only)

Each entry gives the date, the files changed (in backticks), what changed, why, whether any model output
had been seen, and which results it affects. Entries are never edited or removed.

---

## 2026-12-18: Pre-freeze specifications (implementation of design v1.1)

No model output had been seen under this design. These entries record choices the design left open,
or where the implementation deviates from its wording. They are part of the registration.

### Analysis

1. **Mixed model df** (`src/bitter_lesson/study2/analysis/stats.py`).
   - The design asks for Satterthwaite df, which the Python stack lacks.
   - The secondary Experiment 3b mixed model is fitted by REML in statsmodels: crossed random intercepts and treatment slopes for study and model, plus a random intercept for parent.
   - It is tested with t on (number of studies − 1) df.
   - It remains secondary. The primary test is the paired cluster bootstrap.
2. **H1 p-value for Holm** (`analysis/stats.py`).
   - H1 is a decision rule, so for Holm it needs a p-value.
   - The p-value is the bootstrap probability that the max-t null statistic reaches T. T is the 2nd largest, over models, of each model's 5th largest t across studies.
   - The rule "≥ 2 models with lower bound > 0 on ≥ 5 studies" holds at simultaneous level 1 − α exactly when p ≤ α.
   - The 97.5 % simultaneous bounds are reported as designed.
3. **Bootstrap p-values for H2, H4 and H5′** (`analysis/stats.py`).
   - The test is the null-centred bootstrap, p = (1 + #{θ* − θ̂ ≥ θ̂}) / (B + 1), with the direction reversed for H5′.
   - B = 10,000.
   - Units (H2) or parents (H4, H5′) are resampled within studies.
4. **Rules for H3** (`analysis/stats.py`).
   - A study needs at least 4 images.
   - A study whose predictor or score is constant is excluded, and the exclusion is reported.
   - Ties are handled by average ranks.
   - ρ is clipped at ±0.97.
   - The HKSJ SE is truncated so it is never smaller than the REML SE. The test is t with k − 1 df.
5. **Coarser clustering sensitivity:** whole clusters (institution, contributor, species and so on) are resampled within studies.

### Sampling

6. **Zoom and separation parents** (`selector.py`).
   - "Lower half of `thick_p10`" and "upper half of `bhatt`" are taken relative to the study's own stage-1 set, split at its median.
   - The first 3 qualifying positions in draw order are the parents.
7. **Second draws** (`runner.py`).
   - The 16 stage-1 images are position 1 of every study plus position 2 of six studies, chosen with seed 20263218.
   - Each image is run on the 9 T1 models without Grok.
8. **Seeds:**
   - selector: 20261218 + study number;
   - manipulations: 20262218;
   - schedule: 20263218;
   - bootstrap: 20264218 (+ offsets);
   - per-call seeds: SHA-256 of input, model and draw.

### Studies

9. **Wheat** (`studies/plant.py`).
   - Eligibility adds "at least 50 head pixels in the reference", because the H3 target (heads) must exist.
   - Paper-1 images are excluded by exact pixel hash, since their HF row offsets were never mapped to file names.
   - Institutions with no parseable unit ID are capped at 2 of 20.
10. **Rosettes** (`studies/plant.py`).
    - **Pot grid:** the tray's pot grid is fixed once, by k-means (k = 20) on plant centroids over all annotated frames. The pot square side is the median nearest-centre distance.
    - **Separability rule:** exactly one plant component (11-px dilation) meets the square, and no component crosses its edge.
    - **Growth stage strata:** days after sowing < 28, 28–34, ≥ 35.
    - **Paper-1 pots:** excluded (§3.1 rule 2), so the pool is below 20 pots. The shortfall is accepted, as the design allows.
11. **Cells** (`studies/plant.py`).
    - The crop window side is half the shorter image side. It is placed at the highest grey-level variance (stride 8, ties by seed).
    - Cell fragments cut by the window that are smaller than 50 px are dropped from the reference.
12. **Anatomy crop** (`studies/plant.py`).
    1. Gaussian blur 5×5.
    2. Otsu threshold. The side that touches the image border least is the section.
    3. Opening 7×7.
    4. Largest component.
    5. Bounding box plus a 5 % margin on each side.
13. **Veins** (`studies/plant.py`).
    - The reference is `*_seg.png` within `*_roi.png`, cropped to the ROI's bounding box.
    - The CNN's held-out leaves are **not yet confirmed**. Until they are, all leaves are eligible and the specialist comparison is flagged.
    - The unit is the tree (site + T-number). Trees SLF-T111, T114 and T116 are excluded (pilot).
14. **MV003** (`studies/microbe_uav.py`).
    - The source defines no test split, so all 30 plates except the 3 pilot plates (13, 16, 26) are eligible.
    - The stratum is strain × nitrogen. The day (growth stage) is the random image choice within each plate and is not a balancing level.
    - The reference is the black area of the gt mask, cropped at (1188, 684) to the 1504-px transmission frame.
15. **Colony counting (AGAR)** (`studies/microbe_uav.py`, `decode.py`, `roundtrip.py`).
    - **Unit:** the plate is AGAR's `sample_id`, which can differ from the file name.
    - **Countable:** `colonies_number` ≠ −1, and the number of non-contaminant boxes equals `colonies_number` (box completeness).
    - **Colony range:** 5–80 colonies, counting contaminant boxes. AGAR's `colonies_number` leaves contaminants out (demo plate 734: 54 listed, plus 24 contaminant boxes).
    - **Contaminants:** counted as colonies, because the prompt is class-agnostic.
    - **Demo plates:** the 40 public demo plates are development and illustrative material, excluded from the pool.
    - **Strata:** read from the plate's `classes`.
    - **Decoder:** connected components use **4-connectivity**, so a 1-px black line separates touching colonies. With 8-connectivity the oracle ceiling on the demo was 0.88.
    - **Oracle:** ellipses are drawn largest first, with 1-px black lines where two touch. On the 30 countable demo plates the oracle scores detection F1 = 1.000 at native resolution and at the 1 MP grid (minimum 0.981 at the 0.59 MP grid).

### Pipeline

16. **Input preparation** (`prepare.py`).
    - The image is padded with grey (128) along one axis to the nearest of the five aspects, then the padded canvas is resized: INTER_AREA when shrinking, bicubic when enlarging.
    - Bicubic enlargement can bleed up to 2 px of content into the padding.
    - PNG at compression level 6, checked lossless on encode.
17. **Reading outputs** (`readout.py`).
    - The full returned frame is mapped proportionally onto the requested canvas. A frame of a different aspect is therefore stretched and flagged.
    - The content box is cut on the output grid and decoded there. Labels are resampled to the reference with pixel-centred nearest neighbour.
    - The padding is reported as % black and % grey.
18. **Shift-corrected score** (`scoring.py`).
    - **Mask studies:** the search covers all integer shifts within ±40 px on the 1024 content grid, by FFT correlation with zero fill. The smallest shift wins ties. The shift is then applied in reference pixels.
    - **Colonies:** centroids are translated on a 4-px grid, then refined at 1 px.
19. **Instance decoder** (`decode.py`).
    - Paper 1's thresholds are kept.
    - It runs on each model's output grid, with area thresholds scaled to that grid, instead of on a fixed 512 grid.
20. **Validity** (`validity.py`).
    - **Features:** palette fit (RGB distance < 60, or vivid/black for instance maps), flatness, grey-level correlation with the input, and colour counts.
    - **Rule:** invalid if palette fit < 0.60 or flatness < 0.60. Such an output is classed "photo" if its correlation with the input is ≥ 0.50, otherwise "invented". "Empty" means the top colour covers > 99.9 % of the frame or the target covers < 0.01 %.
    - **Calibration:** thresholds are re-calibrated on perfect labels and synthetic controls, then checked on the pilot as designed. The calibrated values replace the defaults in a logged entry before the freeze.
21. **Zoom arms** (`manipulations.py`).
    - Both arms are 1:1, 1024-px canvases. The crop side is half the shorter parent canvas side, limited by the content.
    - The crop is centred at the highest grey-level variance within the content (stride 4, ties by seed) and cut from the native image.
    - Arm (a) places it at the parent scale and arm (b) at 2× that scale, both centred on grey. The achieved scale is logged.
22. **Noise challenge** (`manipulations.py`).
    - The noise goes on the content only, never the grey padding.
    - The noise field is seeded per parent. σ is found by bisection until the realised `bhatt` is within 3 % of half the parent's.
    - σ, realised `bhatt`, ΔE2000 between means before and after, and the clipped share are logged.
23. **JPEG sensitivity and oracle** (`runner.py`, `roundtrip.py`): 4:2:0 JPEG at quality 90. The oracles for Grok and Seedream 4 use the same JPEG.
24. **Provider caps** (`config.py`): fal $75 and OpenRouter $40, inside the $100 total cap enforced by the ledger.
25. **Prompts** (`prompts.py`).
    - Version 1 of each template is frozen as written. The texts and their SHA-256 are recorded in `MANIFEST.json`.
    - The rosette and cell templates ask for "bright, saturated, flat" colours with black gaps, as the instance decoder expects.
26. **Loader fixes found while building the pools** (`studies/plant.py`, `pool.py`).
    - **PRMI masks** are RGBA. The alpha channel is always 255, so the mask is now the maximum over the three colour channels only, thresholded at > 128, as in paper 1. Before this fix every pixel read as root and no image was eligible.
    - **Images tried per unit:** at most 25 (`MAX_TRIES`), in the seeded random order, before the unit is dropped as ineligible. This bounds the time spent on PRMI tubes with thousands of frames.
    - **Wheat:** the paper-1 raw palette is confirmed; many GWFSS images have no head pixels (early growth stages), and those units are dropped by the existing ≥ 50 px rule.
27. **Analysis code** (`analysis/stats.py`, `analysis/hypotheses.py`, `analysis/figures.py`).
    - **Partial ρ controlling for `fg_pct`** (design §8, "also reported"): per study, the Pearson correlation of the residuals of rank(predictor) and rank(score) after regression on rank(`fg_pct`). Fisher z with variance 1.06/(n−4); pooled with the same REML + HKSJ meta-analysis.
    - **Boundary per area** (`perim_per_area`) is analysed descriptively by the same meta-analysis. Pool features `fg_pct` and `perim_per_area` are carried into the selection and score rows.
    - **The mixed model** takes a fresh 0..n−1 index and numeric `treated`; the configuration module is no longer imported as `C`, which clashed with the formula's `C()` for categorical terms.
    - **Bootstrap replicates:** `run_all(n_boot)` now reaches the H4 and H5′ bootstraps too (default 10 000 everywhere).
    - **Figure 3** plots the T0 and T1 levels from the H2 result itself, i.e. the paired positions 1–5 images, with dodged direct labels.
    - The full analysis and every figure were run end to end on simulated outputs (`output/study2/simulated/`).
28. **Rosettes: second tray** (`studies/plant.py`, design §3 table and §5.2).
    - **Why:** Tray032 has 20 pots, and paper 1 used 9 of them, so only 11 units were left for a 20-image sequence plus reserves.
    - **Change:** the pool now also draws from PSI_Tray031, the only other annotated tray in the ALED record (Zenodo 168158; 43 annotated frames, the same sowing date and camera geometry). Each tray gets its own pot grid. The unit is tray × pot, and the cluster is the tray.
    - **Exclusions:** paper 1 used two Tray031 plants as in-context exemplars (`exemplar_01_d31`, `exemplar_02_d39`), so their pots (Tray031 pots 10 and 02) are excluded like the test pots.
    - **Result:** 40 pots, 11 excluded, 29 eligible (Tray031 18, Tray032 11). Decided before any selection was frozen.
29. **Wheat: paper-1 exclusion and RRES units** (`studies/plant.py`, `audit/independence/units.py`).
    - **Paper-1 images mapped:** paper 1 took its 12 wheat images (10 test, 2 exemplars) by Hugging Face row offset through the datasets-server API, which re-encodes them, so the pixel-hash check never matched. They are now mapped to file names by 64×64 grey-thumbnail distance (≤ 1.0 grey level; the 12 matches are ≤ 0.11 and the next candidates ≥ 22). The whole unit of every match is excluded. The map is in `audit/independence/wheat_gwfss_paper1_map.json`. This closes the open item in `audit/independence/README.md`.
    - **RRES units:** GWFSS stores some RRES photos twice, once as `15-1-NIT-…` and once with a numeric prefix (`0_15-1-NIT-…`). The plot rule now allows the prefix, so both copies fall in the same plot. A thumbnail scan of all 1 096 labelled images found 14 duplicate pairs, all RRES and all across units before the fix, and none after. Units: 736 → 716.
    - The wheat pool was rebuilt after both fixes, before any selection was frozen.
30. **One target colour for two-class studies** (`studies/base.py: BINARY_TARGET_RGB`, prompts).
    - **Why:** the binary, thin-network and colony studies used red (lesions, veins, colonies, fungal) or green (PRMI, SCS). Green is the natural colour of the SCS target, so a returned photo could land near the "canopy" colour; red has a milder form of the same problem for rust lesions. A single colour also makes the two-class studies comparable.
    - **Change:** all six two-class studies and the colony study now ask for magenta (RGB 255, 0, 255), which no plant, soil, agar or stain in these images has naturally. Multi-class (wheat, anatomy) and instance palettes are unchanged.
    - **Effect:** the prompt texts and SHA-256 of lesions, PRMI, veins, colonies, SCS and fungal changed (template versions stay 1: no model had been run with them). Decoders and scoring read the palette, so they are unchanged.
31. **Fineness measured at native resolution** (`image_metrics.py`, `pool.py`).
    - **Why:** on the 1024 grid, `thick_p10` took only a few odd whole-pixel values for fine-structure studies (anatomy 3, 5, 7, 9 px; about half the anatomy pool at exactly 3), so the tertile cuts and the H3a correlation were limited by measurement resolution.
    - **Change:** local thickness is measured on the reference target at its native resolution and converted to 1024-grid px by the image's content scale. The radius grid now uses every distinct distance-transform value up to 8 px (square roots of integers) instead of 0.5-px steps. The grid-measured values are kept as `thick_p10_grid` and `thick_med_grid`. Every other metric (including `bhatt`) is still measured on the 1024 grid.
    - All pools were rebuilt with the new measure before any selection was frozen.
32. **Cells: shortfall accepted** (design §3 table, §5 rule 5).
    - **Dry run:** the StomataQuant S2 test split has 27 eligible specimens after the paper-1 exclusions, 14 of them from one contributor (`set9`). With the contributor cap (≤ 2 in 10, ≤ 3 in 20) and the dev and reserve images taken first, the selector draws 14 images: positions 1–10 complete, positions 11–14 in stage 2, 6 short of 20.
    - **Decision:** accept n = 14 under the existing shortfall rule (take all eligible units in drawn order, report n, never repeat). The cap is not raised, so no contributor dominates, and S1/S3 (the source model's training sets) are not added, so the test-split rule stands.
    - **Effect on analysis:** cells contributes 10 images to every stage-1 analysis and 14 to analyses over positions 1–20; the per-study n is reported. Decided before any selection was frozen.
33. **Development-exposure audit; four fungal plates excluded** (`studies/microbe_uav.py`, design §3.1, §3.4).
    - **Audit:** every earlier exploratory session on this machine (other agent tools as well as this repository) was searched for images from the ten pools. Images sent to a model count as development use.
    - **Found:** MV003 plates 1, 14, 15 and 18 were sent to NB3 and NB2 through OpenRouter on 13 December 2026, in exploratory 6-zone, few-shot and figure work outside this repository. Other plates appear only in a printed list of the U-Net's scores; no image of theirs was sent, so they stay eligible. The earlier `roots-prmi-benchmark` NB3 run used the same 12 PRMI images as paper 1, which are already excluded. The rhizobox and switchgrass images used elsewhere are not from any pool. No other pool's images were found.
    - **Change:** plates 1, 14, 15 and 18 are excluded as development units (`Fungal.DEV_PLATES`), like the pilot plates 13, 16 and 26.
    - **Result:** 30 plates, 7 excluded, 23 eligible. With the pilot unit and 3 reserves taken first, the draw gives 19 images: positions 1–10 complete, one short at position 20, under the shortfall rule (as for cells, item 32). The other nine studies' draws are unchanged. Decided before any selection was frozen.
34. **§9.4 implemented: finer label sets with merge-back scoring** (`illustrative.py`, `models.py`, `providers.py`, `prereg.py`, `__main__.py`, design §9.4).
    - **Why:** §9.4 had no code, and its outputs could only be shown, not checked. Exploratory calls on 13 December 2026 (item 33) had NB3 separate lateral from main roots and split a fungal colony into plug, dense body and sparse margin.
    - **Design:** six variants ask for classes the datasets never annotated: wheat awns apart from the spike body; main and lateral roots (PRMI); lesion, healthy tissue and background (PlantSeg); six plate zones (MV003); colony types on mixed AGAR plates, zero-shot and one-shot. The finer classes merge back onto the dataset's classes, and the merged map is scored against the existing reference exactly as in the benchmark. The merge-back gap is the merged score minus the standard prompt's score on the same image and model. Colony types are also scored directly: type agreement on matched colonies under the better of the two colour-to-species assignments.
    - **Images and models:** fixed in advance. For the plant and fungal variants, the development unit and the first unused reserve; for colony types, two mixed-culture AGAR demo plates as queries and a third as the one-shot example, drawn with seed 20265218. NB3 plus the two non-Google T1 models with the highest stage-1 index, chosen by code after Experiment 1. About 54 paid calls, within the §10 line of $3.
    - **Example images:** request bodies take optional example images after the image to label; the cache key covers all of them. Requests without examples, and their cache keys, are unchanged. Single-image T0 endpoints refuse examples.
    - The prompts' SHA-256 are written to `MANIFEST.json` at the freeze. Offline check: perfect refined maps merge back to a 4-class mIoU of 1.000 on wheat, to the resampling ceiling on the binary studies, and to detection F1 and type agreement of 1.000 on the colony plates. Tests: `tests/study2/test_design.py`.
35. **Development (pilot) units come from already-used images** (`pool.py: build_used`, `selector.py: choose_dev`, design §3.2 step 2, §6.5).
    - **Why:** the pilot checks formats, seeds, grids, the validity rule and prompt readability, not accuracy, so it does not need unseen images. The old rule took one fresh unit per study from the pool, which cost a benchmark image in the two studies already short (cells, fungal). Units already used (paper 1, earlier pilots, development, the AGAR demo with the full set) are excluded from the benchmark anyway; showing them to models again adds no exposure.
    - **Rule:** `pools` also writes `<study>_used.jsonl`: one eligible image (same eligibility and preparation as the pool, seeded per unit) for every unit excluded as used. Units excluded for other reasons (for example on both sides of a source split) are never used. The draw no longer takes a development unit from the pool: after the sequence is drawn, one used unit is taken for each aspect ratio in the sequence, most frequent first, at random with the study's seed + 1. An aspect no used unit has is covered by an undrawn pool unit of that aspect (else a reserve of that aspect), which then never enters the benchmark. A study with no eligible used unit would keep the old rule; none does.
    - **Effect** (dry run, 2026-12-19): 11 development units, all already used: one per study (wheat, cells, lesions, anatomy, PRMI: paper 1; rosettes: a paper-1 exemplar pot; veins, SCS, fungal: earlier pilot or development units; colonies: a §9.4 demo plate), plus SCS_SHD_007 for 9:16. They cover all five aspects, so no pool unit is spent. Fungal now fills all 20 positions (shortfall withdrawn; item 33's 19 is superseded) and cells draws 15 instead of 14 (item 32). Because the draw no longer removes a development unit before the reserves, the reserves and sequences were redrawn: stage-1 overlap with the previous dry run is 10/10 for wheat, lesions, veins and SCS, 9/10 for rosettes, cells and fungal, 6/10 for anatomy and PRMI (colonies changed pool, item 36). The flagged near-duplicate pairs are ones already reviewed (SCS_SHD_089/158; MV003 plates 3/8). Pre-flight: 11 units ($7.9) and cross-provider check ($1.1); the contingency falls from $9.1 to $8.3.
    - Decided before any selection was frozen and before any pilot call.
36. **AGAR public demo as the first colony-counting fallback** (`studies/microbe_uav.py`, design §2.1, §15).
    - **Why:** the full AGAR set needs registration and a licence reply that may not come. The 40 demo plates are real AGAR plates, 10 from each of its four subsets (bright, dark, vague, lower-resolution), with the same cameras, boxes and species. 30 are countable (5–80 colonies, boxes complete), covering all four culture strata. They are public, so the study can be reproduced by anyone.
    - **Rule:** if the full set is not available at the freeze, the pool is the 30 countable demo plates minus the three §9.4 colony-type plates (11884, 11761, 11764, drawn with seed 20265218), which become the used (development) units: 27 plates. Draw, unit rule, prompt and scoring are unchanged. ADBC and the Zenodo set move to second and third. The earlier sentence "the demo plates are never the benchmark" is withdrawn.
    - **Caveats stated in the paper:** the plates were picked by the dataset authors as representative, not sampled, so the colony results describe this curated set; the decoder and ellipse oracle were built on their reference boxes, but no model output on them has been seen; strata are uneven (B. subtilis 6, mixed with P. aeruginosa 3, other mixed 6, other single 12).
    - Decided before any selection was frozen and before any model call on colony plates.
37. **Exploratory calls on three ineligible AGAR demo plates** (development exposure record; no design change).
    - On 20 December 2026, demo plates 525 (*B. subtilis*, bright, 83 colonies), 5206 (*S. aureus*, dark, 101) and 14581 (*E. coli* + *S. aureus*, lower-resolution, 125) were sent to NB3 on fal. All three have more than 80 colonies, so none is in any pool under the full set or the demo fallback. 14 calls, $0.75, separate ledger and cache (`runs/exploratory/`); scripts outside the package; outputs in `output/study2/exploratory/`.
    - **Prompts:** the frozen colony prompt (v1) and three rewrites: v2 and v3 add instructions about small, rim-hidden and overlapping colonies (v3 also asks for shrunken blobs); v4 only strengthens the gap sentence. Plate 525 also got two more seeds with v1.
    - **Result:** every output was valid and had almost no invented colonies (0 false positives in 14 outputs). Detection F1 with v1: 525 0.97, 0.73, 0.72 over three seeds; 5206 0.97; 14581 0.92. The rewrites gave 525 0.66–0.74, 5206 0.975, 14581 0.91–0.92: no better than v1 once the seed spread on 525 is seen. Misses are almost all touching colonies painted as one fused blob, not colonies left out.
    - **Decoder check (offline, no calls):** splitting fused blobs with a distance-transform watershed raised the fused 525 outputs to 0.92–0.95 and 5206 to 0.99, but split large irregular colonies on 14581 (F1 0.92 → 0.73, about 26 false colonies) and lowered the good 525 run. Not adopted: it trades one error for another, and it would be tuned on these plates.
    - **Decisions:** the frozen prompt and decoder stand (no rule, prompt, decoder or threshold changed). The large draw-to-draw spread on a crowded plate supports the second-draw plan (§6.4); colony counting already gets a second draw at position 1. Plates 525, 5206 and 14581 stay out of every pool.
38. **Benchmark scorecard: skill scale and seven headline scores** (`benchmark.py`, `analysis/scorecard.py`, `analysis/hypotheses.py`, `analysis/figures.py`, `analysis/simulate.py`, `checks.py`, `scoring.py`, `validity.py`, `config.py`, `__main__.py`, `tests/study2/test_design.py`, `tests/study2/test_pipeline.py`, design §6.2, §7, §7.4, §11, §14.2).
    - **Why:** the study is also a benchmark, and later models should be scored on the same scale. The v1.1 headline index averaged raw primary scores, which are not comparable across studies. On the dry-run images a constant all-foreground answer scores 0.39 IoU on SCS and veins and 0.26 on fungal plates, and a perfect answer on the 1024 grid reaches only 0.91 mIoU on anatomy and 0.92 SBD on rosettes. One number also hides why a model fails.
    - **Scale:** per image, a floor (the best constant answer) and a ceiling (the perfect answer on the standard 1024 grid, PNG, through the full read/decode/score pipeline). Both depend on the image only. Skill = (score − floor) / (ceiling − floor), clipped to [0, 1]; undefined where the range is < 0.05.
    - **Headline scores:** overall skill (the new headline index), follows the format, codes every pixel, pure colours (new feature `palette_pure`, RGB ≤ 16), finds the foreground (new score `fg_iou` for the semantic studies), stays aligned, counts objects. Equal weights over the studies where each is defined, 95% cluster-bootstrap intervals.
    - **Comparisons:** paired differences and win rates for every model pair; bootstrap rank intervals; per lab T1 − T0 for every score, with the share of the remaining gap closed.
    - **Kept:** H1–H5′ and their scores are unchanged. The raw-score index becomes a sensitivity analysis.
    - **Found while checking (validity, §6.2):** with the provisional flatness threshold (0.60), the perfect answer on the 1024 grid is classed invalid for 5 of the 10 dry-run anatomy images (flatness 0.47–0.59), though it passes at native resolution. The calibration set of perfect labels therefore includes the 1024-grid perfect answer of every selected image. The thresholds themselves are set at calibration, as planned. Until then the ceiling uses the decoded score and flags the image.
    - **Preview on existing outputs (no calls):** the scorecard was applied to the paper-1 model comparison (one median image for each of 7 paper-1 datasets, 18 models; `output/study2/preview_paper1/`). It found that the provisional validity rule classes some flat label maps in the wrong shades as photos (§6.2). The preview is exploratory: those images are paper-1 units and are excluded from every pool.
    - Checked on the simulated outputs end to end and on the 90 prepared dry-run images of nine studies (colony plates are covered by a test). Decided before the freeze and before any benchmark call.
39. **Scorecard and validity revised after the paper-1 preview** (`validity.py`, `scoring.py`, `analysis/scorecard.py`, `analysis/figures.py`, `analysis/simulate.py`, `benchmark.py`, `evaluate.py`, `config.py`, `tests/study2/test_design.py`, `tests/study2/test_pipeline.py`, design §6.2, §6.5, §7.4, §11).
    - **Why:** the scorecard preview on the paper-1 outputs (125 outputs, 18 models, images outside every pool) showed four problems. (1) The v1.1 validity rule made clean label maps invalid when they used wrong shades (HY, MiniMax, Muse on wheat), had thin structures (HY and MAI on roots, flatness 0.59–0.60), or had many anti-aliased class edges (HY on anatomy, MAI on veins). (2) Foreground IoU gave a constant answer 0.72–0.89 on wheat and cells. (3) Alignment averaged 0.85–0.99 for every model. (4) Format averaged near 1 and hid the outputs that failed.
    - **Validity (§6.2):** an output is invalid if it is the input returned (correlation with the input ≥ 0.90 *and* palette fit < 0.60), or photo-like (flatness < 0.60 *and* more than 30 colour bins; instance studies: flatness alone). Palette fit alone no longer decides: wrong shades are decoded to the nearest colour and penalised by pure colours. Thresholds are still set at calibration. The calibration set adds wrong-shade label maps (valid) and is checked on the paper-1 outputs.
    - **Foreground:** skill on the mean of foreground and background IoU (`scoring.fg_miou`); not defined for colonies.
    - **Alignment:** share of valid outputs not misaligned. Misaligned = best shift > 3 grid px *and* it recovers ≥ 0.05 skill (`config.ALIGN_MIN_GAIN`), judged where the shift-corrected skill is ≥ 0.2 (`config.ALIGN_MIN_SKILL`). The shift length is now stored (`shift_grid_px`; colonies through `scoring.colony_shift`, which breaks ties towards the smallest shift).
    - **Format:** share of outputs fully compliant; each check is still reported.
    - **Leaderboard:** tiers from overlapping rank intervals (`scorecard.add_tiers`).
    - **Prompt bias:** the pilot records whether each model uses the palette at least once; the paper states that the templates were developed with Nano Banana 3.
    - **Effect:** all 90 dry-run perfect answers are now valid (5 anatomy answers were not). In the preview, 4 of 125 outputs are invalid, all the input returned (Nano Banana 1 on wheat and lesions, FLUX.1 Kontext on veins, Qwen-Image-Edit on anatomy). H1–H5′ are unchanged except that their invalid outputs follow the revised rule, which is still to be calibrated. Decided before the freeze and before any benchmark call.
40. **Score per cost** (`analysis/scorecard.py: costs, value`, `analysis/figures.py: value_fig`, `tests/study2/test_design.py`, design §7.4, §10).
    - **Added:** cost per image per model from the ledger (first draws, retries included; the price list where no cost is recorded); skill per dollar per image; the cost-skill frontier; a skill-against-cost figure. Descriptive, like the rest of the scorecard.
    - **Budget wording (§10):** the prices were called "pilot means" before any pilot ran. They are list prices checked against earlier calls. The pilot means replace them before Experiment 1.
    - **Preview:** Muse 61 skill per dollar, Nano Banana 3 12; Muse and Nano Banana 3 form the frontier (`output/study2/preview_paper1/value.csv`).
41. **Open-weight references, benchmark maintenance, and checks-not-rankings wording** (`models.py`, `runner.py`, `analysis/hypotheses.py`, `analysis/figures.py`, `tests/study2/test_design.py`, design §4.5, §7.4, §7.5, §10, §14.2).
    - **Why:** the benchmark is meant to be re-run on later models. Every hosted model can change or close, so at least some models must stay re-runnable from fixed weights. Of the 15 models, only Qwen-Image-Edit has open weights, and it scored 0.07 overall skill in the paper-1 preview, too close to the floor to show how much harder later image sets are.
    - **Added:** FLUX 3 Image Klein (5.6B) and FLUX.1 Kontext [dev] (12B) as open-weight references (`gen` "R"; new manifest field `weights`). Both run through fal now (endpoints and settings in §4.5), on the stage-1 images (new experiment `refs`) and in pre-flight. They join the scorecard only; H1–H5′, the T0–T1 pairs and the T1 index are unchanged. FLUX.1 Kontext Pro stays the T0 model, because [dev] is a smaller distilled version and replacing Pro would mix generation with product tier in H2. Their weights, with Qwen-Image-Edit's, are to be archived at a pinned revision (about 54 GB for the two references; needs the author's Hugging Face login). No local runs now: the local machine has no CUDA GPU.
    - **Maintenance (§7.5):** frozen versions; the v1 stage-1 images as a permanent core with its own score; raw outputs kept and re-scored when metrics change; references re-run on each version to link versions, with drift checks for API models; item-response linking once several versions exist; studies retired to a legacy group when the best overall skill exceeds 0.95; a hidden set per version for contamination.
    - **Wording (§7.4):** format, coded, pure, alignment and counting are presented as checks that separate failing from compliant models, since the best models score near 1 on them in the preview; the room left is in overall skill and foreground, mainly in the many-class, thin and small-target studies.
    - **Budget (§10):** references $3.4 on 100 images plus $0.4 in pre-flight; contingency falls from $8.3 to $4.5 within the $100 cap.
    - Decided before the freeze and before any benchmark call. No calls made.
42. **Routes, run book and products** (`models.py`, `providers.py`, `config.py`, `runner.py`, `calibration.py`, `pipeline.py`, `site.py`, `release.py`, `paper.py`, `prereg.py`, `validity.py`, `__main__.py`, `analysis/figures.py`, `analysis/gallery.py`, `tests/study2/test_design.py`, `Makefile`, `reproduce/requirements-lock.txt`, `reproduce/download_weights.sh`, `pyproject.toml`, design §0, §4.1–4.3, §6.2, §10, §14.2, §15, §16, §17).
    - **Why:** the author added a dedicated OpenRouter key ($75) and asked that OpenRouter be used where it serves the benchmark, fal where its version is better, and that the study run end to end into a scorecard, website, standardised data release, reproducibility scripts and preprint.
    - **Routes (§4.3):** a rule on documented capabilities only (PNG, then prompt rewriting off, then seed, then OpenRouter on a tie). It moves GPT Image 2.6 Sunburst and GPT Image 2 to OpenRouter; the other fal models stay on fal because OpenRouter cannot request PNG (Nano Banana 3 and 1, Qwen Image 3), a seed (Seedream 5.5, FLUX 3.1) or prompt rewriting off (FLUX 3.1, Qwen Image 3, Klein). Each model has a twin on the other route (`ROUTE_TWIN`); the pre-flight route check swaps a route that returns PNG or succeeds on fewer than 90% of calls. The cross-provider check becomes part of it (twin `gpt26s_or` renamed `gpt26s_fal` since GPT Image 2.6 now runs on OpenRouter). Scores never choose a route.
    - **Keys and caps:** `OPENROUTER_BENCH_KEY` is preferred over `OPENROUTER_API_KEY`; keys are never written or logged. Provider caps: OpenRouter $75, fal $50; total cap $100 unchanged.
    - **Calibration to registered files:** routes, pilot prices and validity thresholds are written to `prereg/routes.json`, `pilot_prices.json`, `validity.json` and read at import, so no code changes after the pilot; the by-eye check is recorded in `prereg/eye_check.md`. These files and `reproduce/`, `Makefile` join the registered files; the manifest records the number of CHANGELOG entries at the freeze so later entries form the deviations table.
    - **Products (§16):** run book in four phases with gates (phase D refuses to start unless frozen, registered and with no unlogged change); static website; data release with every input, reference, raw output, call record, score, licence and checksum; preprint draft whose every number is generated; image figures 1, 4 and 7; `make rescore` re-derives everything from stored outputs.
    - **Budget (§10):** route check $2.4 (was $1.1 for the cross-provider check); contingency $3.2.
    - **Effect:** H1–H5′, the studies, selection, prompts and scoring are unchanged. Tests: 52 pass. Decided before the freeze and before any benchmark call. No calls made.
43. **Fixes from the final reviews of v1.1 (Sol, Neon, DeepSeek)** (`prereg.py`, `pipeline.py`, `calibration.py`, `validity.py`, `providers.py`, `models.py`, `runner.py`, `config.py`, `benchmark.py`, `release.py`, `site.py`, `paper.py`, `illustrative.py`, `__main__.py`, `analysis/scorecard.py`, `analysis/stats.py`, `analysis/simulate.py`, `analysis/hypotheses.py`, `analysis/figures.py`, `tests/study2/test_design.py`, `tests/study2/test_pipeline.py`, `Makefile`, `reproduce/download_weights.sh`, `manuscript-study2/main.tex`, design §4.4, §6.2, §6.4–6.6, §7.4, §9.2–9.4, §10, §13.2, §15, §16, §17; review synthesis in `docs/design-review/synthesis-v1.1-final.md`).
    - **Why:** all three reviewers found the design sound but the new v1.1 infrastructure not ready to freeze: gates that could be bypassed, a release that could not be replayed, calibration run in the wrong order, API cost and caching bugs, scorecard loopholes, registered analyses never run, and a 3% contingency.
    - **Registration gates:** `prereg verify` matches only CHANGELOG entries after the freeze (by path, basename or suffix) and fails on changed job lists or prepared inputs and references, which the freeze now hashes; `eye_check.md`, `eye_check.csv`, `scripts/28_study2.py`, `pyproject.toml`, `Makefile` and `reproduce/` are registered. Phase C refuses to freeze without the calibration files and a passing eye check, and refuses to tag until the registered files are committed. Phase D refuses unless `verify` passes, and no analysis runs until every job of every experiment is complete; a budget stop returns a non-zero code.
    - **Calibration:** both routes failing stops calibration (no silent default). Validity thresholds are the midpoint of the widest range separating every valid control (perfect answers at 1024 and native resolution, wrong-shade maps) from every invalid control, and calibration fails loudly if none does. The pilot is re-scored with the new thresholds in a fresh process before a blind, paginated, untruncated by-eye sample (invalid, near-threshold and a seeded 10% of valid outputs, shuffled, ids only); phase C requires every id judged and ≥ 90% agreement. The prompt-bias check uses purity, as §6.5 says.
    - **API and cost:** failed calls settle at $0 unless the provider reports a charge; transient failures are retried (fal polling and downloads too) and never cached; a setting a provider rejects is dropped once, persisted and logged; the key's variable name is logged; a swapped route takes the chosen twin's pilot price, endpoint and settings, and the pilot is scored with the routes it was run on.
    - **Seed check (§6.4):** new pilot experiment `seedcheck` (draw 1001 repeats draw 1's seed; draw 2 a new seed) on one development unit per seeded model; reported, decides nothing.
    - **Scorecard:** invalid outputs score 0 on coded and pure; follows the format requires a valid map; upper rank bounds use the ceiling; alignment is reported with its n and described as conditional; counting is labelled aggregate count accuracy; the share below the floor is reported; the colony floor is "no colony" only; skill per dollar is no longer a ranking column and "the cheaper one is the better buy" is removed.
    - **Statistics:** a degenerate H1 panel (non-finite bootstrap) does not hold and reports p = 1; H2's bootstrap tolerates gaps in sensitivity subsets; the simulated H3 inflation is sample minus pool ρ.
    - **Analyses now run and reported (§8.3, §9):** JPEG re-score, aspect-compliant-only sensitivity, H2 leave-one-lab-out, second-draw repeatability, route and cross-provider differences, seed reproducibility, the stretch arm (if run), the §9.4 summary, and an H5′ dose-attainment sensitivity (dose attained: realised `bhatt` within 3% of target and ≤ 5% clipped; the primary test keeps every parent). H5′ is described as robustness to noise that lowers measured separation.
    - **Budget (§10):** second draws on 10 images (was 16; −$1.9); §9.4 with NB3 only (was 3 models; −$2.0); seed check +$0.9. Subtotal $93.8, contingency $6.2. Fallbacks reordered; the dissociation arm (not budgeted) has its own rule. §13.2's "12%" corrected. Second draws are described as repeatability, not drift sentinels.
    - **Products:** the release holds only the frozen items with correct roles, the selection, design document, CHANGELOG, eye check, ledger, checks, round trips, figures, a class and colour legend, colony species, and a `replay/` tree; `make rescore-release` re-derives every score from it; §9.4 call labels are parsed correctly; `CITATION.cff` states CC-BY-NC-4.0 when non-commercial sources are included. The website shows tier as a column, the right model counts, alignment n and a working command; simulated builds go to `site-preview/` and `main-simulated.pdf`, and image figures are built only from real outputs. The preprint has a neutral title and claims, no typed numbers, rank intervals, sensitivity and §9.4 tables, and Figures 1, 4, 5b and 7; a failed LaTeX build stops the pipeline. Qwen-Image-Edit is archived by default.
    - **Effect:** H1–H5′, studies, selection rule, prompts and the primary scoring are unchanged. Tests: 54 pass. Decided before the freeze and before any benchmark call. No calls made.
44. **Colony counting uses the AGAR public demo** (`config.py`, `studies/microbe_uav.py`, `pool.py`, `checks.py`, `release.py`, `__main__.py`, `tests/study2/test_design.py`, `manuscript-study2/main.tex`, design §2, §2.1, §3.2, §14.2, §15, §16.1, §17).
    - **Why:** the author decided on 2026-12-20 not to wait for the full AGAR set. The demo is the first declared fallback (CHANGELOG 36), so the draw, unit rule, prompt and scoring are unchanged.
    - **Change:** `config.AGAR_USE_DEMO = True` makes the demo the registered pool by default, so the selection no longer depends on a command-line flag or on whether a full download is on disk. The pool is unchanged: 27 plates (30 countable demo plates minus the three §9.4 colony-type plates, which are the development units); rebuilding it gives identical files.
    - **Release:** the demo zip carries no licence file, so the AGAR images are withheld from the data release (`config.RELEASE_WITHHOLD_INPUTS`) until the maintainers confirm redistribution; the release keeps references, outputs, scores, the source link and the SHA-256 of every input, and the replay README says how to rebuild the inputs.
    - **Claims:** colony results describe a curated, public set of 27 plates; stated in §2.1 and the preprint's limits. The full set is a candidate for a later version.
    - Decided before the freeze and before any benchmark call. No calls made.
45. **Provider caps and the NB3 route confirmed** (`config.py`, design §10, §17).
    - **Why:** the author asked that the dedicated OpenRouter key be the main route. Expected spend is about $51 on OpenRouter and $43 on fal. What stays on fal is either fal-only (Kontext Pro, Seedream 4, Qwen-Image-Edit, Kontext [dev], the cross-provider twins) or worse on OpenRouter for this task (no PNG for Nano Banana 3 and 1 and Qwen Image 3; no switch for prompt rewriting for FLUX 3.1 and Klein).
    - **Considered and rejected:** getting PNG from Nano Banana 3 on OpenRouter by asking for a transparent background (it works: PNG on all 7 paper-1 images, `scripts/17_transparent_background.py`). It changes the prompt for one model, and that model is the H1 anchor; giving every model the transparent prompt would penalise models without real transparency. Seedream 5.5 stays on fal (OpenRouter has no seed for it).
    - **Change:** fal cap lowered from $50 to $45. The dedicated OpenRouter key was stored by the author as `agenticforge-openrouter` (`config.BENCH_KEY_FILE`, read by `providers.load_keys` and logged by that name only); the account check shows $75 of granted credit and a $70 key limit, so the OpenRouter cap is $70. Total cap $100 unchanged. Routes unchanged. Decided before the freeze; the only call was OpenRouter's free key-status check.
46. **Empty-map rule and the native round-trip check** (`validity.py`, `checks.py`, `tests/study2/test_design.py`).
    - **Found in phase A** (offline check on the frozen selection, no calls): the perfect answer for two PRMI images with very few root pixels (134 px, 0.03% of the image; one is stage-2 position 18, one is outside the selection) was classed "empty" and scored 0, because the rule also called any map more than 99.9% one colour empty.
    - **Change:** a map is empty when its decoded target share is below `min_target_px_frac` (1e-4); the single-colour share is used only when the target share is unknown. Both images' perfect answers are now valid with IoU 1.
    - **Clarified:** the native round trip scores 1 for semantic, binary, thin and colony studies (all 225 selected images except those two). Instance studies score below 1 at native resolution by construction, because the prompt asks for a 1-px black gap between touching objects, which removes much of a small leaf (rosettes 0.32–0.94 native; 0.78–0.98 on the 1024 output grid, the ceiling the skill scale uses). Nothing else changes.
    - Decided before the freeze and before any benchmark call.
47. **Regions with no target** (`evaluate.py`, `analysis/hypotheses.py`, design §9.1).
    - **Found in phase A** (anchors on the frozen selection, no calls): the zoom crop of PRMI parent `Switchgrass_T523_L7_2018.05.09_121216_TMPL_DPI300_1_5.png` holds no root pixel; the registered crop rule uses the image only. Its perfect answer (an empty map) was classed "empty" and invalid. The other 20 zoom crops hold 2–100% target.
    - **Change:** every score row records `ref_target_px` (target pixels or colony boxes in the scored region). Where it is 0, an empty map is the correct answer and valid (it scores IoU 1; any painted target scores 0). Parents whose crop holds no target are excluded from H4 and listed in the results; their outputs are still scored and released. H4 has 20 parents.
    - Decided after phase A and before any call; the selection, crops and jobs are unchanged.
48. **Validity rule revised at pilot calibration** (`validity.py`, `calibration.py`, `tests/study2/test_design.py`, design §6.2).
    - **Found:** the strict calibration (CHANGELOG 43) stopped. With the v1.1 rule, 53 of 1,030 synthetic photo-like controls (the input, its JPEG, a recoloured and a blurred copy) passed as label maps, mostly in cells, wheat and anatomy, and no `flat_min` could change that: those photos are flat, and their colours sit near the palette (dark fluorescence images; green wheat leaves), so the "off the palette" test (palette fit < 60%) did not catch them.
    - **Seen in the pilot outputs** (before any eye judgement; used only to set how close a real map can come to the input): the highest input correlation of a real label map was 0.94 (lesion maps of a leaf on black), while edited photos ranged from 0.89 to 0.99.
    - **Change:** "the input came back" now means similar to the input (correlation ≥ 0.90) and less than 50% pure palette pixels (was: palette fit < 60%); or a near-copy (correlation ≥ 0.97) that is not almost all pure palette colours (< 95%) or has more colours than a label map (> 6 bins). Calibration gate: every valid map accepted (perfect answers at 1024 and native resolution, wrong-shade maps) and at most 1% of controls accepted; `flat_min` is the midpoint of the widest run that accepts the fewest controls. Exact separation of the synthetic controls is no longer required: a few recoloured or blurred photos of flat images match real maps on every feature. Real outputs are checked by the blind by-eye sample (≥ 90% agreement gate).
    - **Effect on the pilot:** 5 of 1,030 controls (0.5%) are accepted; 3 of 253 pilot calls change class (two edited photos become invalid; one plate photo with painted colonies becomes valid). Decided before the freeze and before any benchmark call; no further calls.
49. **fal cap raised to $50** (`config.py`, design §10, §17).
    - **Why:** at pilot prices the benchmark plus §9.4 needs about $43 on fal (pilot $5.29 already spent on fal), leaving almost no room for retries under the $45 cap from CHANGELOG 45. The author raised the fal cap to $50 on 2026-12-21 after the pilot.
    - **Change:** `PROVIDER_CAPS_USD["fal"]` 45 → 50. The OpenRouter cap ($70) and the $100 total cap are unchanged, so total spend is still bounded at $100. Routes, models and the design are unchanged. Decided before the freeze and before any benchmark call.
50. **By-eye check shown one item at a time, with the input** (`scripts/30_eye_check_page.py`, `scripts/eye_check_page.html`).
    - **Why:** the author found the contact sheet hard to judge without the original image beside each output (an edited photo and a map can look alike on their own).
    - **Change:** the same 48 blind ids, in the same order, are shown one per screen: the prepared input beside the model output (model, route and scores still hidden). The judge records map / not map, an error type for "not map" (photo returned, photo with colour painted on, invented scene, blank, refusal or text, other) and an optional note. `prereg/eye_check.csv` gains an `error_type` column; the ≥ 90% agreement gate and the rule are unchanged. Decided before any eye judgement was made.
51. **By-eye agreement gate failed** (`prereg/eye_check.csv`, `output/study2/calibration/eye_agreement.json`).
    - **Result (2026-12-21):** the author judged all 48 blind ids (map / not map, with error type and notes) using the page from CHANGELOG 50. Agreement with the rule was 0.73 (35 of 48), below the 0.90 gate. The freeze is blocked.
    - **Direction:** every disagreement but one is a false accept: the rule accepted 12 outputs that the author called "not a map". No real map was rejected. Nine were near a threshold, three came from the random 10% sample of accepted outputs (17 of 20 agreed there), and the one rule-invalid disagreement (E011) was classed empty while the author saw an invented picture. By type: nine photos with colour painted on, two invented images, two "other" (a border-only map; graded colours).
    - **Why the rule missed them:** the painted photos (mostly lesions, rosettes, colonies, cells) correlate with the input at 0.88–0.95 and are 55–85% pure palette pixels. Real maps of a leaf on black have the same values (for example E029: correlation 0.93, 76% pure), so the six features cannot separate them. Two accepted outputs had almost no palette pixels (E016, E039).
    - **Note:** some outputs the author called "not a map" still score well when decoded (E010, a pink disc over a fungal colony: IoU 0.92).
    - The labels are kept as judged. The thresholds were not refitted to them. The next step is the author's decision and will be logged here.
52. **"Photo left behind" added to the validity rule; held-out eye test** (`validity.py`, `calibration.py`, `prereg.py`, `release.py`, `prereg/validity.json`, `prereg/eye_check_dev.csv`).
    - **Why:** CHANGELOG 51. A label map in any shades is flat inside its regions; a photo with colour painted on or tinted in keeps the input's fine texture.
    - **Feature:** `tex_share`, the share of output pixels more than 4 px from the output's own colour edges (steps > 24 levels) whose 5×5 grey-level SD exceeds 4. `detail_corr` (high-pass correlation with the input over the same pixels) is recorded but not used. The constants were fixed before they were measured on any output.
    - **Rule:** not a label map if `tex_share` > 0.04 (`tex_share_max`). The threshold was chosen on the development eye set (CHANGELOG 51: real maps ≤ 0.029; the caught painted photos ≥ 0.043), so that set no longer tests the rule.
    - **Calibration sets:** valid cases now include the perfect answer as a JPEG (quality 90). New "painted" controls are the input with the perfect answer painted on, tinted in at 50%, or painted on a photo dimmed to 35%. These are reported, not gated: on an image whose photo is already flat, a painted photo is a label map by construction.
    - **Calibration result:** all 824 valid maps accepted (`tex_share` = 0 on every one); 0 of 1,030 photo-like controls accepted (was 5); `flat_min` unchanged at 0.568. Painted controls accepted: 22% painted, 9% tinted, 51% painted on a dimmed photo (images with flat photos).
    - **Development set (48, judged before this change):** agreement rises from 0.73 to 0.875. The five remaining disagreements are a gradient disc, two maps with graded or border-only colours, a painted colony plate and a cells map the author called "close to a wrong mask".
    - **Test set:** a new blind sample of pilot outputs the author has not seen. It holds every rule-invalid and near-threshold output (now also within 0.02 of `tex_share_max`) and at least 20 random accepted outputs; ids start with F. It is judged on the same page. The ≥ 90% gate applies to this set (`prereg/eye_check.csv`); the development labels are kept in `prereg/eye_check_dev.csv`.
    - The pilot was re-scored with the new rule; no calls were made.
53. **By-eye test set: agreement 0.84; gate still fails** (`prereg/eye_check.csv`, `output/study2/calibration/eye_agreement.json`).
    - **Result (2026-12-21):** the author judged all 43 held-out ids (F000–F042), none seen before and none used to set the rule. Agreement with the revised rule (CHANGELOG 52) was 0.84 (36 of 43), below the 0.90 gate.
    - **Disagreements, now in both directions:**
      - **2 false rejects:** F003 and F042, seedream maps in brightness-shaded pink. The shading counts as texture (`tex_share` 0.054 and 0.073).
      - **5 false accepts:** F001, F016, F024, F028 and F029, photos with the mask applied or invented green shapes. Three of them sit just under the threshold (0.020–0.037).
    - **Effect:** several of these the author marked hard to judge. Development and test results together (0.875 and 0.84) suggest an automatic rule tops out at about 85% agreement with an expert on these outputs. Tightening or loosening the threshold trades one direction for the other.
    - **Next step:** the author decides whether scores depend on the rule (gated) or every output is scored as decoded, with the rule kept as a descriptive format measure and a sensitivity analysis. Logged when decided.
54. **One-row-per-output tracking file; label parsing fixed** (`index.py`, `release.py`, `pipeline.py`, `__main__.py`, `Makefile`, `tests/study2/test_design.py`).
    - **Added:** `output/study2/outputs.csv` (`make index`; also built by `make rescore` and copied into the release with release paths). It has one row per call. Each row holds:
      - URL- and file-safe ids: `item_uid` = `<study>-<10 hex of SHA-256(image id)>`; `output_uid` = `<experiment>__<item_uid>__<arm>__<model>__d<draw>`;
      - the request (prompt and input SHA-256, aspect, seed, settings);
      - the route (provider, endpoint, version);
      - the result (format, size, output SHA-256, the raw file and call record in the run store);
      - cost, latency and attempts;
      - the validity verdict and features;
      - the primary metric, the score as scored and as decoded, the image's floor and ceiling, and skill both ways.
    - **Fixed:** call labels whose image id contains "/" (wheat ids such as `UQ_new/<hash>.png`) were split wrongly when parsed. That gave wrong study, image and arm fields in the release's `calls.csv` and output file names. Scoring was not affected, because it does not parse labels.
    - Nothing in the design changes.
55. **Every output is scored as decoded; validity becomes descriptive** (`evaluate.py`, `scoring.py`, `analysis/scorecard.py`, `analysis/hypotheses.py`, `calibration.py`, `pipeline.py`, `paper.py`, `manuscript-study2/main.tex`, design §6.2, §7.4, §8, §17; `tests/study2/test_pipeline.py`; `prereg/eye_check.md`).
    - **Decision (author, 2026-12-21):** after CHANGELOG 53.
    - **Why:** the validity rule agreed with the author's blind judgement on 84% of held-out outputs, and the disagreements are borderline. For example, F003, a shaded pink colony map, decodes to IoU 0.86 but would score 0 under gating. A yes/no call should not swing an output between 0 and its real score. Scoring everything barely changes the ranking: on the pilot, rank correlation with gating is 0.98 and only weak models move. Gating mainly enlarges H2, because the old models return more photos.
    - **Change:**
      - **Primary scores:** every output that holds an image is scored as decoded (primary and count accuracy). Refusals, errors and frames with no content score 0.
      - **What the rule still decides:** "follows the format", and 0 on the coding and purity scores. Alignment is still computed among outputs the rule accepts.
      - **New sensitivity analysis:** `family_A_sensitivity.gated` scores outputs the rule rejects as 0 (the earlier design), beside `valid_only`.
      - **By-eye check:** agreement is reported (`\EyeAgreement` in the paper), no longer a gate; phase C still needs every id judged. `prereg/eye_check.md` summarises both rounds.
    - **Stated limit:** returning the input unchanged earns about 0.04 skill on average (0 on fungal, SCS and veins; most on PRMI). The paper states this.
    - **Pilot re-scored:** no calls. Tests: 57 pass.
56. **Output types refined and tracked per output** (`validity.py`, `prereg/validity.json`, `index.py`).
    - **Why:** the author asked that every output keep the type information that predicts their judgement and notes.
    - **Change:**
      - **Type split:** among outputs the rule does not call a label map, "photo" (returned, painted on or tinted) now means |input correlation| ≥ 0.30 (was input correlation ≥ 0.50). A recoloured or inverted photo keeps the input's layout with either sign. This was set using the author's 91 judgements, and it is descriptive only: scores do not depend on it (CHANGELOG 55).
      - **`outputs.csv`:** gains `output_type` (map, photo, invented, empty, refusal), a documented key to the descriptive measures (`vf_palette_pure` purity, `vf_tex_share` photo texture, `vf_detail_corr` photo detail, `vf_input_corr`, `vf_flat`, colour count), and, for the 91 pilot outputs in the eye check, the author's judgement, error type, note and round.
    - **Agreement with the author's types:** on all 91 judged outputs (map, photo, invented; "other" counted as map) the automatic type agrees on 85% (77 of 91). Main confusions: 6 photos typed as maps, 2 maps typed as photos.
    - **Ceiling check (exploratory, not used):** a logistic model on all validity features, fitted leave-one-out to the 91 judgements, predicts "map / not map" at 82%, no better than the rule (80% over both rounds). These features are near their limit; the rest is expert judgement.
    - **Pilot re-scored:** no calls. Tests: 57 pass.
57. **Registered on OSF** (`prereg/OSF.txt`). Open-Ended Registration "Can general image generators segment plants and microbes? A pre-registered benchmark (Study 2, v1.1)", registered 2026-12-21 at https://osf.io/a372c. It holds the design document, MANIFEST.json and the code snapshot at tag study2-v1.1-prereg (commit d1c21d7). Foreknowledge was declared as "authors' limited observation of the data could not influence their analysis decisions" (inputs, references and development-image pilot outputs seen; no benchmark outcomes). Not a deviation: nothing registered changes.
58. **Phase D scores Experiment 1 before the §9.4 plan; tracking file skips the §9.4 table** (`pipeline.py`, `index.py`).
    - **Why:** the benchmark calls finished (2,078 ok, 2 failed, $92.14), then phase D stopped at `illustrative plan` because it chooses the §9.4 models from `scores/exp1.csv`, which `analyse_all` only wrote later. An ordering bug in the runner, found on the first real run.
    - **Change:** phase D now scores Experiment 1 (stored outputs only, no calls) before the plan. The §9.4 choice rule is unchanged: NB3 plus the two non-Google T1 models with the highest stage-1 headline index, computed from primary scores as decoded (CHANGELOG 55).
    - Not a deviation: no registered rule, workload or analysis changes.
    - **Also:** `index.build` stopped on `scores/illustrative.csv`, which has one row per variant with merge-back scores and no draw or arm. It is now left out of the per-output score join; the §9.4 calls keep their rows in `outputs.csv` from the call log, and their scores stay in the paper's illustrative table.
59. **Preprint revised after an outside read** (`paper.py`, `analysis/figures.py`, `manuscript-study2/main.tex`, `manuscript-study2/references.bib`).
    - **Why:** a reviewer of the first build found clipped and overlapping tables, a Figure 2 caption that did not match the figure, an unreadable scorecard figure, text placeholders, and p-values printed as 0.000.
    - **Change:** Figure 2 now prints each cell's 95% interval and a perfect-answer (ceiling) row, and its title says scores are as decoded (it said "invalid = 0", left from before CHANGELOG 55; the numbers were already as decoded). The scorecard figure is full width; Tables 4 and 5 fit the column, with readable labels. P-values below 0.001 are written "p < 0.001" (bootstrap resolution 1/10,001). The results, discussion and data sections are written from generated macros (closest model under H1, per-study profile, what the earliest models returned, H3–H5′ verdicts and the mixed-model checks). The AGAR dataset paper is cited. Floats are kept before the discussion.
    - Not a deviation: no analysis, score or verdict changes.
60. **Benchmark website rebuilt as a data browser** (`site.py`, `site_assets/`).
    - **Why:** the author found the first site hard to use and too close to the paper.
    - **Change:** the site is now a static app with no dependencies and no server: overview with key findings, a leaderboard by any headline score, per-study pages with a score-per-image heatmap, an image comparator (every model's output on any benchmark image beside the input and reference, with a drag slider and overlay), a head-to-head view for any two models, and an earliest-vs-current page. It shows web-sized copies of the inputs, references and stored outputs (cropped to the image area); every number comes from the analysis outputs.
    - Not a deviation: no analysis, score or verdict changes.
61. **Three failed calls retried; a result-step 5xx is now a transport error** (`providers.py`, `retries.py`, `index.py`, `site.py`, `site_assets/`; `runs/study2/retries.jsonl`).
    - **Bug:** fal reported HTTP 504 ("Downstream service unavailable") in the result step for FLUX 3.1 on one separation-challenge image (lesions, `wheat_leaf_rust_Google_0058.jpg`, noise arm). The code returned it without its status, so it was cached as a model result after one attempt. The registered rule (design §4.4) treats 5xx as a transport error with up to 2 retries. A 5xx in the result step now resubmits, and its status is kept.
    - **Author's decision (2026-12-21), a deviation:** the two Nano Banana 3 calls that returned HTTP 422 "Could not generate images with the given prompts and images" (Experiment 1, root anatomy `110.png`; §9.4 fungal zones) were retried once, to avoid missing data. Under the registered rule these were results scored 0. The retried outputs are used and labelled.
    - **How:** each failed record was moved, not deleted, to `runs/study2/superseded_calls/`, with its error and the reason in `runs/study2/retries.jsonl`, and the jobs were run again under the same cache key (3 calls, $0.19). All three returned an image. `outputs.csv` marks them (`retried`, `retry_previous_error`, `retry_previous_record`, `retry_reason`), and the website labels them "retry". The pre-flight Nano Banana 1 call (422) is not part of any result and was left as it was.
    - Rescored and reanalysed in full; no other output changed.
62. **Wording corrected in the preprint and website** (`paper.py`, `site.py`, `site_assets/app.js`, `manuscript-study2/main.tex`).
    - **Why:** both said most of the earliest-to-current gain came from returning a label map at all. The registered valid-outputs-only sensitivity does not support that: H2 is 0.27 on valid outputs against 0.30 on all.
    - **Change:** both now report the valid-only difference (generated from `results.json`). The preprint no longer says the easiest studies scored close to the ceiling; it gives the best model's scores. The website's method page now gives wheat stems as blue (it said red) and the rosette measure as Dice (it said boundary scores), and its overview no longer says fine structures are hardest, which H3a did not support.
    - Not a deviation: no analysis, score or verdict changes.
63. **Corrections after three independent model reviews** (GPT-6.2 Sol, Gemini Neon, DeepSeek V4.1; `scripts/28_study2.py`, `src/bitter_lesson/study2/analysis/stats.py`, `analysis/hypotheses.py`, `analysis/figures.py`, `index.py`, `pipeline.py`, `release.py`, `paper.py`, `site.py`, `site_assets/`, `manuscript-study2/`).
    - **Confirmed by the reviews:** each recomputed the confirmatory results and the scorecard from the per-output scores and matched them.
    - **Author's decision:** the retried Nano Banana 3 outputs (CHANGELOG 61) stay in the primary results. The cause of the errors was not given, the same request succeeded on the second try, and intermittent errors are part of using hosted APIs. The paper states the retry, and a sensitivity row (`retried_zero`) scores the retried benchmark call as 0, as registered.
    - **Mixed models:** the H5' fit had not converged, and its p-value was quoted without saying so. The model is now fitted with four optimisers and the converged fit with the highest likelihood is reported, with all fits kept in `results.json`. Variance-component labels were in the wrong order and are fixed.
    - **H2 on subsets with gaps** (valid outputs only, aspect-compliant only): studies are now averaged within each lab before labs are averaged, as documented; labs with gaps were under-weighted. Per-lab values use paired images only. The primary H2 has no gaps and does not change. The number of pairs is reported.
    - **Section 9.4 table:** the validity share was never measured (missing values had been read as true). It is replaced by the merge-back gap and the colony-type agreement; the rule is calibrated only for the benchmark palettes. `outputs.csv` marks these outputs "not assessed".
    - **Paper and website text:** correct source and citation for the leaf veins (LeafVeinCNN, not the poplar set); floor example computed on the benchmark images only; H1 wording and its 97.5% bounds; the registered tolerant-F1 sensitivity, per-study H4 and H5' ranges, all leave-one-lab-out results, repeatability and seed check reported; settings that could not be matched, the later OpenAI baseline, the prompt-development caveat and the validity rule's missed 90% gate stated; withheld colony inputs stated.
    - **Data release:** adds the first attempts of retried calls and the retry log, and the README states which inputs are withheld. The site is now built after the paper, so it ships the current PDF.
    - **Note on the freeze:** `MANIFEST.json` records the parent commit (0d59540) because the freeze ran just before its own commit; the registered state is the tag `study2-v1.1-prereg` (d1c21d7).
    - Not a deviation beyond CHANGELOG 61: no registered score, test or verdict changes.
64. **Finer-label examples shown (design §9.4, §11 figure 8)** (`src/bitter_lesson/study2/illustrative.py`, `analysis/gallery.py`, `paper.py`, `site.py`, `site_assets/`, `manuscript-study2/main.tex`).
    - **Why:** the registered figure (input, standard output and finer output per variant) had not been made, and the paper did not say what finer labels could be used for.
    - **Change:** the figure shows every §9.4 output. The table gives, per variant, the merge-back gap and one measurement the finer labels allow (area shares; colony-type agreement where the reference records the species). A discussion paragraph presents these as possible future directions, as registered. The website has a page for them.
    - The area shares were not listed in the design; they are descriptive and have no reference. No calls, scores or verdicts change.
65. **Hand-picked finer-label examples added** (`src/bitter_lesson/study2/illustrative.py`, `__main__.py`, `analysis/gallery.py`, `index.py`, `release.py`, `paper.py`, `site.py`, `site_assets/`, `manuscript-study2/main.tex`, `runs/study2/retries.jsonl`).
    - **Why:** the images drawn in advance for design §9.4 show some of the finer classes poorly (few clear laterals, half-grown colonies of one fungus). The author asked for clearer examples.
    - **Change, an addition to the design:** four examples picked by hand after the §9.4 outputs had been seen: the tomato image of the fixed set with a new label set (healthy and diseased tissue, for fruit and for leaves and stems, diseased classes in dull colours); a peanut minirhizotron image with clear laterals; and fully grown plates of *F. graminearum* and *L. elongata*. The last three had not been given to any model. None is scored in the benchmark. The registered prompts and the fixed set are unchanged.
    - **Calls:** 7 new Nano Banana 3 calls (4 finer, 3 standard), first image returned, no choosing among answers. The tomato call returned HTTP 422 "Could not generate images" and was retried once, as in CHANGELOG 61 (logged, first attempt kept). Cost $0.47.
    - **Figures:** the paper's main figure shows the four picked examples and one wheat and one mixed plate of the fixed set, and says which are which. The full fixed set moves to a supplementary figure. The table and the website list the two sets separately.
    - The tomato reference marks only the diseased fruit, so the diseased-fruit class was also scored alone (post hoc, descriptive).
    - Descriptive only: no registered score, test or verdict changes.
66. **Published scores of dataset-specific models added** (`src/bitter_lesson/study2/published.py`, `paper.py`, `pipeline.py`, `site.py`, `site_assets/`, `manuscript-study2/`).
    - **Why:** the design (§7, descriptive analyses) planned comparisons with specialists on the same images for soil roots, root anatomy, leaf veins and fungal colonies. They had not been run, and the paper did not say so.
    - **Change:** a table sets Nano Banana 3 beside the scores stated in each dataset's paper, for all ten studies where a matching one exists. For leaf veins and fungal colonies the authors' released masks were also scored on the ten benchmark images (veins at probability 0.5).
    - **Deviation:** no same-image comparison was made for soil roots and root anatomy; the author chose to use the published scores. Published scores use other images, splits and averaging. Whether our images were in the training data of the vein network or the fungal U-Net is not known; the paper says so.
    - Descriptive only: no calls, and no registered score, test or verdict changes.
67. **Release months added** (`src/bitter_lesson/study2/paper.py`, `manuscript-study2/`).
    - **Why:** the paper did not say how much time separated each lab's earliest and current model.
    - **Change:** release months of the five current models with an earliest counterpart, from public announcements and press coverage (checked 2026-12-21), are in the model table; the text gives the range of gaps and says that two models per lab cannot show whether the change was sudden.
    - Descriptive only: no score, test or verdict changes.
68. **Colony input images released** (`src/bitter_lesson/study2/config.py`, `site_assets/app.js`, `tests/study2/test_design.py`, `manuscript-study2/main.tex`, `references.bib`).
    - **Why:** the inputs were withheld because the AGAR demo set ships without a licence file (CHANGELOG 44), but the release datasheet already listed AGAR as CC BY-NC 4.0, and colony photographs were still published in the website, the calibration pages, the figures and the model outputs that returned the photograph. The author decided to treat the AGAR licence (CC BY-NC 4.0) as applying to the public demo and to release the images with attribution.
    - **Change:** no study's inputs are withheld (`RELEASE_WITHHOLD_INPUTS` is empty). The release ships the colony inputs with the other studies' inputs; `items.csv` and the replay tree include them. The paper and the website state the source licences, cite AGAR with its licence, and say that the release as a whole is non-commercial (PlantSeg and AGAR are CC BY-NC 4.0).
    - Not a deviation in the analysis: no calls, scores, tests or verdicts change.
69. **Exploratory analyses added and the preprint reframed after two independent reviews** (`src/bitter_lesson/study2/analysis/exploratory.py`, `models.py`, `paper.py`, `pipeline.py`, `release.py`, `illustrative.py`, `analysis/simulate.py`, `src/bitter_lesson/metrics.py`, `tests/test_metrics_matching.py`, `manuscript-study2/main.tex`, `LICENSE`).
    - **Why:** reviews by Claude Opus 5.5 and GPT-6.3 Astra (2026-12-21/22) found the paper led with the failed breadth test while its largest effects were the change between generations, and listed statistical and wording corrections. Both recomputed the confirmatory results from the score tables and matched them.
    - **Exploratory analyses, chosen after the results were seen** (marked in the paper; `analysis/exploratory.json`, figures `fig0_progress.png`, `fig3b_paired_change.png`): skill against release month for every model with a known month, on the paired images, with an image-bootstrap interval for the slope; current minus earliest model per lab and study; the gain on the registered easiest and hardest studies and its rank correlation with the current level; a balanced sum-of-squares split of skill into study, image, model and model x study; best of two draws and best model per image; per model, studies at the H1 margin on average against studies its bound established; the registered H1 bootstrap repeated with 100 other seeds (a vectorised copy that reproduces the registered bounds exactly with the registered seed); exact parent-level sign-flip tests for H4 and H5'; the JPEG re-score restricted to outputs returned as PNG.
    - **Corrections:** the MiniMax H1 result is reported as borderline with its Monte Carlo share; H4 and H5' carry the sign-flip p-values beside the bootstrap ones; the mixed models are described as fitted (independent random intercepts and slopes); the JPEG row covers PNG outputs only (Grok returned JPEG); the repeatability sentence compares like with like; H1's leave-one-lab-out coverage is stated; the H3a tolerant-F1 sensitivity and the noise-dose attainment are reported; published scores are separated from the same-image comparisons; colony-type agreement is described as separation of the two types (assignment chosen per plate) with counts; the instance-F1 matching convention is documented and pinned by a test; the reference models are described as re-runnable from public weights (no revision lock exists yet).
    - **Release and code:** the replay tree includes the retry log; a replay without the dataset archives keeps the released specialist-mask table instead of failing; the H1 size simulation no longer calls its null the worst case; MIT licence file added.
    - **Paper:** new title and abstract leading with progress between generations; results reordered (progress, where it works, leaderboard and breadth, interventions, more draws); the emergence and what-changed figures move to the supplement.
    - No calls. No registered score, test or verdict changes.
70. **Figures redrawn at printed size; clearer failure examples** (`src/bitter_lesson/study2/analysis/figures.py`, `src/bitter_lesson/study2/analysis/exploratory.py`, `src/bitter_lesson/study2/analysis/gallery.py`, `tests/study2/test_design.py`, `manuscript-study2/main.tex`).
    - **Why:** most figures were drawn wider than the page and shrunk, so their text printed at about 3-5 pt. The failure figure showed only outputs, taken as the first ones the validity rule had flagged; several were shaded label maps the rule had misread as photos, or painted photos it had called invented.
    - **Change:** every figure is drawn at the size it is printed, and saving stops if any text is below 7 pt or the figure is wider than the page. The failure figure shows photo, correct answer and output for six examples picked by eye. The finer-label figures use larger tiles with the key below, and their captions state their purpose.
    - No calls. No score, test or verdict changes.
71. **Corrections after two further independent reviews** (`src/bitter_lesson/study2/analysis/exploratory.py`, `src/bitter_lesson/study2/analysis/figures.py`, `src/bitter_lesson/study2/paper.py`, `src/bitter_lesson/study2/config.py`, `src/bitter_lesson/study2/site.py`, `manuscript-study2/main.tex`).
    - **Why:** reviews by GPT-6.3 Astra and Gemini 4 Carbon (2026-12-22). Each point was recomputed from the score tables before anything was changed.
    - **"Easy tasks first" withdrawn.** CHANGELOG 69 defined easy and hard studies by the current models' score and correlated the gain with that score. The current score contains the gain, so the relation was partly built in. Against the earliest models' skill the correlation is 0.36 (p = 0.31, ten studies). Title, abstract, results and discussion now say that progress was uneven and that the starting level did not clearly predict it.
    - **Skill instead of raw scores wherever studies are compared:** gains per study, the figure of paired changes, and the lists of studies with the highest and lowest scores. H2 keeps its registered raw-score estimate; the matching gain in skill is given beside it.
    - **Rate per year:** the interval that treats the models as the sample is now the main one (the earlier one resampled only images); leave-one-lab-out and within-lab rates are added.
    - **Second draws:** nine models on the same ten images (90 pairs), not 90 images.
    - **Registered disclosures that were missing:** outputs below the floor and above the ceiling, the skill of a photo returned unchanged, the simulated effect of balanced sampling on the H3 correlations, and the soil-root crop left out of H4.
    - **Seed check:** the registered check compared file bytes. Decoded pixels are now compared too: two models returned identical pixels in different files.
    - **Wording:** format, the H3 intervals, the interventions, the by-eye check, the residual of the variance split and the comparison with published models are described more fully; the abstract separates registered from exploratory results and reports H3a.
    - **Study 4 is shown as "Disease lesions"** (was "Leaf lesions"): two of its ten benchmark images show a fruit and a wheat head. Display name only; its key, images, prompt and scores are unchanged.
    - **Figures:** two hidden or crowded labels fixed; the heat map adds the constant-answer floor.
    - No calls. No registered score, test or verdict changes.
72. **Root anatomy rerun with a corrected prompt: plan, written before the calls** (`scripts/29_anatomy_rerun.py`, `prereg/anatomy_corrected_prompt.txt`).
    - **Why:** the registered prompt asked models to label each tissue but did not say that the reference colours only the inside of each cell and leaves the walls (about 37% of the section) as background. Models were scored against a rule they had not been given.
    - **Found how:** after the results were seen, by comparing Nano Banana 3's outputs with the reference. Two rewrites were tried with that model on the ten benchmark images, one draw each: mean IoU 0.314 with the registered prompt, 0.391 with the first and 0.397 with the second. The second is used; it also explains close-ups and where the endodermis lies.
    - **Plan:** the second rewrite, one draw, on the same images as the registered runs: the ten current models and the two open reference models on the ten Experiment 1 images, and the five earliest models on the five Experiment 2 images. Nano Banana 3's ten trial outputs are used as they are. Same inputs, settings, scoring, floors and ceilings as the registered runs; a refusal or an error scores 0. Transient errors may be retried; no output is redrawn because of its score.
    - **Reported:** mean IoU and skill per model beside the registered values, with paired differences and image-bootstrap intervals, and what the main results become with the corrected anatomy scores.
    - **Status:** exploratory, a deviation. The registered anatomy scores and all registered tests stay as they are. The prompt was written after seeing one model's errors on these images, which may favour that model; the paper must say so.
    - **Leaf veins:** the registered prompt asked for "thin lines" although the reference fills each vein to its full width. A corrected prompt was tried once (Nano Banana 3, one image): IoU 0.417 to 0.470, still below the floor. Not rerun.
    - **Budget:** the author raised the cap from $100 to $110 for this rerun (2026-12-23). The registered value in `config.py` is unchanged; the rerun has its own ledger.
73. **Root anatomy results replaced by the corrected prompt's** (`src/bitter_lesson/study2/prompts.py`, `src/bitter_lesson/study2/runner.py`, `src/bitter_lesson/study2/config.py`, `src/bitter_lesson/study2/analysis/hypotheses.py`, `src/bitter_lesson/study2/replaced.py`, `prereg/registered_prompt_results.json`, `scripts/29_anatomy_rerun.py`).
    - **Author's decision (2026-12-23), a deviation:** the registered anatomy prompt tested the wrong thing (entry 72), so its results are replaced, not shown beside the new ones. This supersedes the "Status" line of entry 72. The paper's main text and all tests use the corrected prompt's outputs; a short section says what was registered, what changed and why; the supplement gives both sets of anatomy scores and the main results before and after.
    - **Known when this was decided:** the corrected scores of the 145 outputs of entry 72 (Experiments 1 and 2 and the references), and that they left the main conclusions as they were. The registered tests had not been rerun.
    - **Still to run, decided before seeing any of it:** the anatomy images of the zoom test (54 calls) and of the second draws (9 calls), with the corrected prompt, so that no benchmark result uses the old one. Whatever they give is used.
    - **Unchanged:** images, inputs, references, settings, scoring, floors, ceilings and test definitions. The pilot (pre-flight, cross-provider check) keeps the registered prompt.
    - **Archive:** the 208 replaced outputs and their records are in `runs/study2/replaced_calls/` and in the data release. The retried Nano Banana 3 call on `110.png` (entry 61) is among them, so the sensitivity analysis that scored it zero no longer applies.
    - **Budget:** cap raised from $100 to $110; the prompt trials and the rerun are now in the main ledger. Six calls were cut off by a local time limit and sent again; if the first attempts were billed, the true total is up to $0.47 higher than the ledger's.
74. **Corrections after the second round of reviews; one more failed call retried** (`src/bitter_lesson/study2/roundtrip.py`, `src/bitter_lesson/study2/models.py`, `src/bitter_lesson/study2/analysis/exploratory.py`, `src/bitter_lesson/study2/analysis/figures.py`, `src/bitter_lesson/study2/paper.py`, `src/bitter_lesson/study2/pipeline.py`, `src/bitter_lesson/study2/release.py`, `src/bitter_lesson/study2/site_assets/app.js`, `tests/study2/test_design.py`, `manuscript-study2/main.tex`).
    - **Why:** second reviews by GPT-6.3 Astra and Gemini 4 Carbon (2026-12-22); each point was checked against the data before anything was changed.
    - **Retry:** one Nano Banana 3 zoom call on root anatomy (`21.png`, 1x) returned HTTP 422 "Could not generate images", the error of entry 61, and was retried once under the same rule. Scored zero instead, it would have made the zoom effect (H4) larger.
    - **References of separate cells are drawn in varied colours.** Every cell was painted red because no two touch. Ceilings and floors were recomputed for the 20 rosette and cell images and are identical, so no score changes; the figures now match the prompt.
    - **Release months of five more models** from public announcements (MAI Image 2.7 and HY-Image 3.5 by public preview), so the rate of progress now uses all 17 models; an interval with labs as the independent units is added.
    - **Leaf veins** are no longer called out of reach: most of the network is found, but drawn thinner than the reference. The tolerant F1 and the number of outputs below the floor are given.
    - **Added:** intervals for the gain per study, H2 by lab, that all registered tests are one-sided (with the two-sided value for H3b), H3 with target area held constant, provider differences, returned image sizes, definitions of the two image properties and of alignment, and mentions of every figure.
    - **Wording:** which studies are usable now, same-image comparisons with specialists before published ones, H4 and H5' coverage, the simulation of balanced sampling, and claims that went further than the evidence.
    - No registered score or test changes from this entry, apart from the retried call.
75. **AGAR licence corrected; NeuroSYS agreed to the use of the images** (`src/bitter_lesson/study2/release.py`, `src/bitter_lesson/study2/config.py`, `src/bitter_lesson/study2/site_assets/app.js`, `tests/study2/test_design.py`, `manuscript-study2/main.tex`, `scripts/30_benchmark_images.py`).
    - **Why:** the AGAR website gives the licence as CC BY-NC 2.0 Generic; our text said 4.0 (entries 44 and 68). The other nine licences were checked again on the source records on 2026-12-23 and were right. NeuroSYS told the author, by 2026-12-23, that the images may be used.
    - **Change:** the licence is corrected in the paper, website and release. The release now says that lesion and colony outputs, which can reproduce the photograph, stay under the photograph's licence. A script builds a small package of the images with their references, licences and citations.
    - **Citations:** missing authors added for the AGAR paper, SCS and the fungal colony data set, from the source records.
    - **Disclosure and deposit:** the paper states that the author is a co-author of the fungal colony data set, and names three archives in place of one data release: the 100 main images and the 20 used only in the pilot or finer-label examples, with references; the raw model outputs, and the code with all tables (`scripts/31_outputs_and_tables.py`).
    - No image, score or test changes.

76. **Data archives cited** (`manuscript-study2/main.tex`, `scripts/32_zenodo_drafts.py`).
    - **Change:** the paper cites the image set and the model outputs by their Zenodo DOIs in the methods, the data and code availability section and the reference list; the code archive is cited in the same places and its DOI is still to come. A script makes the two Zenodo drafts and uploads the files; it does not publish them.
    - No image, score or test changes.

77. **New title; the preliminary study moved into the supplement** (`manuscript-study2/main.tex`, `src/bitter_lesson/study2/paper.py`, `scripts/30_benchmark_images.py`, `scripts/31_outputs_and_tables.py`, `README.md`).
    - **Why:** the preliminary study ("paper 1" in the design) will not be published on its own, so the paper can no longer cite it. The design already planned a summary of it in the supplement (S7).
    - **Data archives:** the preliminary images (80) and outputs (110) are added to the two archives, in folders of their own. The *Populus* scans come from Zenodo record 7908197 (GPL-2.0).
    - **Change:** the paper is retitled; the citation is replaced by a supplementary note, a table and a figure on the preliminary study, generated from `results/preliminary/`. The introduction and discussion say what "bitter" and "sweet" mean here. The repository is renamed `bitter-lesson-bioseg`.
    - No image, score or test changes.

78. **Figure 1 shows typical results** (`src/bitter_lesson/study2/analysis/gallery.py`, `manuscript-study2/main.tex`).
    - **Change:** Figure 1 showed one input and reference per study; it now adds the output of the highest-scoring model (Nano Banana 3), on the image with its fifth-best score of ten, and moves to page 2.
    - No image, score or test changes.

79. **Coding agents acknowledged** (`manuscript-study2/main.tex`).
    - **Change:** an Acknowledgements section states the use of coding agents from Anthropic, OpenAI and Google, and that two of these companies make models tested here.

80. **Unannotated area of the leaf-vein references shown in grey** (`src/bitter_lesson/study2/analysis/gallery.py`, `src/bitter_lesson/study2/site.py`, `manuscript-study2/main.tex`).
    - **Why:** the vein references cover only a traced region. Scoring has always been limited to it, but the figures painted the rest black, as if the correct answer there were "no veins".
    - **Change:** the figures paint that area grey and the captions say it is not scored. No score changes.

81. **Leaf-vein and lesion prompts kept, and why** (`manuscript-study2/main.tex`).
    - **Decision (author, after the results were seen):** both prompts fit their references imperfectly, but the study set out to show basic competence from one plain prompt per task, not to find the best prompting strategy. The root anatomy prompt was judged the more serious problem, so only that study was rerun.
    - **Change:** the paper says this in the methods and limits, and encourages others to explore prompting strategies. No prompt, output or score changes.

82. **Thin structures also shown with a tolerant F1; prompting ideas listed** (`src/bitter_lesson/study2/paper.py`, `manuscript-study2/main.tex`).
    - **Added (exploratory):** a supplementary table with IoU and tolerant F1 for leaf veins and soil roots, all current and open-weight models, and a map painted entirely as target. IoU stays the primary score.
    - **Corrected:** the text said this F1 forgives two pixels; the registered tolerance is three pixels on the 1024-pixel grid. The score itself was right.
    - **Added:** a discussion paragraph listing prompting ideas to test. No score or test changes.

83. **Introduction and discussion set the study in functional phenomics** (`manuscript-study2/main.tex`).
    - **Added:** what functional phenomics is, why images and segmentation matter to it, and a discussion paragraph on what this means for science, breeding and agriculture, including that trait recovery (genotype differences, heritability, loci) was not tested. Six papers are newly cited or cited in new places.
    - No score, test or analysis changes.

84. **Trait recovery and unclipped skill added; abstract shortened and a conclusion added** (`src/bitter_lesson/study2/analysis/exploratory.py`, `src/bitter_lesson/study2/paper.py`, `tests/study2/test_pipeline.py`, `manuscript-study2/main.tex`).
    - **Why:** an outside read of the preprint asked for trait-level results. The design registered a trait for each study and planned to report its bias, but the paper only pointed to the data release.
    - **Added (exploratory, after the results were seen):** for nine studies, the trait on the model's map against the reference: bias, absolute error and Spearman correlation across the ten images. Root anatomy is left out because aerenchyma area is close to zero in most of its images. Also overall skill without clipping to [0, 1].
    - **Corrected:** the abstract called the current-minus-earliest difference "the registered comparison" but gave the value from the corrected root anatomy prompt. It now gives both values.
    - **Text:** the discussion says that the cause of the progress cannot be identified; the abstract is shorter; a conclusion is added.
    - No model was called. No score, registered test or verdict changes.

85. **Background section and wider literature** (`manuscript-study2/main.tex`, `manuscript-study2/references.bib`).
    - **Added:** where image generators come from; earlier work that treats segmentation as drawing; image analysis and generative models in plant science and microscopy; and the three studies closest to this one. Methods taken from the literature (local thickness, symmetric best Dice, the modified Hartung-Knapp interval) are now cited.
    - **Text:** the discussion gives the evidence that some generators are trained on vision tasks, so targeted training may explain part of the progress.
    - No model was called. No score, test or analysis changes.

86. **How image generators work, and what that might explain** (`manuscript-study2/main.tex`, `manuscript-study2/references.bib`).
    - **Added:** a background paragraph on the published designs and what the labs do not disclose, and a discussion paragraph on what those designs might explain about the failures, marked as untested and set against our own zoom and structure-width results. The introduction now says in one sentence what these models are.
    - No model was called. No score, test or analysis changes.

87. **Intervals for the comparison with published models, and a metric corrected** (`src/bitter_lesson/study2/published.py`, `src/bitter_lesson/study2/paper.py`, `tests/study2/test_pipeline.py`, `manuscript-study2/main.tex`).
    - **Why:** the paper counted which published models did "better" from point values, with ten images on our side and no interval.
    - **Added (exploratory, after the results were seen):** 95% t intervals over the ten images for Nano Banana 3 and for the paired differences on the released masks; the spread the papers state, where they state one. A difference is now called clear only when the published score or its whole range lies outside our interval.
    - **Corrected:** the leaf-vein paper's 0.945 is an F-beta score with beta = 2, not F1. Our value is now computed in the same metric.
    - **Text:** the paper says that no specialist was trained or run, that the aim is a first estimate over many tasks, and what a conclusive comparison would need.
    - No model was called. No registered score, test or verdict changes.

88. **What strict overlap does not show** (`src/bitter_lesson/study2/published.py`, `src/bitter_lesson/study2/paper.py`, `src/bitter_lesson/study2/analysis/gallery.py`, `manuscript-study2/main.tex`, `manuscript-study2/references.bib`).
    - **Why:** many maps look better than their scores, so the lowest-scoring lesion, root and vein maps were looked at beside their references. This was done after the results were seen and was not blinded.
    - **Found:** in two lesion images (wheat and bean rust) the reference outlines whole leaves while the model marked the spots. No reference was changed and no image was removed; all scores stand.
    - **Added (exploratory):** the tolerant F1 of the released vein and fungal masks beside Nano Banana 3's; precision and recall of its two lowest-scoring vein maps; the lesion-area correlation without the two rust images; a supplementary figure of four hand-picked examples.
    - **Text:** the discussion opens with what the best model can do, says when an approximate map is enough and when it is not, treats the references as measurements with their own error, and cites published losses of trained models on new regions and species.
    - No model was called. No registered score, test or verdict changes.

89. **Packaging so that others can reproduce the study** (`scripts/reproduce.py`, `Makefile`, `src/bitter_lesson/study2/config.py`, `src/bitter_lesson/study2/providers.py`, `src/bitter_lesson/study2/__main__.py`, `src/bitter_lesson/study2/paper.py`, `src/bitter_lesson/study2/analysis/exploratory.py`, `src/bitter_lesson/study2/analysis/gallery.py`, `src/bitter_lesson/study2/analysis/paper_figures.py`, `src/bitter_lesson/study2/studies/microbe_uav.py`, `reproduce/archives.json`, `reproduce/requirements-lock.txt`, `tests/study2/test_design.py`, `tests/study2/test_reproduce.py`).
    - **Added:** three starting points (result tables; raw outputs; images), each with one command, and a comparison with the published results. Every figure can be drawn under its number in the paper.
    - **Changed:** API keys are read only from the environment or a `.env` file in the repository, no longer from the author's own folders. The cost estimate of `run --models` counts only the chosen models. The fungal archive is looked for inside the repository.
    - **Changed:** the few values measured on the images are stored as tables, so the numbers can be rebuilt without the images. Figure S5 is drawn from the released images of the preliminary study, with a slightly different layout.
    - No model was called. No score, test or analysis changes.

90. **Link to the fungal dataset corrected** (`src/bitter_lesson/study2/release.py`, `reproduce/archives.json`, `results/study2/items.csv`, `manuscript-study2/references.bib`).
    - **Why:** the record has three versions. The one cited (10.5281/zenodo.18611664) holds only a preview picture. The latest (10.5281/zenodo.18612453) holds the images, in a zip with the same checksum as in the first version.
    - **Changed:** the citation, the source link in the item table, and the licence notes, citations, image tables and checksums inside the two Zenodo archives, which were not yet published. Every image, reference and model output in them is byte-identical. The registered design keeps the old link.
    - No model was called. No score, test or analysis changes.

91. **Mean scores behind the change between generations stated** (`src/bitter_lesson/study2/paper.py`).
    - **Why:** the abstract gave the gain (0.31) without the scores it came from.
    - **Added:** the mean primary score of the earliest and of the current models on the paired images, from the published table of paired changes.
    - No model was called. No score, test or analysis changes.

92. **BioSegBench local website preview** (`src/bitter_lesson/study2/site.py`, `src/bitter_lesson/study2/site_assets/index.html`, `src/bitter_lesson/study2/site_assets/app.js`, `src/bitter_lesson/study2/site_assets/app.css`).
    - **Change:** five main navigation links, typical examples on the overview, a two-model starting view in the image comparator, and updated citation, archive, licence and methods text.
    - **Display:** generate a fresh cached leaf-vein reference with grey outside the scored region. The website build copies the latest local preprint when available.
    - No model was called. No score, test or analysis changes.

93. **BioSegBench published on Phenotyper** (`src/bitter_lesson/study2/site_assets/app.js`, `manuscript-study2/main.tex`).
    - **Change:** the deployed benchmark loads images and downloads from a versioned Cloudflare asset prefix, and the preprint points readers to the benchmark website. The local build uses relative paths.
    - No model was called. No score, test or analysis changes.

94. **Source links on BioSegBench study pages** (`src/bitter_lesson/study2/site.py`, `src/bitter_lesson/study2/site_assets/app.js`).
    - **Change:** each study links to its source dataset. The soil roots page uses the Dryad DOI cited in the paper.
    - No model was called. No score, test or analysis changes.

95. **BioSegBench text follows the revised abstract** (`src/bitter_lesson/study2/site.py`, `src/bitter_lesson/study2/site_assets/app.js`).
    - **Why:** the site gave the gain between generations without the scores behind it.
    - **Added:** the mean scores of the earliest and current models, the gain with the registered root anatomy prompt, what the 0 to 1 score means, and which photos the published colony counts left out.
    - No model was called. No score, test or analysis changes.

96. **Models and costs page on BioSegBench** (`src/bitter_lesson/study2/site.py`, `src/bitter_lesson/study2/site_assets/index.html`, `src/bitter_lesson/study2/site_assets/app.js`, `src/bitter_lesson/study2/site_assets/app.css`).
    - **Added:** for each model, where it was run, the options sent, notes, and the average cost and median time per image from the recorded calls, with an estimator for other image sets.
    - **Removed:** the total cost of the study.
    - No model was called. No score, test or analysis changes.

97. **Code matched to the final layout of the paper** (`src/bitter_lesson/study2/paper.py`, `src/bitter_lesson/study2/pipeline.py`, `src/bitter_lesson/study2/prereg.py`, `src/bitter_lesson/study2/site.py`, `src/bitter_lesson/study2/analysis/paper_figures.py`, `src/bitter_lesson/study2/analysis/figures.py`, `src/bitter_lesson/study2/analysis/gallery.py`, `src/bitter_lesson/study2/analysis/stats.py`, `tests/study2/test_reproduce.py`, `reproduce/requirements-lock.txt`, `pyproject.toml`).
    - **Why:** the paper now has a short main text and a supplement, so eleven of the sixteen figures have new numbers.
    - **Changed:** figure numbers, and the build of the paper, which makes the main text, the supplement and one file with both. Package versions and the number and dates of the calls are written for the methods section.
    - **Packaging:** name, version 1.0.0, authors and licence; Python 3.12 or later, as the instructions already said; one build of OpenCV instead of two. The lock listed a development release of `wrapt`, an indirect dependency; it now has 2.5.2, the version in the environment that was used.
    - No model was called. No score, test or analysis changes.

98. **How colour carried the labels, and requests to model providers** (`src/bitter_lesson/study2/paper.py`).
    - **Added:** from the stored scores of the current models, the share of pixels in an exactly allowed colour by task, and how often a map had fewer or more objects than the reference. Chosen after the results were seen and marked as exploratory.
    - No model was called. No score, test or registered analysis changes.

99. **The root anatomy authors' model run on our images** (`src/bitter_lesson/study2/published.py`, `src/bitter_lesson/study2/paper.py`, `scripts/reproduce.py`, `reproduce/root_anatomy_model.sh`).
    - **Why:** the design (§7, descriptive analyses) planned this comparison, and entry 66 recorded that published scores were used instead. The authors have released their trained weights (doi.org/10.5281/zenodo.17737703), so it could be run after all.
    - **Change:** their two-stage model was run on a CPU on the ten benchmark images, all from their own test split, and scored with the benchmark scorer. Main result: run on the whole photograph, as they do, and scored on our crop. Also given: run on the crop the generators saw.
    - **Check:** on all 45 of their test images their own script gives a mean IoU of 0.626, close to the 0.59 to 0.61 in their paper.
    - **Still not done:** soil roots. We found no released weights for the models of the dataset paper.
    - Descriptive only: run after the benchmark results were seen. No paid model was called, and no registered score, test or verdict changes.

100. **Preprint file taken off the website, code archive DOI added** (`src/bitter_lesson/study2/site.py`).
    - The website no longer hosts the PDF and will link to bioRxiv when the preprint is posted. It lists the code archive (doi.org/10.5281/zenodo.25764602).
    - No model was called. No score, test or analysis changes.

101. **Check of the paper against the shared code** (`src/bitter_lesson/study2/analysis/paper_figures.py`).
    - **Found:** the panel titles of Fig. S11 in the paper had another font than the figure this code draws, because the paper step did not load the shared chart style. The images were the same. Fixed.
    - The citations in the dataset list of the preliminary study (`datasets.xml`) now match the reference list of the paper.
    - Pictures for the README and the archive pages are drawn from the stored outputs and scores by `scripts/34_infographics.py`.
    - No model was called. No score, test or analysis changes.

102. **Website links back to Phenotyper** (`src/bitter_lesson/study2/site_assets/index.html`, `src/bitter_lesson/study2/site_assets/app.css`, `src/bitter_lesson/study2/site_assets/app.js`).
    - The header and footer of the results website link to phenotyper.com, and the menu moves to a second row on narrower screens. Made after release 1.0.0.
    - No model was called. No score, test or analysis changes.

103. **Phenotyper logo on the website** (`src/bitter_lesson/study2/site_assets/index.html`, `src/bitter_lesson/study2/site_assets/app.css`, `src/bitter_lesson/study2/site_assets/app.js`).
    - The link added in entry 102 now shows the phenotyper logo and wordmark, loaded from phenotyper.com.
    - No model was called. No score, test or analysis changes.

104. **Website links to datasets open in a new tab** (`src/bitter_lesson/study2/site_assets/app.js`).
    - So do all other links that leave the website.
    - No model was called. No score, test or analysis changes.
