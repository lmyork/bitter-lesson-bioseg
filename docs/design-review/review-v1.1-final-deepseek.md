# Review of Study 2 final design v1.1 (DeepSeek, independent reviewer)

Offline tests: `.venv/bin/python -m pytest -q tests/study2` → **52 passed** (20.8 s). No model/API calls made.

## 1. Verdict

**Not ready to freeze and run yet.** The design is strong and the premise (§0) is sound: measuring whether one frozen prompt protocol works across ten labs and ten task types, with causal limits tests and a re-runnable scorecard, is credible and likely impactful. v1.1 fixes the main v1.0 issues: H1 is a formal max-t test, H5′ actually changes `bhatt`, zoom is matched at 2×, and anchors depend only on the image. Remaining threats, ranked:

1. **Run book and release are not clean-run reproducible or internally consistent.** `release.export_items` exports every prepared pool image, not the frozen selection; phase D cannot run §9.4 from a clean tree; `make rescore` omits pre-registered outputs; `export_calls` mis-parses illustrative labels.
2. **Several scored outputs are never analysed or reported:** JPEG-rescored sensitivity, the stretch arm, and §9.4 illustrative results are scored in phase D but absent from `analysis/hypotheses.py` and the preprint.
3. **Calibration and gates have ordering and audit gaps.** Pilot calls are scored with default, uncalibrated validity; the designed held-out-half check is absent; the by-eye sheet is truncated and one-sided; phase C/D gates are weak.
4. **Contingency is effectively gone:** $3.2 (3.2%), contradicting §13.2's "12%", while fal is budgeted at ~$44 against a $50 cap.
5. **Routing/pilot bookkeeping bugs:** swapped-route prices, no dropped-settings writer, fragile 3-call twin check, broken `prereg verify` filename matching.

## 2. Original goals (§0 table)

Breadth (H1), emergence (H2), limits (H3/H4/H5′) and the standing benchmark (§7.4–7.5) all survive; nothing important was lost from v1.0, and the additions are sensible. Two drifts need stating:

- **Colony counting now uses the AGAR public demo**, 27 plates curated by the dataset authors, not a random test split (§2.1, CHANGELOG 36). The paper says so, but the ten-study breadth claim is weaker for microbiology; state that wherever study-level claims appear.
- **The production scorecard covers T1 + open-weight references only.** `analysis/hypotheses.py:170-171` concatenates `exp1` and `refs`; T0 is absent. That is defensible (T0 has positions 1–5 only), but §7.4 says "per model", the preview included T0, and `site.py:158` says "10 studies × 17 models". Define who gets the seven scores and relabel site/paper.

## 3. Scorecard (§7.4–7.5)

The scale is sound: floors are the best constant answer (`benchmark.py:26-46`), ceilings the perfect 1024-grid PNG answer read and scored by model code (`benchmark.py:49-57`), with explicit clipping and `<0.05` undefined handling (`analysis/scorecard.py:106-111`). Fix these definitional gaps:

- **"Stays aligned" uses a model-dependent subset** (`shifted_skill >= 0.2`; `scorecard.py:131-135`), so models are not compared on the same images. Report per-model n and a common-image alignment score.
- **"Follows the format" counts `empty` outputs as label maps** (`scorecard.py:78`), although §6.2 calls them invalid. Decide whether format is presentational or requires a non-empty valid map, and say so.
- **Tiers** (`scorecard.py:224-238`) chain any model whose rank interval reaches the leader's upper rank; tiers can become very wide. Report the rule beside the table.
- **Score per cost** uses first-draw rows with retries/failed-call costs and list-price fallbacks (`scorecard.py:293-303`); swapped-route prices currently distort it. Report uncertainty or state point-estimate status; the frontier definition is fine.
- **Finds the foreground** excludes colonies; **Counts objects** uses 3 studies. Use the `*_studies` columns in site/paper so neither reads as a general capability score.

Maintenance rules (§7.5) are defensible: frozen versions, core images, raw outputs kept, references re-run, retirement >0.95, hidden set later. Add a named owner/versioning policy and keep the public-v1 contamination caveat explicit.

## 4. Routing (§4.3) and references (§4.5)

Capability-based routing is fair and never uses scores; provider mixing is acceptable because the estimand is the hosted system. Problems:

- **Swapped routes get the wrong pilot price.** `_apply_pilot_files` swaps the route, then overwrites `price` from `pilot_prices.json` keyed by the original tag (`models.py:108-119`), which holds the old-route mean. Use the chosen twin's price for a swapped tag. It also hardcodes the repo path instead of `C.ROOT` (`models.py:106`), ignoring `BL_STUDY2_ROOT`.
- **The route check is fragile for six twins.** Non-full twins run on only 3 units (`runner.py:60-67`), so the 90% threshold requires 3/3; one transient error or JPEG swaps the route. If both routes fail, `route_check` silently keeps the documented choice (`calibration.py:60-76`). Require a minimum n, and make both-fail a pre-flight gate failure.
- **Rejected settings are not auto-dropped.** `Client._load_drops` reads `runs/study2/dropped_settings.json`, but nothing writes it (`providers.py:171-190`); a rejected setting (e.g. FLUX 3.1 seed, `models.py:36`) just fails. Implement detection/drop/log or drop the claim.
- **Mismatch:** `nb3_or` has `CAPS["png"]=False` (`calibration.py:39`) yet style `"or"` sends `output_format: "png"` (`models.py:145-149`). Align CAPS, body and notes.
- **Keys:** `load_keys` falls back to `~/code/agenticforge-platform/.env` (`config.py:21`), reading another project's environment silently. Require an explicit study env file; log key name only.
- **References:** keeping Kontext Pro as T0 and adding Kontext [dev] and Klein to the scorecard only is right (avoids tier/generation confounding in H2); code enforces refs exclusion from H1–H5′. But `reproduce/download_weights.sh` needs the `hf` CLI absent from `requirements-lock.txt`, and `weights.lock` does not exist; archiving is untested. Also note Klein and FLUX 3.1 share a lab in the scorecard.

## 5. Calibration and gates (§6.2, §16.1)

Writing routes, prices and validity thresholds to registered JSON before freeze is sound. Fix:

- **Ordering bug:** `pipeline.phase_b` scores preflight/crossprov before `calibration.run()` (`pipeline.py:84-87`); `validity.THRESHOLDS` is loaded at import (`validity.py:23-28`), so persisted pilot scores use default thresholds, not the ones later written. `eye_sheet` uses the new `flat_min` for borderline selection but the old `valid` column (`calibration.py:129-159`). Write thresholds first (or rescore pilot in a fresh process).
- **Held-out-half check missing.** No held-out half of pilot examples is implemented; no false-negative check (photo called valid); no quantitative agreement recorded. `eye_sheet` truncates to `head(60)` (`calibration.py:134`) and checks only near `flat_min`, not palette-fit or input-correlation thresholds. Predefine and blind the selection, include both error directions, avoid silent truncation, and state whether thresholds may change after the eye check.
- **Calibration does not enforce its contract.** `calibrate` silently keeps the existing `flat_min` if valid/invalid flatness overlap (`validity.py:122-125`), and does not require all controls caught; the test weakens this with `or` (`test_design.py:168-171`). Fail loudly unless all valid maps are valid and all controls invalid.
- **Weak gates:** phase C checks only that `eye_check.md` exists (`pipeline.py:92-102`), not the three calibration JSON files or completed pilot; phase D does not check calibration files either (`pipeline.py:105-112`). Require them before freezing.

## 6. Run book, data release, website, preprint (§16)

**A third party cannot reproduce every number from the release as built.**

- **Release over-exports and mislabels.** `release.export_items` iterates every prepared directory (`release.py:77-84`); the repo has 3,091 `item.json` files (~3 GB), including all pool and illustrative plates. `items.csv` labels anything outside dev/reserves as `role="benchmark"` (`release.py:108-109`), so unselected images appear as benchmark items with `position=None`. Export only the frozen selection (sequence, dev, reserves and arms) with correct roles.
- **Release omits essentials:** `selection_v1.1.json`, `CHANGELOG.md`, `eye_check.md`, `checks/`, `roundtrip/`, `figures/`, the ledger, code and prepared reference data (`release.py:217-223`). `make rescore` needs `data/study2/prepared` and the selection file, so the claimed rescore check cannot run from the release. Bundle a self-contained rescore path or include code + prepared files, design and selection.
- **`export_calls` mis-parses illustrative labels.** It assumes `experiment/study/image_id/arm` (`release.py:126-136`), but illustrative labels are `illustrative/<variant>/<study>/<image_id>` (`illustrative.py:264`), corrupting columns and output paths.
- **Provenance/licence gaps:** no per-item source filename/row/URL, no class-index→name/colour legend, no reference scalars/species in `items.csv`, and `SOURCES` hardcodes AGAR as CC BY-NC 4.0 despite the provisional audit (§2.1). Add per-item provenance, class/palette table, reference metadata, licence texts/attribution, and conditional AGAR terms. `LICENSES.md`/`CITATION.cff` are minimal.
- **`make rescore` incomplete:** omits `stretch`, `illustrative score`, `score exp1 --jpeg-rescore` and `roundtrip exp1` (`Makefile:25-29`).
- **Clean run book breaks at §9.4:** `pipeline.phase_d` never calls `illustrative prepare`, while `illustrative plan` reads `data/study2/illustrative_plan.json` unconditionally (`__main__.py:229`); on a clean tree phase D fails. Add `illustrative prepare` (with plan/prompts frozen). Phase A omits `refs` anchors; phase D builds anchors after calls (`pipeline.py:123`), not outcome-dependent but contrary to "fixed before calls".
- **Analysis gaps:** `analysis/hypotheses.py:146-175` never loads `exp1_jpeg` (declared JPEG sensitivity, §7), never analyses `stretch` (§9.3), and never summarises `illustrative.csv` (§9.4). `paper.py`/`site.py` lack §9.4 content; `main.tex` lacks a Beyond-the-benchmark section and Figure 8, and has hard-coded numbers ("0.26–0.39 IoU", "five labs", "80%") despite "every number is a macro". Scorecard table omits rank intervals promised in §11 Table 4.
- **Website:** static/no external scripts/SIMULATED banner are good, but it claims 17 models while the leaderboard has 12 (no T0) and silently omits missing figures. Link the actual release.
- **Other bugs/risks:** `prereg.verify` matches CHANGELOG backticked tokens against full relative paths (`prereg.py:71-74`), while entries use shorthand (`benchmark.py`), so logged post-freeze edits are reported unlogged. `paper.build` ignores a tectonic compile failure (`paper.py:156-160`), and tectonic is only in `/tmp` (§17 #14). `figures.all_figures` runs `all_gallery` whenever `fig_dir` is default, including inside `checks.simulations` where `C.OUT` is simulated (`figures.py:251-253`), so simulated previews can pull real call-cache outputs.
- **Tests:** no tests for `release.py`, `pipeline.py`, `site.py`, `paper.py`, `checks.py`, or a clean simulated end-to-end run. Add one.

## 7. Budget (§10)

**$96.8 + $3.2 is too tight.** Contingency is 3.2%, not the ~12% adopted in the v1.0 synthesis and claimed in §13.2. fal is ~$44 against its $50 cap; only $6 remains for retries and drift beyond the shared $3.2. A template revision costs ~$0.8–1.5 per study × 17 models; several revisions/retries exhaust the reserve, and a ledger stop mid-phase D leaves an incomplete benchmark. Also the first fallback ("no dissociation arm") saves nothing because stretch is not in the §10 subtotal.

**Cut first:** the descriptive §9.4 section (NB3-only saves ~$2; remove saves ~$3), then reduce second draws 16→12 (−$1.3), then 2 zoom parents per study (−$4.5, last resort as it weakens H4). Keep the references ($3.4) unless the weight archive cannot be completed. Build an 8–10% contingency or predeclare a reduced scope; fix §10/§13.2 wording.

## 8. Gaps (§17)

Missing: (1) release/runbook defects above; (2) unanalysed JPEG sensitivity, stretch and illustrative outputs, and missing §9.4 figure/section; (3) calibration order/held-out/by-eye enforcement; (4) `prereg verify` filename matching and gate checks; (5) route swap price, dropped-settings writer, 3-call twin fragility, `nb3_or` mismatch, `BL_STUDY2_ROOT`, env-file fallback; (6) release provenance/class legend/AGAR licence condition/code+selection+checks; (7) T0 scorecard ambiguity and edge definitions (empty as label map, alignment subset, tier chaining); (8) selection freeze omits mask/reference SHA-256 required by §3.2 step 8 (`selector.py:65-69`); (9) untested weights archive, curated AGAR demo caveat and pending LeafVein test leaves; (10) no product/runbook tests and simulated gallery reading real outputs; (11) validity empty/format interaction and adversarial wrong-shade controls per study.

**Should block the freeze:** fix release/export and clean-run path; implement and wire the missing pre-registered analyses; fix calibration ordering, held-out/eye protocol and gates; fix verify/routing bookkeeping; resolve AGAR licence/fallback, LeafVein decision and budget cuts. The core scientific design needs no further rewrite.

## 9. Top 5 concrete changes before freezing

1. **Make release and run book clean-run reproducible:** restrict export to the frozen selection and label roles correctly; include selection, design, CHANGELOG, eye check, checks/roundtrip/figures/ledger and a self-contained rescore path; fix illustrative label parsing; add `illustrative prepare` to phase D; complete `make rescore`; add an offline A→finish integration test.
2. **Analyse and report every scored output:** add JPEG-rescored sensitivity to `family_a`/results, report stretch, summarise illustrative merge-back/type agreement, generate Figure 8 and a §9.4 section; wire into `paper.py`/`site.py`; remove hard-coded numbers from `main.tex`; add rank intervals to the scorecard table.
3. **Fix pilot calibration and gates:** write `validity.json` before scoring the pilot (or rescore in a fresh process); implement the held-out-half check, a pre-defined blinded two-sided eye sheet without `head(60)`, and strict validity/control assertions; require all calibration files and a non-empty check in phases C/D; log any post-eye change as a deviation.
4. **Fix bookkeeping:** price swapped routes from the chosen twin; use `C.ROOT`; implement/log dropped settings; make both-failed routes a gate failure with sufficient twin n; align `nb3_or` request with CAPS; match CHANGELOG filenames in `prereg.verify`; record mask/reference hashes in the frozen selection.
5. **Restore an honest budget and close dataset decisions:** raise contingency toward 8–10% or predeclare cuts (illustrative first, then second draws, then zoom parents); correct the fallback wording; resolve the AGAR licence/fallback and LeafVein test-leaf question before the freeze or state their effects explicitly.
