# Independent Review: Study 2 Final Plan (v1.1)

Reviewed `docs/study-design-v1.1.md`, `prereg/{README,CHANGELOG}.md`, `src/bitter_lesson/study2/`, `manuscript-study2/main.tex`, `Makefile`, `reproduce/`, and `tests/study2/` (all 52 offline tests pass via `.venv/bin/python -m pytest -q tests/study2`).

## 1. Verdict

**Not ready to freeze yet—scientifically solid, blocked by concrete bugs in the new v1.1 infrastructure and a thin budget.** The premise (§0) is sound and high-impact: a pre-registered, 10-lab, 10-study benchmark on scientific imaging with paired causal tests (H4, H5′) and an open raw-output release serves both phenotyping/microbiology and multimodal evaluation. Every major v1.0 methodological issue was cleanly resolved (max-$t$ H1, matched-context 2× zoom, H5′ noise challenge, AGAR CFU replacing Stover, magenta binary target, native-resolution `thick_p10`, test-split pools, exposure audit).

**Biggest remaining threats, ranked:**
1. **Broken pre-registration, calibration, and API-execution gates** (`prereg.py:71`, `pipeline.py:84-99`, `calibration.py:129-187`, `providers.py:204-275`, `models.py:100-119`): post-freeze edits bypass `prereg verify`, `git tag` can tag uncommitted files, failed API calls settle at full price and permanently cache errors, and route swaps corrupt prices and rescoring.
2. **Scorecard metric loopholes** (`analysis/scorecard.py:73-74,131-136`): `alignment` suffers survivorship bias (already visible in the paper-1 preview) and `coded`/`pure` award `1.00` to invalid all-black outputs.
3. **Broken third-party reproducibility from `release/v1/`** (`release.py`, `Makefile:31-35`): `make rescore` cannot read the release layout, key registration/selection files and AGAR `species` are omitted, §9.4 rows are misparsed, and `CITATION.cff` misstates the licence.
4. **Thin contingency ($3.2 / 3.2%) and unbudgeted pre-flight seed checks** (§4.4 #4, §10): a small price rise, retry burst, or one template revision ($8.3) breaks the $100 cap mid-run.
5. **Pre-registered diagnostics missing from analysis/paper code** (`analysis/hypotheses.py`, `analysis/figures.py`, `manuscript-study2/main.tex`): `exp1_jpeg.csv`, `draws2.csv`, `crossprov.csv`, aspect-mismatch sensitivity, and §9.4 Figure 8 are never analysed or plotted.

## 2. Original Goals (§0 Table)

Breadth (H1), emergence (H2), mechanistic limits (H3–H5′), and the standing benchmark (§7.4–7.5) remain intact and sharper than v1.0. Moving development units onto already-used images (CHANGELOG 35) solved the MV003 shortfall without spending pool units, and replacing Stover with AGAR CFU (with the public demo fallback) strengthens microbial breadth.

Three things drifted since v1.0:
- **Scope creep compressed contingency:** adding open-weight references ($3.8), §9.4 merge-back examples ($3.0), and the 8-twin route check ($2.4) cut contingency from $10.6 (`synthesis-v1.0.md`) to $3.2.
- **Several registered diagnostics stop at scoring:** `exp1_jpeg.csv`, `draws2.csv`, and `crossprov.csv` are produced, but `analysis/hypotheses.py:146-175` never reads them and never runs the aspect-compliant-only sensitivity (§5.3). Pre-flight seed verification (§4.4 #4) is absent from `runner.py:55-60`.
- **Simulation bug:** `analysis/simulate.py:88` sets `inflation=("sample_rho", lambda s: np.nanmean(s))`, duplicating `sample_rho` instead of computing `sample_rho - pool_rho` (confirmed in `output/study2/checks/simulations.json`).

## 3. Scorecard (§7.4) and Maintenance (§7.5)

**Skill scale.** Anchoring each image to `[floor, ceiling]` (`benchmark.py`) is far better than averaging raw metrics across studies (0.39 constant IoU on SCS/veins vs 0.91 ceiling mIoU on anatomy). Two edge cases need fixes:
- **Colony constant floor (`benchmark.py:28-32`):** predicting one dot at `(w-1)/2, (h-1)/2` yields a spurious non-zero floor (up to 0.33 on 5-colony plates) whenever a colony happens to cover the centre pixel. Set `primary_floor = 0.0` for colony detection F1.
- **Per-image `[0, 1]` clipping (`scorecard.py:111`):** clamping below-floor scores to 0 equates worse-than-constant masks with constant floors and refusals. Report the share of outputs below floor alongside `share_above_ceiling`.

**Seven headline scores.** Four flaws require fixes:
1. **Alignment survivorship bias (`scorecard.py:131-135, 194-204`):** `alignment` is judged only where `shifted_skill >= 0.2`, then `nanmean`-ed over whichever studies survive. Failing models get judged only on easy studies—this already occurred in `output/study2/preview_paper1/card.csv:14` vs `:2`, where T0 `seedream4` (overall 0.25, 3 judged images) scored `alignment = 1.00`, beating `nb3` (overall 0.63, 6 judged images, `0.83`). Also, `scoring.py:277,285` estimates shifts via binary foreground union (`P > 0`) for semantic/instance studies, missing internal boundary shifts on dense anatomy/cells. Fix: print `n_judged` beside `alignment` in every table (or compute alignment on a common subset / pair it with valid-and-above-threshold coverage), and estimate semantic shifts by multi-class agreement.
2. **Invalid outputs score `1.00` on `coded` and `pure` (`scorecard.py:73-74`):** only `refusal` is zeroed (`where(~refusal, 0.0)`). An invalid all-black `empty` output is 100% RGB `(0,0,0)` and scores `coded = 1.00` and `pure = 1.00`. Zero all invalid outputs (`where(valid, 0.0)`).
3. **Counting (`scorecard.py:136`):** `max(0, 1 - |err|/n_ref)` is spatially ungrounded (false positives cancel misses), asymmetric (2× and 10× overcounts both score 0), and fixes floor at 0. Label it *aggregate count accuracy*, secondary to `det_f1`.
4. **Score per cost (`scorecard.py:312`):** `overall / cost_per_image` explodes as cost → 0, letting cheap unusable models outrank usable ones. Lead with the **Pareto cost–skill frontier** paired with tiers (defensible), and demote raw `skill_per_dollar` from a headline sortable column.

**Tiers and T0 visibility.** Greedy leader-overlap tiers (`scorecard.py:224-238`) are sensible, except `np.quantile(ranks, 0.975, 0).astype(int)` (`scorecard.py:220`) floors instead of calling `np.ceil` (narrowing upper rank bounds by up to 1). Also, `hypotheses.py:170-171` rightly excludes the 5 T0 models from `scorecard.csv` (positions 1–5 only), but `site.py:89,158` and `figures.py:189,214` still advertise 17 models / an empty "earliest generation" legend entry.

**Maintenance (§7.5).** Frozen versions, permanent v1 core, archived raw outputs, open-weight anchors, IRT linking, 0.95 retirement, and round-2 hidden sets are well thought out. Note that hosted-vs-local sampler drift (§4.5) requires running local baselines on the v1 core once a CUDA GPU is available before linking version 2.

## 4. Routing (§4.3) and References (§4.5)

The capability-only route rule (`models.py:125-129`, `calibration.py:38-57`: PNG → no rewrite → seed → OpenRouter tie-break) is fair, deterministic, and free of outcome peeking. Mixing fal and OpenRouter matches the stated "hosted system" estimand, and the 11-unit cross-provider twins (`nb3_or`, `gpt26s_fal`) directly measure provider differences (once analysed in `hypotheses.py`).

Keeping **FLUX.1 Kontext Pro as T0** and adding **FLUX 3 Image Klein** and **FLUX.1 Kontext [dev]** as `gen="R"` scorecard-only references is the right call—replacing Pro with distilled [dev] would confound generation with product tier in H2. Because both references are from Black Forest Labs, archive `Qwen-Image-Edit` by default rather than gating it behind `WITH_QWEN=1` (`reproduce/download_weights.sh:21`).

Two **bugs** affect route swaps:
- `models.py:100-119`: if `routes.json` swaps `tag` to its twin, lines 115–119 overwrite `BY_TAG[tag].price` with `prices[tag]["mean"]` (the *failed* route's price) instead of `prices[r["chosen"]]["mean"]`.
- `runner.py:170`: `make rescore` recomputes `cache_key()` from post-swap `BY_TAG[tag].endpoint`, silently dropping all `preflight` rows of any swapped model.

## 5. Calibration and Gates (§6.2, §16.1)

Writing pilot outputs (`routes.json`, `pilot_prices.json`, `validity.json`) to registered files under `prereg/` before the freeze is sound in principle, **but five bugs break the gates:**

1. **Bypassable `prereg verify` (`prereg.py:71`):** `verify()` scans backticked filenames across the *entire* `CHANGELOG.md` rather than only entries after `changelog_entries` in `MANIFEST.json`. Files already mentioned in pre-freeze entries 1–42 (`prereg/routes.json`, `models.py`, `Makefile`, etc.) can be edited post-freeze without failing `verify()`. Also add `prereg/eye_check.md`, `scripts/28_study2.py`, and `pyproject.toml` to `REGISTERED_GLOBS` (`prereg.py:17-29`).
2. **Dirty `git tag` (`pipeline.py:95-99`):** `phase_c` runs `git tag study2-v1.1-prereg` without checking `git status` or committing `MANIFEST.json` and `prereg/*.json`, risking a tag on a prior commit.
3. **Calibration mismatches §6.2 (`calibration.py:173,182`, `validity.py:117-125`):** `calibration.py` uses only the 11 `dev` units at 1024 grid (omitting all selected images, native resolution, and the held-out pilot half). Worse, `validity.calibrate()` only tunes `flat_min` via `lo_valid > hi_invalid`; blurred or smooth-agar controls (`validity.py:111`) routinely exceed the flatness of thin-vein/9-class anatomy perfect answers (0.47–0.59, CHANGELOG 38), silently falling back to the uncalibrated `0.60`.
4. **Stale flags and truncation in `eye_sheet` (`pipeline.py:84-87`, `calibration.py:129-159`):** `phase_b` scores `preflight`/`crossprov` *before* `calibrate()` updates `validity.json`, so `eye_sheet` selects invalid tiles using uncalibrated flags and silently truncates at `max_tiles=60`.
5. **Prompt-bias check contradicts §6.5 (`calibration.py:162-166`):** checks `vf_palette_fit >= 0.5` (RGB 60—trivially passed by all-black outputs) instead of §6.5's `vf_palette_pure > 0.5` on ≥1 unit.

**By-eye check constraint:** adequate once `eye_sheet` uses calibrated flags with no 60-tile truncation and §6.2 states a strict override rule (adjust only for genuine label-map/photo misclassifications, never for accuracy).

## 6. Run Book, Data Release, Website, Preprint (§16)

**Third-party reproducibility from `release/v1/`:** **Not currently possible.** `make rescore` (`Makefile:31-35`) expects `data/study2/selection_v1.1.json`, `data/study2/prepared/`, and `runs/study2/calls/<model>/<k[:2]>/<k>.{json,out}`, whereas `release.py` exports a different flat layout (`inputs/`, `references/`, `outputs/`, `calls.csv`) with **no rescore-from-release loader**. `release.py:217-223` also omits `selection_v1.1.json`, `prereg/CHANGELOG.md`, `prereg/eye_check.md`, `illustrative_plan.json`, `output/study2/roundtrip/`, and `output/study2/checks/`; `Makefile:32` omits `score exp1 --jpeg-rescore`, `roundtrip exp1`, and `illustrative score`.

**Other concrete bugs:**
- **`release.py:99-103, 127-135, 229`:** AGAR `boxes` JSON omits `species` (breaking §9.4 type agreement); `export_calls` misparses `illustrative/<variant>/<study>/<iid>` labels (`illustrative.py:264`), scrambling `calls.csv` and `outputs/` paths; `CITATION.cff` declares `CC-BY-4.0` while `LICENSES.md` declares non-commercial (`CC BY-NC 4.0` from PlantSeg/AGAR). Datasheet should also record AGAR fallback status, provider output-publication terms, and `weights.lock` commits.
- **`providers.py:204-206, 222-225, 249-275` (high severity):** (a) failed calls settle at full `m.price` instead of `$0`, burning ledger cap and biasing `pilot_prices.json`/`costs()`; (b) retries do not sum attempt costs (§7.4); (c) transient transport/timeout errors are permanently cached as `{ok: False}`, breaking idempotent reruns (cache only refusals/4xx); (d) `_fal()` retries only `submit`, not `status_url`, `response_url`, or `_fetch_bytes`; (e) `openrouter_key_name` (§4.3) is never logged in `rec`.
- **`pipeline.py:67-75`:** `phase_a` omits `illustrative prepare`, crashing `phase_d` on a clean tree (`__main__.py:229`).
- **`paper.py:157-160` & `manuscript-study2/main.tex`:** `paper.build()` returns `"compile failed"` instead of raising, letting `phase_d` exit 0 on a failed PDF; `main.tex` omits Tables 3 & 5, Figures 1, 4, 5b, 7, 8, and the §9.4 section (§11).
- **`site.py:59, 179`:** recommends `.venv/bin/python -I -m bitter_lesson.study2` (fails with `ModuleNotFoundError` unless installed in `.venv`; `Makefile` uses `scripts/28_study2.py`), and JS sorting permanently removes tier rows on first click.

## 7. Budget (§10)

Unit math is accurate ($8.28 preflight + $2.37 crossprov + $3.40 refs + $39.00 exp1 + $16.45 exp2 + $13.40 zoom + $5.74 separation + $5.10 draws2 + ~$3.00 illustrative = $96.74; fal ~$42.3, OpenRouter ~$51.4).

**$3.2 contingency (3.2%) is too thin.** Unbudgeted seed checks (§4.4 #4, ~$0.6–$1.0), a 10% price increase on GPT/NB3, retries, or one template revision ($8.3) will trip the $100 cap mid-phase D.

**Cut order before phase B (target $8–$10 contingency):**
1. Limit §9.4 illustrative to NB3 only (−$2.0) or defer post-phase D if funds remain.
2. Cut `draws2` from 16 to 10 (1 per study, −$1.9).
3. Trim the 6 non-full-check route twins from 3 studies to 1–2 studies (−$0.6), keeping full 11-unit checks on NB3 and GPT Image 2.6.
4. Only if pilot prices rise further: trim T0 (`exp2`) from 5 to 4 images across **all** 5 labs (−$3.3, preserving pairing). Do not cut `exp1` or H4/H5′ parents.

## 8. Gaps (§17)

**Missing from §17:** all code/gate bugs in §§4–6; unimplemented analyses (`exp1_jpeg`, `draws2`, `crossprov`, `out_aspect_mismatch`, Figure 8); uncoded/unbudgeted pre-flight seed checks; broken third-party rescore from `release/v1/`; `CITATION.cff` licence mismatch; BFL-only reference bias.

**Must block the freeze:** fixing the bugs in `prereg.py`, `pipeline.py`, `calibration.py`, `validity.py`, `providers.py`, `models.py`, `scorecard.py`, `benchmark.py`, `simulate.py`, and `release.py`; adding a tested release-rescore path; wiring missing analyses in `hypotheses.py`; restoring ≥$8 contingency; resolving AGAR and freezing `selection_v1.1.json`; running full simulations on the frozen selection.

**Need not block the freeze:** LeafVeinCNN/SCS email replies (already flagged), permanent `tectonic` path, Discussion/author prose, Stage 2 funding, website sort UX.

## 9. Top 5 Concrete Changes Before Freezing (Priority Order)

1. **Fix pre-registration, calibration, and API gates:** restrict `prereg.py:71` to post-freeze CHANGELOG entries and register `eye_check.md`, `scripts/28_study2.py`, and `pyproject.toml`; require a clean committed tree before tagging (`pipeline.py:95-99`); fix `providers.py:204-275` (failed calls settle at `$0`, don't cache transport errors, retry fal polling/download, sum retry costs, log `openrouter_key_name`); fix `models.py:100-119` (swapped routes use chosen twin's price); fix `calibration.py` + `validity.py:117-125` (calibrate on all selected images handling blurred controls, rescore before an untruncated `eye_sheet`, check `vf_palette_pure > 0.5`).
2. **Fix scorecard loopholes and wire missing analyses:** zero invalid outputs in `coded`/`pure` (`scorecard.py:73-74`), fix `alignment` survivorship bias (`scorecard.py:131-135`, multi-class shift in `scoring.py:277,285`), set `colonies` floor to 0 (`benchmark.py:28-32`), use `np.ceil` for `rank_hi` (`scorecard.py:220`), demote raw `skill_per_dollar`, fix `simulate.py:88`, and wire `exp1_jpeg`, `draws2`, `crossprov`, and aspect-mismatch analyses in `hypotheses.py`.
3. **Make `release/v1/` self-reproducible:** include `selection_v1.1.json`, `CHANGELOG.md`, `eye_check.md`, `roundtrip/`, `checks/`, and AGAR `species` in `release.py`; fix §9.4 label parsing (`release.py:127-135`) and `CITATION.cff` (`CC-BY-NC-4.0`); add a tested `rescore --from-release` path (including `--jpeg-rescore`, `roundtrip`, and `illustrative`).
4. **Restore contingency to ~$8–$10 and add seed checks:** implement and budget §4.4 #4 seed checks in `runner.py:55-60`; restrict §9.4 to NB3 (or defer) and trim `draws2` to 10 images.
5. **Close run-book, preprint, and reference gaps:** add `illustrative prepare` to `pipeline.py:phase_a`; raise on `tectonic` failure (`paper.py:157-160`); align `site.py:179` CLI command and fix T0/17-model inconsistencies in `site.py`/`figures.py`; add Tables 3 & 5 and Figures 1, 4, 5b, 7, 8 to `manuscript-study2/main.tex`; archive `Qwen-Image-Edit` by default in `reproduce/download_weights.sh`.
