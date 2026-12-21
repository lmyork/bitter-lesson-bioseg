# Synthesis of the final v1.1 reviews (Sol, Neon, DeepSeek), 2026-12-20

Reviews: `review-v1.1-final-sol.md`, `review-v1.1-final-neon.md`, `review-v1.1-final-deepseek.md`; brief:
`brief-v1.1-final.md`. Changes are logged as CHANGELOG 43.

## Verdicts

All three reviewers said **not ready to freeze**. They agreed the premise and the scientific design are sound:
H1 max-t, matched-context zoom, the H5′ noise challenge, AGAR in place of Stover, image-only anchors, the
capability-only route rule, Kontext Pro kept as T0 with Klein and Kontext [dev] as references, and the
maintenance rules. Their objections were to the new infrastructure and the budget:

1. registration and run gates could be bypassed;
2. the data release could not be replayed;
3. calibration ran in the wrong order and did not enforce its own contract;
4. API cost and caching bugs;
5. scorecard loopholes;
6. registered analyses were scored but never analysed;
7. a contingency of $3.2 (3%).

## Adopted

| Issue | Raised by | Change |
|---|---|---|
| `prereg verify` matched pre-freeze CHANGELOG entries and full paths only | all | matches post-freeze entries only, by path, basename or suffix; returns `ok` |
| Workload not bound to the registration | Sol | the freeze hashes every job list and every prepared input and reference; `verify` fails on a change |
| Missing registered files | Neon | `eye_check.md/.csv`, `scripts/28_study2.py`, `pyproject.toml`, `Makefile`, `reproduce/` registered |
| Phase C tagged a dirty tree; weak C/D gates | all | C needs the calibration files and a passing eye check, freezes, then refuses to tag until the registered files are committed; D needs `verify()["ok"]` |
| Partial runs could be analysed; budget stop exited 0 | Sol | `missing_jobs` blocks analysis until every job is complete; `run` returns 1 when stopped |
| Calibration order (pilot scored with old thresholds) | all | thresholds written first, pilot re-scored in a fresh process, then the eye sample |
| Validity calibration silently kept 0.60 | Neon, DeepSeek | strict: midpoint of the widest separating range; fails if none; perfect answers at native resolution added; test tightened |
| Eye sheet: truncated at 60, one-sided, unblinded | all | all invalid and near-threshold outputs plus a seeded 10% of valid ones, shuffled, paginated, ids only; ≥ 90% agreement gate in phase C |
| Both routes failing kept the default | Sol, DeepSeek | gate failure; calibration stops |
| Prompt-bias check used palette fit | all | purity > 0.5, as §6.5 |
| Swapped route kept the old price and broke re-scoring of the pilot | all | chosen twin's price, endpoint and settings; pilot always scored with its original routes |
| Failed calls charged at full price; transient errors cached; fal polling not retried; key name not logged; no dropped-settings writer | Neon, DeepSeek | all fixed |
| Seed check (§4.4 item 4) not implemented or budgeted | Neon | `seedcheck` pilot experiment, $0.9 |
| Invalid all-black outputs scored 1 on coded and pure | Neon | invalid = 0 |
| Format counted empty invalid maps as compliant | Sol, DeepSeek | format requires a valid map |
| Rank upper bound floored | Neon | ceiling |
| Alignment survivorship | all | n shown everywhere; described as conditional on valid outputs |
| Counting is spatially ungrounded | Neon, Sol | labelled aggregate count accuracy; primary score stays detection F1 |
| Colony constant floor from a central dot | Neon | floor is "no colony" only |
| Below-floor outputs hidden by clipping | Neon, Sol | share below floor reported |
| Skill per dollar as a ranking; "cheaper one is the better buy" | all | removed from the leaderboard columns and the text; frontier and cost per image kept |
| H1 degenerate panel gave p = 0.01 | Sol | non-finite bootstrap: does not hold, p = 1 |
| Simulated H3 inflation duplicated `sample_rho` | Neon | sample − pool ρ |
| JPEG re-score, draws2, crossprov, aspect-only, stretch, §9.4 never analysed | all | `hypotheses.secondary()`; Table 3 and Table 5 in the preprint |
| H2 leave-one-lab-out | Sol | added |
| H5′ dose attainment | Sol | rule declared (within 3%, ≤ 5% clipped); sensitivity without missed doses; wording "robustness to noise that lowers measured separation" |
| Second draws called drift sentinels | Sol | described as repeatability |
| Release exported every prepared file with wrong roles | DeepSeek | only the frozen items (every job, reserves, §9.4 plates) with roles |
| Release missing selection, CHANGELOG, eye check, ledger, checks, round trips, figures, species, legend | all | added |
| No release-only rescore | all | `replay/` tree and `make rescore-release REL=…`; test added |
| §9.4 call labels misparsed | Neon, DeepSeek | `parse_label` |
| `CITATION.cff` said CC BY | all | CC-BY-NC-4.0 when non-commercial sources are included |
| `make rescore` incomplete | all | JPEG re-score, §9.4, round trips, anchors for every experiment |
| Phase A lacked `illustrative prepare` and `refs` anchors | Neon, DeepSeek | added |
| Compile failure ignored; simulated builds overwrote real destinations; simulated previews read real outputs | all | raises; `site-preview/`, `main-simulated.pdf`; gallery only for real outputs |
| Website: tier rows lost on sort, wrong model counts, broken command | Neon, DeepSeek | tier column, counts from the manifest, `scripts/28_study2.py run refs --models NEWTAG` |
| Preprint: directional title and claims, typed numbers, missing tables and figures | all | neutral title; verdicts from the registered tests; macros only; rank intervals; Tables 3 and 5; Figures 1, 4, 5b, 7; §9.4 section |
| Qwen weights opt-in; `hf` not documented | Neon, DeepSeek | archived by default (`SKIP_QWEN=1` to skip); install note |
| Budget: 3% contingency, §13.2 said 12%, fallback 1 saved $0 | all | NB3-only §9.4 (−$2.0), 10 second draws (−$1.9), seed check (+$0.9): contingency $6.2; §13.2 and fallbacks corrected; raising the cap offered to the author |
| Oracle wording | Sol | the ceiling is called an oracle rendering; share above it reported |

## Not adopted, and why

| Suggestion | Raised by | Decision |
|---|---|---|
| Stop reading keys from the platform `.env` | DeepSeek | The author asked for that key to be used. Only the variable name is logged, and the dedicated key comes first. |
| Trim the six other route twins to 1–2 studies (−$0.6) | Neon | Kept at three studies so the check covers semantic, instance and thin tasks. Transient failures are retried and not cached, so one network error cannot swap a route. |
| Minimum n for the six twins | DeepSeek | Same reason. Both-fail is now a gate failure. |
| Multi-class shift search for alignment | Neon | Changing the primary shift estimator before the freeze is larger than the problem. Alignment is a descriptive check, reported with n. Kept as a v2 item. |
| Common-image alignment score | DeepSeek | Same reason. n is shown. |
| Figure 8 for §9.4 | Neon, DeepSeek | Table 5 instead: the section is descriptive and NB3-only. Its outputs are released. |
| Reserve the cost of every retry in the ledger | Sol | Retries happen only on transport errors, which are usually unbilled. Over-reserving would stop runs early. The settled cost is the provider-reported cost of the response that came back. The provider caps sit below the account limits, and the fal and OpenRouter billing pages are checked against the ledger after the pilot. |
| Raise the contingency to 8–10% | Neon, DeepSeek | Reached $6.2 by cuts. Going further means cutting registered tests or raising the cap. The cap is the author's decision, offered in §10 and §15. |
| Score T0 on the scorecard | DeepSeek | T0 runs on positions 1–5 only. The scorecard is T1 plus references, and the site and paper now say so. T0 appears in the generations comparison. |
| Item-level provenance beyond the current `items.csv` | DeepSeek | Source, licence, URL, unit, cluster, stratum, mapping and source-image hash are included. Row-level source paths are in the prepared records in `replay/`. |

## Still open (author)

- AGAR: the full set, or the declared demo fallback.
- Confirm the fal balance (≥ $50) and the $75 limit on the OpenRouter key. The key is supplied at run time and never written.
- Whether to raise the total cap.
- The OSF registration and the code licence (MIT proposed).
- The repository remote and uploads.
- Hugging Face login for the weights.
- Emails to the SCS, LeafVeinCNN and AGAR authors.
