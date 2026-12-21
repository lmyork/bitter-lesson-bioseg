# Review brief: Study 2 final plan (v1.1, 2026-12-20)

You are an independent reviewer (plant phenotyping and microbiology imaging, computer-vision evaluation,
statistics, research reproducibility). Review the final plan `docs/study-design-v1.1.md` in the repository
`/home/larry/code/bitter-lesson-plant-seg`, together with the code that implements it
(`src/bitter_lesson/study2/`), its change log (`prereg/CHANGELOG.md`, especially entries 38–42) and the tests
(`tests/study2/`). Your v1.0 review and the synthesis are in `docs/design-review/` (`review-v1.0-*.md`,
`synthesis-v1.0.md`); §13 of the plan maps earlier concerns to resolutions.

What the study is: general image generation/editing models from 10 labs are prompted to paint colour-coded
label maps for 10 plant and microbial imaging studies. It tests breadth (H1), emergence across model
generations (H2), what limits performance (H3 meta-analysis; H4 zoom and H5′ separation causal tests), and
publishes a benchmark scorecard on a skill scale (§7.4) meant to be re-run on later models (§7.5). Since v1.0
it added: the scorecard and cost metrics (§7.4), open-weight reference models (§4.5), maintenance rules (§7.5),
a provider-routing rule (§4.3), pilot calibration written to registered files (§6.2), a four-phase run book
with gates, a website, a standardised data release and an auto-generated preprint (§16), and a gap list (§17).
Budget: $100 total cap (a dedicated $75 OpenRouter key plus an existing fal key). The preprint draft is
`manuscript-study2/main.tex` (numbers come from `paper.py`).

Rules: read whatever you need; do not run model or API calls; do not spend money; do not edit any file except
your own review. You may run the offline tests (`.venv/bin/python -m pytest -q tests/study2`).

Please cover, concisely and concretely (cite sections, files and line numbers):
1. **Verdict.** Is this ready to freeze and run? Is the premise (§0) sound, and is the work likely to be
   impactful? Biggest remaining threats, ranked.
2. **Original goals (§0 table).** Does the plan still deliver breadth, emergence, limits and a standing
   benchmark? Has anything drifted or been lost since v1.0?
3. **Scorecard (§7.4) and maintenance (§7.5).** Is the skill scale (floor = best constant answer, ceiling =
   perfect answer on the 1024 grid) sound? Are the seven headline scores well defined? Are tiers, score per
   cost and the comparability rules defensible?
4. **Routing (§4.3) and references (§4.5).** Is the route rule fair and free of outcome peeking? Any problem
   with mixing providers, with the twins/route check, or with keeping FLUX.1 Kontext Pro as T0 and adding
   Kontext [dev] and Klein as references?
5. **Calibration and gates (§6.2, §16.1).** Is writing pilot results (routes, prices, validity thresholds) to
   registered JSON files before the freeze sound? Is the by-eye check adequately constrained?
6. **Run book, data release, website, preprint (§16).** Will a third party be able to reproduce every number
   from the release? Anything missing from the release (formats, licences, provenance, datasheet)? Bugs or
   risks you see in `pipeline.py`, `calibration.py`, `release.py`, `site.py`, `paper.py`?
7. **Budget (§10).** Is $100 enough with a $3.2 contingency? What would you cut first?
8. **Gaps (§17).** What is missing from the list? What should block the freeze?
9. **Your top 5 concrete changes before freezing, in priority order.**

Write your review (target 1,200–2,000 words, Markdown) to the file named in your task. Be direct; disagree
where warranted; do not pad.
