# Review brief: Study 2 design v1.0

You are an independent methods reviewer (plant phenotyping, computer vision evaluation, statistics).
Review `docs/study-design-v1.0.md` in the repository `/home/larry/code/bitter-lesson-plant-seg`.

Context: the study tests whether general image-generation/editing models from 10 labs, prompted to
draw colour-coded label maps, can segment plant and microbial images (breadth), whether this ability is
new (earliest vs current model per lab), and which image properties limit it (meta-analysis + two
manipulations). Budget is hard-capped at about $100 of API calls. Earlier reviews of a previous version
are in `docs/design-review/review-gpt.md` and `review-gemini.md`; archived plans in `docs/archive/`
(v0.4 has the dataset screening and pilot appendices). Exploratory analyses: `scripts/25_image_metrics.py`,
`26_common_scores.py`, `27_meta_analysis.py`; model routing code `scripts/15_compare_models.py`.
Read whatever you need; do not run model/API calls; do not edit any file except your own review.

Please cover, concisely and concretely (cite sections and files):
1. Verdict: is this design defensible and impactful at this budget? Biggest remaining threats, ranked.
2. Study selection (§2). Specific question from the author: should one of the 10 studies be replaced
   by a microbial colony-forming-unit (CFU) counting task, since CFU counting is extremely common?
   If yes, which study should it replace and which dataset (for example AGAR — large, bounding boxes,
   counts; MIPRO bacterial colonies — 111 plates, pixel masks, 8 strains; MicrobIA; others you know),
   what primary metric (count error vs instance F1 vs mask IoU), and how this interacts with the
   existing fungal-plate study (MV003) and with the instance-task decoder.
3. Sampling (§3): the balanced sequential draw over biological strata and two image predictors with
   prefix stages (20 → 10 → 5 → 3). Is it valid, does it threaten generalisation claims, and is the
   independence handling adequate?
4. API routing, PNG/format handling, scaling, cropping and padding (§4–5). Anything unfair or wrong?
5. Hypotheses and analysis (§7–9): H1–H5, families/Holm, the meta-analysis of within-study ρ, the
   zoom and separability manipulations (mask leakage, confounds, power with 24 parents).
6. Budget (§10): is the allocation sensible; what would you cut or add within $100?
7. Anything in the two earlier reviews not adequately resolved (§13).
8. Your top 5 concrete changes before freezing, in priority order.

Write your review (target 1,000–1,800 words, Markdown) to the file named in your task. Be direct;
disagree where warranted; do not pad.
