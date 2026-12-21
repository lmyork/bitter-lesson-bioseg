# Blind by-eye check of the validity rule (design §6.2)

Judge: the author, blind to model, route and scores. Outputs were shown one at a time, with the input beside the
output (`scripts/30_eye_check_page.py`). Each output was judged as a map or not a map, by form only, with an
error type and an optional note.

| Round | File | Outputs | Rule | Agreement | Use |
|---|---|---|---|---|---|
| Development | `eye_check_dev.csv` (E000–E047) | 48 | v1.1 + CHANGELOG 48 | 0.73 | showed the rule let painted photos through; used to design the "photo left behind" test (CHANGELOG 51–52) |
| Development, revised rule | same | 48 | + photo left behind | 0.875 | not a test: the 4% threshold was chosen on these outputs |
| Held-out test | `eye_check.csv` (F000–F042) | 43 | + photo left behind | **0.84** | outputs not seen before (CHANGELOG 53) |

**Held-out disagreements (7):**
- **F003, F042:** maps in brightness-shaded pink, rejected by the rule. The author called them maps and noted the impure, shaded colour.
- **F001, F016, F024, F028, F029:** photos with the mask applied, or invented shapes, accepted by the rule.

**Use (CHANGELOG 55):** the rule is descriptive. It feeds "follows the format", the coding and purity scores, the
failure-type counts and the gated sensitivity analysis. Primary scores are computed on every decoded output.
Agreement is reported in the paper as the rule's measured accuracy.
