# Study 2 results

Tables behind the paper, written by `scripts/31_outputs_and_tables.py`. The images with their references, and the raw
model outputs, are two separate archives; `study` and `image_id` match across all three.

- `items.csv`: every image and arm, with source, licence, crop, mapping and checksums. The `*_file` columns are paths in
  the full local release that `pipeline finish` builds. The image archive holds the 120
  images that were sent to a model; the others were selected but never used
- `calls.csv`: every call: model, provider, endpoint, settings, seed, cost, time, error
- `outputs.csv`: one row per call, with validity, scores and skill. `output_file` is the path in the output archive
- `scores/`, `anchors/`: scores per experiment; ceilings and floors
- `analysis/`: scorecard, hypothesis tests and exploratory analyses (`results.json`, `exploratory.json`)
- `checks/`, `roundtrip/`: checks of the scoring
- `prompts/`, `legend.json`: prompts, and class numbers and colours
- `retries.jsonl`: retried calls and why
- `calibration/`: the check of the validity rule by eye
- `paper/`: every number and table of the paper, as LaTeX; `figures.json`: hashes of its figures

Tables: CC BY 4.0. Code: MIT.
