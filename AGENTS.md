# For coding agents

This repository is the code behind a published, pre-registered benchmark. Most tasks are reproducing it, reading its
results, or testing another model. [`README.md`](README.md) explains the study; this file says what is safe to run.

## Rules

1. **Do not spend money without the user's agreement.** Only commands given `YES=1` or `--yes` call a paid model. Run
   the command without it first, show the user the estimate, and wait for a yes. Do not raise `BUDGET_CAP_USD`.
2. **Never print, log or commit API keys.** They belong in `.env` (ignored by git) or the environment.
3. **Do not edit results by hand.** Files in `results/`, `data/study2/` and `reproduce/records/` are written by code.
   Use `make reproduce-tables` or `make reproduce-scores`, which write to `reproduction/`.
4. **Registered files need a log entry.** They are listed by `REGISTERED_GLOBS` in `src/bitter_lesson/study2/prereg.py`
   and include all of `src/bitter_lesson/study2/`, `tests/study2/`, `reproduce/` and the `Makefile`. After changing one,
   add the next numbered entry to the end of `prereg/CHANGELOG.md`, naming the file in backticks. Never edit or remove
   earlier entries, and never run `make freeze`.
5. **Prompts, settings, image selection and scoring rules are fixed.** Changing them makes results no longer comparable
   with the paper. Ask first.

## Commands

| Command | Does | Time | Cost |
|---|---|---|---|
| `make env` | creates `.venv` | 1 min | free |
| `make test` | tests, offline | under a minute | free |
| `make figures` | the nine charts, from the tables | seconds | free |
| `make reproduce-tables` | all statistics, tables and charts | 17 min | free |
| `make reproduce-scores` | scores every stored output again | 35 min, 2.5 GB download | free |
| `make figures-all` | all sixteen figures | under a minute, same download | free |
| `make run-model MODEL=nb3` | prints the cost and stops | seconds, same images download | free |
| `make run-model MODEL=nb3 YES=1` | calls the model, scores it, compares it with the paper | depends on the provider | **paid** |
| `make run-all YES=1` | repeats every call | depends on the providers | **paid, about $94** |

Times are for 8 cores. Run the long ones in the background. `ARCHIVES=/path` uses zips already downloaded.
Avoid `make pilot` and `make benchmark`: they are the original run book, and both are paid with `YES=1`.

## Where to look

- **A result:** `results/study2/`; its [README](results/study2/README.md) describes each table.
- **How a figure is made:** the figure table in [`README.md`](README.md).
- **Why something was done:** `prereg/CHANGELOG.md` and `docs/study-design-v1.1.md`.

## Functions worth reusing

All in `src/bitter_lesson/study2/`.

| Job | Function |
|---|---|
| Prompt for a study | `prompts.build(study)` returns text, SHA-256 and version |
| Call a model (**paid**) | `providers.Client.call`, which caches calls and keeps to the budget |
| Read a model's image | `readout.read_output` |
| Colours to classes | `decode.nearest_palette` |
| Colours to separate leaves or cells | `decode.vivid_instances` |
| Colours to colonies | `decode.colony_components` |
| Refused, blank or returned photo | `validity.classify` |
| Compare masks | `scoring.iou`, `f1`, `tolerant_f1`, `boundary_f1`, `instance_scores` |
| All of the above for one benchmark output | `evaluate.evaluate` |

Images are BGR, as OpenCV reads them; palettes passed to `decode` are BGR too, while prompts state RGB. For example, to
score a painted map against a reference mask of the same size:

```python
import cv2, numpy as np
from bitter_lesson.study2 import decode, scoring

palette = np.array([[0, 0, 0], [0, 255, 0]])            # background, target (BGR)
labels, _ = decode.nearest_palette(cv2.imread("output.png"), palette)
reference = cv2.imread("reference.png", 0) > 0
print(scoring.iou(labels == 1, reference))
```

There is no command for segmenting an arbitrary photo: prompts and scoring are tied to the ten benchmark datasets.

## Adding a model

1. Add an entry to `MODELS` in `models.py`. Use `"T1"` as its generation (`"R"` for open weights), and the request
   `style` of a similar model; `body()` in the same file shows what each style sends.
2. Log it (rule 4) and run `make test`.
3. Run `make run-model MODEL=<tag>` for the estimate.

Do this on a separate branch: a new entry changes the list of current models, which the paper's statistics use.

## Before you finish

```bash
make test
.venv/bin/python -c "from bitter_lesson.study2 import prereg; r = prereg.verify(); print(r['ok'], r['unlogged'])"
```

The second line needs the prepared images, so on a fresh clone look only at `unlogged`, which should be `[]`.
