# Pre-registration record for Study 2 (design v1.1)

The study is registered as **code plus design document**. The design document is
`docs/study-design-v1.1.md`. The code that carries out the design is the `bitter_lesson.study2`
package (`src/bitter_lesson/study2/`), together with its tests (`tests/study2/`). The code alone goes
from the source datasets to every confirmatory test, sensitivity analysis and figure.

| File | What it is |
|---|---|
| `MANIFEST.json` | SHA-256 of every registered file, the prompt hashes and the selection-file hash. Written by `prereg freeze`. |
| `CHANGELOG.md` | Append-only log of every change to a registered file, and of every specification added while implementing the design. |

## How the registration works

1. **Before the freeze**, implementation details that the design leaves open are fixed in code. Each one is listed in `CHANGELOG.md` under "Pre-freeze specifications". These entries are part of the registration.
2. **Freeze.** Build the pools, dry-run the selector and review it. Then:
   - `freeze-selection`;
   - run the pilot;
   - calibrate validity;
   - `prereg freeze`;
   - tag the repository;
   - register on OSF, uploading `MANIFEST.json`, the design document and the tag.
3. **After the freeze**, a change to any registered file needs a dated entry in `CHANGELOG.md` that names the file in backticks and states:
   - why the change was made;
   - whether any model output had been seen;
   - which results it affects.

   `prereg verify` lists changed files that have no log entry. Every such change is reported in the deviations table of the paper's supplement.

## Commands

All run from the repository root, isolated (`-I`), so nothing in the downloaded data is importable:

```
.venv/bin/python -I scripts/28_study2.py pools                   # eligible pools (downloads, no API cost)
.venv/bin/python -I scripts/28_study2.py select                  # balanced draw, dry run + near-duplicate pairs
.venv/bin/python -I scripts/28_study2.py freeze-selection        # data/study2/selection_v1.1.json
.venv/bin/python -I scripts/28_study2.py arms                    # zoom, noise, stretch inputs
.venv/bin/python -I scripts/28_study2.py check                   # native round trips must score 1
.venv/bin/python -I scripts/28_study2.py simulate                # H1 size, H3 inflation, 3b power, full analysis on simulated data
.venv/bin/python -I scripts/28_study2.py prereg freeze|verify
.venv/bin/python -I scripts/28_study2.py plan preflight exp1 ...  # calls and estimated cost
.venv/bin/python -I scripts/28_study2.py run preflight --yes      # spends money
.venv/bin/python -I scripts/28_study2.py score exp1 [--jpeg-rescore]
.venv/bin/python -I scripts/28_study2.py roundtrip exp1
.venv/bin/python -I scripts/28_study2.py analyse
.venv/bin/python -I scripts/28_study2.py illustrative prepare     # §9.4 images; then plan, run --yes, score after Experiment 1
.venv/bin/python -m pytest tests/study2
```
