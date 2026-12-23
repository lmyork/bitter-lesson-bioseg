# Website: changes to make

The website is on hold while the paper is revised. Anything that makes it out of date is logged here, then done in one pass.
Source: `src/bitter_lesson/study2/site.py` and `site_assets/`; built copy: `site/`. `pipeline finish` rebuilds the built copy.

Last full build: 2026-12-23 15:12 (has the corrected root anatomy results and the AGAR licence fix).

## To do

| Logged | What | Where | Why |
|---|---|---|---|
| 12-23 | Replace the paper PDF | `site/paper.pdf` (copied by the build) | New Figure 1, acknowledgements, grey vein area |
| 12-23 | Show the unannotated part of leaf-vein references in grey and say it is not scored | `site.py`: drop `mark_unscored=False`; add a line on the leaf-vein study page | Black reads as "no veins here" |
| 12-23 | Name the paper: title and how to cite | `site_assets/index.html` (title, description), Method & data page | Title was settled after the site was written |
| 12-23 | Link the archives directly: images 10.5281/zenodo.25576531, outputs 10.5281/zenodo.25576541, code (no DOI yet) | Downloads list in `app.js` | Now says only "linked from the paper"; links work once the records are published |
| 12-23 | Link the code repository, `bitter-lesson-bioseg` | Downloads list | Only if the repository is made public |
| 12-23 | Put "shared for non-commercial, academic purposes" at the top of the downloads | Downloads list | Same wording as the archives (AGAR CC BY-NC 2.0, PlantSeg CC BY-NC 4.0) |
| 12-23 | Check "agreed with a blind expert" | Method & data page, `app.js` | The paper says the judgement was the author's own; use the same words |
| 12-23 | Acknowledge the coding agents | Method & data page | Matches the paper |
| 12-23 | Check any mention of the tolerant F1 says three pixels on the 1024 grid | text and data notes | The paper said two; corrected |

## To decide

- Will the site be public, and at what address? The paper has a placeholder for it (`\SiteURL`).
- Should the overview page show the new Figure 1 examples?

## If scores or analyses change

Rebuild all data, images and downloads (`pipeline finish`), then recheck the text typed by hand in `app.js`.

## Done

