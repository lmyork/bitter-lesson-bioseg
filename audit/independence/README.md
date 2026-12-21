# Independence audit and selection rules

This folder preserves how images are grouped into independent units and how they will be selected.
Treat the rules below as frozen for benchmark v1.0. Change them only with a dated entry in the
decision log, and never after seeing model outputs on the images concerned.

Related: `docs/metadata-issues.md` (what metadata is missing and why it matters),
`docs/archive/study-plan-v2.md` (study design at the time; current: `docs/study-design-v1.0.md`).

## Files

| File | What it is | How it was made |
|---|---|---|
| `*_files.txt` | Complete file listings of each source archive | ZIP central directories read by HTTP range request (no full download), 2026-12-17 |
| `plantseg_Metadata.csv` | PlantSeg per-image metadata (source URL, split, license) | Read from the PlantSeg Zenodo archive |
| `root_anatomy_{train,test}_{joint,millet,sorghum}.txt` | Root-anatomy source splits | Read from the Zenodo archive |
| `root_anatomy_thumbs/` | Visual evidence for duplicate sections | Image-similarity screen of all 125 sections |
| `<dataset>_units.csv` | Every annotated pool image with `unit`, `cluster`, `split`, `confidence` | `units.py` |
| `summary.csv` | Images, units and clusters per dataset and split | `units.py` |
| `units.py` | Rebuilds the unit tables from the files above | `.venv/bin/python audit/independence/units.py` |

`confidence` values: `metadata` = parsed from documented fields; `filename` = parsed from an
undocumented naming pattern; `visual` = merged after a confirmed duplicate check; `none` = no
information, so each file is its own unit until checked.

## Unit definitions (per dataset)

| Dataset | unit | cluster | Basis |
|---|---|---|---|
| populus_veins | tree (`C_block_row_position`) | block | Barcode described in Lagergren et al. |
| wheat_gwfss | plot, camera or source photo, parsed per institution; else file | institution | File-name patterns (see `units.py`) |
| arabidopsis_aled | pot on tray (20 per tray) | tray | Tray layout; pot assigned from crop position |
| plant_cells | inferred leaf/specimen | contributor prefix | File-name prefixes |
| plantseg_disease | source URL | disease class | Metadata.csv |
| root_anatomy | section, with confirmed duplicates merged | species | Source numbering; similarity screen |
| roots_prmi | species collection × year × tube | collection × year | File names |
| deeprootlab | pipe | year | PipeID |
| plantrootseg | tube | species | File names |

## Selection rules (v1.0)

1. **Eligible pool.** Annotated images in the dataset, excluding any unit used for demonstrations,
   prompt development or the hidden set. Where a specialist comparison is reported, test units come
   from the source's test split. Units on both sides of a source split are flagged and excluded from
   that comparison.
2. **Reserve first.** Before sampling the public test set, draw the demonstration units and the
   hidden-set units (about 25%) from the same pool with the same procedure, and remove them.
3. **Stratify.** Within each dataset, stratify by cluster (institution, contributor, collection,
   disease class, species) and spread draws evenly. Where the width × contrast quadrant is used,
   stratify by quadrant within cluster, with quadrant computed on the reference mask at output scale.
4. **Draw units without replacement** with a seeded generator (`numpy.random.default_rng(seed)`,
   seed recorded per dataset). One image per unit.
5. **Pick the image within the unit at random**, subject only to pre-stated technical eligibility
   (for ALED: the pot is separable from its neighbours at that date; for wheat: a mask is present).
6. **Shortfall.** If a dataset has fewer eligible units than the target n, take all units and report
   the smaller n. Never fill with repeats.
7. **Near-duplicate check** on the drawn set (perceptual hash and embedding similarity), with flagged
   pairs reviewed by eye. Confirmed duplicates are merged into one unit and the draw is repeated for
   that stratum.
8. **Freeze.** Write the drawn list, seeds, the version of `units.py`, and checksums of images and
   masks to `selection_v1.0.json` before any model call. Never replace a drawn image because of a
   model result.

## Repeats found in the published 68-image sample

| Images | Relation | Evidence |
|---|---|---|
| aled_04_d31, aled_09_d40 | same plant (Tray032 pot 10) | crop centres map to the same pot |
| prmi_03_cotton, prmi_04_cotton | same tube and season (T001, 2012) | file names |
| prmi_07_sunflower, prmi_08_sunflower | same tube and season (T008, 2017) | file names |
| prmi_05_peanut, prmi_06_peanut | same tube number, different seasons | file names; probably different plants |
| root_05_millet_30 | copy of source training image 43 | similarity 0.999, confirmed by eye |
| root_02_millet_45 | copy of source training image 31 | confirmed by eye |
| cell_08, cell_09 | same confocal series, different specimens | file names |

Resolved: the 12 wheat picks (10 test, 2 exemplars) are mapped to file names by thumbnail match in `wheat_gwfss_paper1_map.json` (prereg CHANGELOG item 29).

## Decision log

Append-only. Date, decision, reason.

- 2026-12-17: Units defined as above; PlantRootSeg excluded as an independent quadrant source (one
  peanut tube; switchgrass tubes overlap PRMI).
- 2026-12-17: Root-anatomy sections 43=30, 58=29, 45=31 merged as duplicates after visual check.
- 2026-12-17: Selection rules v1.0 recorded (above). Not yet applied; no new sample drawn.
- 2026-12-17: PRMI screened for width and contrast (`scripts/18_screen_prmi.py`, seed 20261217, 2
  root-bearing images per tube, 416 images from 208 tubes; output `output/analysis/prmi_screening.csv`).
  PRMI is almost all thin roots (95th percentile width 14.3 px against the 15 px cut). Thin roots
  split across contrast: Q4 180 tubes, Q3 74. Thick roots are rare: Q1 9 tubes (mostly papaya),
  Q2 7. A tube's two images fell in different quadrants for 62 of 208 tubes, so assign the quadrant
  per image and keep one image per tube.
