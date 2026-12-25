# Study 2 run book (design §16). Every target runs from the repository root with the project venv, isolated (-I)
# so nothing in downloaded data is importable. Targets marked $ spend money and need YES=1.
PY      ?= .venv/bin/python
S2      = $(PY) -I scripts/28_study2.py
YESFLAG = $(if $(YES),--yes,)
ENVFLAG = $(if $(ENV_FILE),--env-file $(ENV_FILE),)

REPRO   = $(PY) scripts/reproduce.py
OPTS    = $(if $(ARCHIVES),--archives $(ARCHIVES),) $(if $(JOBS),--jobs $(JOBS),)

.PHONY: reproduce-tables reproduce-scores figures figures-all run-model run-all env test status offline pilot calibrate freeze benchmark finish rescore index preview site release paper weights

# ---- reproduce the paper (see README.md); results go to reproduction/, never over the published ones
reproduce-tables:       ## 1. from the result tables: statistics, numbers, tables, charts (no key, no download)
	$(REPRO) tables

reproduce-scores:       ## 2. from the raw model outputs: every score, then all of the above (no key; ARCHIVES=folder)
	$(REPRO) scores $(OPTS)

figures:                ## the nine charts, from the result tables (no key, no download)
	$(REPRO) charts

figures-all:            ## every figure, image panels included (no key; ARCHIVES=folder)
	$(REPRO) figures $(OPTS)

run-model:              ## $ 3. from the images: MODEL=nb3 [YES=1]; prints the cost and stops without YES=1
	$(REPRO) run $(MODEL) $(OPTS) $(YESFLAG) $(ENVFLAG)

run-all:                ## $ every call in the paper again [YES=1]
	$(REPRO) run all $(OPTS) $(YESFLAG) $(ENVFLAG)

# ---- the study itself, as it was run
env:                    ## create the environment exactly as used
	python3 -m venv .venv && $(PY) -m pip install -r reproduce/requirements-lock.txt && $(PY) -m pip install -e .

test:                   ## all tests (offline)
	$(PY) -m pytest -q tests/study2

status:                 ## what is done, and the money spent so far
	$(S2) pipeline status

offline:                ## phase A: arms, offline checks, simulations, anchors (no calls)
	$(S2) pipeline A

pilot:                  ## $ phase B: pre-flight + route check (~$12), scoring, calibration, by-eye sheet
	$(S2) pipeline B $(YESFLAG) $(ENVFLAG)

freeze:                 ## phase C: prereg freeze + git tag; then register on OSF and write prereg/OSF.txt
	$(S2) pipeline C

benchmark:              ## $ phase D: all experiments (~$85), scoring, analysis, figures, site, release, paper
	$(S2) pipeline D $(YESFLAG) $(ENVFLAG)

index:                  ## one-row-per-output tracking file: output/study2/outputs.csv (no calls)
	$(S2) index

rescore:                ## re-score everything from stored outputs (no calls): the reproducibility check
	$(S2) pipeline rescore
	$(S2) pipeline finish

rescore-release:        ## the same check on the released replay mirror: make rescore-release REL=release/v1/replay
	BL_STUDY2_ROOT=$(REL) $(S2) pipeline rescore

preview:                ## website and preprint from simulated outputs (no calls)
	$(S2) simulate --quick && $(S2) site --simulated && $(S2) paper --simulated

site release paper:
	$(S2) $@

weights:                ## archive open weights at pinned revisions (needs `hf auth login` and licence acceptance)
	bash reproduce/download_weights.sh
