# Study 2 run book (design §16). Every target runs from the repository root with the project venv, isolated (-I)
# so nothing in downloaded data is importable. Targets marked $ spend money and need YES=1.
PY      ?= .venv/bin/python
S2      = $(PY) -I scripts/28_study2.py
YESFLAG = $(if $(YES),--yes,)
ENVFLAG = $(if $(ENV_FILE),--env-file $(ENV_FILE),)

.PHONY: env test status offline pilot calibrate freeze benchmark finish rescore index preview site release paper weights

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
