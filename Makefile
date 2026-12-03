# Reproduce the analyses of the paper. Run `make help` for the list of targets.
# Paths are configured with FEP_DATA / FEP_RESULTS / AAL3_DIR (see README).
# Subject-specific settings go in configs/local.mk (not tracked; see configs/README.md).
-include configs/local.mk

SHELL := /bin/bash
PAR ?= 4
SCORES_CSV ?= $(or $(FEP_DATA),data)/clinical_scores.csv
LEAVE_OUT ?=

.DEFAULT_GOAL := help
.PHONY: help install install-dev lint format test \
        prepare behaviour fit robustness ppc recovery clinical fmri all

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------------------- development
install:  ## Install the package (model + behaviour)
	pip install -e .

install-dev:  ## Install with fMRI extras and development tools
	pip install -e ".[fmri,dev]" && pre-commit install

lint:  ## Static checks
	ruff check . && ruff format --check .

format:  ## Auto-format
	ruff check --fix . && ruff format .

test:  ## Unit tests (self-contained, no participant data needed)
	pytest

# ---------------------------------------------------------------------------- analysis
prepare:  ## 1. Two-armed bandit -> model-input format
	fep-kf prepare-data

behaviour: prepare  ## 2. Model-free learning tests
	fep-kf behaviour

fit: prepare  ## 3. Pre-modelling RT check, the main joint fit and its trial-by-trial quantities
	fep-kf rt-summary
	fep-kf fit --name main
	fep-kf trajectories --fit main

robustness: fit  ## 3b. Single-version fits and leave-out fit
	fep-kf fit --name bandit_alone --tasks bandit
	fep-kf fit --name binary_alone --tasks binary
ifneq ($(strip $(LEAVE_OUT)),)
	fep-kf fit --name main_leave_out --exclude $(LEAVE_OUT)
else
	@echo "LEAVE_OUT not set (configs/local.mk): leave-out fit skipped"
endif

ppc: fit  ## 4. Posterior predictive checks and Supplementary Figures 1-2
	fep-kf ppc-return-curve
	fep-kf ppc-rt
	fep-kf ppc-rt-within
	fep-kf ppc-learning-rate
	fep-kf ppc-figures

recovery: fit  ## 5. Parameter recovery (25 refits; slow)
	scripts/run_recovery.sh 25 $(PAR)
	fep-kf recovery-summary

clinical: fit  ## 6. Clinical correlations (PANSS) and age check
	fep-kf clinical-correlation --scores $(SCORES_CSV) --score "PANSS positive"
	fep-kf clinical-correlation --scores $(SCORES_CSV) --score P1 --versus P3
	fep-kf covariate-check --scores $(SCORES_CSV) --covariate Age --task bandit

fmri: fit  ## 7. Model-based fMRI and Figure 3 (needs spm-python)
	fep-kf fmri-regressors
	scripts/run_fmri_preprocess.sh $(PAR)
	scripts/run_fmri_glms.sh $(PAR)
	fep-kf fmri-figure

all: behaviour robustness ppc recovery clinical fmri  ## Everything
