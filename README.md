<div align="center">

# FEP-KF

**A free-energy Kalman-filter model of learning, choice and reaction times**

Code for *Too little doubt: uncertainty about unchosen options in schizophrenia*<br>
Suveges, Feile, Gilbertson & Steele (2026)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Built with JAX / NumPyro](https://img.shields.io/badge/built%20with-JAX%20%7C%20NumPyro-orange.svg)](https://num.pyro.ai/)
[![CI](https://github.com/unky4/FEP-KF/actions/workflows/ci.yml/badge.svg)](https://github.com/unky4/FEP-KF/actions/workflows/ci.yml)

</div>

<p align="center">
  <img src="docs/images/schematics.jpg" alt="Schematic of the FEP-Kalman model" width="850">
</p>

---

## Overview

**FEP-KF** is a hierarchical Bayesian model of how people learn from rewards in multi-armed bandit
tasks. Each option's value and uncertainty are tracked with a Kalman filter; choices weigh expected
value against the information an option would provide (its epistemic value, as in active
inference); and reaction times follow a shifted Wald distribution whose shape depends on the same
beliefs. The model is fitted with NUTS (JAX/NumPyro) to one task, or jointly to several versions of
a task, with a patient - control difference for every parameter.

The package has two parts:

* **`fep_kf`** - the model and the general tools: fitting your own data, parameter recovery,
  trial-by-trial model quantities and clinical correlations. These need only data in the format
  below.
* **`fep_kf.study`** - the analyses of the paper: people with treatment-resistant schizophrenia
  (n = 30) and controls (n = 35) performed a four-armed bandit and a two-armed bandit during fMRI;
  the model was fitted jointly to both. The central parameter, uncertainty growth d<sub>σ</sub>, is
  how fast uncertainty about an option grows while it is not chosen. This part adds the data
  preparation, model-free tests, posterior predictive checks and the model-based fMRI.

> **Paper.** Suveges, S. B., Feile, M., Gilbertson, T., & Steele, J. D. (2026). *Too little doubt:
> uncertainty about unchosen options in schizophrenia.* Submitted to *Psychological Medicine*.

## The model

On every trial each option *a* has an expected value $V_a$ and an uncertainty $\sigma_a$; the
environment has a learned volatility $\sigma_w$.

| Component | Equation |
|---|---|
| Epistemic value | $G_a = \log\left(1 + \sigma_a^2 / \sigma_w^2\right)$ |
| Choice | $P(a) = \mathrm{softmax}_a\left(\beta_v V_a + \beta_e G_a\right)$ |
| Reaction time | $RT = \tau \cdot RT_{\min} + \mathrm{Wald}\left(\gamma_\mu e^{\sum_a P_a V_a},\ \gamma_\lambda \left(1 + \gamma_e \sum_a P_a G_a\right)\right)$ |
| Prediction error | $\delta = \phi r - V_c$ |
| Volatility | $\sigma_w^2 \leftarrow (1-\eta)\sigma_w^2 + \eta\delta^2$ |
| Chosen option (Kalman) | $K = \sigma_c^2 / (\sigma_c^2 + \sigma_w^2)$, $V_c \leftarrow V_c + K\delta$, $\sigma_c^2 \leftarrow (1-K)\sigma_c^2$ |
| Unchosen options | $V_u \leftarrow (1-d)V_u + d\,\phi/2$, $\sigma_u^2 \leftarrow (1-d)\sigma_u^2 + d_\sigma \sigma_w^2$, with $d = 1 - e^{-d_v\sigma_w^2}$ |

On missed trials no belief changes. Outcomes $r$ are divided by the largest outcome in the data, so
that they lie between 0 and 1.

### Parameters

Every participant has their own value of each parameter (Supplementary Table 1 of the paper).

| Parameter | Symbol | Name in the code | What it does | Range | Role in the paper |
|---|---|---|---|---|---|
| Uncertainty growth | d<sub>σ</sub> | `uncertainty_growth` | How fast uncertainty about an unchosen option grows | > 0 | Hypothesis (primary) |
| Volatility learning | η | `belief_flexibility` | How fast the volatility estimate follows recent surprises | 0-1 | Hypothesis |
| Epistemic sensitivity | β<sub>e</sub> | `epistemic_sensitivity` | Weight given to information in choice | > 0 | Hypothesis |
| Value sensitivity | β<sub>v</sub> | `value_sensitivity` | Weight given to expected value in choice | > 0 | Hypothesis (as β<sub>v</sub>φ) |
| Reward scaling | φ | `reward_scaling` | Converts outcomes (scaled to 0-1) into the person's own units | > 0 | Hypothesis (as β<sub>v</sub>φ) |
| Value decay | d<sub>v</sub> | `value_decay` | How fast the value of an unchosen option returns to a neutral level | > 0 | Not tested |
| Reaction-time scale | γ<sub>μ</sub> | `response_caution` | Typical reaction time (mean of the decision time) | > 0 | Measurement |
| Reaction-time noise | γ<sub>λ</sub> | `epistemic_precision` | Variability of reaction times (shape of the decision time) | > 0 | Measurement |
| Reaction-time epistemic effect | γ<sub>e</sub> | `epistemic_drift` | How the information to be gained changes that variability | > 0 | Measurement |
| Non-decision time | τ | `non_decision_time` | Time for perception and movement, as a fraction of the fastest valid RT | 0-1 | Measurement |

Positive parameters use a softplus transform and the two bounded ones (η, τ) a logistic transform.
Priors, transforms and descriptions are defined in one place,
[`model/parameters.py`](src/fep_kf/model/parameters.py).

**Hierarchy.** Every parameter θ, on an unconstrained scale:
$\theta_i = \mu + b_{\text{patients}}\,[\text{patient}_i] + s\,z_i$, $z_i \sim \mathcal{N}(0,1)$, shared by all
tasks of a fit. Parameters can also get a task term when two task versions are fitted together (in
the paper γ<sub>λ</sub>, decided by a pre-modelling RT check). In a fit (`fit.nc`), parameter
`<name>` has the sites `<name>_mu` (population mean), `<name>_b_patients` (patient - control
difference), `<name>_sd` (between-participant SD), `<name>_z_<task>` (standardised deviations) and
`<name>_<task>` (participant values on the natural scale).

The equations live in [`model/fep_kalman.py`](src/fep_kf/model/fep_kalman.py) and the
hierarchy in [`model/hierarchical.py`](src/fep_kf/model/hierarchical.py).

## Installation

Requires Python ≥ 3.10.

```bash
git clone https://github.com/unky4/FEP-KF.git
cd FEP-KF
python -m venv .venv && source .venv/bin/activate

pip install -e .              # the model and all analyses except fMRI
pip install -e ".[fmri]"      # + nibabel, nilearn, Pillow for the paper's fMRI steps
pip install -e ".[dev]"       # + pytest, ruff, pre-commit
```

The paper's fMRI preprocessing and GLMs additionally need **SPM25** through
[spm-python](https://github.com/spm/spm-python) (`pip install spm-python`; uses the MATLAB Runtime, no
MATLAB licence needed).

**CPU or GPU.** Everything runs on the CPU by default, which is the recommended set-up: the model
is a scan over trials in which each trial depends on the previous one, so a GPU can only
parallelise across participants and in our tests was not faster (it was slower). On the CPU, the
four MCMC chains run in parallel on separate cores. To use a GPU anyway, install a CUDA-enabled
`jaxlib` and pass `--device gpu` to `fep-kf fit` / `fep-kf recover` (chains are then vectorised on
the GPU), or set `JAX_PLATFORM_NAME=gpu` for the other commands.

## Using the model with your own data

Each task is one CSV file with one row per participant × trial:

| Column | Content |
|---|---|
| `ID` | Participant identifier |
| `trial_ID` | Trial number (used for ordering); every participant needs the same number of trials |
| `group` | `controls` or `patients` (use one value if there is only one group) |
| `choices` | Chosen option, 1 … K (any valid option on missed trials) |
| `reinforcements_1` … `reinforcements_K` | Outcome each option would have given on that trial (≥ 0) |
| `reaction_times` | Reaction time in seconds |
| `is_valid` | 1 if the participant responded in time and the trial should be modelled, else 0 |

Any number of options K ≥ 2 works, and several task versions can be fitted jointly. Then:

```bash
export FEP_RESULTS=results
fep-kf fit --name mine --data bandit=my_bandit.csv            # one task
fep-kf fit --name both --data a=task_a.csv b=task_b.csv \
       --task-terms epistemic_precision                       # two tasks, with a task term
fep-kf trajectories --fit mine                                # trial-by-trial model quantities
fep-kf recover --source-fit mine --idx 0                      # parameter recovery (one dataset)
fep-kf clinical-correlation --fit mine --scores scores.csv --score HAMD
```

Each fit is written to `$FEP_RESULTS/model/fits/<name>/`:

* `fit.nc` - the posterior (ArviZ InferenceData);
* `group_effects.csv` - population means, patient - control differences and SDs;
* `results.csv` - the paper's pre-specified patient - control contrasts;
* `config.json` - settings, data files, package versions and sampler diagnostics.

Every later command finds the data of a fit through its `config.json`. With a single group, the
patient - control differences are not informed by the data and simply follow their prior.

**Trajectories.** `fep-kf trajectories` saves, for every participant and trial, the value and
uncertainty of every option, choice probabilities, volatility, prediction errors and Kalman gains
(posterior means), with the observed choices, outcomes and RTs. They are labelled NetCDF files
(dimensions `subject`, `trial`, `option`), one per task; `xarray.open_dataset(...).to_dataframe()`
turns them into a table.

**Clinical scores.** Score tables are CSV files with a column `ID` (optionally `task`) and one column
per score; the column headers are the score names used on the command line and in the outputs.
`clinical-correlation` gives the partial Spearman correlation of a parameter (default d<sub>σ</sub>)
with a score, adjusting for task version and any `--control` scores; `--versus` tests whether the
correlation is specific to one of two scores. `covariate-check` tests whether a group difference
survives adjusting for a covariate such as age.

**In Python.** The same pieces can be used directly:

```python
from fep_kf.data import read_trials
from fep_kf.model.fep_kalman import run_task  # the learning model, for given parameters
from fep_kf.model.hierarchical import joint_model  # the NumPyro model

data = {"bandit": read_trials("my_bandit.csv")}
```

`run_task(params, data["bandit"])` runs the learning model for given parameter values, and
`run_task(params, data["bandit"], key)` simulates choices and reaction times.

**Group labels.** The code refers to the groups only as `controls` and `patients`. The labels shown
in figures, tables and logs are set in one place, `GROUP_LABELS` in
[`groups.py`](src/fep_kf/groups.py) (e.g. `"Depression"` instead of `"Patients"`).

## Reproducing the paper

No participant data are included in, or distributed with, this repository. The code is published so
that the analyses can be inspected; running them requires the original study data. The locations
are set with environment variables:

```bash
export FEP_DATA=/path/to/data          # default: ./data
export FEP_RESULTS=/path/to/results    # default: ./results
export AAL3_DIR=/path/to/AAL3          # default: $FEP_DATA/AAL3 (fMRI cluster labels only)
```

Participant-specific settings (fMRI preprocessing options, onset corrections, the leave-out set of
the robustness fit) are read from local, untracked files in `configs/`; see
[`configs/README.md`](configs/README.md). The clinical scores are one table,
`$FEP_DATA/clinical_scores.csv`, with columns `task`, `ID`, `PANSS positive`, `P1`, `P3` and `Age`.

The `Makefile` runs the steps in order (`fep-kf --help` lists every command):

| Stage | `make` target | Commands | Main outputs (under `$FEP_RESULTS`) |
|---|---|---|---|
| 1. Data preparation | `prepare` | `prepare-data` | `model_input/` |
| 2. Model-free learning tests | `behaviour` | `behaviour` | `behaviour/pooled_tests.csv` |
| 3. RT check and main fit | `fit` | `rt-summary`, `fit --name main`, `trajectories --fit main` | `model/fits/main/` |
| 3b. Robustness fits | `robustness` | `fit --tasks bandit\|binary`, `fit --exclude $LEAVE_OUT` | `model/fits/<name>/` |
| 4. Posterior predictive checks | `ppc` | `ppc-return-curve`, `ppc-rt`, `ppc-rt-within`, `ppc-learning-rate`, `ppc-figures` | `model/ppc/` (Supplementary Figs 1-2) |
| 5. Parameter recovery | `recovery` | `scripts/run_recovery.sh`, `recovery-summary` | `model/recovery/` (Supplementary Table 3, Fig. 3) |
| 6. Clinical | `clinical` | `clinical-correlation`, `covariate-check` | `clinical/` |
| 7. fMRI | `fmri` | `fmri-regressors`, `scripts/run_fmri_preprocess.sh`, `scripts/run_fmri_glms.sh`, `fmri-figure` | `fmri/` (Figure 3) |

```bash
make fit          # prepare the data, run the RT check and fit the main model
make ppc          # posterior predictive checks and supplementary figures
make all          # everything (the recovery and fMRI stages take many hours)
```

Default sampler settings are those reported in the paper: NUTS, 1000 warm-up and 3000 samples per
chain, 4 chains, seed 0.

<details>
<summary><b>Notes on the fMRI stage</b></summary>

* Run `fep-kf fmri-regressors` first; its subject list drives the preprocessing scripts.
* After the first preprocessing pass, inspect `fep-kf fmri-qc <ids>`. Subjects whose normalisation
  fails can be re-run with header fixes (`--flipz`, `--com`) and a pre-alignment to an EPI template
  (`fep-kf fmri-epi-template --exclude <failed ids>`, then `--prealign`), listed per subject in
  `configs/fmri_preprocess_overrides.tsv`.
* Event onsets are aligned with the first retained volume in `study/fmri/regressors.py`
  (`ONSET_SHIFT`, plus optional per-subject corrections from `configs/onset_corrections.tsv`).
* The reported analysis uses parametric signals z-scored within subject (`--z`, `second_level_z/`),
  thresholded with Slotnick's cluster-extent method (voxel p < 0.05, k ≥ 141).

</details>

## Repository structure

```
├── src/fep_kf/
│   ├── cli.py                  # `fep-kf` command-line entry point
│   ├── data.py                 # trial-table format and model input
│   ├── groups.py               # group names and their display labels
│   ├── paths.py                # results locations (env-configurable)
│   ├── model/                  # Wald RT distribution, FEP-Kalman equations, hierarchy, priors
│   ├── analysis/               # fitting, trial-by-trial quantities, parameter recovery
│   ├── clinical/               # score tables, clinical correlations, covariate check
│   └── study/                  # the paper: data preparation, behaviour, RT check,
│       ├── ppc/                #   posterior predictive checks + Supplementary Figures 1-2
│       └── fmri/               #   SPM25 preprocessing, GLMs, Slotnick threshold, AAL3 labels, Figure 3
├── scripts/                    # parallel runners (parameter recovery, fMRI)
├── configs/                    # templates for local, participant-specific settings (not tracked)
├── tests/                      # self-contained unit tests
├── docs/images/                # README figures
├── Makefile                    # one target per stage of the paper's analyses
└── pyproject.toml
```

## Testing and development

```bash
make test         # pytest: model, data format, clinical statistics, metrics, CLI
make lint         # ruff
```

The tests generate their own random inputs, need no participant data and run in CI on every push
(`.github/workflows/ci.yml`). Pre-commit hooks (`pre-commit install`) apply the same formatting and
lint checks locally.

## Citation

If you use this code, please cite the paper (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{suveges2026doubt,
  title   = {Too little doubt: uncertainty about unchosen options in schizophrenia},
  author  = {Suveges, Szabolcs B. and Feile, M. and Gilbertson, T. and Steele, J. Douglas},
  journal = {Psychological Medicine},
  year    = {2026},
  note    = {Submitted}
}
```

## Credit

The analysis code was written by **Szabolcs B. Suveges**, with modifications by **Claude** (Anthropic).

## Licence

Released under the [MIT Licence](LICENSE).

## Contact

Prof. J. Douglas Steele, Department of Neuroscience, School of Medicine, University of Dundee
(dsteele@dundee.ac.uk).
