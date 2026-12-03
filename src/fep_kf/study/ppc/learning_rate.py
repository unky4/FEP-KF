"""What lower d_sigma does to learning: the model's learning rate by time since last choice.

The learning rate is the Kalman gain ``K = sigma^2 / (sigma^2 + sigma_w^2)`` on the outcome of each
chosen option, by trials since that option was last chosen (lag 1 = chosen on the previous trial;
lags >= 8 pooled). It is computed on each subject's *real* choices and outcomes (no simulation of
choices), for 500 posterior draws of the main fit:

* controls and patients with their fitted parameters;
* patients with d_sigma's patient - control difference removed, everything else unchanged.

Per draw: per-subject mean K per lag bin, then the group mean. Effect of lower d_sigma =
patients fitted / patients without it (1 / ratio = how many outcomes are needed for the same total update).

Writes ``$FEP_RESULTS/model/ppc/learning_rate.{csv,png}``.

Usage::

    fep-patient ppc-learning-rate
"""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

import jax
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ...groups import CONTROLS, GROUP_LABELS, PATIENTS
from ...model.fep_kalman import run_task
from ...plotting import GROUP_COLOURS, TASK_LABELS, despine, save_figure, set_lag_ticks
from ...utils import configure_logging, ensure_dir
from ..paths import StudyPaths
from .common import DEFAULT_FIT, DEFAULT_N_DRAWS, DEFAULT_SEED, SIM_GROUPS, load_task_posteriors, summarise_draws
from .metrics import DEFAULT_MAX_LAG, lag_of_choice, mean_by_lag

log = logging.getLogger(__name__)

SUMMARY_COLUMNS = [
    "task", "lag", "n_trials_patients", "controls", "patients", "patients_no_dsigma",
    "ratio_patients_vs_no_dsigma", "ratio_patients_vs_no_dsigma_lo", "ratio_patients_vs_no_dsigma_hi",
    "ratio_patients_vs_controls", "ratio_patients_vs_controls_lo", "ratio_patients_vs_controls_hi",
]  # fmt: skip


def gains_by_lag(tp, draws: np.ndarray, lag: np.ndarray, max_lag: int) -> dict[str, np.ndarray]:
    d, patient = tp.data, tp.is_patient
    gain_fn = jax.jit(lambda p: run_task(p, d)["kalman_gain"])
    res = {k: [] for k in SIM_GROUPS}
    for i in draws:
        p = tp.params(i)
        g = mean_by_lag(np.asarray(gain_fn(p)), lag, max_lag)
        gc = mean_by_lag(np.asarray(gain_fn(tp.params_without_dsigma_effect(p, i))), lag, max_lag)
        res["controls"].append(np.nanmean(g[~patient], 0))
        res["patients"].append(np.nanmean(g[patient], 0))
        res["patients_no_dsigma"].append(np.nanmean(gc[patient], 0))
    return {k: np.array(v) for k, v in res.items()}


def tabulate(task: str, res: dict[str, np.ndarray], lag: np.ndarray, patient: np.ndarray, max_lag: int) -> list[dict]:
    series = {
        "controls": res["controls"],
        "patients": res["patients"],
        "patients_no_dsigma": res["patients_no_dsigma"],
        "ratio_patients_vs_no_dsigma": res["patients"] / res["patients_no_dsigma"],
        "ratio_patients_vs_controls": res["patients"] / res["controls"],
    }
    summaries = {name: summarise_draws(x) for name, x in series.items()}
    rows = []
    for k in range(max_lag):
        row = {
            "task": task,
            "lag": k + 1,
            "n_trials_patients": int(np.sum(lag[patient] == k + 1)),
            "n_trials_controls": int(np.sum(lag[~patient] == k + 1)),
        }
        for name, (m, lo, hi) in summaries.items():
            row.update({name: m[k], f"{name}_lo": lo[k], f"{name}_hi": hi[k]})
        rows.append(row)
    return rows


def plot(tab: pd.DataFrame, tasks: Sequence[str], max_lag: int) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    styles = (
        (CONTROLS, GROUP_COLOURS[CONTROLS], "-", GROUP_LABELS[CONTROLS]),
        (PATIENTS, GROUP_COLOURS[PATIENTS], "-", GROUP_LABELS[PATIENTS]),
        ("patients_no_dsigma", GROUP_COLOURS[PATIENTS], "--", f"{GROUP_LABELS[PATIENTS]}, d$_σ$ at control value"),
    )
    for ax, task in zip(axes, tasks):
        x = tab[tab.task == task]
        for name, colour, ls, label in styles:
            ax.fill_between(x.lag, x[f"{name}_lo"], x[f"{name}_hi"], color=colour, alpha=0.15, lw=0)
            ax.plot(x.lag, x[name], color=colour, ls=ls, lw=1.6, label=label)
        set_lag_ticks(ax, max_lag)
        ax.set_xlabel("Trials since the chosen option was last chosen")
        ax.set_title(TASK_LABELS[task], fontsize=11)
        despine(ax)
    axes[0].set_ylabel("Learning rate on the outcome (Kalman gain)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(
        0.5,
        -0.02,
        "Model learning rate on each subject's real choices and outcomes; posterior median and 95% "
        "interval of the group mean over posterior draws.",
        ha="center",
        fontsize=9,
    )
    plt.tight_layout()
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", default=DEFAULT_FIT)
    ap.add_argument("--draws", type=int, default=DEFAULT_N_DRAWS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--max-lag", type=int, default=DEFAULT_MAX_LAG)
    args = ap.parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()
    out = ensure_dir(paths.ppc)

    rng = np.random.default_rng(args.seed)
    rows = []
    posteriors = load_task_posteriors(paths, args.fit)
    for task, tp in posteriors.items():
        lag = lag_of_choice(np.asarray(tp.data["choices"]), np.asarray(tp.data["is_valid"]), tp.n_options, args.max_lag)
        draws = rng.choice(tp.n_draws, args.draws, replace=False)
        rows += tabulate(task, gains_by_lag(tp, draws, lag, args.max_lag), lag, tp.is_patient, args.max_lag)
        log.info("done %s", task)

    tab = pd.DataFrame(rows)
    tab.to_csv(out / "learning_rate.csv", index=False)
    save_figure(plot(tab, list(posteriors), args.max_lag), out / "learning_rate", dpi=200)
    log.info("\n%s", tab[SUMMARY_COLUMNS].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
