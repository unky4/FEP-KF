"""Choice check of the d_sigma finding: return curves (pre-specified; figure only, no test).

Model-free measure: the probability of choosing an option as a function of the number of trials
since it was last chosen (lag 1 = chosen on the previous trial; lags >= 8 pooled), valid trials
only. Lower d_sigma (less uncertainty growth for unchosen options) predicts fewer returns to
options left unchosen for a while, i.e. a lower curve at longer lags in patients.

* Real data: per-subject curve, then group mean +- SEM.
* Simulated: for each of 500 posterior draws of the main fit, each subject's parameters simulate
  choices on the subject's own reward sequence and valid-trial mask; group mean per draw; median
  and 95% band over draws.
* d_sigma alone (counterfactual): the same simulation for patients with d_sigma's patient - control
  difference removed, all else unchanged, same random numbers. The gap between the fitted and the
  counterfactual curve is what lower d_sigma alone does to behaviour.

Writes ``$FEP_RESULTS/model/ppc/return_curve.{csv,png}``.

Usage::

    fep-patient ppc-return-curve
"""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

import jax
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ...groups import GROUP_LABELS, PATIENTS
from ...model.fep_kalman import run_task
from ...plotting import GROUP_COLOURS, TASK_LABELS, despine, save_figure, set_lag_ticks
from ...utils import configure_logging, ensure_dir
from ..paths import StudyPaths
from .common import DEFAULT_FIT, DEFAULT_N_DRAWS, DEFAULT_SEED, SIM_GROUPS, load_task_posteriors, sem
from .metrics import DEFAULT_MAX_LAG, lag_curves

log = logging.getLogger(__name__)


def simulate(tp, draws: np.ndarray, max_lag: int) -> dict[str, np.ndarray]:
    """Group-mean simulated curves per draw: ``{group: (n_draws, max_lag)}``."""
    d, valid, patient = tp.data, np.asarray(tp.data["is_valid"]), tp.is_patient
    sim_fn = jax.jit(lambda p, key: run_task(p, d, key)["choice"])
    sims = {g: [] for g in SIM_GROUPS}
    for i in draws:
        p = tp.params(i)
        key = jax.random.PRNGKey(int(i))
        curves = lag_curves(np.asarray(sim_fn(p, key)), valid, tp.n_options, max_lag)
        curves_cf = lag_curves(
            np.asarray(sim_fn(tp.params_without_dsigma_effect(p, i), key)), valid, tp.n_options, max_lag
        )
        sims["patients"].append(np.nanmean(curves[patient], 0))
        sims["controls"].append(np.nanmean(curves[~patient], 0))
        sims["patients_no_dsigma"].append(np.nanmean(curves_cf[patient], 0))
    return {g: np.array(v) for g, v in sims.items()}


def tabulate(task: str, real: np.ndarray, sims: dict[str, np.ndarray], patient: np.ndarray, max_lag: int) -> list[dict]:
    rows = []
    for g, mask in (("controls", ~patient), ("patients", patient), ("patients_no_dsigma", patient)):
        r, s = real[mask], sims[g]
        for lag in range(max_lag):
            row = {
                "task": task,
                "group": g,
                "lag": lag + 1,
                "real_mean": np.nanmean(r[:, lag]),
                "real_sem": sem(r[:, lag]),
                "n_subjects": int(np.sum(~np.isnan(r[:, lag]))),
                "sim_median": np.nanmedian(s[:, lag]),
                "sim_lo": np.nanpercentile(s[:, lag], 2.5),
                "sim_hi": np.nanpercentile(s[:, lag], 97.5),
            }
            if g == "patients_no_dsigma":  # effect of lower d_sigma = patients fitted - patients without it
                e = sims["patients"][:, lag] - s[:, lag]
                row.update(
                    real_mean=np.nan,
                    real_sem=np.nan,
                    dsigma_effect_median=np.nanmedian(e),
                    dsigma_effect_lo=np.nanpercentile(e, 2.5),
                    dsigma_effect_hi=np.nanpercentile(e, 97.5),
                )
            rows.append(row)
    return rows


def plot(tab: pd.DataFrame, tasks: Sequence[str], max_lag: int) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, task in zip(axes, tasks):
        for g in ("controls", "patients"):
            x = tab[(tab.task == task) & (tab.group == g)]
            ax.fill_between(x.lag, x.sim_lo, x.sim_hi, color=GROUP_COLOURS[g], alpha=0.18, lw=0)
            ax.plot(x.lag, x.sim_median, color=GROUP_COLOURS[g], lw=1.5)
            ax.errorbar(
                x.lag,
                x.real_mean,
                yerr=x.real_sem,
                fmt="o",
                color=GROUP_COLOURS[g],
                ms=5,
                capsize=2,
                label=GROUP_LABELS[g],
            )
        x = tab[(tab.task == task) & (tab.group == "patients_no_dsigma")]
        ax.plot(
            x.lag,
            x.sim_median,
            color=GROUP_COLOURS[PATIENTS],
            lw=1.5,
            ls="--",
            label=f"{GROUP_LABELS[PATIENTS]}, d$_σ$ at control value",
        )
        set_lag_ticks(ax, max_lag)
        ax.set_xlabel("Trials since the option was last chosen")
        ax.set_title(TASK_LABELS[task], fontsize=11)
        despine(ax)
    axes[0].set_ylabel("Probability of choosing the option")
    axes[0].legend(frameon=False)
    fig.text(
        0.5,
        -0.02,
        "Points: real data, group mean ± SEM. Lines and bands: combined model, posterior median and 95% "
        "interval of the group mean over posterior draws. Dashed: patients simulated with d$_σ$ set to the "
        "control value, all else unchanged.",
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
        real = lag_curves(np.asarray(tp.data["choices"]), np.asarray(tp.data["is_valid"]), tp.n_options, args.max_lag)
        draws = rng.choice(tp.n_draws, args.draws, replace=False)
        rows += tabulate(task, real, simulate(tp, draws, args.max_lag), tp.is_patient, args.max_lag)
        log.info("done %s", task)

    tab = pd.DataFrame(rows)
    tab.to_csv(out / "return_curve.csv", index=False)
    save_figure(plot(tab, list(posteriors), args.max_lag), out / "return_curve", dpi=200)
    log.info("\n%s", tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
