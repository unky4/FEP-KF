"""Reaction-time check of the d_sigma finding (figure and descriptive numbers only).

In the model, uncertainty enters the RT distribution through the epistemic term (shape
``lambda = gamma_lambda * (1 + gamma_e * sum P G_e)``, with G_e larger for options left unchosen
longer), so d_sigma should act on RT spread when options have been neglected for a while.

Model-free measure, per trial: *staleness* = trials since the most-neglected option was last chosen,
binned into task-specific quartiles of the real data. Per subject and bin: median RT and RT
interquartile range. Real data: group mean +- SEM. Simulated (main fit, 500 posterior draws): group
mean per draw, median and 95% band. d_sigma alone: patients re-simulated with d_sigma's patient - control
difference removed, same random numbers; effect = patients fitted - patients without it.

Writes ``$FEP_RESULTS/model/ppc/rt_check.{csv,png}``.

Usage::

    fep-patient ppc-rt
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
from ...plotting import GROUP_COLOURS, TASK_LABELS, despine, save_figure
from ...utils import configure_logging, ensure_dir
from ..paths import StudyPaths
from .common import DEFAULT_FIT, DEFAULT_N_DRAWS, DEFAULT_SEED, SIM_GROUPS, load_task_posteriors, sem
from .metrics import DEFAULT_N_BINS, rt_by_bin, staleness, staleness_edges

log = logging.getLogger(__name__)

STATS = ("median_rt", "iqr_rt")


def simulate(tp, draws: np.ndarray, edges: np.ndarray) -> dict[str, np.ndarray]:
    """Group means per draw: ``{group: (n_draws, 2 stats, n_bins)}``."""
    d, valid, patient = tp.data, np.asarray(tp.data["is_valid"]), tp.is_patient
    sim_fn = jax.jit(lambda p, key: run_task(p, d, key))

    def binned(o):
        return rt_by_bin(np.asarray(o["rt"]), staleness(np.asarray(o["choice"]), valid, tp.n_options), edges)

    sims = {g: [] for g in SIM_GROUPS}
    for i in draws:
        p = tp.params(i)
        key = jax.random.PRNGKey(int(i))
        r = binned(sim_fn(p, key))
        rc = binned(sim_fn(tp.params_without_dsigma_effect(p, i), key))
        sims["controls"].append([np.nanmean(x[~patient], 0) for x in r])
        sims["patients"].append([np.nanmean(x[patient], 0) for x in r])
        sims["patients_no_dsigma"].append([np.nanmean(x[patient], 0) for x in rc])
    return {g: np.array(v) for g, v in sims.items()}


def tabulate(task: str, real, sims, patient: np.ndarray, edges: np.ndarray) -> list[dict]:
    rows = []
    for g, mask in (("controls", ~patient), ("patients", patient), ("patients_no_dsigma", patient)):
        s = sims[g]
        for j, stat in enumerate(STATS):
            for k in range(len(edges) - 1):
                x = real[j][mask][:, k]
                is_real = g != "patients_no_dsigma"
                row = {
                    "task": task,
                    "stat": stat,
                    "group": g,
                    "bin": k + 1,
                    "staleness": f"{edges[k]:.0f}-{edges[k + 1]:.0f}",
                    "real_mean": np.nanmean(x) if is_real else np.nan,
                    "real_sem": sem(x) if is_real else np.nan,
                    "sim_median": np.nanmedian(s[:, j, k]),
                    "sim_lo": np.nanpercentile(s[:, j, k], 2.5),
                    "sim_hi": np.nanpercentile(s[:, j, k], 97.5),
                }
                if not is_real:
                    e = sims["patients"][:, j, k] - s[:, j, k]
                    row.update(
                        dsigma_effect_median=np.nanmedian(e),
                        dsigma_effect_lo=np.nanpercentile(e, 2.5),
                        dsigma_effect_hi=np.nanpercentile(e, 97.5),
                    )
                rows.append(row)
    return rows


def plot(tab: pd.DataFrame, tasks: Sequence[str]) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for c, task in enumerate(tasks):
        for r, stat in enumerate(STATS):
            ax = axes[r, c]
            for g in ("controls", "patients"):
                x = tab[(tab.task == task) & (tab.stat == stat) & (tab.group == g)]
                ax.fill_between(x.bin, x.sim_lo, x.sim_hi, color=GROUP_COLOURS[g], alpha=0.18, lw=0)
                ax.plot(x.bin, x.sim_median, color=GROUP_COLOURS[g], lw=1.5)
                ax.errorbar(
                    x.bin,
                    x.real_mean,
                    yerr=x.real_sem,
                    fmt="o",
                    color=GROUP_COLOURS[g],
                    ms=5,
                    capsize=2,
                    label=GROUP_LABELS[g],
                )
            x = tab[(tab.task == task) & (tab.stat == stat) & (tab.group == "patients_no_dsigma")]
            ax.plot(
                x.bin,
                x.sim_median,
                color=GROUP_COLOURS[PATIENTS],
                lw=1.5,
                ls="--",
                label=f"{GROUP_LABELS[PATIENTS]}, d$_σ$ at control value",
            )
            ax.set_xticks(x.bin, x.staleness)
            ax.set_xlabel("Trials since the most-neglected option was chosen")
            ax.set_ylabel("Median RT (s)" if stat == "median_rt" else "RT interquartile range (s)")
            if r == 0:
                ax.set_title(TASK_LABELS[task], fontsize=11)
            despine(ax)
    axes[0, 0].legend(frameon=False, fontsize=8)
    plt.tight_layout()
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", default=DEFAULT_FIT)
    ap.add_argument("--draws", type=int, default=DEFAULT_N_DRAWS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--bins", type=int, default=DEFAULT_N_BINS)
    args = ap.parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()
    out = ensure_dir(paths.ppc)

    rng = np.random.default_rng(args.seed)
    rows = []
    posteriors = load_task_posteriors(paths, args.fit)
    for task, tp in posteriors.items():
        d = tp.data
        valid = np.asarray(d["is_valid"])
        stale = staleness(np.asarray(d["choices"]), valid, tp.n_options)
        edges = staleness_edges(stale, args.bins)
        real = rt_by_bin(np.asarray(d["reaction_times"]), stale, edges)
        draws = rng.choice(tp.n_draws, args.draws, replace=False)
        rows += tabulate(task, real, simulate(tp, draws, edges), tp.is_patient, edges)
        log.info("done %s, staleness bin edges %s", task, edges)

    tab = pd.DataFrame(rows)
    tab.to_csv(out / "rt_check.csv", index=False)
    save_figure(plot(tab, list(posteriors)), out / "rt_check", dpi=200)
    log.info("\n%s", tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
