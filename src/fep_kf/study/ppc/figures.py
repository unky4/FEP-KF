"""Supplementary Figures 1 (choices) and 2 (reaction times), as published.

Replotted from the outputs of ``ppc-return-curve``, ``ppc-rt`` and ``ppc-rt-within``.
Error bars: Fig. 1, 95% CI of the real group mean (t-based, n = subjects with a value at that lag),
to match the 95% bands of the simulated group mean; Fig. 2, within-participant (Cousineau-Morey)
95% CI.

Writes ``$FEP_RESULTS/model/ppc/Supplementary_Figure_{1_choices,2_reaction_times}.{png,tif}``.

Usage::

    fep-patient ppc-figures
"""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

from ...groups import GROUP_LABELS, PATIENTS
from ...plotting import GROUP_COLOURS, PUBLICATION_FONTS, TASK_LABELS, despine, save_figure, set_lag_ticks
from ...utils import configure_logging
from ..paths import StudyPaths

log = logging.getLogger(__name__)

COUNTERFACTUAL_LABEL = f"{GROUP_LABELS[PATIENTS]}, uncertainty growth at control value"
PANEL_LETTER = dict(fontsize=14, fontweight="bold", family="Times New Roman")
FORMATS = ("png", "tif")
DPI = 300


def panel(ax: plt.Axes, x: pd.DataFrame, xcol: str) -> None:
    for g in ("controls", "patients"):
        s = x[x.group == g]
        ax.fill_between(s[xcol], s.sim_lo, s.sim_hi, color=GROUP_COLOURS[g], alpha=0.18, lw=0)
        ax.plot(s[xcol], s.sim_median, color=GROUP_COLOURS[g], lw=1.5)
        ax.errorbar(
            s[xcol],
            s.real_mean,
            yerr=s.real_ci,
            fmt="o",
            color=GROUP_COLOURS[g],
            ms=4.5,
            capsize=2,
            label=GROUP_LABELS[g],
        )
    s = x[x.group == "patients_no_dsigma"]
    ax.plot(s[xcol], s.sim_median, color=GROUP_COLOURS[PATIENTS], lw=1.5, ls="--", label=COUNTERFACTUAL_LABEL)
    despine(ax)


def figure_choices(rc: pd.DataFrame) -> plt.Figure:
    rc = rc.assign(real_ci=rc.real_sem * stats.t.ppf(0.975, rc.n_subjects - 1))
    max_lag = int(rc.lag.max())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (ax, task) in enumerate(zip(axes, TASK_LABELS)):
        panel(ax, rc[rc.task == task], "lag")
        set_lag_ticks(ax, max_lag)
        ax.set_xlabel("Trials since the option was last chosen")
        ax.set_title(TASK_LABELS[task], fontsize=11)
        ax.text(-0.12, 1.04, "AB"[i], transform=ax.transAxes, **PANEL_LETTER)
    axes[0].set_ylabel("Probability of choosing the option")
    axes[0].legend(frameon=False, fontsize=9)
    plt.tight_layout()
    return fig


def figure_rts(rt: pd.DataFrame, within: pd.DataFrame) -> plt.Figure:
    keys = ["task", "stat", "group", "bin"]
    w = within[keys + ["real_mean", "ci_within"]].rename(columns={"real_mean": "check_mean", "ci_within": "real_ci"})
    rt = rt.merge(w, how="left", on=keys)
    ok = rt.check_mean.notna()
    if (rt.real_mean[ok] - rt.check_mean[ok]).abs().max() > 1e-9:
        raise ValueError("rt_check.csv and rt_within_ci.csv disagree on the real-data means")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    ylabels = (("median_rt", "Median reaction time (s)"), ("iqr_rt", "Reaction-time interquartile range (s)"))
    for c, task in enumerate(TASK_LABELS):
        for r, (stat, ylabel) in enumerate(ylabels):
            ax = axes[r, c]
            x = rt[(rt.task == task) & (rt.stat == stat)]
            panel(ax, x, "bin")
            ticks = x[x.group == "controls"].sort_values("bin")
            ax.set_xticks(ticks.bin, [s.replace("-", "–") for s in ticks.staleness])
            ax.set_xlabel("Trials since the least recently chosen option was chosen")
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == 0:
                ax.set_title(TASK_LABELS[task], fontsize=11)
            ax.text(-0.14, 1.04, "ABCD"[2 * r + c], transform=ax.transAxes, **PANEL_LETTER)
    plt.tight_layout()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=9)
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()
    d = paths.ppc
    plt.rcParams["font.family"] = PUBLICATION_FONTS

    fig = figure_choices(pd.read_csv(d / "return_curve.csv"))
    save_figure(fig, d / "Supplementary_Figure_1_choices", FORMATS, dpi=DPI, facecolor="white")
    fig = figure_rts(pd.read_csv(d / "rt_check.csv"), pd.read_csv(d / "rt_within_ci.csv"))
    save_figure(fig, d / "Supplementary_Figure_2_reaction_times", FORMATS, dpi=DPI, facecolor="white")
    log.info("Saved supplementary figures to %s", d)


if __name__ == "__main__":
    main()
