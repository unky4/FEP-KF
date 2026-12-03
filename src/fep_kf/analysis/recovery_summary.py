"""Summarise the parameter recovery (``fep-kf recover``): Supplementary Table 3 and Figure 3.

Subject level, per parameter, true vs recovered (posterior median) values pooled over datasets:
Pearson r over both task versions with its p-value and recovery band (excellent r >= 0.75, good
0.55-0.75, weak < 0.55), r within each version, and % of true values inside the 50% and 95% HDI.
Group level: for each patient - control difference (b_patients), the mean true and recovered value and the
number of datasets whose 95% HDI contains the true value. All on the unconstrained scale.

Writes to ``$FEP_RESULTS/model/recovery/``: ``<source_fit>_summary.txt``,
``<source_fit>_subjects.csv`` (the subject-level table) and ``<source_fit>_subjects.{png,pdf}``
(Supplementary Figure 3).

Usage::

    fep-kf recovery-summary
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from ..model.parameters import PARAMS, SYMBOLS
from ..paths import Paths
from ..plotting import TASK_LABELS, despine, save_figure
from ..utils import configure_logging, read_json, write_text

log = logging.getLogger(__name__)

#: One colour per task, in the order of the fit.
TASK_COLOURS = ("tab:blue", "tab:orange", "tab:green", "tab:purple")
#: Lower bounds of the recovery bands for r.
BANDS = ((0.75, "excellent"), (0.55, "good"), (-np.inf, "weak"))


def band(r: float) -> str:
    return next(label for lo, label in BANDS if r >= lo)


def correlation(x: pd.DataFrame) -> pd.Series:
    """Pearson r (and two-sided p) of recovered on true values."""
    res = stats.pearsonr(x["true"], x["median"])
    return pd.Series({"r": res.statistic, "p": res.pvalue})


def load_datasets(root: Path) -> tuple[list[Path], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dirs = [d for d in sorted(root.glob("dataset_*")) if (d / "diagnostics.json").exists()]
    if not dirs:
        raise FileNotFoundError(f"no finished recovery datasets in {root}")
    subj = pd.concat([pd.read_csv(d / "subjects.csv").assign(dataset=d.name) for d in dirs])
    grp = pd.concat([pd.read_csv(d / "group.csv").assign(dataset=d.name) for d in dirs])
    diag = pd.DataFrame([read_json(d / "diagnostics.json") for d in dirs])
    return dirs, subj, grp, diag


def subject_table(subj: pd.DataFrame) -> pd.DataFrame:
    """One row per parameter (in model order): r, p, band, r per version, HDI coverage."""
    rows = []
    for name in [p for p in PARAMS if p in set(subj["parameter"])]:
        x = subj[subj["parameter"] == name]
        c = correlation(x)
        row = {"parameter": name, "symbol": SYMBOLS[name], "r": c["r"], "p": c["p"], "band": band(c["r"])}
        for t in x["task"].unique():
            if (x["task"] == t).sum() > 2:
                row[f"r_{t}"] = correlation(x[x["task"] == t])["r"]
        row["in_50HDI_%"] = 100 * x["in_hdi50"].mean()
        row["in_95HDI_%"] = 100 * x["in_hdi95"].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("parameter")


def group_table(grp: pd.DataFrame) -> pd.DataFrame:
    g = (
        grp[grp["site"].str.endswith("_b_patients")]
        .groupby("site", sort=False)
        .agg(
            true_mean=("true", "mean"),
            recovered_mean=("median", "mean"),
            true_in_95HDI=("in_hdi95", "sum"),
            datasets=("in_hdi95", "size"),
        )
    )
    order = [f"{n}_b_patients" for n in PARAMS if f"{n}_b_patients" in g.index]
    g = g.loc[order]
    g.index = [SYMBOLS[i.removesuffix("_b_patients")] for i in g.index]
    return g


def summarise(name: str, n: int, subj_tab: pd.DataFrame, grp_tab: pd.DataFrame, diag: pd.DataFrame) -> str:
    shown = subj_tab.set_index("symbol").copy()
    shown["p"] = shown["p"].map(lambda p: f"{p:.1e}")
    return "\n".join(
        [
            f'Parameter recovery of the joint fit "{name}": {n} datasets',
            f"Divergences: total {int(diag.divergences.sum())}, datasets with any "
            f"{int((diag.divergences > 0).sum())}; max R-hat {diag.max_rhat.max():.3f}; "
            f"minutes per fit {diag.minutes.median():.0f}",
            "",
            "Subject level (unconstrained scale; true vs posterior median, pooled over datasets):",
            shown.round(2).to_string(),
            "",
            "Group level patient - control difference (b_patients):",
            grp_tab.round(2).to_string(),
        ]
    )


def central_range(values: np.ndarray, coverage: float = 0.99, pad: float = 0.05) -> tuple[float, float]:
    """Axis limits showing the central ``coverage`` of ``values``, padded by ``pad`` of the range."""
    lo, hi = np.percentile(values, [50 * (1 - coverage), 100 - 50 * (1 - coverage)])
    margin = pad * (hi - lo)
    return lo - margin, hi + margin


def plot(subj: pd.DataFrame, subj_tab: pd.DataFrame) -> plt.Figure:
    """Supplementary Figure 3: true vs recovered values, one panel per parameter."""
    names = list(subj_tab.index)
    ncols = 5
    nrows = int(np.ceil(len(names) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows), constrained_layout=True, squeeze=False)
    for ax, name in zip(axs.ravel(), names):
        x = subj[subj["parameter"] == name]
        for t, colour in zip(subj["task"].unique(), TASK_COLOURS):
            xt = x[x["task"] == t]
            if len(xt):
                ax.scatter(xt["true"], xt["median"], s=6, alpha=0.4, c=colour, lw=0, label=TASK_LABELS.get(t, t))
        xlim, ylim = central_range(x["true"].to_numpy()), central_range(x["median"].to_numpy())
        fit = stats.linregress(x["true"], x["median"])
        xs = np.array(xlim)
        ax.plot(xs, fit.intercept + fit.slope * xs, c="red", lw=1.5)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        row = subj_tab.loc[name]
        p_text = "p < 0.001" if row["p"] < 0.001 else f"p = {row['p']:.3f}"
        ax.text(
            0.04, 0.96, f"r = {row['r']:.2f} ({row['band']})\n{p_text}", transform=ax.transAxes, va="top", fontsize=9
        )
        ax.set_title(f"{PARAMS[name].label}, {PARAMS[name].latex}", fontsize=10)
        ax.set_xlabel("True")
        ax.set_ylabel("Recovered (posterior median)")
        despine(ax)
    for ax in axs.ravel()[len(names) :]:
        ax.set_visible(False)
    axs[0, 0].legend(loc="lower right", fontsize=8, markerscale=2, frameon=False)
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-fit", default="main")
    args = ap.parse_args(argv)
    configure_logging()
    root = Paths.from_env().recovery

    dirs, subj, grp, diag = load_datasets(root / args.source_fit)
    subj_tab, grp_tab = subject_table(subj), group_table(grp)
    subj_tab.to_csv(root / f"{args.source_fit}_subjects.csv")
    text = summarise(args.source_fit, len(dirs), subj_tab, grp_tab, diag)
    write_text(text, root / f"{args.source_fit}_summary.txt")
    log.info("\n%s", text)
    save_figure(plot(subj, subj_tab), root / f"{args.source_fit}_subjects", formats=("png", "pdf"), dpi=300)


if __name__ == "__main__":
    main()
