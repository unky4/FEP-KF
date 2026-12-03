"""Correlation of a fitted parameter with a clinical score (partial Spearman).

Each participant's posterior median of ``--parameter`` (default: uncertainty growth, d_sigma)
is correlated with ``--score``. Both are ranked; with two task versions, task version is a
covariate (this also absorbs scale differences between versions); further scores can be
controlled for with ``--control``. The rank residuals are correlated and tested with a t-test
(df = n - 2 - number of covariates). Zero-order Spearman correlations within each task are also
reported.

``--versus B`` tests specificity: the correlation with ``--score`` controlling for B, the
correlation with B controlling for ``--score``, and a bootstrap interval of their difference.

Score tables: see :mod:`fep_kf.clinical.scores`.

Writes ``$FEP_RESULTS/clinical/correlation_<parameter>_<score>[_vs_<B>].csv`` (results) and
``..._data.csv`` (the values analysed).

Usage::

    fep-kf clinical-correlation --scores scores.csv --score "PANSS positive"
    fep-kf clinical-correlation --scores scores.csv --score P1 --versus P3
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..groups import PATIENTS
from ..model.parameters import D_SIGMA
from ..paths import Paths
from ..stats import partial_corr_test, partial_spearman
from ..utils import configure_logging, ensure_dir
from .scores import GROUP_CHOICES, attach_score, parameter_values, read_score_tables, select_group, slug, task_dummies

log = logging.getLogger(__name__)

N_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0


def partial(df: pd.DataFrame, parameter: str, score: str, controls: Sequence[str]) -> float:
    """Partial Spearman of parameter and score, controlling for ``controls`` and task version."""
    covariates = [df[c].to_numpy() for c in controls] + task_dummies(df)
    return partial_spearman(df[parameter].to_numpy(), df[score].to_numpy(), covariates)


def n_covariates(df: pd.DataFrame, controls: Sequence[str]) -> int:
    return len(controls) + len(task_dummies(df))


def bootstrap_difference(
    df: pd.DataFrame, parameter: str, a: str, b: str, controls: Sequence[str], n_boot: int, seed: int
) -> np.ndarray:
    """Bootstrap distribution of partial(a | b) - partial(b | a), resampling participants."""
    rng = np.random.default_rng(seed)
    n = len(df)
    diff = []
    for _ in range(n_boot):
        s = df.iloc[rng.integers(0, n, n)]
        try:
            d = partial(s, parameter, a, [b, *controls]) - partial(s, parameter, b, [a, *controls])
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(d):
            diff.append(d)
    return np.array(diff)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", nargs="+", type=Path, required=True, help="score table(s), CSV")
    ap.add_argument("--score", required=True, help="score to correlate (column name)")
    ap.add_argument("--versus", help="second score: specificity test (each controlling for the other)")
    ap.add_argument("--control", nargs="*", default=[], help="further scores to control for")
    ap.add_argument("--parameter", default=D_SIGMA, help=f"model parameter (default: {D_SIGMA})")
    ap.add_argument("--group", choices=GROUP_CHOICES, default=PATIENTS, help="participants included")
    ap.add_argument("--fit", default="main")
    ap.add_argument("--n-boot", type=int, default=N_BOOTSTRAP)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    configure_logging()
    paths = Paths.from_env()
    tables = read_score_tables(args.scores)
    scores = [args.score, *([args.versus] if args.versus else []), *args.control]

    df = select_group(parameter_values(paths, args.fit, args.parameter), args.group)
    for s in scores:
        df = attach_score(df, tables, s)
    missing = df[scores].isna().any(axis=1)
    if missing.any():
        log.info("left out (missing %s): %d participants", " / ".join(scores), int(missing.sum()))
    df = df[~missing]
    n, k = len(df), n_covariates(df, args.control)
    per_task = ", ".join(f"{t} {m}" for t, m in df["task"].value_counts(sort=False).items())
    log.info("%s: n = %d (%s)", args.group, n, per_task)

    rows = []

    def add(analysis: str, r: float, covs: int, task: str = "all", n_rows: int = n) -> None:
        t, dof, p = partial_corr_test(r, n_rows, covs)
        rows.append(dict(analysis=analysis, task=task, n=n_rows, rho=r, t=t, dof=dof, p=p))
        log.info("%s [%s]: rho = %+.3f, t(%d) = %+.2f, p = %.4f, n = %d", analysis, task, r, dof, t, p, n_rows)

    controls_text = "".join(f" | {c}" for c in args.control)
    if args.versus:
        a, b = args.score, args.versus
        log.info("%s vs %s: Spearman rho = %+.2f", a, b, stats.spearmanr(df[a], df[b])[0])
        ra = partial(df, args.parameter, a, [b, *args.control])
        rb = partial(df, args.parameter, b, [a, *args.control])
        add(f"{args.parameter} ~ {a} | {b}{controls_text}", ra, k + 1)
        add(f"{args.parameter} ~ {b} | {a}{controls_text}", rb, k + 1)
        diff = bootstrap_difference(df, args.parameter, a, b, args.control, args.n_boot, BOOTSTRAP_SEED)
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(dict(analysis="difference (first - second)", task="all", n=n, rho=ra - rb, lo95=lo, hi95=hi))
        log.info("difference = %+.3f, bootstrap 95%% interval [%+.3f, %+.3f] (n = %d)", ra - rb, lo, hi, len(diff))
    else:
        add(f"{args.parameter} ~ {args.score}{controls_text}", partial(df, args.parameter, args.score, args.control), k)

    if df["task"].nunique() > 1:
        for task, g in df.groupby("task", sort=False):
            for s in [args.score, *([args.versus] if args.versus else [])]:
                rho, p = stats.spearmanr(g[args.parameter], g[s])
                rows.append(dict(analysis=f"{args.parameter} ~ {s} (zero-order)", task=task, n=len(g), rho=rho, p=p))
                log.info("zero-order Spearman within %s: %s rho = %+.3f, p = %.4f, n = %d", task, s, rho, p, len(g))

    out = ensure_dir(paths.clinical) / f"correlation_{args.parameter}_{slug(args.score)}"
    if args.versus:
        out = out.with_name(f"{out.name}_vs_{slug(args.versus)}")
    pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False)
    df.to_csv(out.with_name(out.name + "_data.csv"), index=False)


if __name__ == "__main__":
    main()
