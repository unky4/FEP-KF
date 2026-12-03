"""Does a group difference in a fitted parameter survive adjusting for a covariate (e.g. age)?

For one task of a fit, each participant's posterior median of ``--parameter`` (default d_sigma)
is regressed on group (OLS), and on group + ``--covariate``, for the participants with a value
of the covariate. Also reported: the covariate's group means, its Spearman correlation with the
parameter within each group, and the covariate-adjusted group coefficient over all posterior
draws (median, 95% interval).

Score tables: see :mod:`fep_kf.clinical.scores`.

Writes ``$FEP_RESULTS/clinical/covariate_<parameter>_<covariate>_<task>.csv``.

Usage::

    fep-kf covariate-check --scores scores.csv --covariate Age --task bandit
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import arviz as az
import numpy as np
import pandas as pd
from scipy import stats

from ..data import fit_data, is_patient
from ..groups import CONTROLS, PATIENTS
from ..model.parameters import D_SIGMA, PARAMS
from ..paths import Paths
from ..stats import ols
from ..utils import configure_logging, ensure_dir
from .scores import attach_score, read_score_tables, slug

log = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", nargs="+", type=Path, required=True, help="score table(s), CSV")
    ap.add_argument("--covariate", required=True, help="covariate (column name), e.g. Age")
    ap.add_argument("--parameter", default=D_SIGMA, help=f"model parameter (default: {D_SIGMA})")
    ap.add_argument("--task", help="task of the fit (required if the fit has several)")
    ap.add_argument("--fit", default="main")
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    configure_logging()
    paths = Paths.from_env()
    if args.parameter not in PARAMS:
        raise SystemExit(f"unknown parameter {args.parameter!r}; choose from {list(PARAMS)}")
    data = fit_data(paths, args.fit)
    task = args.task or (next(iter(data)) if len(data) == 1 else None)
    if task not in data:
        raise SystemExit(f"--task: choose one of {list(data)}")
    d = data[task]
    cov = args.covariate

    posterior = az.from_netcdf(str(paths.fit_dir(args.fit) / "fit.nc")).posterior
    draws = posterior[f"{args.parameter}_{task}"].values.reshape(-1, len(d["ids"]))
    df = pd.DataFrame(
        {
            "task": task,
            "ID": [str(i) for i in d["ids"]],
            "patient": is_patient(d).astype(int),
            "value": np.median(draws, axis=0),
        }
    )
    df = attach_score(df, read_score_tables(args.scores), cov)
    keep = df[cov].notna().to_numpy()
    n_con, n_pat = ((df.patient == 0) & keep).sum(), ((df.patient == 1) & keep).sum()
    log.info(
        "%s participants %d; with %s %d (%s %d, %s %d)",
        task,
        len(df),
        cov,
        keep.sum(),
        CONTROLS,
        n_con,
        PATIENTS,
        n_pat,
    )
    if (~keep).any():
        log.info("no %s: %s", cov, ", ".join(df.ID[~keep]))
    df = df[keep]

    means = df.groupby("patient")[cov].mean()
    log.info("mean %s: %s %.1f, %s %.1f", cov, CONTROLS, means.get(0, np.nan), PATIENTS, means.get(1, np.nan))
    rows = []
    for cols in (["patient"], ["patient", cov]):
        X = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(dtype=float) for c in cols])
        fit = ols(df["value"].to_numpy(), X)
        model = f"{args.parameter} ~ " + " + ".join(cols)
        terms = []
        for i, c in enumerate(cols, start=1):
            t, p = fit.t(i), fit.p_two_sided(i)
            rows.append(dict(model=model, term=c, b=fit.beta[i], se=fit.se[i], t=t, dof=fit.dof, p=p))
            terms.append(f"{c}: b = {fit.beta[i]:+.3f} (SE {fit.se[i]:.3f}), t({fit.dof}) = {t:+.2f}, p = {p:.4f}")
        log.info("%s:  %s", model, ";  ".join(terms))

    for g, label in ((0, CONTROLS), (1, PATIENTS)):
        s = df[df.patient == g]
        rho, p = stats.spearmanr(s[cov], s["value"])
        rows.append(dict(model=f"Spearman {cov} vs {args.parameter} within {label}", term=cov, rho=rho, p=p))
        log.info("%s vs %s within %s: rho = %+.2f, p = %.3f, n = %d", cov, args.parameter, label, rho, p, len(s))

    X = np.column_stack([np.ones(len(df)), df["patient"], df[cov]])
    B = np.linalg.lstsq(X, draws[:, keep].T, rcond=None)[0][1]  # group coefficient per posterior draw
    lo, hi = np.percentile(B, [2.5, 97.5])
    rows.append(dict(model=f"{args.parameter} ~ patient + {cov}, over posterior draws", term="patient",
                     b=np.median(B), lo95=lo, hi95=hi, p_gt_0=np.mean(B > 0)))  # fmt: skip
    log.info(
        "adjusted group coefficient over %d draws: median %+.3f, 95%% interval [%+.3f, %+.3f], P(>0) = %.4f",
        len(B), np.median(B), lo, hi, np.mean(B > 0),
    )  # fmt: skip
    out = ensure_dir(paths.clinical) / f"covariate_{args.parameter}_{slug(cov)}_{task}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
