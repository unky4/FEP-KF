"""Fit the hierarchical model with NUTS.

Data: your own trial tables with ``--data`` (one ``TASK=CSV`` per task; format in
:mod:`fep_kf.data`), or by default the paper's data (:mod:`fep_kf.study.data`). Every later step
(trajectories, recovery, clinical analyses) finds the data of a fit through its ``config.json``.

Usage::

    fep-kf fit --name mine --data bandit=my_bandit.csv            # your own data, one task
    fep-kf fit --name main                                        # the paper: both task versions
    fep-kf fit --name binary_alone --tasks binary                 # the paper: one version alone
    fep-kf fit --name main_leave_out --exclude <id> <id>          # leave participants out

Writes to ``$FEP_RESULTS/model/fits/<name>/``: ``fit.nc`` (ArviZ InferenceData),
``group_effects.csv``, ``results.csv`` (pre-specified patient - control contrasts) and ``config.json``
(settings, package versions, sampler diagnostics). Default sampler settings are those of the
paper: 1000 warm-up, 3000 samples, 4 chains, seed 0.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Sequence

import arviz as az
import jax
import numpy as np
import numpyro
import pandas as pd
from numpyro.infer import MCMC, NUTS

from ..data import is_patient, load_fit_data
from ..model.hierarchical import contrasts, group_sites, joint_model
from ..model.parameters import PARAMS
from ..paths import Paths
from ..utils import DEVICES, configure_device, configure_logging, ensure_dir, write_json

log = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="name of the fit (output sub-folder)")
    ap.add_argument("--data", nargs="+", metavar="TASK=CSV", help="trial table per task (default: paper's data)")
    ap.add_argument("--task-terms", nargs="*", metavar="PARAMETER", help="parameters with a task term (two tasks)")
    ap.add_argument("--tasks", choices=["both", "bandit", "binary"], default="both", help="the paper's task versions")
    ap.add_argument("--exclude", nargs="*", default=[], help="participant IDs to leave out")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=3000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=DEVICES, default="cpu", help="compute device (default: cpu; see README)")
    return ap


def data_files(specs: Sequence[str] | None) -> dict[str, str]:
    """``["bandit=a.csv", ...]`` -> ``{"bandit": "/abs/a.csv", ...}``."""
    files = {}
    for spec in specs or []:
        task, sep, path = spec.partition("=")
        if not sep or not task or not path:
            raise SystemExit(f"--data expects TASK=CSV, got {spec!r}")
        if not Path(path).is_file():
            raise SystemExit(f"--data: no such file {path!r}")
        files[task] = str(Path(path).resolve())
    return files


def choose_task_terms(paths: Paths, requested: Sequence[str] | None, own_data: bool) -> tuple[str, ...]:
    """Explicit ``--task-terms``; else none for own data and the RT check's decision for the paper's."""
    if requested is not None:
        unknown = set(requested) - set(PARAMS)
        if unknown:
            raise SystemExit(f"--task-terms: unknown parameters {sorted(unknown)}")
        return tuple(requested)
    if own_data:
        return ()
    from ..study.paths import StudyPaths
    from ..study.rt_summary import task_terms

    return task_terms(StudyPaths.from_paths(paths))


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    # Must run before JAX initialises its backend (i.e. before the first computation).
    chain_method = configure_device(args.device, args.chains)
    configure_logging()
    paths = Paths.from_env()
    out_dir = ensure_dir(paths.fit_dir(args.name))
    files = data_files(args.data)
    task_terms = choose_task_terms(paths, args.task_terms, own_data=bool(files))
    cfg = {
        **vars(args),
        "data": files,
        "task_terms": list(task_terms),
        "started": time.strftime("%F %T"),
        "versions": {m.__name__: m.__version__ for m in (jax, numpyro, az, np)},
    }
    write_json(cfg, out_dir / "config.json")

    data = load_fit_data(paths, cfg)
    cfg["reward_scale"] = {t: d["reward_scale"] for t, d in data.items()}
    for t, d in data.items():
        log.info("%s: outcomes divided by %.6g (largest outcome in the data)", t, d["reward_scale"])
        n_pat = int(is_patient(d).sum())
        log.info(
            "%s: %d trials, %d controls, %d patients", t, d["reinforcements"].shape[1], len(d["ids"]) - n_pat, n_pat
        )

    mcmc = MCMC(
        NUTS(joint_model),
        num_warmup=args.warmup,
        num_samples=args.samples,
        num_chains=args.chains,
        chain_method=chain_method,
        progress_bar=True,
    )
    t0 = time.time()
    mcmc.run(jax.random.PRNGKey(args.seed), data=data, task_terms=task_terms)
    log.info("sampling time: %.1f min", (time.time() - t0) / 60)

    idata = az.from_numpyro(mcmc)
    az.to_netcdf(idata, str(out_dir / "fit.nc"))
    summary = az.summary(idata, var_names=group_sites(idata.posterior), hdi_prob=0.95)
    summary.to_csv(out_dir / "group_effects.csv")

    rows = []
    for k, draws in contrasts(idata.posterior).items():
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rows.append(
            {
                "result": k,
                "mean": draws.mean(),
                "lo95": lo,
                "hi95": hi,
                "P_gt_0": (draws > 0).mean(),
                "significant": bool(lo > 0 or hi < 0),
            }
        )
    results = pd.DataFrame(rows).set_index("result")
    results.to_csv(out_dir / "results.csv")

    divergences = int(idata.sample_stats["diverging"].sum())
    log.info("Group-level summary:\n%s", summary.to_string())
    log.info("Pre-specified results (patients - controls):\n%s", results.round(3).to_string())
    log.info(
        "divergences: %d | max R-hat: %.3f | min tail-ESS: %.0f",
        divergences,
        summary["r_hat"].max(),
        summary["ess_tail"].min(),
    )
    cfg.update(
        {
            "finished": time.strftime("%F %T"),
            "divergences": divergences,
            "max_rhat": float(summary["r_hat"].max()),
            "min_ess_tail": float(summary["ess_tail"].min()),
        }
    )
    write_json(cfg, out_dir / "config.json")


if __name__ == "__main__":
    main()
