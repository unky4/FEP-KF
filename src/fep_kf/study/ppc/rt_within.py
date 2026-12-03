"""Within-participant 95% CIs for the real data of the reaction-time check (Supplementary Fig. 2).

Real data only, no model. Same staleness bins and per-subject median RT / IQR as ``fep-patient ppc-rt``.
Cousineau-Morey: each subject's values are centred on their own mean over bins plus the group grand
mean; then ``CI = t(0.975, n-1) * SD / sqrt(n) * sqrt(K / (K - 1))`` with K bins and n subjects
with a value in that bin.

Writes ``$FEP_RESULTS/model/ppc/rt_within_ci.csv``.

Usage::

    fep-patient ppc-rt-within
"""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ...data import TaskData, is_patient
from ...utils import configure_logging, ensure_dir
from ..data import load_task_data
from ..paths import StudyPaths
from .metrics import DEFAULT_N_BINS, rt_by_bin, staleness, staleness_edges
from .rt import STATS

log = logging.getLogger(__name__)


def within_ci_rows(task: str, d: TaskData, n_bins: int) -> list[dict]:
    choices, valid, rts = (np.asarray(d[k]) for k in ("choices", "is_valid", "reaction_times"))
    stale = staleness(choices, valid, int(d["reinforcements"].shape[2]))
    real = rt_by_bin(rts, stale, staleness_edges(stale, n_bins))
    patient = is_patient(d)
    rows = []
    for g, mask in (("controls", ~patient), ("patients", patient)):
        for j, stat in enumerate(STATS):
            x = real[j][mask]
            normed = x - np.nanmean(x, 1, keepdims=True) + np.nanmean(x)
            for k in range(n_bins):
                n = np.sum(~np.isnan(x[:, k]))
                between = np.nanstd(x[:, k], ddof=1) / np.sqrt(n)
                within = np.nanstd(normed[:, k], ddof=1) / np.sqrt(n) * np.sqrt(n_bins / (n_bins - 1))
                t = stats.t.ppf(0.975, n - 1)
                rows.append(
                    {
                        "task": task,
                        "stat": stat,
                        "group": g,
                        "bin": k + 1,
                        "n": n,
                        "real_mean": np.nanmean(x[:, k]),
                        "ci_between": t * between,
                        "ci_within": t * within,
                    }
                )
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bins", type=int, default=DEFAULT_N_BINS)
    args = ap.parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()

    rows = []
    for task, d in load_task_data(paths).items():
        rows += within_ci_rows(task, d, args.bins)
    tab = pd.DataFrame(rows)
    tab.to_csv(ensure_dir(paths.ppc) / "rt_within_ci.csv", index=False)
    log.info("\n%s", tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
