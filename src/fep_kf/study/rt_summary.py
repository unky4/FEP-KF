"""Pre-modelling reaction-time check: puts both tasks' RTs on a common scale.

Per task, pooled over patients and controls (no group split), valid trials only (same rule as the
model): median RT and relative spread (interquartile range / median).

* Two-armed RTs are later rescaled by ``bandit median / binary median``.
* Decision rule, fixed in advance: if the relative spreads are within 25% of each other,
  gamma_lambda gets no task term.

Writes ``$FEP_RESULTS/model/rt_task_summary.{txt,json}``.

Usage::

    fep-kf rt-summary
"""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

import numpy as np

from ..utils import configure_logging, read_json, write_json, write_text
from .data import load_bandit, load_binary
from .paths import StudyPaths

log = logging.getLogger(__name__)

SPREAD_RATIO_BAND = (0.75, 1.25)


def summarise(tasks: dict) -> tuple[dict, list[str]]:
    res, lines = {}, ["RT per task, pooled over patients and controls, valid trials only", ""]
    for name, d in tasks.items():
        rts = np.asarray(d["reaction_times"])[np.asarray(d["is_valid"]) == 1]
        q1, med, q3 = np.percentile(rts, [25, 50, 75])
        res[name] = {
            "n_subjects": len(d["ids"]),
            "n_valid_trials": int(rts.size),
            "median": float(med),
            "q1": float(q1),
            "q3": float(q3),
            "rel_spread": float((q3 - q1) / med),
        }
        lines.append(
            f"{name:7s} subjects {len(d['ids']):2d}  valid trials {rts.size:5d}  median {med:.3f} s  "
            f"IQR [{q1:.3f}, {q3:.3f}]  relative spread (IQR/median) {(q3 - q1) / med:.3f}"
        )

    scale = res["bandit"]["median"] / res["binary"]["median"]
    ratio = res["binary"]["rel_spread"] / res["bandit"]["rel_spread"]
    lo, hi = SPREAD_RATIO_BAND
    task_term = not (lo <= ratio <= hi)
    res.update(
        {
            "binary_rt_scale": scale,
            "rel_spread_ratio_binary_over_bandit": ratio,
            "gamma_lambda_task_term": task_term,
        }
    )
    lines += [
        "",
        f"Binary RT rescale factor (bandit median / binary median): {scale:.4f}",
        f"Relative spread ratio (binary / bandit): {ratio:.3f}  -> rule: within {lo}-{hi} = no task term",
        f"gamma_lambda task term: {'YES' if task_term else 'NO'}",
    ]
    return res, lines


def task_terms(paths: StudyPaths) -> tuple[str, ...]:
    """Parameters with a task term in the joint fit, as decided by this check."""
    return ("epistemic_precision",) if read_json(paths.rt_summary)["gamma_lambda_task_term"] else ()


def main(argv: Sequence[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()
    res, lines = summarise({"bandit": load_bandit(paths), "binary": load_binary(paths)})
    write_text("\n".join(lines), paths.rt_summary.with_suffix(".txt"))
    write_json(res, paths.rt_summary)
    log.info("\n%s", "\n".join(lines))


if __name__ == "__main__":
    main()
