"""Convert the two-armed bandit data into the four-armed bandit's model-input format.

Input (``$FEP_DATA/05_binary-task-parsed/``): ``data_combined_healthy_depressed_schizophrenia.csv``
(100 trials per participant) and ``subject_ids.csv``.

Output (``$FEP_RESULTS/model_input/``): ``data_binary_all_numpyro.csv`` plus one file per group, with
columns ``ID, [group], trial_ID, choices (1/2), chosen_reinforcements, reinforcements_1,
reinforcements_2, is_valid, reaction_times, upper_boundary_choice``; and the QC report
``binary_data_QC.txt``.

Coding decisions
----------------
* Only the chosen option's outcome is shown in this task. The unchosen option's reinforcement
  column is set to 0; the model only ever reads the chosen option's column.
* Missed trials are coded like the bandit: ``is_valid = 0``, ``choices = 1`` (placeholder),
  RT = 10.0 s, outcome 0.
* Anticipatory responses (RT < 0.2 s) are invalid. The bandit data have no valid RT below 0.20 s
  in any group, so this matches its floor. Their choice and outcome are kept in the CSV but the
  trial is not used.
* Patients and controls only (IDs starting with ``s`` and ``c``).
* ``upper_boundary_choice`` (not used by the model): the option with the higher pooled win rate in
  each 5-trial bin.

Usage::

    fep-kf prepare-data
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from ..utils import configure_logging, ensure_dir, write_text
from .paths import StudyPaths

log = logging.getLogger(__name__)

RT_MIN = 0.2
TRIALS_PER_SUBJECT = 100
BIN_SIZE = 5
MISSED_RT = 10.0
GROUP_PREFIX = {"c": "controls", "s": "patients"}
OUTPUT_COLUMNS = [
    "ID",
    "group",
    "trial_ID",
    "choices",
    "chosen_reinforcements",
    "reinforcements_1",
    "reinforcements_2",
    "is_valid",
    "reaction_times",
    "upper_boundary_choice",
]


@dataclass
class PreparedBinary:
    table: pd.DataFrame
    qc_report: str
    n_anticipatory: int


def prepare_binary(raw: pd.DataFrame, subject_ids: pd.Series) -> PreparedBinary:
    """Pure conversion of the raw two-armed trial table (see module docstring)."""
    ids = subject_ids.str.strip()
    if set(ids) != set(raw["ID"]):
        raise ValueError("subject_ids.csv and the trial data list different participants")
    if not (raw.groupby("ID").size() == TRIALS_PER_SUBJECT).all():
        raise ValueError(f"expected {TRIALS_PER_SUBJECT} trials per participant")

    d = raw[raw["ID"].str[0].isin(GROUP_PREFIX)].sort_values(["ID", "trial_ID"]).reset_index(drop=True)
    d["group"] = d["ID"].str[0].map(GROUP_PREFIX)

    responded = d["is_valid"] == 1
    anticipatory = responded & (d["reaction_times"] < RT_MIN)
    valid = responded & ~anticipatory

    # Best option per 5-trial bin, from pooled win rates on responded trials
    r = d[responded].copy()
    r["bin"] = (r["trial_ID"] - 1) // BIN_SIZE
    win_rate = r.groupby(["bin", "choices"])["reinforcements"].mean().unstack().fillna(0)
    best_by_bin = (win_rate[2] > win_rate[1]).astype(int) + 1

    out = pd.DataFrame(
        {
            "ID": d["ID"],
            "group": d["group"],
            "trial_ID": d["trial_ID"],
            "choices": np.where(responded, d["choices"], 1).astype(int),
            "chosen_reinforcements": np.where(responded, d["reinforcements"], 0).astype(float),
            "is_valid": valid.astype(int),
            "reaction_times": np.where(responded, d["reaction_times"], MISSED_RT),
            "upper_boundary_choice": ((d["trial_ID"] - 1) // BIN_SIZE).map(best_by_bin).astype(int),
        }
    )
    for option in (1, 2):
        out[f"reinforcements_{option}"] = np.where(out["choices"] == option, out["chosen_reinforcements"], 0.0)
    out = out[OUTPUT_COLUMNS]

    # QC report
    d["fast"] = anticipatory
    d["valid_final"] = valid
    per_subject = d.groupby(["group", "ID"]).agg(
        responded=("is_valid", "sum"),
        fast=("fast", "sum"),
        valid=("valid_final", "sum"),
        min_rt=("reaction_times", lambda x: x[responded.loc[x.index]].min()),
        p_option1=("choices", lambda x: (x == 1).sum() / max(1, (x > 0).sum())),
    )
    per_group = per_subject.groupby("group").agg(
        n=("valid", "size"),
        mean_valid=("valid", "mean"),
        min_valid=("valid", "min"),
        total_fast=("fast", "sum"),
    )
    report = "\n".join(
        [
            "Binary-task model input QC (fep-kf prepare-data)",
            "",
            f"Anticipatory cut-off: RT < {RT_MIN} s -> invalid. Trials removed: {int(anticipatory.sum())}",
            "",
            "Best option per 5-trial bin (pooled win rates, option 1 / option 2):",
            win_rate.assign(best=best_by_bin).round(2).to_string(),
            "",
            "Per group:",
            per_group.round(1).to_string(),
            "",
            "Per subject:",
            per_subject.round(3).to_string(),
        ]
    )
    return PreparedBinary(table=out, qc_report=report, n_anticipatory=int(anticipatory.sum()))


def main(argv: Sequence[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()
    out_dir = ensure_dir(paths.model_input)

    raw = pd.read_csv(paths.binary_trials)
    ids = pd.read_csv(paths.binary_subject_ids)["ID"]
    prepared = prepare_binary(raw, ids)

    prepared.table.to_csv(paths.binary_model_input, index=False)
    for group in GROUP_PREFIX.values():
        prepared.table[prepared.table["group"] == group].drop(columns="group").to_csv(
            out_dir / f"data_binary_{group}_numpyro.csv", index=False
        )
    write_text(prepared.qc_report, out_dir / "binary_data_QC.txt")
    log.info("Wrote model input to %s (%d anticipatory trials removed)", out_dir, prepared.n_anticipatory)


if __name__ == "__main__":
    main()
