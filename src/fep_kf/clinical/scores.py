"""Clinical (or any participant-level) scores and the fitted parameter values they are related to.

Score tables are CSV files with one row per participant:

* ``ID`` - participant ID, as in the trial data of the fit;
* ``task`` (optional) - task of the fit; without it a row applies to that ID in every task;
* every other column is a score (e.g. ``PANSS positive``, ``P1``, ``HAMD``, ``Age``); its header is
  the name used on the command line and in the outputs.

Several tables can be given; each score is taken from the one table that contains it. Missing
values are allowed (those participants are left out of analyses of that score).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import arviz as az
import numpy as np
import pandas as pd

from ..data import fit_data, is_patient
from ..groups import CONTROLS, PATIENTS
from ..model.hierarchical import subject_median
from ..model.parameters import PARAMS
from ..paths import Paths

KEYS = ("task", "ID")
GROUP_CHOICES = (PATIENTS, CONTROLS, "all")


def read_score_tables(files: Sequence[Path]) -> list[pd.DataFrame]:
    """Read score tables, normalising the key column names (``id``/``Task`` etc. accepted)."""
    tables = []
    for f in files:
        df = pd.read_csv(f)
        df.columns = [" ".join(str(c).split()) for c in df.columns]
        df = df.rename(columns={c: k for c in df.columns for k in KEYS if c.lower() == k.lower()})
        if "ID" not in df.columns:
            raise ValueError(f"{f}: no ID column")
        df["ID"] = df["ID"].astype(str)
        keys = [k for k in KEYS if k in df.columns]
        if df.duplicated(keys).any():
            raise ValueError(f"{f}: duplicate rows for {keys}")
        tables.append(df)
    return tables


def score_names(tables: Sequence[pd.DataFrame]) -> list[str]:
    return [c for t in tables for c in t.columns if c not in KEYS]


def attach_score(df: pd.DataFrame, tables: Sequence[pd.DataFrame], score: str) -> pd.DataFrame:
    """Add column ``score`` to ``df`` (columns ``task``, ``ID``), keeping the row order of ``df``."""
    found = [t for t in tables if score in t.columns]
    if len(found) != 1:
        where = "no score table" if not found else "several score tables"
        raise ValueError(f"score {score!r} is in {where}; available: {score_names(tables)}")
    t = found[0]
    keys = [k for k in KEYS if k in t.columns]
    values = pd.to_numeric(t[score], errors="coerce")
    return df.merge(t[keys].assign(**{score: values}), on=keys, how="left")


def parameter_values(paths: Paths, fit: str, parameter: str) -> pd.DataFrame:
    """Posterior median of ``parameter`` for every participant of the fit.

    Columns ``task, ID, patient, <parameter>``; tasks in fit order, IDs sorted.
    """
    if parameter not in PARAMS:
        raise ValueError(f"unknown parameter {parameter!r}; choose from {list(PARAMS)}")
    posterior = az.from_netcdf(str(paths.fit_dir(fit) / "fit.nc")).posterior
    frames = [
        pd.DataFrame(
            {
                "task": task,
                "ID": [str(i) for i in d["ids"]],
                "patient": is_patient(d).astype(int),
                parameter: subject_median(posterior, parameter, task, len(d["ids"])),
            }
        )
        for task, d in fit_data(paths, fit).items()
    ]
    return pd.concat(frames, ignore_index=True)


def select_group(df: pd.DataFrame, group: str) -> pd.DataFrame:
    if group == "all":
        return df
    return df[df["patient"] == int(group == PATIENTS)]


def task_dummies(df: pd.DataFrame) -> list[np.ndarray]:
    """One indicator per task after the first (task-version covariates); none for a single task."""
    tasks = list(dict.fromkeys(df["task"]))
    return [(df["task"] == t).astype(float).to_numpy() for t in tasks[1:]]


def slug(text: str) -> str:
    """File-name-safe version of a score name."""
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
