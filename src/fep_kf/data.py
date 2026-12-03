"""Model input: the trial-table format and its conversion to per-task arrays.

A task's data are a long table with one row per participant x trial:

==================================== =========================================================
Column                               Content
==================================== =========================================================
``ID``                               Participant identifier
``trial_ID``                         Trial number (ordering); same number of trials for everyone
``group``                            ``controls`` or ``patients`` (:mod:`fep_kf.groups`)
``choices``                          Chosen option, 1 ... K (any valid option on missed trials)
``reinforcements_1`` ... ``_K``      Outcome each option would have given (>= 0)
``reaction_times``                   Seconds
``is_valid``                         1 = response given and modelled, 0 = missed
==================================== =========================================================

:func:`to_arrays` turns it into a :data:`TaskData` dictionary, one row per participant (sorted by
ID) and one column per trial:

==================== ============== ===================================================
Key                  Shape          Content
==================== ============== ===================================================
``ids``              list[S]        Participant IDs (sorted)
``group``            (S,)           0 = controls, 1 = patients
``choices``          (S, T)         Chosen option, 0-based
``reaction_times``   (S, T)         Seconds, multiplied by ``rt_scale``
``reinforcements``   (S, T, K)      Outcomes divided by ``reward_scale`` (0-1)
``is_valid``         (S, T)         1 = trial used by the model
``min_valid_rt``     (S,)           Fastest valid RT (bounds the non-decision time)
``reward_scale``     float          Divisor of the outcomes (default: largest outcome)
``rt_scale``         float          Factor applied to the RTs (default 1)
==================== ============== ===================================================

A fit can use several tasks (task versions) at once; their data are a ``{task name: TaskData}``
dictionary. A fit records where its data came from in ``config.json`` and :func:`fit_data` loads
them again for every later step.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

import jax.numpy as jnp
import numpy as np
import pandas as pd

from .groups import GROUPS, PATIENTS
from .paths import Paths
from .utils import read_json

TaskData = dict[str, Any]

#: Index of each task of the paper's data (keeps their simulation random streams fixed).
TASKS = {"bandit": 0, "binary": 1}

REQUIRED_COLUMNS = ("ID", "trial_ID", "group", "choices", "reaction_times", "is_valid")


def n_options(df: pd.DataFrame) -> int:
    """Number of options: the ``reinforcements_<k>`` columns, k = 1 ... K."""
    k = 0
    while f"reinforcements_{k + 1}" in df.columns:
        k += 1
    if k < 2:
        raise ValueError("need columns reinforcements_1 ... reinforcements_K with K >= 2")
    return k


def max_reward(df: pd.DataFrame, n_opt: int) -> float:
    """Largest outcome in a trial table, over every option, trial and participant."""
    return float(df[[f"reinforcements_{o + 1}" for o in range(n_opt)]].to_numpy().max())


def to_arrays(
    df: pd.DataFrame, group_of_id: Mapping[str, str], n_options: int, reward_scale: float | None = None
) -> TaskData:
    """Convert a trial table (one row per participant x trial) to :data:`TaskData`.

    Outcomes are divided by ``reward_scale`` so that they lie between 0 and 1, with one scale for
    every participant. By default it is the largest outcome in ``df`` (:func:`max_reward`).
    """
    df = df.sort_values(["ID", "trial_ID"])
    ids = sorted(df["ID"].unique())
    scale = max_reward(df, n_options) if reward_scale is None else float(reward_scale)
    if scale <= 0:
        raise ValueError(f"reward scale must be positive, got {scale}")

    def per_subject(col: str) -> np.ndarray:
        return np.array(df.groupby("ID", sort=True)[col].apply(list).tolist())

    reinf = np.stack([per_subject(f"reinforcements_{o + 1}") for o in range(n_options)], axis=-1) / scale
    if reinf.min() < 0:
        raise ValueError("outcomes must be non-negative")
    rts = per_subject("reaction_times").astype(float)
    valid = per_subject("is_valid").astype(float)
    min_valid_rt = np.where(valid == 1, rts, np.inf).min(axis=1)
    return {
        "ids": ids,
        "group": jnp.array([GROUPS[group_of_id[i]] for i in ids]),
        "choices": jnp.array(per_subject("choices") - 1),
        "reaction_times": jnp.array(rts),
        "reinforcements": jnp.array(reinf),
        "is_valid": jnp.array(valid),
        "min_valid_rt": jnp.array(min_valid_rt),
        "reward_scale": scale,
        "rt_scale": 1.0,
    }


def read_trials(path: Path, exclude_ids: Iterable[str] = ()) -> TaskData:
    """Read one task's trial table (CSV, format above) and convert it with :func:`to_arrays`."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    unknown = set(df["group"]) - set(GROUPS)
    if unknown:
        raise ValueError(f"{path}: unknown group labels {sorted(unknown)}; use {sorted(GROUPS)}")
    df = df[~df["ID"].isin(list(exclude_ids))]
    return to_arrays(df, dict(zip(df["ID"], df["group"])), n_options(df))


def is_patient(d: TaskData) -> np.ndarray:
    """Boolean (S,) mask of patients."""
    return np.asarray(d["group"]) == GROUPS[PATIENTS]


def load_fit_data(paths: Paths, cfg: Mapping[str, Any]) -> dict[str, TaskData]:
    """The data of a fit, from its ``config.json`` settings.

    Fits of user data list their trial tables under ``data`` (``{task: CSV path}``); fits without
    it use the paper's data (:mod:`fep_kf.study.data`).
    """
    exclude = cfg.get("exclude", [])
    if cfg.get("data"):
        return {task: read_trials(Path(f), exclude) for task, f in cfg["data"].items()}
    from .study.data import TASK_CHOICES, load_task_data
    from .study.paths import StudyPaths

    return load_task_data(StudyPaths.from_paths(paths), TASK_CHOICES[cfg.get("tasks", "both")], exclude)


def fit_data(paths: Paths, fit: str) -> dict[str, TaskData]:
    """The data the fit ``fit`` was run on."""
    return load_fit_data(paths, read_json(paths.fit_dir(fit) / "config.json"))
