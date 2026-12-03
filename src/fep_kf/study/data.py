"""The paper's data: the four-armed bandit and the two-armed bandit (fMRI task).

Both are converted with :func:`fep_kf.data.to_arrays`. Two-armed RTs (and the fastest valid RT)
are multiplied by the fixed constant ``four-armed median / two-armed median`` measured before
modelling (``fep-kf rt-summary``), so that both versions share one RT scale.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd

from ..data import TaskData, to_arrays
from ..utils import read_json
from .paths import StudyPaths

#: Task versions of a fit (``fep-kf fit --tasks``).
TASK_CHOICES = {"both": ("bandit", "binary"), "bandit": ("bandit",), "binary": ("binary",)}
ALL_TASKS = TASK_CHOICES["both"]

#: Four-armed bandit input files and the group each contains.
BANDIT_FILES = {
    "data_schizophrenia_numpyro.csv": "patients",
    "data_controls_out_numpyro.csv": "controls",
}
BANDIT_N_OPTIONS = 4
BINARY_N_OPTIONS = 2


def read_bandit_frames(paths: StudyPaths) -> dict[str, pd.DataFrame]:
    """Four-armed bandit trial tables keyed by group."""
    return {grp: pd.read_csv(paths.bandit_dir / fname) for fname, grp in BANDIT_FILES.items()}


def load_bandit(paths: StudyPaths) -> TaskData:
    frames = read_bandit_frames(paths)
    group_of_id = {i: grp for grp, d in frames.items() for i in d["ID"].unique()}
    return to_arrays(pd.concat(frames.values()), group_of_id, BANDIT_N_OPTIONS)


def load_binary(paths: StudyPaths, exclude_ids: Iterable[str] = ()) -> TaskData:
    """Two-armed bandit, from the file written by ``fep-kf prepare-data``. RTs are not rescaled."""
    d = pd.read_csv(paths.binary_model_input)
    d = d[~d["ID"].isin(list(exclude_ids))]
    return to_arrays(d, dict(zip(d["ID"], d["group"])), BINARY_N_OPTIONS)


def binary_rt_scale(paths: StudyPaths) -> float:
    return float(read_json(paths.rt_summary)["binary_rt_scale"])


def load_task_data(
    paths: StudyPaths, tasks: Sequence[str] = ALL_TASKS, exclude_ids: Iterable[str] = ()
) -> dict[str, TaskData]:
    """Model input of the joint fit (``exclude_ids``: two-armed participants to leave out)."""
    data: dict[str, TaskData] = {}
    if "bandit" in tasks:
        data["bandit"] = load_bandit(paths)
    if "binary" in tasks:
        d = dict(load_binary(paths, exclude_ids=exclude_ids))
        scale = binary_rt_scale(paths)
        d["reaction_times"] = d["reaction_times"] * scale
        d["min_valid_rt"] = d["min_valid_rt"] * scale
        d["rt_scale"] = scale
        data["binary"] = d
    return data
