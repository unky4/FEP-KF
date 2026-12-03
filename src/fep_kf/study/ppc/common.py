"""Shared set-up of the posterior predictive checks."""

from __future__ import annotations

from dataclasses import dataclass

import arviz as az
import jax.numpy as jnp
import numpy as np

from ...data import TaskData, fit_data, is_patient
from ...model.hierarchical import subject_draws, without_group_effect
from ...model.parameters import D_SIGMA, PARAMS
from ..paths import StudyPaths

DEFAULT_FIT = "main"
DEFAULT_N_DRAWS = 500
DEFAULT_SEED = 0
SIM_GROUPS = ("controls", "patients", "patients_no_dsigma")


@dataclass
class TaskPosterior:
    """One task's data together with its subject-level posterior draws."""

    data: TaskData
    draws: dict[str, np.ndarray]  # parameter -> (n_draws, S), transformed
    d_sigma_without_group: np.ndarray  # (n_draws, S): d_sigma with the patient - control difference removed
    is_patient: np.ndarray  # (S,)

    @property
    def n_draws(self) -> int:
        return next(iter(self.draws.values())).shape[0]

    @property
    def n_options(self) -> int:
        return int(self.data["reinforcements"].shape[2])

    def params(self, i: int) -> dict[str, jnp.ndarray]:
        """Subject parameters at posterior draw ``i``."""
        return {n: jnp.array(self.draws[n][i]) for n in PARAMS}

    def params_without_dsigma_effect(self, p: dict[str, jnp.ndarray], i: int) -> dict[str, jnp.ndarray]:
        """``p`` with each patient's d_sigma set to its value without the group difference."""
        p = dict(p)
        p[D_SIGMA] = jnp.where(jnp.array(self.is_patient), jnp.array(self.d_sigma_without_group[i]), p[D_SIGMA])
        return p


def load_task_posteriors(paths: StudyPaths, fit: str = DEFAULT_FIT) -> dict[str, TaskPosterior]:
    data = fit_data(paths, fit)
    posterior = az.from_netcdf(str(paths.fit_dir(fit) / "fit.nc")).posterior
    out = {}
    for task, d in data.items():
        n = len(d["ids"])
        out[task] = TaskPosterior(
            data=d,
            draws=subject_draws(posterior, task, n),
            d_sigma_without_group=without_group_effect(posterior, D_SIGMA, task, n),
            is_patient=is_patient(d),
        )
    return out


def summarise_draws(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median and 95% interval over posterior draws."""
    return (
        np.nanmedian(x, axis),
        np.nanpercentile(x, 2.5, axis),
        np.nanpercentile(x, 97.5, axis),
    )


def sem(x: np.ndarray) -> float:
    return np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x)))
