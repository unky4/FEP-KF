"""Hierarchical FEP-Kalman model, fitted to one task or jointly to two task versions.

Every parameter, on its unconstrained scale::

    participant value = mu + b_patients * [patient] + sd * z,     z ~ N(0, 1)

shared by all tasks. Parameters listed in ``task_terms`` also get a task term ``b_task * c`` when
two tasks are fitted together (c = -0.5 for the first task, +0.5 for the second). In the paper,
reaction-time noise (``epistemic_precision``) has a task term, as decided by the pre-modelling RT
check (``fep-kf rt-summary``).
"""

from __future__ import annotations

from typing import Mapping, Sequence

import jax.numpy as jnp
import jax.random as random
import numpy as np
import numpyro
import numpyro.distributions as dist

from ..data import TASKS, TaskData
from ..groups import GROUPS, PATIENTS
from .fep_kalman import run_task
from .parameters import D_SIGMA, PARAMS, TRANSFORMS

#: Group-level sites of every parameter ``<name>_<kind>``.
GROUP_KINDS = ("mu", "b_patients", "sd", "b_task")


def task_codes(task_names: Sequence[str]) -> dict[str, float]:
    """Coding of the task term: -0.5 for the first task, +0.5 for the second."""
    if len(task_names) != 2:
        raise ValueError(f"a task term needs exactly two tasks, got {list(task_names)}")
    return {task_names[0]: -0.5, task_names[1]: 0.5}


def joint_model(data: Mapping[str, TaskData], task_terms: Sequence[str] = (), key=None) -> None:
    """NumPyro model.

    Parameters
    ----------
    data
        ``{task name: TaskData}`` (:mod:`fep_kf.data`), one or more tasks.
    task_terms
        Parameter names that get a task term (only used when two tasks are fitted together).
    key
        ``None`` to fit; a PRNG key to simulate (adds ``sim_choices_<task>`` and ``sim_rts_<task>``).
    """
    both = len(data) == 2
    code = task_codes(list(data)) if both and task_terms else {}
    g = {}
    for name, prior in PARAMS.items():
        g[name, "mu"] = numpyro.sample(f"{name}_mu", dist.Normal(prior.mu_loc, prior.mu_scale))
        g[name, "b_patients"] = numpyro.sample(f"{name}_b_patients", dist.Normal(0.0, 1.0))
        g[name, "sd"] = numpyro.sample(f"{name}_sd", dist.HalfNormal(prior.sd_scale))
        if both and name in task_terms:
            g[name, "b_task"] = numpyro.sample(f"{name}_b_task", dist.Normal(0.0, 1.0))

    for i, (task_name, d) in enumerate(data.items()):
        is_patient = d["group"] == GROUPS[PATIENTS]
        p = {}
        with numpyro.plate(f"subjects_{task_name}", is_patient.shape[0]):
            for name, prior in PARAMS.items():
                z = numpyro.sample(f"{name}_z_{task_name}", dist.Normal(0.0, 1.0))
                val = g[name, "mu"] + is_patient * g[name, "b_patients"] + g[name, "sd"] * z
                if (name, "b_task") in g:
                    val = val + code[task_name] * g[name, "b_task"]
                p[name] = numpyro.deterministic(f"{name}_{task_name}", TRANSFORMS[prior.transform](val))
        task_key = None if key is None else random.fold_in(key, TASKS.get(task_name, i))
        out = run_task(p, d, task_key)
        if key is None:
            numpyro.factor(f"logp_{task_name}", jnp.sum(out["logp_choice"]) + jnp.sum(out["logp_rt"]))
        else:
            numpyro.deterministic(f"sim_choices_{task_name}", out["choice"])
            numpyro.deterministic(f"sim_rts_{task_name}", out["rt"])


# ----------------------------------------------------------------------------------------------
# Posterior helpers
# ----------------------------------------------------------------------------------------------
def is_group_site(name: str) -> bool:
    """True for group-level sites (``<parameter>_<kind>``, kind in :data:`GROUP_KINDS`)."""
    return any(name == f"{p}_{kind}" for p in PARAMS for kind in GROUP_KINDS)


def group_sites(posterior) -> list[str]:
    return [v for v in posterior.data_vars if is_group_site(v)]


def subject_draws(posterior, task: str, n_subjects: int) -> dict[str, np.ndarray]:
    """Transformed subject parameters per draw: ``{name: (n_draws, n_subjects)}``."""
    return {n: posterior[f"{n}_{task}"].values.reshape(-1, n_subjects) for n in PARAMS}


def without_group_effect(posterior, name: str, task: str, n_subjects: int) -> np.ndarray:
    """Counterfactual subject values with the patient - control difference removed.

    ``transform(mu + sd * z)`` per draw and subject, all else as fitted.
    """
    flat = lambda site: posterior[site].values.reshape(-1, 1)  # noqa: E731
    z = posterior[f"{name}_z_{task}"].values.reshape(-1, n_subjects)
    return np.asarray(TRANSFORMS[PARAMS[name].transform](flat(f"{name}_mu") + flat(f"{name}_sd") * z))


def subject_median(posterior, name: str, task: str, n_subjects: int) -> np.ndarray:
    return np.median(posterior[f"{name}_{task}"].values.reshape(-1, n_subjects), axis=0)


def contrasts(posterior) -> dict[str, np.ndarray]:
    """Pre-specified patient - control results, one value per posterior draw."""

    def f(site: str) -> np.ndarray:
        return posterior[site].values.reshape(-1)

    def softplus(x: np.ndarray) -> np.ndarray:
        return np.logaddexp(0.0, x)

    out = {
        "d_sigma": f(f"{D_SIGMA}_b_patients"),
        "eta": f("belief_flexibility_b_patients"),
        "beta_e": f("epistemic_sensitivity_b_patients"),
    }
    mv, bv = f("value_sensitivity_mu"), f("value_sensitivity_b_patients")
    mp, bp = f("reward_scaling_mu"), f("reward_scaling_b_patients")
    # Effective value weight beta_v * phi, log ratio patients / controls
    out["value_weight_logratio"] = (np.log(softplus(mv + bv)) + np.log(softplus(mp + bp))) - (
        np.log(softplus(mv)) + np.log(softplus(mp))
    )
    return out
