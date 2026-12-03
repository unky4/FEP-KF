"""Synthetic fixtures: no participant data are needed to run the tests."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from fep_kf.data import to_arrays
from fep_kf.model.parameters import PARAMS, transform


def synthetic_trials(n_subjects: int, n_trials: int, n_options: int, seed: int = 0) -> pd.DataFrame:
    """Long trial table in the model-input format."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subjects):
        sid = f"{'s' if s % 2 else 'c'}{s:02d}"
        rewards = rng.integers(0, 2, size=(n_trials, n_options)).astype(float)
        choices = rng.integers(1, n_options + 1, size=n_trials)
        valid = (rng.random(n_trials) > 0.05).astype(int)
        rts = np.where(valid == 1, rng.uniform(0.3, 1.5, n_trials), 10.0)
        for t in range(n_trials):
            row = {
                "ID": sid,
                "group": "patients" if s % 2 else "controls",
                "trial_ID": t + 1,
                "choices": choices[t],
                "chosen_reinforcements": rewards[t, choices[t] - 1],
                "is_valid": valid[t],
                "reaction_times": rts[t],
            }
            row.update({f"reinforcements_{o + 1}": rewards[t, o] for o in range(n_options)})
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def task_data():
    df = synthetic_trials(n_subjects=4, n_trials=30, n_options=4)
    return to_arrays(df, dict(zip(df.ID, df.group)), n_options=4, reward_scale=1.0)


@pytest.fixture
def params(task_data):
    """Subject parameters at the prior group means."""
    n = len(task_data["ids"])
    return {name: transform(name, jnp.full(n, prior.mu_loc)) for name, prior in PARAMS.items()}
