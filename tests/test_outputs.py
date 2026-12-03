"""Trajectory export, recovery statistics, reward scaling and device selection."""

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_trials
from fep_kf.analysis.recovery_summary import band, group_table, subject_table
from fep_kf.analysis.trajectories import QUANTITIES, posterior_mean_trajectories, to_dataset
from fep_kf.data import to_arrays
from fep_kf.model.parameters import PARAMS, SYMBOLS
from fep_kf.utils import configure_device


def test_trajectory_dataset(task_data, params):
    draws = {k: np.repeat(np.asarray(v)[None], 3, axis=0) for k, v in params.items()}
    means = posterior_mean_trajectories(task_data, draws, np.arange(3))
    ds = to_dataset("bandit", task_data, means, draws)
    n_subj, n_trials, n_opt = task_data["reinforcements"].shape
    assert dict(ds.sizes) == {"subject": n_subj, "trial": n_trials, "option": n_opt}
    assert set(QUANTITIES) <= set(ds.data_vars) and set(PARAMS) <= set(ds.data_vars)
    assert ds["values"].dims == ("subject", "trial", "option")
    valid = ds["is_valid"].values == 1
    # learning signals only on valid trials; beliefs on every trial
    assert np.isnan(ds["prediction_error"].values[~valid]).all()
    assert np.isfinite(ds["prediction_error"].values[valid]).all()
    assert np.isfinite(ds["values"].values).all()
    # value of the chosen option + prediction error = phi * outcome
    phi = ds["reward_scaling"].values[:, None]
    lhs = (ds["value_chosen"] + ds["prediction_error"]).values
    np.testing.assert_allclose(lhs[valid], (phi * ds["outcome"].values)[valid], rtol=1e-5, atol=1e-6)
    assert list(ds["group"].values) == ["patients" if i.startswith("s") else "controls" for i in task_data["ids"]]


def test_reward_scale_is_read_from_the_data():
    df = synthetic_trials(n_subjects=3, n_trials=10, n_options=4)
    cols = [f"reinforcements_{o + 1}" for o in range(4)]
    df[cols] *= 80.0
    df.loc[5, "reinforcements_3"] = 92.5
    d = to_arrays(df, dict(zip(df.ID, df.group)), n_options=4)
    assert d["reward_scale"] == 92.5
    assert float(np.max(d["reinforcements"])) == 1.0 and float(np.min(d["reinforcements"])) >= 0.0
    # an explicit scale overrides the data maximum
    assert to_arrays(df, dict(zip(df.ID, df.group)), n_options=4, reward_scale=100.0)["reward_scale"] == 100.0
    df.loc[0, "reinforcements_1"] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        to_arrays(df, dict(zip(df.ID, df.group)), n_options=4)


def test_recovery_band_edges():
    assert band(0.80) == "excellent" and band(0.75) == "excellent"
    assert band(0.60) == "good" and band(0.55) == "good"
    assert band(0.54) == "weak" and band(-0.3) == "weak"


def test_recovery_tables():
    rng = np.random.default_rng(0)
    rows = []
    for name in ("uncertainty_growth", "belief_flexibility"):
        true = rng.normal(size=200)
        noise = 0.1 if name == "uncertainty_growth" else 3.0
        for i, t in enumerate(true):
            rows.append(
                dict(
                    parameter=name,
                    task="bandit" if i % 2 else "binary",
                    true=t,
                    median=t + noise * rng.normal(),
                    in_hdi50=i % 2 == 0,
                    in_hdi95=True,
                )
            )
    tab = subject_table(pd.DataFrame(rows))
    assert list(tab.index) == ["uncertainty_growth", "belief_flexibility"]  # model order
    assert tab.loc["uncertainty_growth", "band"] == "excellent" and tab.loc["uncertainty_growth", "p"] < 1e-10
    assert tab.loc["belief_flexibility", "band"] == "weak"
    assert {"r_bandit", "r_binary", "in_95HDI_%"} <= set(tab.columns)

    grp = pd.DataFrame(
        dict(
            site=["belief_flexibility_b_patients", "uncertainty_growth_b_patients"],
            true=[0.1, -1.0],
            median=[0.2, -0.9],
            in_hdi95=[1, 0],
        )
    )
    g = group_table(grp)
    assert list(g.index) == [SYMBOLS["uncertainty_growth"], SYMBOLS["belief_flexibility"]]
    assert g.loc["d_sigma", "true_in_95HDI"] == 0


def test_configure_device_rejects_unknown():
    with pytest.raises(ValueError):
        configure_device("tpu", 4)
