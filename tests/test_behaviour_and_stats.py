import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fep_kf.stats import ols, partial_corr_test, partial_spearman
from fep_kf.study.behaviour import matching_slope, pooled_intercept_test, win_stay


def test_win_stay_counts_only_within_block_valid_pairs():
    choices = np.array([1, 1, 2, 2, 1, 1])
    valid = np.array([True, True, True, True, True, True])
    trial = np.arange(1, 7)
    win = np.array([True, False, True, True, False, False])
    # pairs (block_len 3): (1,2) win stay; (2,3) loss shift; [3|4 crosses block]; (4,5) win shift; (5,6) loss stay
    assert win_stay(choices, valid, trial, block_len=3, win=win) == pytest.approx(0.5)


def test_win_stay_nan_without_losses():
    choices = np.array([1, 1, 1])
    assert np.isnan(win_stay(choices, np.ones(3, bool), np.arange(1, 4), 10, np.ones(3, bool)))


def test_matching_slope_needs_three_blocks():
    x = np.array([0.2, 0.5, 0.8])
    assert np.isnan(matching_slope(x, np.array([0.1, np.nan, np.nan]), np.arange(3)))
    assert matching_slope(x, 2 * x, np.arange(3)) == pytest.approx(2.0)


def test_ols_matches_linregress():
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    y = 1.5 + 0.7 * x + rng.normal(size=40)
    fit = ols(y, np.column_stack([np.ones(40), x]))
    ref = stats.linregress(x, y)
    assert fit.beta[1] == pytest.approx(ref.slope)
    assert fit.se[1] == pytest.approx(ref.stderr)
    assert fit.p_two_sided(1) == pytest.approx(ref.pvalue)


def test_pooled_intercept_test_detects_positive_mean():
    rng = np.random.default_rng(1)
    y = 0.3 + rng.normal(scale=0.1, size=30)
    version = np.repeat([-0.5, 0.5], 15)
    res = pooled_intercept_test(y, version)
    assert res["ci_low"] < res["intercept"] < res["ci_high"]
    assert res["p_one_sided"] < 1e-6


def test_partial_spearman_without_covariate_variation_equals_spearman():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=25), rng.normal(size=25)
    binary = np.repeat([0.0, 1.0], [12, 13])
    r = partial_spearman(x, y, [binary])
    # Residualising ranks on a binary covariate: compare with an explicit computation
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    X = np.column_stack([np.ones(25), binary])
    res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    assert r == pytest.approx(np.corrcoef(res(rx), res(ry))[0, 1])
    t, dof, p = partial_corr_test(r, 25, 1)
    assert dof == 22 and 0 <= p <= 1


def test_prepare_binary_coding():
    from fep_kf.study.prepare import prepare_binary

    rows = []
    for sid in ("c01", "s01", "d01"):
        for t in range(1, 101):
            rows.append(
                {"ID": sid, "trial_ID": t, "choices": 1 + t % 2, "reinforcements": t % 3 == 0,
                 "is_valid": int(t != 5), "reaction_times": 0.1 if t == 7 else 0.6}
            )  # fmt: skip
    raw = pd.DataFrame(rows)
    out = prepare_binary(raw, pd.Series(["c01", "s01", "d01"])).table
    assert set(out.ID) == {"c01", "s01"}  # other groups dropped
    missed = out[(out.ID == "c01") & (out.trial_ID == 5)].iloc[0]
    assert missed.is_valid == 0 and missed.choices == 1 and missed.reaction_times == 10.0
    fast = out[(out.ID == "c01") & (out.trial_ID == 7)].iloc[0]
    assert fast.is_valid == 0 and fast.reaction_times == pytest.approx(0.1)
    # unchosen option's reinforcement is 0
    assert ((out.choices == 1) | (out.reinforcements_1 == 0)).all()
    assert ((out.choices == 2) | (out.reinforcements_2 == 0)).all()


def test_prepare_binary_rejects_mismatched_ids():
    from fep_kf.study.prepare import prepare_binary

    raw = pd.DataFrame({"ID": ["c01"] * 100, "trial_ID": range(1, 101)})
    with pytest.raises(ValueError):
        prepare_binary(raw, pd.Series(["c02"]))
