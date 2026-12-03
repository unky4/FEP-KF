import numpy as np
import pytest

from fep_kf.study.ppc.metrics import (
    lag_curves,
    lag_of_choice,
    mean_by_lag,
    rt_by_bin,
    staleness,
    staleness_edges,
)

# One subject, 2 options: A A B A B B (all valid)
CHOICES = np.array([[0, 0, 1, 0, 1, 1]])
VALID = np.ones_like(CHOICES)


def test_lag_of_choice():
    lag = lag_of_choice(CHOICES, VALID, n_opt=2, max_lag=8)
    # trial: 0 first A -> nan; 1 A after 1; 2 first B -> nan; 3 A after 2; 4 B after 2; 5 B after 1
    np.testing.assert_array_equal(lag[0], [np.nan, 1, np.nan, 2, 2, 1])


def test_lag_of_choice_skips_invalid_trials():
    valid = np.array([[1, 0, 1, 1, 1, 1]])
    lag = lag_of_choice(CHOICES, valid, n_opt=2)
    assert np.isnan(lag[0, 1])
    assert lag[0, 3] == 2  # invalid trial does not advance the clock


def test_lag_curves_probabilities():
    curves = lag_curves(CHOICES, VALID, n_opt=2, max_lag=3)
    # lag-1 opportunities: t1 A (hit), t2 A (miss), t3 B (miss), t4 A (miss), t5 B (hit) -> 2 / 5
    assert curves[0, 0] == pytest.approx(0.4)
    assert np.all((curves[~np.isnan(curves)] >= 0) & (curves[~np.isnan(curves)] <= 1))


def test_lag_curves_pool_long_lags():
    choices = np.array([[0, 1, 1, 1, 1, 0]])  # A B B B B A
    curves = lag_curves(choices, np.ones_like(choices), n_opt=2, max_lag=3)
    # option A at lags 3, 4 and 5 (pooled into "3+"): missed, missed, chosen
    assert curves[0, 2] == pytest.approx(1 / 3)


def test_mean_by_lag():
    lag = np.array([[1, 1, 2, np.nan]])
    vals = np.array([[0.2, 0.4, 0.9, 5.0]])
    out = mean_by_lag(vals, lag, max_lag=3)
    np.testing.assert_allclose(out[0, :2], [0.3, 0.9])
    assert np.isnan(out[0, 2])


def test_staleness():
    st = staleness(CHOICES, VALID, n_opt=2)
    # options never chosen count from the start
    np.testing.assert_array_equal(st[0], [0, 1, 2, 2, 2, 2])


def test_rt_by_bin_and_edges():
    rng = np.random.default_rng(0)
    stale = rng.integers(0, 20, size=(3, 200)).astype(float)
    rt = rng.uniform(0.3, 1.0, size=(3, 200))
    edges = staleness_edges(stale, 4)
    med, iqr = rt_by_bin(rt, stale, edges)
    assert med.shape == iqr.shape == (3, 4)
    assert np.all(iqr >= 0)


def test_staleness_edges_rejects_degenerate_bins():
    with pytest.raises(ValueError):
        staleness_edges(np.zeros((2, 50)), 4)
