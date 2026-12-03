"""Model-free behavioural measures used by the posterior predictive checks.

All functions take ``(S, T)`` arrays of 0-based choices and a validity mask, and count time in
*valid* trials.
"""

from __future__ import annotations

import numpy as np

DEFAULT_MAX_LAG = 8
DEFAULT_N_BINS = 4
MIN_TRIALS_PER_BIN = 5


def lag_curves(choices: np.ndarray, valid: np.ndarray, n_opt: int, max_lag: int = DEFAULT_MAX_LAG) -> np.ndarray:
    """P(choose an option | trials since it was last chosen), per subject.

    Lag 1 = chosen on the previous valid trial; lags >= ``max_lag`` are pooled.
    Returns ``(S, max_lag)``, NaN where a lag never occurred.
    """
    n_subj, n_trials = choices.shape
    last = np.full((n_subj, n_opt), -1)  # valid-trial index of each option's last choice
    n_valid = np.zeros(n_subj, int)
    hits = np.zeros((n_subj, max_lag))
    opportunities = np.zeros((n_subj, max_lag))
    rows = np.arange(n_subj)
    for t in range(n_trials):
        v = valid[:, t] == 1
        lag = n_valid[:, None] - last
        seen = (last >= 0) & v[:, None]
        k = np.clip(lag, 1, max_lag) - 1
        for a in range(n_opt):
            m = seen[:, a]
            np.add.at(opportunities, (rows[m], k[m, a]), 1)
            np.add.at(hits, (rows[m], k[m, a]), (choices[m, t] == a))
        last[rows[v], choices[v, t]] = n_valid[v]
        n_valid += v
    with np.errstate(invalid="ignore"):
        return hits / opportunities


def lag_of_choice(choices: np.ndarray, valid: np.ndarray, n_opt: int, max_lag: int = DEFAULT_MAX_LAG) -> np.ndarray:
    """Trials since the *chosen* option was last chosen, ``(S, T)``, capped at ``max_lag``.

    NaN on invalid trials and on an option's first choice.
    """
    n_subj, n_trials = choices.shape
    last = np.full((n_subj, n_opt), -1)
    n_valid = np.zeros(n_subj, int)
    out = np.full((n_subj, n_trials), np.nan)
    rows = np.arange(n_subj)
    for t in range(n_trials):
        v = valid[:, t] == 1
        prev = last[rows, choices[:, t]]
        ok = v & (prev >= 0)
        out[ok, t] = (n_valid - prev)[ok]
        last[rows[v], choices[v, t]] = n_valid[v]
        n_valid += v
    return np.minimum(out, max_lag)


def mean_by_lag(values: np.ndarray, lag: np.ndarray, max_lag: int = DEFAULT_MAX_LAG) -> np.ndarray:
    """Per-subject mean of ``values`` for each lag 1..max_lag -> ``(S, max_lag)``."""
    out = np.full((values.shape[0], max_lag), np.nan)
    for k in range(1, max_lag + 1):
        m = lag == k
        with np.errstate(invalid="ignore"):
            out[:, k - 1] = np.where(m.sum(1) > 0, np.where(m, values, 0).sum(1) / m.sum(1), np.nan)
    return out


def staleness(choices: np.ndarray, valid: np.ndarray, n_opt: int) -> np.ndarray:
    """Trials since the most-neglected option was last chosen, before the choice, ``(S, T)``.

    Options never chosen count from the start. NaN on invalid trials.
    """
    n_subj, n_trials = choices.shape
    last = np.zeros((n_subj, n_opt), int)
    n_valid = np.zeros(n_subj, int)
    out = np.full((n_subj, n_trials), np.nan)
    rows = np.arange(n_subj)
    for t in range(n_trials):
        v = valid[:, t] == 1
        out[v, t] = (n_valid[:, None] - last).max(1)[v]
        last[rows[v], choices[v, t]] = n_valid[v]
        n_valid += v
    return out


def staleness_edges(stale: np.ndarray, n_bins: int = DEFAULT_N_BINS) -> np.ndarray:
    """Quantile bin edges of the (real-data) staleness distribution."""
    edges = np.unique(np.nanpercentile(stale, np.linspace(0, 100, n_bins + 1)))
    if len(edges) != n_bins + 1:
        raise ValueError(f"staleness quantiles are not distinct: {edges}")
    return edges


def rt_by_bin(rt: np.ndarray, stale: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per subject and staleness bin: median RT and RT interquartile range, each ``(S, n_bins)``.

    Bins with fewer than ``MIN_TRIALS_PER_BIN`` trials are NaN.
    """
    n_bins = len(edges) - 1
    b = np.digitize(stale, edges[1:-1])
    med = np.full((rt.shape[0], n_bins), np.nan)
    iqr = med.copy()
    for s in range(rt.shape[0]):
        for k in range(n_bins):
            x = rt[s][(b[s] == k) & ~np.isnan(stale[s])]
            if len(x) >= MIN_TRIALS_PER_BIN:
                med[s, k] = np.median(x)
                q = np.percentile(x, [25, 75])
                iqr[s, k] = q[1] - q[0]
    return med, iqr
