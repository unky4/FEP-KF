"""Frequentist helpers shared by the behavioural and clinical analyses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class OLSResult:
    beta: np.ndarray
    se: np.ndarray
    dof: int

    def t(self, i: int) -> float:
        return float(self.beta[i] / self.se[i])

    def p_two_sided(self, i: int) -> float:
        return float(2 * stats.t.sf(abs(self.t(i)), self.dof))


def ols(y: np.ndarray, X: np.ndarray) -> OLSResult:
    """Ordinary least squares with classical standard errors. ``X`` must include the intercept."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = len(y) - X.shape[1]
    s2 = np.sum((y - X @ beta) ** 2) / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return OLSResult(beta=beta, se=se, dof=dof)


def one_sided_t(a: np.ndarray, mu: float = 0.0) -> dict[str, float]:
    """One-sample t test of mean(a) > mu, NaNs dropped."""
    a = a[~np.isnan(a)]
    t, p = stats.ttest_1samp(a, mu, alternative="greater")
    return dict(n=len(a), mean=a.mean(), sd=a.std(ddof=1), t=t, df=len(a) - 1, p_one_sided=p)


def residualise(v: np.ndarray, X: np.ndarray) -> np.ndarray:
    return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]


def partial_spearman(x: np.ndarray, y: np.ndarray, covariates: Sequence[np.ndarray]) -> float:
    """Partial Spearman correlation of ``x`` and ``y``.

    Both variables are ranked; the covariates are ranked too unless binary (e.g. a task-version
    indicator). The rank residuals after regressing out the covariates are then correlated.
    """
    X = np.column_stack([np.ones(len(x))] + [stats.rankdata(c) if len(np.unique(c)) > 2 else c for c in covariates])
    rx, ry = residualise(stats.rankdata(x), X), residualise(stats.rankdata(y), X)
    return float(np.corrcoef(rx, ry)[0, 1])


def partial_corr_test(r: float, n: int, n_covariates: int) -> tuple[float, int, float]:
    """t statistic, degrees of freedom and two-sided p of a partial correlation."""
    dof = n - 2 - n_covariates
    t = r * np.sqrt(dof / (1 - r**2))
    return float(t), dof, float(2 * stats.t.sf(abs(t), dof))
