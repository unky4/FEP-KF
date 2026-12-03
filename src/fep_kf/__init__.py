"""FEP-KF: a free-energy Kalman-filter model of learning, choice and reaction times.

A hierarchical Bayesian model (JAX/NumPyro) of choices and reaction times in multi-armed bandit
tasks, fitted to one task or jointly to several task versions, with parameter recovery,
trial-by-trial model quantities and clinical correlations. :mod:`fep_kf.study` reproduces the
analyses of Suveges, Feile, Gilbertson & Steele (2026), *Too little doubt: uncertainty about
unchosen options in schizophrenia*.
"""

__version__ = "1.0.0"
