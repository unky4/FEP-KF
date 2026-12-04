"""Model parameters: priors, transforms, symbols and descriptions (Supplementary Table 1).

Every parameter is sampled on an unconstrained scale and mapped through ``transform``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax

TRANSFORMS = {"softplus": jax.nn.softplus, "sigmoid": jax.nn.sigmoid}


class Prior(NamedTuple):
    mu_loc: float  # location of the normal prior on the population mean
    mu_scale: float  # scale of the normal prior on the population mean
    sd_scale: float  # scale of the half-normal prior on the between-participant SD
    transform: str  # key of TRANSFORMS
    symbol: str  # plain-text symbol (tables, logs)
    latex: str  # matplotlib mathtext symbol (figures)
    label: str  # name used in the paper
    description: str  # what the parameter does
    role: str  # "hypothesis" or "measurement" / "not tested"


#: Parameters of the free energy account (the four tested ones, plus reward scaling and value decay).
CORE: dict[str, Prior] = {
    "uncertainty_growth": Prior(
        0.54, 1.0, 0.5, "softplus", "d_sigma", r"$d_\sigma$", "Uncertainty growth",
        "How fast uncertainty about an unchosen option grows", "hypothesis (primary)",
    ),
    "belief_flexibility": Prior(
        -2.0, 1.0, 0.5, "sigmoid", "eta", r"$\eta$", "Volatility learning",
        "How fast the volatility estimate follows recent surprises", "hypothesis",
    ),
    "epistemic_sensitivity": Prior(
        0.54, 1.0, 1.0, "softplus", "beta_e", r"$\beta_e$", "Epistemic sensitivity",
        "Weight given to information in choice", "hypothesis",
    ),
    "value_sensitivity": Prior(
        0.54, 1.0, 1.0, "softplus", "beta_v", r"$\beta_v$", "Value sensitivity",
        "Weight given to expected value in choice", "hypothesis (as beta_v x phi)",
    ),
    "reward_scaling": Prior(
        0.54, 1.0, 1.0, "softplus", "phi", r"$\phi$", "Reward scaling",
        "Converts outcomes into the person's own units", "hypothesis (as beta_v x phi)",
    ),
    "value_decay": Prior(
        0.54, 1.0, 1.0, "softplus", "d_v", r"$d_v$", "Value decay",
        "How fast the value of an unchosen option returns to a neutral level", "not tested",
    ),
}  # fmt: skip

#: Reaction-time (measurement) parameters.
NUISANCE: dict[str, Prior] = {
    "response_caution": Prior(
        -1.0, 1.0, 1.0, "softplus", "gamma_mu", r"$\gamma_\mu$", "Reaction-time scale",
        "Typical reaction time (scales the mean decision time)", "measurement",
    ),
    "epistemic_precision": Prior(
        -1.0, 1.0, 1.0, "softplus", "gamma_lambda", r"$\gamma_\lambda$", "Reaction-time noise",
        "Variability of reaction times (scales the decision-time shape; higher = less variable)", "measurement",
    ),
    "epistemic_drift": Prior(
        0.54, 1.0, 1.0, "softplus", "gamma_e", r"$\gamma_e$", "Reaction-time epistemic effect",
        "How the information to be gained changes reaction-time variability", "measurement",
    ),
    "non_decision_time": Prior(
        0.0, 1.0, 1.0, "sigmoid", "tau", r"$\tau$", "Non-decision time",
        "Time for perception and movement (fraction of the fastest valid RT)", "measurement",
    ),
}  # fmt: skip

PARAMS: dict[str, Prior] = {**CORE, **NUISANCE}

#: Plain-text symbols used in tables and logs.
SYMBOLS: dict[str, str] = {name: p.symbol for name, p in PARAMS.items()}

#: The parameter at the centre of the paper: growth of uncertainty about unchosen options.
D_SIGMA = "uncertainty_growth"


def transform(name: str, x):
    """Map an unconstrained value of parameter ``name`` to its natural scale."""
    return TRANSFORMS[PARAMS[name].transform](x)
