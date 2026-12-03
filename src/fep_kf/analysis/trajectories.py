"""Trial-by-trial model quantities (beliefs, learning signals, choice probabilities) of a fit.

For each task, the model is run on every participant's own choices and outcomes with a random
subset of posterior draws of their parameters, and each quantity is averaged over draws
(posterior mean). Nothing is simulated.

Output: one NetCDF file per task, ``$FEP_RESULTS/model/fits/<fit>/trajectories_<task>.nc``, with
labelled dimensions ``subject`` (ID, group), ``trial`` and ``option`` (1-based, as in the input
data). NetCDF rather than CSV because the quantities have different shapes (per trial, and per
trial and option) and the two tasks differ in participants, trials and options; it is the same
format as ``fit.nc``. To get a long table::

    import xarray as xr
    xr.open_dataset("trajectories_bandit.nc")[["prediction_error", "kalman_gain"]].to_dataframe()

All model quantities are in model units (outcome x reward scaling phi), where outcomes are
divided by the largest outcome in the data (file attribute ``reward_scale``) to lie between 0 and
1. Quantities that need a response (prediction error, Kalman gain, chosen-option values) are NaN
on missed trials, on which the model does not learn. Reaction times are model input, i.e.
two-armed RTs are rescaled to the four-armed median (``fep-kf rt-summary``).

Usage::

    fep-kf trajectories --fit main
"""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from ..data import TaskData, is_patient, load_fit_data
from ..groups import CONTROLS, PATIENTS
from ..model.fep_kalman import run_task
from ..model.hierarchical import subject_draws
from ..model.parameters import PARAMS
from ..paths import Paths
from ..utils import configure_logging, read_json

log = logging.getLogger(__name__)

N_DRAWS = 500
SEED = 0

#: Exported model quantities: name -> (description, defined on missed trials).
QUANTITIES: dict[str, tuple[str, bool]] = {
    "p_choice": ("Choice probability of each option", True),
    "values": ("Expected value of each option at choice, before the update", True),
    "uncertainty": ("Uncertainty (SD) of each option at choice, before the update", True),
    "volatility": ("Volatility estimate sigma_w (SD) after the trial's update", True),
    "epistemic_chosen": ("Epistemic value of the chosen option, log(1 + s_c^2 / sigma_w^2)", False),
    "value_chosen": ("Expected value of the chosen option at choice", False),
    "unc_chosen": ("Uncertainty (SD) of the chosen option at choice", False),
    "prediction_error": ("Prediction error phi * outcome - value of the chosen option", False),
    "kalman_gain": ("Learning rate of the chosen option (Kalman gain)", False),
}


def posterior_mean_trajectories(d: TaskData, draws: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    """Posterior mean of every exported quantity, ``(S, T)`` or ``(S, T, O)``."""

    @jax.jit
    def one_draw(p):
        out = run_task(p, d)
        return {k: out[k] for k in QUANTITIES}

    acc: dict[str, jnp.ndarray] | None = None
    for i in idx:
        r = one_draw({n: jnp.array(draws[n][i]) for n in PARAMS})
        acc = r if acc is None else {k: acc[k] + r[k] for k in acc}
    return {k: np.asarray(v) / len(idx) for k, v in acc.items()}


def to_dataset(task: str, d: TaskData, means: dict[str, np.ndarray], draws: dict[str, np.ndarray]) -> xr.Dataset:
    n_subj, n_trials, n_opt = d["reinforcements"].shape
    valid = np.asarray(d["is_valid"]) == 1
    choice = np.asarray(d["choices"])
    reinf = np.asarray(d["reinforcements"])
    st = ("subject", "trial")

    ds = xr.Dataset(
        coords={
            "subject": list(d["ids"]),
            "group": ("subject", np.where(is_patient(d), PATIENTS, CONTROLS)),
            "trial": np.arange(1, n_trials + 1),
            "option": np.arange(1, n_opt + 1),
        },
        attrs={"task": task, "reward_scale": d["reward_scale"]},
    )
    ds["is_valid"] = (st, valid.astype(np.int8), {"description": "1 = response given and used by the model"})
    ds["choice"] = (st, np.where(valid, choice + 1, np.nan), {"description": "Chosen option (NaN if missed)"})
    outcome = np.take_along_axis(reinf, choice[..., None], axis=-1)[..., 0]
    ds["outcome"] = (
        st,
        np.where(valid, outcome, np.nan),
        {"description": "Outcome of the chosen option / reward_scale"},
    )
    ds["reaction_time"] = (st, np.where(valid, np.asarray(d["reaction_times"]), np.nan), {"description": "RT (s)"})

    for name, (desc, on_missed) in QUANTITIES.items():
        x = means[name]
        if not on_missed:
            x = np.where(valid, x, np.nan)
        dims = (*st, "option") if x.ndim == 3 else st
        ds[name] = (dims, x, {"description": desc, "units": "model units (outcome x phi)"})

    for name, prior in PARAMS.items():
        ds[name] = ("subject", draws[name].mean(axis=0), {"description": f"{prior.label}: posterior mean"})
    return ds


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", default="main", help="name of the fit (folder under model/fits/)")
    ap.add_argument("--draws", type=int, default=N_DRAWS, help="posterior draws to average over")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    configure_logging()
    paths = Paths.from_env()
    fit_dir = paths.fit_dir(args.fit)

    cfg = read_json(fit_dir / "config.json")
    data = load_fit_data(paths, cfg)
    posterior = az.from_netcdf(str(fit_dir / "fit.nc")).posterior
    n_total = posterior.sizes["chain"] * posterior.sizes["draw"]
    idx = np.random.default_rng(args.seed).choice(n_total, min(args.draws, n_total), replace=False)

    for task, d in data.items():
        draws = subject_draws(posterior, task, len(d["ids"]))
        ds = to_dataset(task, d, posterior_mean_trajectories(d, draws, idx), draws)
        ds.attrs.update({"fit": args.fit, "n_draws": len(idx), "seed": args.seed})
        out = fit_dir / f"trajectories_{task}.nc"
        ds.to_netcdf(out, engine="h5netcdf")
        log.info("%s: %d subjects x %d trials -> %s", task, ds.sizes["subject"], ds.sizes["trial"], out)


if __name__ == "__main__":
    main()
