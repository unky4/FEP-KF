"""Parameter recovery: simulate datasets from the posterior of a fit, then refit them.

One synthetic dataset per call (``--idx``):

1. Take a random posterior draw of the group-level values of the source fit (draw indices chosen
   once with seed 123).
2. Create new people: subject value = draw's group values + draw's sd * z with fresh z ~ N(0, 1);
   same subjects, groups, trials and reward sequences as the real data.
3. Simulate choices and RTs; a trial counts as missed if the simulated RT is outside the
   response window (``--valid-rt``, default 0.2-4 s, in seconds before any RT rescaling).
4. Refit with the same model and sampler settings.
5. Save, per subject and parameter (untransformed scale): true value, posterior median, 50% and
   95% HDI and whether the truth is inside; plus the group-level values.

Writes ``$FEP_RESULTS/model/recovery/<source_fit>/dataset_<idx>/{subjects,group}.csv`` and
``diagnostics.json``. Summarise with ``fep-kf recovery-summary``; run many datasets in parallel
with ``scripts/run_recovery.sh``.

Usage::

    fep-kf recover --idx 0
"""

from __future__ import annotations

import argparse
import logging
import time
from typing import Sequence

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpyro import handlers
from numpyro.infer import MCMC, NUTS

from ..data import load_fit_data
from ..groups import CONTROLS, GROUPS, PATIENTS
from ..model.hierarchical import GROUP_KINDS, group_sites, is_group_site, joint_model, task_codes
from ..model.parameters import PARAMS
from ..paths import Paths
from ..utils import DEVICES, configure_device, configure_logging, ensure_dir, read_json, write_json

log = logging.getLogger(__name__)

DRAW_SEED = 123
Z_SEED_OFFSET = 1000
SIM_SEED_OFFSET = 2000
VALID_RT_RANGE = (0.2, 4.0)  # seconds, before any RT rescaling


def untransformed(g: dict, name: str, task: str, is_patient: np.ndarray, code: dict[str, float]) -> np.ndarray:
    """Subject values on the unconstrained scale from group values and z (draws x subjects)."""
    v = (
        g[f"{name}_mu"][..., None]
        + is_patient * g[f"{name}_b_patients"][..., None]
        + g[f"{name}_sd"][..., None] * g[f"{name}_z_{task}"]
    )
    if f"{name}_b_task" in g:
        v = v + code[task] * g[f"{name}_b_task"][..., None]
    return v


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--idx", type=int, required=True, help="dataset index (0-based)")
    ap.add_argument("--source-fit", default="main")
    ap.add_argument("--num-datasets", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=3000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--valid-rt", nargs=2, type=float, default=VALID_RT_RANGE, metavar=("LO", "HI"))
    ap.add_argument("--device", choices=DEVICES, default="cpu", help="compute device (default: cpu; see README)")
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    chain_method = configure_device(args.device, args.chains)  # before JAX's first computation
    configure_logging()
    paths = Paths.from_env()
    src = paths.fit_dir(args.source_fit)
    cfg = read_json(src / "config.json")
    out_dir = ensure_dir(paths.recovery / args.source_fit / f"dataset_{args.idx:03d}")
    task_terms = tuple(cfg["task_terms"])
    data = load_fit_data(paths, cfg)
    code = task_codes(list(data)) if len(data) == 2 and task_terms else {}

    # 1. Random posterior draw of the group-level values
    post = az.from_netcdf(str(src / "fit.nc")).posterior
    n_chains, n_draws = post.sizes["chain"], post.sizes["draw"]
    flat = np.random.RandomState(DRAW_SEED).randint(0, n_chains * n_draws, size=args.num_datasets)[args.idx]
    chain, draw = np.unravel_index(flat, (n_chains, n_draws))
    truth = {v: jnp.array(post[v].values[chain, draw]) for v in group_sites(post)}

    # 2. New people
    rng = np.random.default_rng(Z_SEED_OFFSET + args.idx)
    for t, d in data.items():
        for name in PARAMS:
            truth[f"{name}_z_{t}"] = jnp.array(rng.standard_normal(d["group"].shape[0]))

    # 3. Simulate: the synthetic person responds and learns on every trial; then missed = RT out of range
    gen = {t: {**d, "is_valid": jnp.ones_like(d["is_valid"])} for t, d in data.items()}
    trace = handlers.trace(handlers.substitute(joint_model, data=truth)).get_trace(
        data=gen, task_terms=task_terms, key=jax.random.PRNGKey(SIM_SEED_OFFSET + args.idx)
    )
    sim = {}
    lo, hi = args.valid_rt
    for t, d in data.items():
        d = dict(d)
        rts = np.array(trace[f"sim_rts_{t}"]["value"])
        secs = rts / d["rt_scale"]
        valid = ((secs >= lo) & (secs <= hi)).astype(float)
        d["choices"] = trace[f"sim_choices_{t}"]["value"]
        d["reaction_times"] = jnp.array(rts)
        d["is_valid"] = jnp.array(valid)
        d["min_valid_rt"] = jnp.array(np.where(valid == 1, rts, np.inf).min(axis=1))
        sim[t] = d

    # 4. Refit (seed 0, as the fit to the real data)
    mcmc = MCMC(
        NUTS(joint_model),
        num_warmup=args.warmup,
        num_samples=args.samples,
        num_chains=args.chains,
        chain_method=chain_method,
        progress_bar=False,
    )
    t0 = time.time()
    mcmc.run(jax.random.PRNGKey(0), data=sim, task_terms=task_terms)
    idata = az.from_numpyro(mcmc)
    rp = idata.posterior

    # 5. Save
    true_g = {k: np.asarray(v) for k, v in truth.items()}
    rec_g = {
        v: rp[v].values.reshape(-1, *rp[v].shape[2:]) for v in rp.data_vars if "_z_" in v or is_group_site(v)
    }  # group values + z (not the transformed subject sites)

    rows = []
    for t, d in data.items():
        is_patient = np.asarray(d["group"] == GROUPS[PATIENTS], dtype=float)
        for name in PARAMS:
            tv = untransformed(true_g, name, t, is_patient, code)
            rv = untransformed(rec_g, name, t, is_patient, code)  # draws x subjects
            for s in range(rv.shape[1]):
                h95 = az.hdi(rv[:, s], hdi_prob=0.95)
                h50 = az.hdi(rv[:, s], hdi_prob=0.50)
                rows.append(
                    {
                        "task": t,
                        "subject": d["ids"][s],
                        "group": PATIENTS if is_patient[s] else CONTROLS,
                        "parameter": name,
                        "true": float(tv[s]),
                        "median": float(np.median(rv[:, s])),
                        "hdi95_lo": h95[0],
                        "hdi95_hi": h95[1],
                        "in_hdi95": bool(h95[0] <= tv[s] <= h95[1]),
                        "hdi50_lo": h50[0],
                        "hdi50_hi": h50[1],
                        "in_hdi50": bool(h50[0] <= tv[s] <= h50[1]),
                    }
                )
    pd.DataFrame(rows).to_csv(out_dir / "subjects.csv", index=False)

    group_rows = []
    for name in PARAMS:
        for kind in GROUP_KINDS:
            k = f"{name}_{kind}"
            if k in rec_g:
                h95 = az.hdi(rec_g[k], hdi_prob=0.95)
                group_rows.append(
                    {
                        "site": k,
                        "true": float(true_g[k]),
                        "median": float(np.median(rec_g[k])),
                        "hdi95_lo": h95[0],
                        "hdi95_hi": h95[1],
                        "in_hdi95": bool(h95[0] <= true_g[k] <= h95[1]),
                    }
                )
    pd.DataFrame(group_rows).to_csv(out_dir / "group.csv", index=False)

    summary = az.summary(idata, var_names=group_sites(rp))
    minutes = (time.time() - t0) / 60
    write_json(
        {
            "idx": args.idx,
            "posterior_draw": [int(chain), int(draw)],
            "divergences": int(idata.sample_stats["diverging"].sum()),
            "max_rhat": float(summary["r_hat"].max()),
            "minutes": minutes,
            "missed_trials": {t: float(1 - np.asarray(sim[t]["is_valid"]).mean()) for t in sim},
        },
        out_dir / "diagnostics.json",
    )
    log.info("done dataset %d in %.1f min", args.idx, minutes)


if __name__ == "__main__":
    main()
