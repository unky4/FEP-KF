"""Trial-wise fMRI regressors for the two-armed bandit, from the main joint fit.

For each subject, the model is run on the subject's actual choices and outcomes with each of 1000
posterior draws of that subject's parameters, and averaged over draws. Quantities are in outcome
units (divided by the subject's phi), so prediction error = outcome - expected value exactly:

* ``pe``  - prediction error at outcome
* ``ev``  - expected value of the chosen option at outcome (before the update)
* ``unc`` - uncertainty (SD) of the chosen option at choice (before the update)

Only trials with a choice and an outcome are events (missed trials have no onsets in the trial
file). Onsets are in seconds from the first retained volume. Subject-specific onset corrections
(see ``--onset-corrections``) are read from a local file that is not part of the repository.

Writes ``$FEP_RESULTS/fmri/regressors.csv`` and ``regressor_checks.txt``.

Usage::

    fep-kf fmri-regressors
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from ...data import fit_data, is_patient
from ...groups import CONTROLS, PATIENTS
from ...model.fep_kalman import run_task
from ...model.hierarchical import subject_draws
from ...model.parameters import PARAMS
from ...utils import configure_logging, ensure_dir, write_text
from ..paths import StudyPaths

log = logging.getLogger(__name__)

N_DRAWS = 1000
SEED = 0
ONSET_COLUMNS = ["onsets_pics_presentation", "onsets_outcome"]

# Timing: the trial-file onsets are relative to the first scanner pulse, which includes the dummy
# scans that were not saved, so they are shifted by N_DISCARD * TR (4 x 2.5 s) to the first
# retained volume.
ONSET_SHIFT = -10.0
#: Optional per-subject corrections (seconds, added on top of ONSET_SHIFT) for scanner logs with
#: irregular pulse logging. Two columns, ``ID`` and ``shift``, tab- or whitespace-separated.
ONSET_CORRECTIONS = Path("configs/onset_corrections.tsv")


def read_onset_corrections(path: Path) -> dict[str, float]:
    """``{ID: shift}`` from ``path``; empty if the file does not exist. ``#`` starts a comment."""
    if not path.exists():
        log.info("no onset corrections file (%s); none applied", path)
        return {}
    table = pd.read_csv(path, sep=r"\s+", comment="#", header=None, names=["ID", "shift"], dtype={"ID": str})
    return dict(zip(table["ID"], table["shift"].astype(float)))


def model_regressors(d: dict, draws: dict[str, np.ndarray], idx: np.ndarray) -> tuple[np.ndarray, ...]:
    """Posterior-mean pe, ev and unc, each ``(S, T)``, in outcome units."""

    @jax.jit
    def one_draw(p):
        out = run_task(p, d)
        phi = p["reward_scaling"][:, None]
        return out["prediction_error"] / phi, out["value_chosen"] / phi, out["unc_chosen"] / phi

    acc = None
    for i in idx:
        r = one_draw({n: jnp.array(draws[n][i]) for n in PARAMS})
        acc = r if acc is None else tuple(a + b for a, b in zip(acc, r))
    return tuple(np.asarray(a) / len(idx) for a in acc)


def aligned_trials(trials: pd.DataFrame, corrections: dict[str, float] | None = None) -> pd.DataFrame:
    tr = trials[["ID", "trial_ID", "is_valid", "outcomes", *ONSET_COLUMNS]].copy()
    tr[ONSET_COLUMNS] += ONSET_SHIFT
    for sid, shift in (corrections or {}).items():
        tr.loc[sid == tr.ID, ONSET_COLUMNS] += shift
    return tr


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", default="main")
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument(
        "--onset-corrections",
        type=Path,
        default=ONSET_CORRECTIONS,
        help=f"per-subject onset shifts in seconds (default: {ONSET_CORRECTIONS}, if present)",
    )
    args = ap.parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()
    out_dir = ensure_dir(paths.fmri)

    d = fit_data(paths, args.fit)["binary"]
    posterior = az.from_netcdf(str(paths.fit_dir(args.fit) / "fit.nc")).posterior
    draws = subject_draws(posterior, "binary", len(d["ids"]))
    idx = np.random.default_rng(SEED).choice(next(iter(draws.values())).shape[0], args.draws, replace=False)
    pe, ev, unc = model_regressors(d, draws, idx)

    patient = is_patient(d)
    rows = [
        {
            "ID": sid,
            "trial_ID": t + 1,
            "group": PATIENTS if patient[s] else CONTROLS,
            "valid": int(d["is_valid"][s, t]),
            "pe": pe[s, t],
            "ev": ev[s, t],
            "unc": unc[s, t],
        }
        for s, sid in enumerate(d["ids"])
        for t in range(pe.shape[1])
    ]
    trials = aligned_trials(pd.read_csv(paths.binary_trials), read_onset_corrections(args.onset_corrections))
    reg = pd.DataFrame(rows).merge(trials, on=["ID", "trial_ID"], how="left")
    # Events = trials valid in the trial file (choice made, outcome shown). The model input also
    # treats RTs < 0.2 s as missed; those trials still happened, so they are kept as events with the
    # model's values at that trial (the model computes them but does not learn from the trial).
    if not (reg["valid"] <= reg["is_valid"]).all():
        raise ValueError("a trial is valid in the model input but not in the trial file")
    n_fast = int(((reg["is_valid"] == 1) & (reg["valid"] == 0)).sum())
    reg = reg[reg.is_valid == 1].drop(columns=["valid"])
    reg.to_csv(paths.fmri_regressors, index=False)

    lines = [
        f"Fast (<0.2 s) trials kept as events: {n_fast}",
        f"max |outcome - (ev + pe)| = {np.abs(reg.outcomes - reg.ev - reg.pe).max():.2e}",
        "",
        "Per-subject correlation with the outcome (median [min, max]):",
    ]
    for col in ("pe", "ev", "unc"):
        r = reg.groupby("ID").apply(lambda x, col=col: np.corrcoef(x["outcomes"], x[col])[0, 1], include_groups=False)
        lines.append(f"  {col}: {r.median():.2f} [{r.min():.2f}, {r.max():.2f}]")
    lines += ["", "Valid trials per subject: " + ", ".join(f"{k} {v}" for k, v in reg.groupby("ID").size().items())]
    write_text("\n".join(lines), out_dir / "regressor_checks.txt")
    log.info("\n%s", "\n".join(lines))


if __name__ == "__main__":
    main()
