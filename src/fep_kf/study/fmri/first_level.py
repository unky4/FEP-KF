"""First-level fMRI models of the two-armed bandit (SPM25), one subject per call.

Event-related design: delta functions (duration 0), canonical HRF without derivatives, the 6
realignment parameters, high-pass filter 128 s and AR(1). Four separate models, each with at most
one parametric modulator (orthogonalisation off):

======= ================================================ ======================
Model   Conditions                                       Contrast
======= ================================================ ======================
``pe``  choice + outcome x prediction error              prediction error
``win`` choice + win outcome + no-win outcome            win - no-win
``ev``  choice + outcome x expected value (chosen)       expected value
``unc`` choice x chosen-option uncertainty + outcome     uncertainty
======= ================================================ ======================

Choice event = options shown; outcome event = outcome shown. Regressors from ``fmri-regressors``.

``--z`` z-scores the parametric signal within subject (mean 0, SD 1), so the beta is the BOLD change
per subject-SD of the model signal and group contrasts are not driven by group differences in the
signal's spread (ev and unc vary about half as much in patients). This is the reported analysis.

Output: ``$FEP_RESULTS/fmri/first_level[_z]/<model>/<id>/con_0001.nii``.

Usage::

    fep-kf fmri-first-level --id <id> --z
"""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

import numpy as np
import pandas as pd

from ...utils import configure_logging, ensure_dir
from ..paths import StudyPaths
from .spm import SPM, TR, volume_list

log = logging.getLogger(__name__)

MODELS = ("pe", "win", "ev", "unc")
PARAMETRIC = ("pe", "ev", "unc")
HIGH_PASS_S = 128.0


def first_level_dir(z: bool, tag: str = "") -> str:
    return ("first_level_z" if z else "first_level") + tag


def load_subject_regressors(paths: StudyPaths, sid: str, zscore: bool) -> dict[str, np.ndarray]:
    reg = pd.read_csv(paths.fmri_regressors)
    reg = reg[sid == reg.ID].sort_values("trial_ID")
    if reg.empty:
        raise ValueError(f"no regressors for {sid} in {paths.fmri_regressors}")
    r = {k: reg[k].to_numpy(float) for k in (*PARAMETRIC, "outcomes", "onsets_pics_presentation", "onsets_outcome")}
    if zscore:
        for k in PARAMETRIC:
            r[k] = (r[k] - r[k].mean()) / r[k].std()
    return r


def condition(spm: SPM, name: str, onsets: np.ndarray, pmod: tuple[str, np.ndarray] | None = None) -> dict:
    """One SPM condition; events before the first retained volume (onset < 0) are dropped."""
    keep = onsets >= 0
    c = {"name": name, "onset": onsets[keep].reshape(-1, 1), "duration": 0.0, "tmod": 0.0, "orth": 0.0}
    if pmod is None:
        c["pmod"] = spm.empty_struct()
    else:
        c["pmod"] = spm.Struct.from_any({"name": pmod[0], "param": pmod[1][keep].reshape(-1, 1), "poly": 1.0})
    return c


def designs(spm: SPM, r: dict[str, np.ndarray], shift: float) -> dict[str, tuple[list[dict], list[float]]]:
    """Conditions and contrast weights of each model."""
    choice, outcome = r["onsets_pics_presentation"] + shift, r["onsets_outcome"] + shift
    win = r["outcomes"] == 1
    if win.all() or not win.any():
        raise ValueError("need both win and no-win outcomes")
    return {
        "pe": ([condition(spm, "choice", choice), condition(spm, "outcome", outcome, ("pe", r["pe"]))], [0, 0, 1]),
        "win": (
            [
                condition(spm, "choice", choice),
                condition(spm, "win", outcome[win]),
                condition(spm, "nowin", outcome[~win]),
            ],
            [0, 1, -1],
        ),
        "ev": ([condition(spm, "choice", choice), condition(spm, "outcome", outcome, ("ev", r["ev"]))], [0, 0, 1]),
        "unc": ([condition(spm, "choice", choice, ("unc", r["unc"])), condition(spm, "outcome", outcome)], [0, 1, 0]),
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", required=True)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--z", action="store_true", help="z-score the parametric signals within subject")
    ap.add_argument("--shift", type=float, default=0.0, help="timing test: add to all onsets (s)")
    ap.add_argument("--tag", default="", help="suffix for the output folder")
    args = ap.parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()
    sid = args.id

    r = load_subject_regressors(paths, sid, args.z)
    pre = paths.fmri_preproc / sid
    scans = volume_list(pre / f"swr{sid}.nii")
    motion = str(pre / f"rp_{sid}.txt")

    spm = SPM()
    col = spm.column
    for model in args.models:
        conds, weights = designs(spm, r, args.shift)[model]
        out = ensure_dir(paths.fmri / first_level_dir(args.z, args.tag) / model / sid)
        (out / "SPM.mat").unlink(missing_ok=True)
        spec = {
            "dir": col([str(out)]),
            "timing": {"units": "secs", "RT": TR, "fmri_t": 16.0, "fmri_t0": 8.0},
            "sess": {
                "scans": col(scans),
                "cond": spm.Struct.from_any(conds).reshape([1, -1]),
                "multi": col([""]),
                "regress": spm.empty_struct(),
                "multi_reg": col([motion]),
                "hpf": HIGH_PASS_S,
            },
            "fact": spm.empty_struct(),
            "bases": {"hrf": {"derivs": np.array([0.0, 0.0])}},
            "volt": 1.0,
            "global": "None",
            "mthresh": 0.8,
            "mask": col([""]),
            "cvi": "AR(1)",
        }
        spm.run({"spm": {"stats": {"fmri_spec": spec}}})
        spmmat = col([str(out / "SPM.mat")])
        spm.run(
            {"spm": {"stats": {"fmri_est": {"spmmat": spmmat, "write_residuals": 0.0, "method": {"Classical": 1.0}}}}}
        )
        contrast = spm.Struct.from_any(
            {"tcon": {"name": model, "weights": np.array(weights, float), "sessrep": "none"}}
        )
        spm.run(
            {"spm": {"stats": {"con": {"spmmat": spmmat, "consess": spm.Cell.from_any([contrast]), "delete": 1.0}}}}
        )
        log.info("done %s %s", sid, model)


if __name__ == "__main__":
    main()
