"""Second-level whole-brain model (exploratory), per first-level model.

Two-sample t-test controls vs patients (unequal variance) on the ``con_0001`` images. Contrasts:
1 all subjects positive, 2 all subjects negative, 3 controls > patients, 4 patients > controls.

Output: ``$FEP_RESULTS/fmri/second_level[_z]/<model>/``.

Usage::

    fep-kf fmri-second-level --model pe --z
"""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

import numpy as np
import pandas as pd

from ...groups import CONTROLS, PATIENTS
from ...utils import configure_logging, ensure_dir
from ..paths import StudyPaths
from .first_level import MODELS, first_level_dir

log = logging.getLogger(__name__)

#: Contrast name -> weights [controls, patients]; order = spmT_0001 ... spmT_0004.
CONTRASTS = {
    "all_pos": [0.5, 0.5],
    "all_neg": [-0.5, -0.5],
    "controls_gt_patients": [1, -1],
    "patients_gt_controls": [-1, 1],
}


def second_level_dir(z: bool, tag: str = "") -> str:
    return ("second_level_z" if z else "second_level") + tag


def main(argv: Sequence[str] | None = None) -> None:
    from .spm import SPM

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--z", action="store_true", help="use the z-scored first-level models")
    ap.add_argument("--exclude", nargs="*", default=[], help="subject IDs to leave out (sensitivity)")
    ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. _excl_p01p04")
    args = ap.parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()

    groups = pd.read_csv(paths.fmri_regressors, usecols=["ID", "group"]).drop_duplicates().set_index("ID")["group"]
    excluded = set(args.exclude)
    controls = sorted(i for i, g in groups.items() if g == CONTROLS and i not in excluded)
    patients = sorted(i for i, g in groups.items() if g == PATIENTS and i not in excluded)
    log.info("%d controls, %d patients; excluded: %s", len(controls), len(patients), sorted(excluded))

    first = paths.fmri / first_level_dir(args.z)

    def con_images(ids):
        return [f"{first / args.model / i / 'con_0001.nii'},1" for i in ids]

    spm = SPM()
    col = spm.column
    out = ensure_dir(paths.fmri / second_level_dir(args.z, args.tag) / args.model)
    (out / "SPM.mat").unlink(missing_ok=True)
    design = {
        "dir": col([str(out)]),
        "des": {"t2": {"scans1": col(con_images(controls)), "scans2": col(con_images(patients)),
                       "dept": 0.0, "variance": 1.0, "gmsca": 0.0, "ancova": 0.0}},
        "cov": spm.empty_struct(),
        "multi_cov": spm.empty_struct(),
        "masking": {"tm": {"tm_none": 1.0}, "im": 1.0, "em": col([""])},
        "globalc": {"g_omit": 1.0},
        "globalm": {"gmsca": {"gmsca_no": 1.0}, "glonorm": 1.0},
    }  # fmt: skip
    spm.run({"spm": {"stats": {"factorial_design": design}}})
    spmmat = col([str(out / "SPM.mat")])
    spm.run({"spm": {"stats": {"fmri_est": {"spmmat": spmmat, "write_residuals": 0.0, "method": {"Classical": 1.0}}}}})
    cons = spm.Cell.from_any(
        [
            spm.Struct.from_any({"tcon": {"name": n, "weights": np.array(w, float), "sessrep": "none"}})
            for n, w in CONTRASTS.items()
        ]
    )
    spm.run({"spm": {"stats": {"con": {"spmmat": spmmat, "consess": cons, "delete": 1.0}}}})
    log.info("done %s: controls %d, patients %d", args.model, len(controls), len(patients))


if __name__ == "__main__":
    main()
