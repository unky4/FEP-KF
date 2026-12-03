"""EPI template for ``fmri-preprocess --prealign``.

Voxelwise mean over subjects of each subject's normalised, smoothed EPI (mean of the first 20
volumes of ``swr<id>.nii``, scaled to its own global mean). Subjects whose normalisation failed QC
are left out with ``--exclude``.

Writes ``$FEP_RESULTS/fmri/preproc/epi_template.nii``.

Usage::

    fep-kf fmri-epi-template --exclude <id> [<id> ...]
"""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

import numpy as np

from ...utils import configure_logging
from ..paths import StudyPaths

log = logging.getLogger(__name__)

N_FRAMES = 20


def main(argv: Sequence[str] | None = None) -> None:
    import nibabel as nib

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exclude", nargs="*", default=[], help="subject IDs to leave out")
    args = ap.parse_args(argv)
    configure_logging()
    root = StudyPaths.from_env().fmri_preproc

    files = [f for f in sorted(root.glob("*/swr*.nii")) if f.parent.name not in args.exclude]
    if not files:
        raise FileNotFoundError(f"no swr*.nii images under {root}")
    acc, img = None, None
    for f in files:
        img = nib.load(f)
        m = np.asarray(img.dataobj[..., :N_FRAMES], dtype=np.float64).mean(-1)
        acc = m / m.mean() if acc is None else acc + m / m.mean()
    nib.save(nib.Nifti1Image((acc / len(files)).astype(np.float32), img.affine), root / "epi_template.nii")
    log.info("EPI template from %d subjects", len(files))


if __name__ == "__main__":
    main()
