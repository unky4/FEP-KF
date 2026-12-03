"""Normalisation QC: mean normalised EPI with the outline of SPM's grey-matter tissue prior.

Three orthogonal slices through MNI (0, -18, 10); red contour = grey-matter TPM at 0.5.

Writes ``$FEP_RESULTS/fmri/qc/<id>_norm.png``.

Usage::

    fep-kf fmri-qc <id> [<id> ...]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from ...utils import configure_logging, ensure_dir
from ..paths import StudyPaths

log = logging.getLogger(__name__)

N_FRAMES = 20
SLICE_MNI = (0, -18, 10)


def main(argv: Sequence[str] | None = None) -> None:
    import nibabel as nib
    from nibabel.processing import resample_from_to

    from .spm import spm_directory

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ids", nargs="+", help="subject IDs")
    ap.add_argument("--tpm", type=Path, help="SPM TPM.nii (default: <SPM dir>/tpm/TPM.nii)")
    args = ap.parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()
    out_dir = ensure_dir(paths.fmri / "qc")
    tpm = args.tpm or spm_directory() / "tpm" / "TPM.nii"
    grey_matter = nib.load(tpm).slicer[..., 0]

    for sid in args.ids:
        img = nib.load(paths.fmri_preproc / sid / f"swr{sid}.nii")
        mean = nib.Nifti1Image(np.asarray(img.dataobj[..., :N_FRAMES]).mean(-1), img.affine)
        gm = resample_from_to(grey_matter, mean, order=1).get_fdata()
        m = mean.get_fdata()
        c = [int(x) for x in np.round(np.linalg.inv(img.affine) @ [*SLICE_MNI, 1])[:3]]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        slices = [(m[c[0]], gm[c[0]]), (m[:, c[1]], gm[:, c[1]]), (m[:, :, c[2]], gm[:, :, c[2]])]
        for ax, (sl, g) in zip(axes, slices):
            ax.imshow(sl.T, origin="lower", cmap="gray")
            ax.contour(g.T, [0.5], colors="r", linewidths=0.6)
            ax.axis("off")
        fig.suptitle(f"{sid}: normalised EPI, red = SPM grey-matter TPM 0.5")
        fig.savefig(out_dir / f"{sid}_norm.png", dpi=80)
        plt.close(fig)
        log.info("qc %s", sid)


if __name__ == "__main__":
    main()
