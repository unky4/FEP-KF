"""Preprocessing of the two-armed bandit fMRI (SPM25), one subject per call.

Steps: discard the first 4 volumes; realign to the subject's mean image; normalise to MNI (unified
segmentation of the mean EPI, affine regularisation "ICBM European brains"), 2 mm voxels; smooth
8 mm FWHM. No slice-timing correction.

Header fixes for subjects whose normalisation fails QC (``fep-kf fmri-qc``):

``--flipz``
    Reverse the slice axis in the header (data unchanged). Some images are stored with the slices
    in the opposite order (first slice = top of the head), so they are upside down with the shared
    header.
``--com``
    Move the image origin to the brain's centre of mass before realignment (translation only,
    header change).
``--prealign TEMPLATE``
    After realignment, rigid-body coregistration (estimate only) of the mean EPI, and the realigned
    images with it, to an EPI template (``fep-kf fmri-epi-template``). Scripted equivalent of manual
    reorientation for strongly tilted heads.

Outputs in ``$FEP_RESULTS/fmri/preproc/<id>/``: ``swr<id>.nii`` (analysis input) and
``rp_<id>.txt`` (motion parameters).

Usage::

    fep-kf fmri-preprocess --id <id>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from ...utils import configure_logging, ensure_dir
from ..paths import StudyPaths
from .spm import N_DISCARD, N_VOLUMES, SPM, volume_list

log = logging.getLogger(__name__)

FWHM_MM = 8.0
VOXEL_MM = 2.0
BOUNDING_BOX = np.array([[-78.0, -112, -70], [78, 76, 85]])


def source_name(sid: str) -> str:
    """Raw image file name for a model subject ID (patient numbers are stored without zero padding)."""
    return f"s{int(sid[1:])}.nii" if sid.startswith("s") else f"{sid}.nii"


def _with_affine(img, affine):
    import nibabel as nib

    out = nib.Nifti1Image(np.asarray(img.dataobj), affine, img.header)
    out.set_qform(affine, 1)
    out.set_sform(affine, 1)
    return out


def write_trimmed_input(src: Path, dst: Path, flipz: bool, centre_of_mass: bool) -> None:
    """Copy ``src`` without the dummy volumes, applying the optional header fixes."""
    import nibabel as nib
    from scipy import ndimage

    img = nib.load(src)
    if img.shape[3] != N_VOLUMES:
        raise ValueError(f"{src}: expected {N_VOLUMES} volumes, found shape {img.shape}")
    out = img.slicer[..., N_DISCARD:]
    if flipz:  # slice k -> (nz - 1) - k, same mm coverage
        aff = out.affine.copy()
        aff[:3, 3] += aff[:3, 2] * (out.shape[2] - 1)
        aff[:3, 2] *= -1
        out = _with_affine(out, aff)
    if centre_of_mass:
        aff = out.affine.copy()
        com = aff @ np.r_[ndimage.center_of_mass(np.asarray(out.dataobj).mean(3)), 1]
        aff[:3, 3] -= com[:3]
        out = _with_affine(out, aff)
        log.info("centre of mass moved to origin, shift (mm): %s", np.round(-com[:3], 1))
    nib.save(out, dst)


def preprocess(spm: SPM, subject_dir: Path, sid: str, prealign: str | None) -> None:
    image = subject_dir / f"{sid}.nii"
    tpm = spm.directory() / "tpm" / "TPM.nii"
    col = spm.column

    realign = {
        "data": col([col(volume_list(image))]),
        "eoptions": {"quality": 0.9, "sep": 4.0, "fwhm": 5.0, "rtm": 1.0, "interp": 2.0,
                     "wrap": np.zeros(3), "weight": ""},
        "roptions": {"which": np.array([2.0, 1.0]), "interp": 4.0, "wrap": np.zeros(3), "mask": 1.0,
                     "prefix": "r"},  # register to mean; write all images + mean
    }  # fmt: skip
    spm.run({"spm": {"spatial": {"realign": {"estwrite": realign}}}})

    mean_image = f"{subject_dir / f'mean{sid}.nii'},1"
    realigned = volume_list(subject_dir / f"r{sid}.nii")
    if prealign:
        coreg = {
            "ref": col([prealign + ",1"]),
            "source": col([mean_image]),
            "other": col(realigned),
            "eoptions": {
                "cost_fun": "nmi",
                "sep": np.array([4.0, 2.0]),
                "tol": np.array([0.02, 0.02, 0.02, 0.001, 0.001, 0.001, 0.01, 0.01, 0.01, 0.001, 0.001, 0.001]),
                "fwhm": np.array([7.0, 7.0]),
            },
        }
        spm.run({"spm": {"spatial": {"coreg": {"estimate": coreg}}}})

    normalise = {
        "subj": {"vol": col([mean_image]), "resample": col(realigned)},
        "eoptions": {"biasreg": 0.0001, "biasfwhm": 60.0, "tpm": col([str(tpm)]),
                     "affreg": "mni",  # ICBM space template - European brains
                     "reg": np.array([0, 0.001, 0.5, 0.05, 0.2]), "fwhm": 0.0, "samp": 3.0},
        "woptions": {"bb": BOUNDING_BOX, "vox": np.full(3, VOXEL_MM), "interp": 4.0, "prefix": "w"},
    }  # fmt: skip
    spm.run({"spm": {"spatial": {"normalise": {"estwrite": normalise}}}})

    smooth = {"data": col(volume_list(subject_dir / f"wr{sid}.nii")), "fwhm": np.full(3, FWHM_MM),
              "dtype": 0.0, "im": 0.0, "prefix": "s"}  # fmt: skip
    spm.run({"spm": {"spatial": {"smooth": smooth}}})
    (subject_dir / f"wr{sid}.nii").unlink()  # keep r (realigned) and swr (analysis input)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", required=True, help="model subject ID")
    ap.add_argument("--com", action="store_true", help="move the origin to the centre of mass")
    ap.add_argument("--flipz", action="store_true", help="reverse the slice axis in the header")
    ap.add_argument("--prealign", metavar="TEMPLATE", help="coregister to this EPI template first")
    args = ap.parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()

    subject_dir = ensure_dir(paths.fmri_preproc / args.id)
    trimmed = subject_dir / f"{args.id}.nii"
    if args.com or args.flipz or not trimmed.exists():
        write_trimmed_input(paths.fmri_raw / source_name(args.id), trimmed, args.flipz, args.com)
    preprocess(SPM(), subject_dir, args.id, args.prealign)
    log.info("done %s", args.id)


if __name__ == "__main__":
    main()
