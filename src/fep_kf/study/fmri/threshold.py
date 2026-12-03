"""Slotnick cluster-extent threshold of the second-level t maps.

Voxel p < ``--p`` (one-sided), clusters of at least ``--k`` contiguous 2 mm voxels. K comes from
Slotnick's ``cluster_threshold_beta`` (1000 iterations; acquisition 64x64x30, 3.75x3.75x5 mm,
8 mm FWHM, resampled to 2 mm; corrected p 0.05): k = 141 at voxel p 0.05, k = 124 at p 0.01.
Clusters are face-connected (6-connectivity), as in Slotnick's simulation.

Reads ``spmT_000{1..4}.nii`` from ``second_level[_z]/<model>/``; writes the thresholded maps
``<contrast>_slotnick.nii``, ``clusters.csv`` and ``threshold.json`` to
``second_level[_z]<tag>/[<model>/]`` (``--tag`` keeps several thresholds side by side).

Usage::

    fep-kf fmri-threshold --z --k 141 --p 0.05
    fep-kf fmri-threshold --z --k 124 --p 0.01 --tag _p01
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from ...utils import configure_logging, ensure_dir, write_json
from ..paths import StudyPaths
from .second_level import CONTRASTS, second_level_dir

log = logging.getLogger(__name__)

COLUMNS = ["model", "contrast", "voxels", "peak_t", "x", "y", "z", "df", "t_threshold"]


def degrees_of_freedom(img) -> float:
    """Error df from SPM's NIfTI description field, e.g. ``SPM{T_[54.0]}``."""
    return float(re.search(r"T_\[([\d.]+)\]", img.header["descrip"].item().decode()).group(1))


def threshold_map(t: np.ndarray, t_thr: float, k: int) -> tuple[np.ndarray, list[tuple[np.ndarray, int]]]:
    """Keep supra-threshold clusters of at least ``k`` voxels.

    Returns the thresholded map and, per surviving cluster, its mask and size.
    """
    labels, n = ndimage.label(t > t_thr)  # default structure = 6-connectivity
    sizes = ndimage.sum(np.ones_like(t), labels, range(1, n + 1))
    keep = np.zeros_like(t)
    clusters = []
    for c, size in enumerate(sizes, start=1):
        if size >= k:
            m = labels == c
            keep[m] = t[m]
            clusters.append((m, int(size)))
    return keep, clusters


def threshold_model(src: Path, dst: Path, p: float, k: int) -> list[dict]:
    import nibabel as nib

    rows = []
    for i, cname in enumerate(CONTRASTS, start=1):
        f = src / f"spmT_{i:04d}.nii"
        if not f.exists():
            continue
        img = nib.load(f)
        t = np.nan_to_num(img.get_fdata())
        df = degrees_of_freedom(img)
        t_thr = stats.t.isf(p, df)
        keep, clusters = threshold_map(t, t_thr, k)
        for m, size in clusters:
            ijk = np.unravel_index(np.argmax(np.where(m, t, -np.inf)), t.shape)
            xyz = img.affine @ np.r_[ijk, 1]
            rows.append(
                {"model": src.name, "contrast": cname, "voxels": size, "peak_t": round(float(t[ijk]), 2),
                 "x": int(xyz[0]), "y": int(xyz[1]), "z": int(xyz[2]), "df": df, "t_threshold": round(t_thr, 3)}
            )  # fmt: skip
        nib.save(nib.Nifti1Image(keep.astype(np.float32), img.affine), ensure_dir(dst) / f"{cname}_slotnick.nii")
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--k", type=int, required=True, help="minimum cluster size (voxels)")
    ap.add_argument("--p", type=float, default=0.05, help="voxel-level one-sided p")
    ap.add_argument("--z", action="store_true", help="use the z-scored models")
    ap.add_argument("--tag", default="", help="suffix of the output folder, e.g. _p01")
    args = ap.parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()
    src_root = paths.fmri / second_level_dir(args.z)
    dst_root = ensure_dir(paths.fmri / second_level_dir(args.z, args.tag))

    rows = []
    for model_dir in sorted(d for d in src_root.iterdir() if d.is_dir()):
        rows += threshold_model(model_dir, dst_root / model_dir.name, args.p, args.k)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(dst_root / "clusters.csv", index=False)
    write_json({"voxel_p": args.p, "k": args.k}, dst_root / "threshold.json")

    log.info("k = %d voxels, voxel p < %s", args.k, args.p)
    for r in rows:
        log.info(" ".join(f"{k}={r[k]}" for k in COLUMNS))
    if not rows:
        log.info("no clusters survive")


if __name__ == "__main__":
    main()
