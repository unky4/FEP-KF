"""AAL3 anatomical labels of the clusters surviving ``fmri-threshold``.

For each cluster: the AAL3 regions it overlaps, as % of the cluster's voxels (regions covering
>= 10% are listed; "% outside AAL3" = white matter, CSF or outside the brain), and up to 3 peaks
>= 8 mm apart (as in SPM's results table) with MNI coordinates and the AAL3 region at each peak
(1 mm atlas; if a peak lies outside AAL3, the nearest region within 4 mm is given, marked ``~``).
The 1 mm atlas is resampled to the 2 mm analysis grid (nearest neighbour) for the overlap %.
Clusters are the connected components (6-connectivity) of each ``<contrast>_slotnick.nii`` map.

Writes ``clusters_labelled.{csv,txt}`` and ``clusters_peaks.csv`` next to the thresholded maps.

Usage::

    fep-kf fmri-label --z [--tag _p01]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import ndimage

from ...utils import configure_logging, read_json, write_text
from ..paths import StudyPaths
from .second_level import CONTRASTS, second_level_dir

log = logging.getLogger(__name__)

ATLAS_FILE = "AAL3v1_1mm.nii"
MIN_PCT = 10
N_PEAKS = 3
PEAK_SEPARATION_MM = 8.0
NEAREST_MM = 4


class AAL3:
    """AAL3 atlas with region lookup at MNI coordinates."""

    def __init__(self, folder: Path) -> None:
        import nibabel as nib

        self.names: dict[int, str] = {}
        for line in (folder / f"{ATLAS_FILE}.txt").read_text().splitlines():
            p = line.split()
            if len(p) >= 2:
                self.names[int(p[0])] = p[1]
        self.image = nib.load(folder / ATLAS_FILE)
        self.labels = np.rint(self.image.get_fdata()).astype(int)
        self._inv_affine = np.linalg.inv(self.image.affine)
        r = NEAREST_MM
        offsets = np.array(
            [(i, j, k) for i in range(-r, r + 1) for j in range(-r, r + 1) for k in range(-r, r + 1)
             if i * i + j * j + k * k <= r**2]
        )  # fmt: skip
        self._offsets = offsets[np.argsort((offsets**2).sum(1))]  # nearest offsets first

    def name(self, label: int) -> str:
        return self.names.get(label, str(label))

    def label_at(self, xyz: np.ndarray) -> str:
        """Region at an MNI coordinate; nearest region within 4 mm marked with ``~``."""
        import nibabel as nib

        v = np.rint(nib.affines.apply_affine(self._inv_affine, xyz)).astype(int)
        for o in self._offsets:
            q = v + o
            if np.all(q >= 0) and np.all(q < self.labels.shape) and self.labels[tuple(q)]:
                return self.names.get(int(self.labels[tuple(q)]), "?") + ("" if not o.any() else "~")
        return "outside AAL3"

    def resampled_to(self, img) -> np.ndarray:
        from nibabel.processing import resample_from_to

        return np.rint(resample_from_to(self.image, img, order=0).get_fdata()).astype(int)


def peaks(t: np.ndarray, mask: np.ndarray, affine: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """Up to ``N_PEAKS`` local maxima of ``t`` within ``mask``, at least 8 mm apart."""
    import nibabel as nib

    local_max = (t == ndimage.maximum_filter(np.where(mask, t, -np.inf), size=3)) & mask
    ijk = np.argwhere(local_max)
    ijk = ijk[np.argsort(-t[tuple(ijk.T)])]
    kept: list[tuple[np.ndarray, float]] = []
    for v in ijk:
        xyz = nib.affines.apply_affine(affine, v)
        if all(np.linalg.norm(xyz - k[0]) >= PEAK_SEPARATION_MM for k in kept):
            kept.append((xyz, float(t[tuple(v)])))
        if len(kept) == N_PEAKS:
            break
    return kept


def label_clusters(root: Path, atlas: AAL3) -> tuple[list[dict], list[dict], list[str]]:
    import nibabel as nib

    rows, peak_rows, lines = [], [], []
    atlas_grid = None
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        model = d.name
        for cname in CONTRASTS:
            f = d / f"{cname}_slotnick.nii"
            if not f.exists():
                continue
            img = nib.load(f)
            if atlas_grid is None:
                atlas_grid = atlas.resampled_to(img)
            t = img.get_fdata()
            lab, n = ndimage.label(t > 0)
            clusters = sorted(range(1, n + 1), key=lambda c: -(lab == c).sum())
            lines.append(f"\n{model} {cname}: {n} cluster(s)" if n else f"\n{model} {cname}: none")
            for ci, c in enumerate(clusters, 1):
                m = lab == c
                size = int(m.sum())
                ids, counts = np.unique(atlas_grid[m], return_counts=True)
                pct = {int(i): 100 * k / size for i, k in zip(ids, counts)}
                outside = pct.pop(0, 0.0)
                regions = sorted(((v, atlas.name(i)) for i, v in pct.items() if v >= MIN_PCT), reverse=True)
                peak_t = float(t[m].max())
                label = "; ".join(f"{r} {v:.0f}%" for v, r in regions) or f"no single AAL3 region >= {MIN_PCT}%"
                lines.append(f"  {size:5d} voxels, peak t {peak_t:.2f}: {label} (outside AAL3 {outside:.0f}%)")
                for pi, (xyz, tv) in enumerate(peaks(t, m, img.affine), 1):
                    region = atlas.label_at(xyz)
                    lines.append(
                        f"        peak {pi}: t {tv:.2f} at ({xyz[0]:+.0f}, {xyz[1]:+.0f}, {xyz[2]:+.0f}) {region}"
                    )
                    peak_rows.append(
                        {"model": model, "contrast": cname, "cluster": ci, "voxels": size, "peak": pi,
                         "t": round(tv, 2), "x": int(round(xyz[0])), "y": int(round(xyz[1])),
                         "z": int(round(xyz[2])), "aal3_at_peak": region}
                    )  # fmt: skip
                rows.append(
                    {"model": model, "contrast": cname, "voxels": size, "peak_t": round(peak_t, 2),
                     "regions_ge10pct": label, "pct_outside_aal3": round(outside, 1)}
                )  # fmt: skip
    return rows, peak_rows, lines


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--z", action="store_true", help="use the z-scored models")
    ap.add_argument("--tag", default="", help="threshold folder suffix used in fmri-threshold, e.g. _p01")
    args = ap.parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()
    root = paths.fmri / second_level_dir(args.z, args.tag)
    thr = read_json(root / "threshold.json")

    rows, peak_rows, lines = label_clusters(root, AAL3(paths.aal3))
    for name, rr in (("clusters_labelled.csv", rows), ("clusters_peaks.csv", peak_rows)):
        if rr:
            pd.DataFrame(rr).to_csv(root / name, index=False)
    text = (
        f"Clusters surviving voxel p < {thr['voxel_p']}, k >= {thr['k']} (Slotnick, whole-brain cluster-corrected "
        f"p < 0.05). AAL3 regions covering >= {MIN_PCT}% of each cluster; peaks >= {PEAK_SEPARATION_MM:.0f} mm apart, "
        f"MNI mm, AAL3 at peak (~ = nearest within {NEAREST_MM} mm)." + "\n".join(lines)
    )
    write_text(text, root / "clusters_labelled.txt")
    log.info("\n%s", text)


if __name__ == "__main__":
    main()
