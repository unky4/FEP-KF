"""Figure 3 (fMRI): 2 x 2 panels, one slice each, on the Colin-27 template from SPM.

Each panel is auto-cropped to the head and scaled to a common mm-per-pixel (coronal and sagittal
matched on head height = z; axial matched to coronal on head width = x):

* A - prediction error, coronal y = -10, controls > patients (hot)
* B - expected value, sagittal x = 10, controls > patients (hot)
* C - uncertainty, axial z = 2, controls > patients (hot)
* D - prediction error, sagittal x = 12, patients > controls (winter)

z-scored signals, Slotnick p < 0.05, k >= 141; display threshold 1.7, maximum 5.7.

Writes ``$FEP_RESULTS/fmri/figures/Figure_03_fMRI.{png,tif}``.

Usage::

    fep-kf fmri-figure
"""

from __future__ import annotations

import argparse
import io
import logging
from pathlib import Path
from typing import NamedTuple, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors

from ...utils import configure_logging, ensure_dir
from ..paths import StudyPaths

log = logging.getLogger(__name__)


class Panel(NamedTuple):
    letter: str
    title: str
    model: str
    contrast: str
    display_mode: str
    coord: float
    cmap: str


PANELS = (
    Panel("A", "Prediction error", "pe", "controls_gt_patients", "y", -10, "hot"),
    Panel("B", "Expected value", "ev", "controls_gt_patients", "x", 10, "hot"),
    Panel("C", "Uncertainty", "unc", "controls_gt_patients", "z", 2, "hot"),
    Panel("D", "Prediction error", "pe", "patients_gt_controls", "x", 12, "winter"),
)
LAYOUT = {"A": (0, 0), "B": (1, 0), "C": (0, 1), "D": (1, 1)}  # (column, row)
THRESHOLD, VMAX = 1.7, 5.7
HEAD_HEIGHT_PX = 1300
PAD, GAP, COLORBAR_H = 40, 70, 260
LETTER_SIZE, TICK_SIZE = 40, 22
DPI = 300


def render(stat_map: Path, background: Path, panel: Panel) -> np.ndarray:
    """One slice on black, cropped to non-background pixels."""
    from nilearn import plotting
    from PIL import Image

    f = plt.figure(figsize=(8, 8), facecolor="black")
    ax = f.add_axes([0, 0, 1, 1])
    plotting.plot_stat_map(
        str(stat_map), bg_img=str(background), display_mode=panel.display_mode, cut_coords=[panel.coord],
        threshold=THRESHOLD, vmax=VMAX, cmap=panel.cmap, black_bg=True, draw_cross=False, annotate=False,
        colorbar=False, axes=ax, dim=0,
    )  # fmt: skip
    buf = io.BytesIO()
    f.savefig(buf, dpi=DPI, facecolor="black")
    plt.close(f)
    a = np.asarray(Image.open(buf).convert("RGB"))
    ys, xs = np.where(a.max(axis=2) > 12)
    return a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def common_scale(imgs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    from PIL import Image

    scale = {k: HEAD_HEIGHT_PX / imgs[k].shape[0] for k in ("A", "B", "D")}
    scale["C"] = imgs["A"].shape[1] * scale["A"] / imgs["C"].shape[1]
    return {
        k: np.asarray(
            Image.fromarray(im).resize((round(im.shape[1] * scale[k]), round(im.shape[0] * scale[k])), Image.LANCZOS)
        )
        for k, im in imgs.items()
    }


def compose(res: dict[str, np.ndarray]) -> plt.Figure:
    col_w = [max(res["A"].shape[1], res["C"].shape[1]), max(res["B"].shape[1], res["D"].shape[1])]
    row_h = [max(res["A"].shape[0], res["B"].shape[0]), max(res["C"].shape[0], res["D"].shape[0])]
    W = PAD * 2 + col_w[0] + GAP + col_w[1]
    H = PAD + row_h[0] + GAP + row_h[1] + COLORBAR_H
    f = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="black")

    for letter, (col, row) in LAYOUT.items():
        im = res[letter]
        h, w = im.shape[:2]
        left = PAD + (0 if col == 0 else col_w[0] + GAP)
        top = PAD + (0 if row == 0 else row_h[0] + GAP)
        x0, y0 = left + (col_w[col] - w) / 2, top + (row_h[row] - h) / 2
        ax = f.add_axes([x0 / W, 1 - (y0 + h) / H, w / W, h / H])
        ax.imshow(im)
        ax.set_axis_off()
        # Only a large panel letter; all other text is in the legend (legible at ~180 mm print width)
        f.text(
            left / W, 1 - top / H, letter, fontweight="bold", fontsize=LETTER_SIZE, color="white", va="top", ha="left"
        )

    # Colour bars: left controls > patients (hot), right patients > controls (winter)
    norm = colors.Normalize(THRESHOLD, VMAX)
    ticks = [THRESHOLD, 3, 4, 5, VMAX]
    for i, name in enumerate(("hot", "winter")):
        cx, cw = PAD + i * (col_w[0] + GAP) + 0.1 * col_w[i], 0.8 * col_w[i]
        cax = f.add_axes([cx / W, 150 / H, cw / W, 60 / H])
        # The maps are positive only, so nilearn spreads the colour map over 0..VMAX; THRESHOLD..VMAX
        # uses its top part.
        base = plt.get_cmap(name)
        cmap = colors.LinearSegmentedColormap.from_list(name + "_top", base(np.linspace(THRESHOLD / VMAX, 1, 256)))
        cb = f.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks)
        cb.ax.set_xticklabels([f"{v:g}" for v in ticks], color="white", fontsize=TICK_SIZE)
        cb.outline.set_edgecolor("white")
        cax.tick_params(color="white", width=1.5, length=6)
    return f


def main(argv: Sequence[str] | None = None) -> None:
    from PIL import Image

    from .spm import spm_directory

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", default="second_level_z", help="folder of the thresholded maps under fmri/")
    ap.add_argument("--background", type=Path, help="anatomical image (default: SPM's canonical single_subj_T1)")
    args = ap.parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()
    maps = paths.fmri / args.source
    background = args.background or spm_directory() / "canonical" / "single_subj_T1.nii"  # Colin 27
    out = ensure_dir(paths.fmri / "figures") / "Figure_03_fMRI"

    imgs = {p.letter: render(maps / p.model / f"{p.contrast}_slotnick.nii", background, p) for p in PANELS}
    res = common_scale(imgs)
    for k, im in res.items():
        log.info("panel %s: %s px", k, im.shape)
    fig = compose(res)
    fig.savefig(out.with_suffix(".png"), dpi=DPI, facecolor="black")
    plt.close(fig)
    Image.open(out.with_suffix(".png")).convert("RGB").save(
        out.with_suffix(".tif"), compression="tiff_lzw", dpi=(DPI, DPI)
    )
    log.info("saved %s.{png,tif}", out)


if __name__ == "__main__":
    main()
