"""Shared figure style."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GROUP_COLOURS = {"controls": "#4D4D4D", "patients": "#B20000"}
TASK_LABELS = {"bandit": "Four-armed bandit", "binary": "Two-armed bandit"}
PUBLICATION_FONTS = ["Arial", "Liberation Sans", "DejaVu Sans"]


def despine(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def set_lag_ticks(ax: plt.Axes, max_lag: int) -> None:
    """Lag axis 1..max_lag, the last bin labelled 'max_lag+'."""
    ax.set_xticks(range(1, max_lag + 1), [str(k) for k in range(1, max_lag)] + [f"{max_lag}+"])


def save_figure(fig: plt.Figure, stem: Path, formats: Iterable[str] = ("png",), dpi: int = 200, **kwargs) -> None:
    """Save ``fig`` as ``stem.<fmt>`` for every format; TIFFs are LZW-compressed."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        extra = {"pil_kwargs": {"compression": "tiff_lzw"}} if fmt in ("tif", "tiff") else {}
        fig.savefig(stem.with_suffix(f".{fmt}"), dpi=dpi, bbox_inches="tight", **extra, **kwargs)
    plt.close(fig)
