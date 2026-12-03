"""Thin helpers around SPM25's batch system (`spm-python <https://github.com/spm/spm-python>`_).

``spm-python`` is imported lazily so that the rest of the package works without it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

#: Acquisition of the two-armed bandit EPI.
TR = 2.5  # seconds
N_VOLUMES = 246
N_DISCARD = 4  # dummy volumes dropped before analysis
N_SCANS = N_VOLUMES - N_DISCARD


class SPM:
    """Initialised SPM session (``spm('defaults', 'fmri')`` and ``spm_jobman('initcfg')``)."""

    def __init__(self) -> None:
        try:
            from spm import Cell, Struct, spm, spm_jobman
        except ImportError as e:  # pragma: no cover - depends on the local SPM install
            raise ImportError(
                "The fMRI steps need SPM25 through spm-python: pip install spm-python "
                "(see https://github.com/spm/spm-python)."
            ) from e
        self.Cell, self.Struct, self._spm, self._jobman = Cell, Struct, spm, spm_jobman
        spm("defaults", "fmri")
        spm_jobman("initcfg")

    def column(self, items: Iterable[Any]):
        """Column cell array (SPM file lists must be column cellstr)."""
        items = list(items)
        c = self.Cell(len(items), 1)
        for i, x in enumerate(items):
            c[i, 0] = x
        return c

    def empty_struct(self):
        return self.Struct.from_shape([1, 0])

    def run(self, job: dict) -> None:
        """Run one batch job, e.g. ``{"spm": {"stats": {"fmri_est": {...}}}}``."""
        self._jobman("run", self.Cell.from_any([self.Struct.from_any(job)]))

    def directory(self) -> Path:
        return Path(str(self._spm("dir")))


def spm_directory() -> Path:
    """SPM installation folder: ``$SPM_DIR`` if set, otherwise asked from spm-python."""
    if "SPM_DIR" in os.environ:
        return Path(os.environ["SPM_DIR"])
    from spm import spm

    return Path(str(spm("dir")))


def volume_list(image: Path, n: int = N_SCANS) -> list[str]:
    """``image,1`` ... ``image,n`` frame references for a 4D NIfTI."""
    return [f"{image},{i}" for i in range(1, n + 1)]
