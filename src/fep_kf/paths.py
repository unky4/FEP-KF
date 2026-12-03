"""Where results are written, read from environment variables.

========== ============================================== ===========================
Variable   Meaning                                        Default
========== ============================================== ===========================
FEP_DATA   Input data of the paper's analyses              ``./data``
FEP_RESULTS Where every step writes (and later steps       ``./results``
           read earlier outputs)
========== ============================================== ===========================

Relative defaults are resolved against the current working directory, so run the commands from
the repository root or set the variables explicitly. The paper's input files and its additional
outputs are defined in :mod:`fep_kf.study.paths`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser().resolve()


@dataclass(frozen=True)
class Paths:
    """Resolved data and results roots, and the locations of the model outputs."""

    data: Path
    results: Path

    @classmethod
    def from_env(cls) -> Paths:
        return cls(data=env_path("FEP_DATA", Path("data")), results=env_path("FEP_RESULTS", Path("results")))

    @property
    def model(self) -> Path:
        return self.results / "model"

    def fit_dir(self, name: str) -> Path:
        """``fit.nc``, summaries, ``config.json`` and trajectories of fit ``name``."""
        return self.model / "fits" / name

    @property
    def recovery(self) -> Path:
        return self.model / "recovery"

    @property
    def clinical(self) -> Path:
        return self.results / "clinical"
