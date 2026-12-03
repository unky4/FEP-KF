"""Input files and additional outputs of the paper's analyses.

The participant data are not part of this repository; the file names below are those of the
authors' local copy under ``$FEP_DATA``. The AAL3 atlas (fMRI cluster labels) is read from
``$AAL3_DIR`` (default ``$FEP_DATA/AAL3``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..paths import Paths, env_path


@dataclass(frozen=True)
class StudyPaths(Paths):
    aal3: Path

    @classmethod
    def from_env(cls) -> StudyPaths:
        return cls.from_paths(Paths.from_env())

    @classmethod
    def from_paths(cls, paths: Paths) -> StudyPaths:
        return cls(data=paths.data, results=paths.results, aal3=env_path("AAL3_DIR", paths.data / "AAL3"))

    # ------------------------------------------------------------------ raw inputs
    @property
    def bandit_dir(self) -> Path:
        """Four-armed bandit model-input files (one CSV per group)."""
        return self.data / "03_four-armed-0bandit-task" / "02_stan_logs"

    @property
    def binary_dir(self) -> Path:
        """Parsed two-armed bandit (fMRI task) trial data."""
        return self.data / "05_binary-task-parsed"

    @property
    def binary_trials(self) -> Path:
        return self.binary_dir / "data_combined_healthy_depressed_schizophrenia.csv"

    @property
    def binary_subject_ids(self) -> Path:
        return self.binary_dir / "subject_ids.csv"

    @property
    def fmri_raw(self) -> Path:
        """Raw 4D EPI images of the two-armed bandit."""
        return self.data / "02_binary-task-fMRI"

    # ------------------------------------------------------------------ outputs
    @property
    def model_input(self) -> Path:
        return self.results / "model_input"

    @property
    def binary_model_input(self) -> Path:
        return self.model_input / "data_binary_all_numpyro.csv"

    @property
    def behaviour(self) -> Path:
        return self.results / "behaviour"

    @property
    def rt_summary(self) -> Path:
        return self.model / "rt_task_summary.json"

    @property
    def ppc(self) -> Path:
        return self.model / "ppc"

    @property
    def fmri(self) -> Path:
        return self.results / "fmri"

    @property
    def fmri_regressors(self) -> Path:
        return self.fmri / "regressors.csv"

    @property
    def fmri_preproc(self) -> Path:
        return self.fmri / "preproc"
