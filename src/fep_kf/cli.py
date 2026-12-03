"""``fep-kf``: single command-line entry point for every analysis step.

Each sub-command forwards its arguments to the ``main()`` of one module, so
``fep-kf fit --name main`` is equivalent to ``python -m fep_kf.analysis.fit --name main``.
Run ``fep-kf <command> --help`` for the options of a step.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import NamedTuple, Sequence

from . import __version__
from .utils import default_to_cpu


class Command(NamedTuple):
    module: str
    help: str


_P = "fep_kf."
_S = "fep_kf.study."
COMMANDS: dict[str, dict[str, Command]] = {
    "Model": {
        "fit": Command(_P + "analysis.fit", "Fit the hierarchical model (NUTS) to your data or the paper's"),
        "trajectories": Command(_P + "analysis.trajectories", "Trial-by-trial model quantities of a fit (NetCDF)"),
        "recover": Command(_P + "analysis.recovery", "Parameter recovery: simulate one dataset and refit"),
        "recovery-summary": Command(_P + "analysis.recovery_summary", "Summarise the parameter recovery"),
    },
    "Clinical": {
        "clinical-correlation": Command(_P + "clinical.correlation", "Parameter vs clinical score (partial Spearman)"),
        "covariate-check": Command(_P + "clinical.covariate", "Group difference adjusted for a covariate"),
    },
    "Paper: data and behaviour": {
        "prepare-data": Command(_S + "prepare", "Convert the two-armed bandit data to model-input format"),
        "behaviour": Command(_S + "behaviour", "Model-free learning tests (win-stay, best option)"),
        "rt-summary": Command(_S + "rt_summary", "Pre-modelling RT check (common RT scale, task term)"),
    },
    "Paper: posterior predictive checks": {
        "ppc-return-curve": Command(_S + "ppc.return_curve", "Choice check: return curves"),
        "ppc-rt": Command(_S + "ppc.rt", "Reaction-time check by option staleness"),
        "ppc-rt-within": Command(_S + "ppc.rt_within", "Within-participant CIs for the RT check"),
        "ppc-learning-rate": Command(_S + "ppc.learning_rate", "Model learning rate by lag"),
        "ppc-figures": Command(_S + "ppc.figures", "Supplementary Figures 1 and 2"),
    },
    "Paper: fMRI (SPM25 via spm-python)": {
        "fmri-regressors": Command(_S + "fmri.regressors", "Trial-wise model regressors"),
        "fmri-preprocess": Command(_S + "fmri.preprocess", "Realign, normalise and smooth one subject"),
        "fmri-epi-template": Command(_S + "fmri.epi_template", "EPI template for --prealign"),
        "fmri-qc": Command(_S + "fmri.qc", "Normalisation QC images"),
        "fmri-first-level": Command(_S + "fmri.first_level", "First-level models of one subject"),
        "fmri-second-level": Command(_S + "fmri.second_level", "Second-level group model"),
        "fmri-threshold": Command(_S + "fmri.threshold", "Slotnick cluster-extent threshold"),
        "fmri-label": Command(_S + "fmri.labels", "AAL3 labels of surviving clusters"),
        "fmri-figure": Command(_S + "fmri.figure", "Figure 3"),
    },
}
_ALL = {name: cmd for section in COMMANDS.values() for name, cmd in section.items()}


def _epilog() -> str:
    lines = []
    for section, cmds in COMMANDS.items():
        lines.append(f"{section}:")
        lines += [f"  {name:<20} {cmd.help}" for name, cmd in cmds.items()]
        lines.append("")
    lines.append("Run 'fep-kf <command> --help' for the options of a command.")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="fep-kf",
        description="FEP-KF: free-energy Kalman-filter model of learning, choice and reaction times.",
        epilog=_epilog(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("command", choices=sorted(_ALL), metavar="command", help="analysis step (see below)")
    if not argv or argv[0].startswith("-"):
        parser.parse_args(argv or ["--help"])
        return
    args = parser.parse_args(argv[:1])
    default_to_cpu()
    module = importlib.import_module(_ALL[args.command].module)
    sys.argv[0] = f"fep-kf {args.command}"
    module.main(argv[1:])


if __name__ == "__main__":
    main()
