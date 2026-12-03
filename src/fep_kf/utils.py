"""Small shared helpers: logging, compute device, file output."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    """Log this package at ``level``; third-party libraries (JAX, ...) only from WARNING up.

    Safe to call repeatedly.
    """
    logging.basicConfig(level=logging.WARNING, format=LOG_FORMAT, datefmt="%H:%M:%S")
    logging.getLogger("fep_kf").setLevel(level)


DEVICES = ("cpu", "gpu")


def default_to_cpu() -> None:
    """Run JAX on the CPU unless the user chose a platform with ``JAX_PLATFORM_NAME``.

    The model is a scan over trials, so each trial waits for the previous one and a GPU can only
    parallelise across subjects; in practice it is not faster than the CPU, where the MCMC chains
    run in parallel on separate cores.
    """
    if "JAX_PLATFORM_NAME" not in os.environ:
        import jax

        jax.config.update("jax_platform_name", "cpu")


def configure_device(device: str, num_chains: int) -> str:
    """Select the compute device for MCMC and return the NumPyro ``chain_method``.

    Must be called before JAX's first computation. ``cpu``: one host device per chain, chains in
    parallel. ``gpu``: chains in parallel if there is one GPU per chain, otherwise vectorised on
    one GPU (needs a CUDA-enabled ``jaxlib``).
    """
    import jax
    import numpyro

    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
    if device == "cpu":
        numpyro.set_host_device_count(num_chains)
        numpyro.set_platform("cpu")
        return "parallel"
    numpyro.set_platform("gpu")
    return "parallel" if jax.local_device_count() >= num_chains else "vectorized"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(obj: Any, path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_text(text: str, path: Path) -> None:
    ensure_dir(path.parent)
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
