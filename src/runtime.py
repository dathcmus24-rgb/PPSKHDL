"""Doc cau hinh va thiet lap moi truong tinh toan."""

import os
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "config.yaml") -> dict:
    """Doc YAML tu thu muc goc cua du an."""

    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Cau hinh YAML phai la mapping.")

    return config


def configure_blas(config: dict) -> None:
    """Thiet lap so luong BLAS truoc khi import NumPy va SciPy."""

    threads = config["runtime"]["blas_threads"]

    if (
        isinstance(threads, bool)
        or not isinstance(threads, int)
        or threads < 1
    ):
        raise ValueError("blas_threads phai la so nguyen duong.")

    if "numpy" in sys.modules or "scipy" in sys.modules:
        raise RuntimeError(
            "Can thiet lap BLAS truoc khi import NumPy va SciPy."
        )

    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        os.environ[name] = str(threads)
        