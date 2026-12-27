"""Cau hinh bai toan va luot thuc nghiem dung chung cho Adam."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from ..interfaces import ExperimentResult, Optimizer, Problem, Vector
from ..experiment import run_experiment
from ..problems.quadratic import QuadraticProblem
from ..problems.ridge import ridge_from_config


@dataclass
class ExperimentCase:
    """Luu thong tin mot cau hinh bai toan."""

    family: str
    problem: Problem
    size: str
    initial_point: Callable[[int], Vector]


@dataclass
class Trial:
    """Luu ket qua cua mot luot thuc nghiem."""

    experiment: str
    case: ExperimentCase
    method: str
    optimizer_name: str
    alpha: float
    epsilon: float | None
    result: ExperimentResult
    budget_error: float | None = None
    selected: bool = False
    measurement_mode: str = "timing"


def build_cases(
    config: Mapping,
    logistic_case: ExperimentCase | None = None,
) -> list[ExperimentCase]:
    """Tao cac bai toan dai dien cho thuc nghiem Adam."""

    settings = config["experiments"]["adam_sensitivity"]
    quadratic_cfg = config["problems"]["quadratic"]

    dtype = config["runtime"]["dtype"]
    data_seed = config["seeds"]["data_generation"]

    # Tao bai toan P1
    quadratic = QuadraticProblem(
        dim=quadratic_cfg["dim"],
        L=quadratic_cfg["default_L"],
        kappa=settings["quadratic_kappa"],
        rotation=settings["quadratic_rotation"],
        seed=data_seed,
        dtype=dtype,
    )

    # Tao bai toan P2
    ridge = ridge_from_config(
        config,
        feature_scale=settings["ridge_feature_scale"],
        correlation=settings["ridge_correlation"],
        seed=data_seed,
        dtype=dtype,
    )

    def quadratic_initial(seed: int) -> Vector:
        """Sinh diem khoi tao P1."""

        return quadratic.sample_initial_point(
            seed,
            dominant_mode_weight=quadratic_cfg[
                "dominant_mode_init_weight"
            ],
        )

    def ridge_initial(seed: int) -> Vector:
        """Sinh diem khoi tao P2."""

        rng = np.random.default_rng(seed)

        return rng.standard_normal(
            ridge.dim
        ).astype(dtype)

    cases = [
        ExperimentCase(
            family="P1",
            problem=quadratic,
            size=f"d={quadratic.dim}",
            initial_point=quadratic_initial,
        ),
        ExperimentCase(
            family="P2",
            problem=ridge,
            size=f"m={ridge.n_samples},d={ridge.dim}",
            initial_point=ridge_initial,
        ),
    ]

    # Bo sung P3 khi TV3 da ban giao
    if logistic_case is not None:
        cases.append(logistic_case)

    return cases


def run_trial(
    config: Mapping,
    case: ExperimentCase,
    method: str,
    optimizer: Optimizer,
    experiment: str,
    x0: Vector,
    seed: int,
    alpha: float,
    epsilon: float | None = None,
    *,
    measurement_mode: str = "timing",
) -> Trial:
    """Thuc hien mot luot thuc nghiem theo che do do."""

    if measurement_mode not in (
        "phase_scan",
        "timing",
        "benchmark",
    ):
        raise ValueError(
            "Che do do khong hop le."
        )

    owner_key = config["optimizers"][method]["owner_key"]

    run_id = (
        f"{experiment}_{case.family}_"
        f"{case.problem.name}_{method}_"
        f"a{alpha:g}_e{epsilon}_s{seed}"
    )

    # Sao chep cau hinh runtime

    run_config = {
        **config,
        "runtime": {
            **config["runtime"],
        },
    }

    # Quet trang thai va sai so

    if measurement_mode == "phase_scan":

        run_config["runtime"]["warmup_runs"] = 0

        run_config["runtime"]["timing_repeats"] = 1

    # Chi do bo nho trong benchmark

    measure_memory = (
        measurement_mode == "benchmark"
    )

    result = run_experiment(
        problem=case.problem,
        optimizer=optimizer,
        x0=x0.copy(),
        config=run_config,
        seed=seed,
        owner_key=owner_key,
        run_id=run_id,
        measure_memory=measure_memory,
    )

    return Trial(
        experiment=experiment,
        case=case,
        method=method,
        optimizer_name=optimizer.name,
        alpha=alpha,
        epsilon=epsilon,
        result=result,
        measurement_mode=measurement_mode,
    )
