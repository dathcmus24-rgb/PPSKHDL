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


def build_rotation_cases(
    config: Mapping,
) -> list[ExperimentCase]:
    """Tao hai bai toan co cung pho va khac he toa do."""

    cfg = config["problems"]["quadratic"]
    settings = config["experiments"]["adam_sensitivity"]

    dtype = config["runtime"]["dtype"]
    data_seed = config["seeds"]["data_generation"]

    if dtype != "float64":
        raise ValueError("E14 su dung float64.")

    common = {
        "dim": cfg["dim"],
        "L": cfg["default_L"],
        "kappa": settings["quadratic_kappa"],
        "seed": data_seed,
        "dtype": dtype,
    }

    # Tao bai toan xoay truoc de lay ma tran Q
    rotated = QuadraticProblem(
        **common,
        rotation="orthogonal",
    )

    Q = rotated.Q

    # Chuyen nghiem tu he toa do xoay ve he duong cheo
    x_star = Q.T @ rotated.reference_solution()

    diagonal = QuadraticProblem(
        **common,
        rotation="diagonal",
        x_star_override=x_star,
    )

    def diagonal_initial(seed: int) -> Vector:
        """Sinh diem dau trong he duong cheo."""

        return diagonal.sample_initial_point(
            seed,
            dominant_mode_weight=cfg[
                "dominant_mode_init_weight"
            ],
        )

    def rotated_initial(seed: int) -> Vector:
        """Xoay diem dau sang he toa do moi."""

        return Q @ diagonal_initial(seed)

    return [
        ExperimentCase(
            family="P1",
            problem=diagonal,
            size=f"d={diagonal.dim}",
            initial_point=diagonal_initial,
        ),
        ExperimentCase(
            family="P1",
            problem=rotated,
            size=f"d={rotated.dim}",
            initial_point=rotated_initial,
        ),
    ]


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
) -> Trial:
    """Thuc hien mot luot thuc nghiem."""

    owner_key = config["optimizers"][method]["owner_key"]

    run_id = (
        f"{experiment}_{case.family}_"
        f"{case.problem.name}_{method}_"
        f"a{alpha:g}_e{epsilon}_s{seed}"
    )

    result = run_experiment(
        problem=case.problem,
        optimizer=optimizer,
        x0=x0.copy(),
        config=config,
        seed=seed,
        owner_key=owner_key,
        run_id=run_id,
    )

    return Trial(
        experiment=experiment,
        case=case,
        method=method,
        optimizer_name=optimizer.name,
        alpha=alpha,
        epsilon=epsilon,
        result=result,
    )
