"""Khao sat do chinh xac so hoc va dung sai toi uu."""

import csv
from collections.abc import Callable, Mapping
from copy import deepcopy
from pathlib import Path

import numpy as np

from ..experiment import run_experiment
from ..interfaces import Problem, Vector
from ..metrics import solution_errors, gradient_norm
from ..optimizers.adam import Adam

from .adam_common import ExperimentCase, build_cases


def get_active_reference(problem: Problem) -> Vector:
    """Lay nghiem tham chieu cua bai toan dang tinh."""

    active_reference = getattr(
        problem,
        "active_reference_solution",
        None,
    )

    if callable(active_reference):
        reference = active_reference()
    else:
        reference = problem.reference_solution()

    return np.asarray(
        reference,
        dtype=np.float64,
    ).copy()
    
    
def run_precision_comparison(
    config: Mapping,
    case_builder: Callable[
        [Mapping],
        list[ExperimentCase],
    ] = build_cases,
) -> list[dict]:
    """Doi chieu kieu so va cac muc dung sai toi uu."""

    settings = config["experiments"]["precision"]
    adam_cfg = config["optimizers"]["adam"]

    dtypes = config["runtime"]["comparison_dtypes"]
    seeds = config["seeds"]["initialization"]

    alpha = settings["alpha"]

    # Tao bai toan goc trong float64
    config64 = deepcopy(config)
    config64["runtime"]["dtype"] = "float64"

    reference_cases = case_builder(config64)

    rows = []

    for dtype in dtypes:

        if dtype not in ("float32", "float64"):
            raise ValueError("Kieu so so sanh khong hop le.")

        active_config = deepcopy(config)

        active_config["runtime"]["dtype"] = dtype
        
        active_config["runtime"]["warmup_runs"] = 0

        active_config["runtime"]["timing_repeats"] = 1

        active_cases = case_builder(active_config)

        reference_keys = [
            (case.family, case.problem.name)
            for case in reference_cases
        ]

        active_keys = [
            (case.family, case.problem.name)
            for case in active_cases
        ]

        if reference_keys != active_keys:
            raise ValueError(
                "Cac bai toan so sanh khong tuong ung."
            )

        for reference_case, active_case in zip(
            reference_cases,
            active_cases,
        ):

            reference = np.asarray(
                reference_case.problem.reference_solution(),
                dtype=np.float64,
            )

            active_reference = get_active_reference(
                active_case.problem
            )

            data_cast_error = solution_errors(
                active_reference,
                reference,
            ).absolute

            reference_loss = active_case.problem.loss(
                active_reference.astype(dtype)
            )

            for seed in seeds:

                # Tao x0 mot lan trong float64
                x0 = reference_case.initial_point(seed)

                # Chuyen cung mot x0 sang dtype can khao sat
                active_x0 = x0.astype(dtype)

                initial_cast_error = solution_errors(
                    active_x0,
                    x0,
                ).absolute

                for tolerance in settings[
                    "relative_tolerances"
                ]:

                    run_config = deepcopy(active_config)

                    run_config["stopping"][
                        "absolute_tolerance"
                    ] = settings["absolute_tolerance"]

                    run_config["stopping"][
                        "relative_tolerance"
                    ] = tolerance

                    optimizer = Adam.from_config(
                        adam_cfg,
                        alpha=alpha,
                    )

                    run_id = (
                        f"precision_{active_case.family}_"
                        f"{active_case.problem.name}_"
                        f"{dtype}_a{alpha:g}_"
                        f"rtol{tolerance:g}_s{seed}"
                    )

                    result = run_experiment(
                        problem=active_case.problem,
                        optimizer=optimizer,
                        x0=active_x0,
                        config=run_config,
                        seed=seed,
                        owner_key=adam_cfg["owner_key"],
                        run_id=run_id,
                        measure_memory=False,
                    )

                    total_error = None
                    normalized_error = None
                    active_error = None
                    active_gap = None
                    original_gradient_norm = None

                    if result.history:

                        errors = solution_errors(
                            result.x_final,
                            reference,
                        )

                        total_error = errors.absolute

                        normalized_error = errors.normalized

                        active_error = solution_errors(
                            result.x_final,
                            active_reference,
                        ).absolute

                        active_gap = (
                            result.loss_final
                            - reference_loss
                        )

                        # Danh gia lai tren bai toan goc
                        original_gradient_norm = gradient_norm(
                            reference_case.problem.grad(
                                result.x_final.astype(np.float64)
                            )
                        )

                    rows.append({
                        "family": active_case.family,
                        "problem": active_case.problem.name,
                        "optimizer": optimizer.name,
                        "size": active_case.size,
                        "dtype": dtype,
                        "measurement_mode": "phase_scan",
                        "seed": seed,
                        "alpha": alpha,
                        "absolute_tolerance": settings[
                            "absolute_tolerance"
                        ],
                        "relative_tolerance": tolerance,
                        "total_error_absolute": total_error,
                        "normalized_error": normalized_error,
                        "active_error_absolute": active_error,
                        "data_cast_error_absolute": (
                            data_cast_error
                        ),
                        "initial_cast_error_absolute": (
                            initial_cast_error
                        ),
                        "objective_gap_active": active_gap,
                        "gradient_norm": result.gradient_norm,
                        "original_gradient_norm": (
                            original_gradient_norm
                        ),
                        "iterations": result.iterations,
                        "function_calls": result.function_calls,
                        "gradient_calls": result.gradient_calls,
                        "elapsed_time_s": result.elapsed_time,
                        "memory_bytes": result.memory_bytes,
                        "status": result.status,
                        "owner": result.owner,
                        "run_id": result.run_id,
                        "failure_reason": result.failure_reason,
                    })

    return rows


def write_precision_csv(
    rows: list[dict],
    path: str | Path,
) -> int:
    """Xuat bang ket qua phan tich sai so."""

    if not rows:
        raise ValueError("Danh sach ket qua rong.")

    columns = list(rows[0])

    if any(
        set(row) != set(columns)
        for row in rows
    ):
        raise ValueError("Cac dong du lieu khong cung schema.")

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(rows)

    return len(rows)
