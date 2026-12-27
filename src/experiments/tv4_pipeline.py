"""Dieu phoi cac thuc nghiem thuoc pham vi TV4."""

from collections.abc import Mapping
from pathlib import Path
from time import perf_counter

import numpy as np

from ..optimizers.gd import GradientDescent
from ..optimizers.backtracking import ArmijoBacktracking
from ..optimizers.momentum import HeavyBallMomentum
from ..optimizers.nesterov import Nesterov
from ..problems.logistic import logistic_from_config

from .adam_common import ExperimentCase, build_cases

from .adam_sensitivity import run_learning_rate_sensitivity

from .adam_comparison import run_optimizer_comparison

from .adam_reporting import (
    trial_to_detail,
    trials_to_main_rows,
    plot_learning_rate_sensitivity,
)

from .precision import (
    run_precision_comparison,
    write_precision_csv,
)

from .precision_reference import (
    run_decimal_comparison,
    logistic_reference_row,
)

from .uncertainty_analysis import (
    summarize_trial_rows,
    summarize_paired_comparison,
)

from .coverage_simulation import run_coverage_simulation


def build_all_cases(config: Mapping) -> list[ExperimentCase]:
    """Tao ba ho bai toan dung cho doi chung Adam."""

    if config["runtime"]["dtype"] != "float64":
        raise ValueError("Doi chung P1-P3 yeu cau float64.")

    settings = config["experiments"]["adam_sensitivity"]

    problem = logistic_from_config(
        config,
        feature_scale=settings["logistic_feature_scale"],
        correlation=settings["logistic_correlation"],
    )

    def initial_point(seed: int):
        return np.random.default_rng(seed).standard_normal(
            problem.dim
        )

    logistic_case = ExperimentCase(
        family="P3",
        problem=problem,
        size=f"m={problem.n_samples},d={problem.dim}",
        initial_point=initial_point,
    )

    return build_cases(
        config,
        logistic_case=logistic_case,
    )
    
    
def build_optimizer_factories(config: Mapping) -> dict:
    """Tao cac ham khoi tao thuat toan doi chung."""

    cfg = config["optimizers"]
    armijo = cfg["backtracking"]

    return {
        "gd": lambda alpha: GradientDescent(
            alpha=alpha,
        ),

        "backtracking": lambda alpha: ArmijoBacktracking(
            alpha0=alpha,
            c=armijo["armijo_c"],
            tau=armijo["shrink_factor"],
            max_backtracks=armijo["max_backtracks"],
        ),

        "momentum": lambda alpha: HeavyBallMomentum(
            alpha=alpha,
            beta=cfg["momentum"]["default_beta"],
        ),

        "nesterov": lambda alpha: Nesterov(
            alpha=alpha,
            beta=cfg["nesterov"]["default_beta"],
        ),
    }
    
    
def add_iteration_cost(rows: list[dict]) -> list[dict]:
    """Bo sung thoi gian trung binh tren mot vong lap."""

    return [
        {
            **row,

            "time_per_iteration_s": (
                row["elapsed_time_s"] / row["iterations"]
                if row["iterations"] > 0
                else None
            ),
        }
        for row in rows
    ]
    
    
def precision_to_main_rows(
    rows: list[dict],
) -> list[dict]:
    """Chuyen cac luot do sai so sang bang chung."""

    results = []

    for row in rows:

        notes = {
            "owner": row["owner"],
            "seed": row["seed"],
            "iters": row["iterations"],
            "status": row["status"],
            "run_id": row["run_id"],
            "experiment": "precision",
            "family": row["family"],
            "dtype": row["dtype"],
            "mode": row["measurement_mode"],
            "alpha": row["alpha"],
            "relative_tolerance": row["relative_tolerance"],
            "absolute_tolerance": row["absolute_tolerance"],
        }

        if row["memory_bytes"] is None:
            notes["memory_measured"] = "false"

        if row["failure_reason"]:
            notes["failure_reason"] = (
                row["failure_reason"]
                .replace(";", ",")
                .replace("\r", " ")
                .replace("\n", " ")
            )

        results.append({
            "phuong_an": row["optimizer"],
            "bai_toan": row["problem"],
            "kich_co": row["size"],
            "sai_so": row["normalized_error"],
            "thoi_gian_s": row["elapsed_time_s"],
            "bo_nho_byte": row["memory_bytes"],
            "ghi_chu": ";".join(
                f"{key}={value}"
                for key, value in notes.items()
            ),
        })

    return results


def run_tv4_pipeline(
    config: Mapping,
    output_dir: str | Path,
) -> dict:
    """Chay va xuat ket qua cua Adam, sai so va do tin cay."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cases = build_all_cases(config)
    factories = build_optimizer_factories(config)

    # Thuc nghiem do nhay Adam

    start = perf_counter()

    learning_rate = run_learning_rate_sensitivity(
        config,
        cases,
    )

    print(
        f"E12 completed: {perf_counter() - start:.2f} s",
        flush=True,
    )

    # Doi chung cac thuat toan

    start = perf_counter()

    evaluation, tuning = run_optimizer_comparison(
        config,
        cases,
        factories,
    )

    print(
        f"E15 completed: {perf_counter() - start:.2f} s",
        flush=True,
    )

    trials = [
        *learning_rate,
        *evaluation,
    ]

    details = add_iteration_cost([
        trial_to_detail(trial, config)
        for trial in trials
    ])

    # Xuat du lieu Adam

    write_precision_csv(
        details,
        out / "adam_trials.csv",
    )

    write_precision_csv(
        add_iteration_cost([
            trial_to_detail(trial, config)
            for trial in tuning
        ]),
        out / "adam_tuning.csv",
    )

    plot_learning_rate_sensitivity(
        learning_rate,
        out / "figures",
        seed=config["seeds"]["initialization"][0],
    )

    # Phan tich sai so

    print("Precision", flush=True)

    start = perf_counter()

    precision = add_iteration_cost(
        run_precision_comparison(config)
    )

    print(
        f"Precision completed: {perf_counter() - start:.2f} s",
        flush=True,
    )

    write_precision_csv(
        precision,
        out / "precision.csv",
    )

    write_precision_csv(
        run_decimal_comparison(config),
        out / "precision_decimal.csv",
    )

    write_precision_csv(
        [
            logistic_reference_row(
                cases[-1].problem,
                config,
            )
        ],
        out / "logistic_reference.csv",
    )

    # Phan tich do tin cay

    print("Uncertainty", flush=True)

    summaries = summarize_trial_rows(
        details,
        config,
        metrics=(
            "solution_error",
            "iterations",
            "elapsed_time_s",
            "time_per_iteration_s",
            "function_calls",
            "gradient_calls",
            "memory_bytes",
        ),
    )

    paired = summarize_paired_comparison(
        details,
        config,
    )

    coverage = run_coverage_simulation(config)

    write_precision_csv(
        summaries,
        out / "uncertainty.csv",
    )

    write_precision_csv(
        paired,
        out / "paired_comparison.csv",
    )

    write_precision_csv(
        coverage,
        out / "coverage_simulation.csv",
    )

    # Chuan bi du lieu cho bang ket qua chung

    return {
        "ket_qua_rows": [
            *trials_to_main_rows(
                [*trials, *tuning],
                config,
            ),
            *precision_to_main_rows(precision),
        ],

        "counts": {
            "learning_rate": len(learning_rate),
            "evaluation": len(evaluation),
            "tuning": len(tuning),
            "precision": len(precision),
        },
    }
    