"""Xuat bang ket qua va ve bieu do thuc nghiem Adam."""

import csv
from collections.abc import Mapping
from pathlib import Path
from statistics import median

import numpy as np

from ..experiment import result_to_row
from .adam_common import Trial


def trial_to_detail(
    trial: Trial,
    config: Mapping,
) -> dict:
    """Chuyen ket qua thanh mot dong du lieu chi tiet."""

    result = trial.result
    problem = trial.case.problem

    return {
        "experiment": trial.experiment,
        "measurement_mode": trial.measurement_mode,
        "family": trial.case.family,
        "problem": problem.name,
        "method": trial.method,
        "optimizer": trial.optimizer_name,
        "size": trial.case.size,
        "dtype": config["runtime"]["dtype"],
        "data_seed": config["seeds"]["data_generation"],
        "seed": result.seed,
        "L": problem.lipschitz_constant(),
        "kappa": problem.condition_number(),
        "alpha": trial.alpha,
        "epsilon": trial.epsilon,
        "iterations": result.iterations,
        "loss_final": result.loss_final,
        "solution_error": result.solution_error,
        "absolute_error": result.absolute_error,
        "relative_error": result.relative_error,
        "objective_gap": result.objective_gap,
        "gradient_norm": result.gradient_norm,
        "function_calls": result.function_calls,
        "gradient_calls": result.gradient_calls,
        "elapsed_time_s": result.elapsed_time,
        "memory_bytes": result.memory_bytes,
        "status": result.status,
        "budget_error": trial.budget_error,
        "selected": trial.selected,
        "owner": result.owner,
        "run_id": result.run_id,
        "failure_reason": result.failure_reason,
    }


def write_trial_csv(
    trials: list[Trial],
    config: Mapping,
    path: str | Path,
) -> int:
    """Xuat bang du lieu chi tiet cua thuc nghiem."""

    if not trials:
        raise ValueError("Danh sach thuc nghiem rong.")

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = [
        trial_to_detail(trial, config)
        for trial in trials
    ]

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


def trials_to_main_rows(
    trials: list[Trial],
    config: Mapping,
) -> list[dict]:
    """Chuyen cac luot chay sang bang ket qua chung."""

    rows = []

    for trial in trials:

        notes = {
            "experiment": trial.experiment,
            "family": trial.case.family,
            "dtype": config["runtime"]["dtype"],
            "alpha": trial.alpha,
            "mode": trial.measurement_mode,
        }

        if trial.epsilon is not None:
            notes["epsilon"] = trial.epsilon

        if trial.budget_error is not None:
            notes["budget_error"] = trial.budget_error

        row = result_to_row(
            result=trial.result,
            optimizer_name=trial.optimizer_name,
            problem_name=trial.case.problem.name,
            size=trial.case.size,
            extra_notes=notes,
        )

        rows.append(row)

    return rows


def plot_learning_rate_sensitivity(
    trials: list[Trial],
    figures_dir: str | Path,
    seed: int,
) -> None:
    """Ve bieu do hoi tu va do nhay buoc hoc cua Adam (E12)."""

    import matplotlib.pyplot as plt

    figures_dir = Path(figures_dir)

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Bieu do quy dao hoi tu tren P1
    selected = [
        trial for trial in trials
        if trial.experiment == "E12"
        and trial.case.family == "P1"
        and trial.result.seed == seed
    ]

    if not selected:
        raise ValueError("Khong co du lieu P1 de ve.")

    fig, ax = plt.subplots(figsize=(9, 5))

    for trial in sorted(
        selected,
        key=lambda trial: trial.alpha,
    ):

        records = trial.result.history

        iterations = [
            record.iteration
            for record in records
        ]

        errors = [
            record.solution_error
            for record in records
        ]

        ax.plot(
            iterations,
            errors,
            label=f"alpha={trial.alpha:g}",
        )

    ax.set_yscale(
        "symlog",
        linthresh=1e-12,
    )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Normalized solution error")
    ax.set_title(f"Adam convergence - P1, seed={seed}")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        figures_dir / "adam_convergence.png",
        dpi=200,
    )

    plt.close(fig)

    # Bieu do sai so trung vi va ty le hoi tu
    families = sorted({
        trial.case.family
        for trial in trials
    })

    alphas = sorted({
        trial.alpha
        for trial in trials
    })

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
    )

    for family in families:

        median_errors = []
        convergence_rates = []

        for alpha in alphas:

            group = [
                trial for trial in trials
                if trial.case.family == family
                and trial.alpha == alpha
            ]

            errors = [
                trial.result.solution_error
                for trial in group
                if trial.result.solution_error is not None
                and trial.result.status != "numerical_failure"
            ]

            converged = sum(
                trial.result.status == "converged"
                for trial in group
            )

            median_errors.append(
                median(errors) if errors else np.nan
            )

            convergence_rates.append(
                converged / len(group)
                if group else np.nan
            )

        axes[0].plot(
            alphas,
            median_errors,
            marker="o",
            label=family,
        )

        axes[1].plot(
            alphas,
            convergence_rates,
            marker="o",
            label=family,
        )

    # Cau hinh truc toa do
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Learning rate alpha")
        ax.legend()
        ax.grid(alpha=0.3)

    axes[0].set_yscale(
        "symlog",
        linthresh=1e-12,
    )

    axes[0].set_ylabel("Median final error")
    axes[0].set_title("Adam sensitivity")

    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Convergence rate")
    axes[1].set_title("Convergence rate by learning rate")

    fig.tight_layout()

    fig.savefig(
        figures_dir / "adam_sensitivity.png",
        dpi=200,
    )

    plt.close(fig)
