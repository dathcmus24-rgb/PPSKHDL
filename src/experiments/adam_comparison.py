"""Doi chung Adam voi cac thuat toan toi uu khac."""

from collections.abc import Callable, Mapping
from copy import deepcopy

import numpy as np

from ..interfaces import ExperimentResult, Optimizer
from ..optimizers.adam import Adam
from .adam_common import ExperimentCase, Trial, run_trial


def error_at_budget(
    result: ExperimentResult,
    budget: int,
) -> float | None:
    """Lay sai so tai diem lap cuoi trong ngan sach."""

    if budget < 0:
        raise ValueError("Ngan sach khong duoc am.")

    error = None
    previous_calls = 0

    for record in result.history:

        # Moi diem lap duoc danh gia loss va gradient
        arrival_calls = previous_calls + 2

        if arrival_calls > budget:
            break

        error = record.solution_error

        # Bo dem trong M07 bao gom buoc di roi x_k
        previous_calls = (
            record.function_calls
            + record.gradient_calls
        )

    return error


def _select_trial(
    trials: list[Trial],
    budget: int,
) -> Trial:
    """Chon buoc hoc tu cac luot tuning hop le."""

    valid = []

    for trial in trials:

        if trial.result.status in (
            "diverged",
            "numerical_failure",
        ):
            continue

        trial.budget_error = error_at_budget(
            trial.result,
            budget,
        )

        if trial.budget_error is not None:
            valid.append(trial)

    if not valid:
        raise RuntimeError(
            "Khong co buoc hoc tuning hop le."
        )

    def score(trial: Trial) -> tuple:
        """Xep hang ung vien tuning."""

        result = trial.result

        calls = (
            result.function_calls
            + result.gradient_calls
        )

        converged_in_budget = (
            result.status == "converged"
            and calls <= budget
        )

        return (
            not converged_in_budget,
            trial.budget_error,
            calls,
            trial.alpha,
        )

    selected = min(valid, key=score)

    selected.selected = True

    return selected


def run_optimizer_comparison(
    config: Mapping,
    cases: list[ExperimentCase],
    factories: Mapping[
        str,
        Callable[[float], Optimizer],
    ],
) -> tuple[list[Trial], list[Trial]]:
    """Doi chung cac thuat toan voi tuning rieng (E15)."""

    settings = config["experiments"]["adam_comparison"]
    adam_cfg = config["optimizers"]["adam"]

    tuning_seed = config["seeds"]["step_tuning"]
    evaluation_seeds = config["seeds"]["initialization"]

    if tuning_seed in evaluation_seeds:
        raise ValueError(
            "Seed tuning phai tach seed danh gia."
        )

    allowed = {
        "gd",
        "backtracking",
        "momentum",
        "nesterov",
    }

    if not set(factories).issubset(allowed):
        raise ValueError("Thuat toan doi chung khong hop le.")

    methods = {
        "adam": lambda alpha: Adam.from_config(
            adam_cfg,
            alpha=alpha,
        ),
        **factories,
    }

    if len(adam_cfg["lr_grid"]) != len(
        settings["alpha_L_grid"]
    ):
        raise ValueError(
            "Cac thuat toan phai co cung so ung vien."
        )

    # Cau hinh gon hon cho giai doan chon buoc
    tuning_config = deepcopy(config)

    tuning_config["stopping"]["max_iterations"] = (
        settings["tuning_iterations"]
    )

    tuning_config["runtime"]["warmup_runs"] = 0
    tuning_config["runtime"]["timing_repeats"] = 1

    evaluation_trials = []
    tuning_trials = []

    for case in cases:

        L = case.problem.lipschitz_constant()

        if not np.isfinite(L) or L <= 0:
            raise ValueError("Hang so L khong hop le.")

        tuning_x0 = case.initial_point(tuning_seed)

        # Giai doan 1: chon buoc hoc cho tung thuat toan
        for method, factory in methods.items():

            if method == "adam":
                alpha_grid = adam_cfg["lr_grid"]
                epsilon = adam_cfg["epsilon"]

            else:
                alpha_grid = [
                    value / L
                    for value in settings["alpha_L_grid"]
                ]
                epsilon = None

            candidates = []

            for alpha in alpha_grid:

                trial = run_trial(
                    config=tuning_config,
                    case=case,
                    method=method,
                    optimizer=factory(alpha),
                    experiment="E15_tuning",
                    x0=tuning_x0,
                    seed=tuning_seed,
                    alpha=alpha,
                    epsilon=epsilon,
                )

                trial.budget_error = error_at_budget(
                    trial.result,
                    settings["evaluation_budget"],
                )

                candidates.append(trial)

            selected = _select_trial(
                candidates,
                settings["evaluation_budget"],
            )

            tuning_trials.extend(candidates)

            # Giai doan 2: danh gia bang cac seed doc lap
            for seed in evaluation_seeds:

                trial = run_trial(
                    config=config,
                    case=case,
                    method=method,
                    optimizer=factory(selected.alpha),
                    experiment="E15",
                    x0=case.initial_point(seed),
                    seed=seed,
                    alpha=selected.alpha,
                    epsilon=epsilon,
                )

                trial.budget_error = error_at_budget(
                    trial.result,
                    settings["evaluation_budget"],
                )

                evaluation_trials.append(trial)

    return evaluation_trials, tuning_trials
