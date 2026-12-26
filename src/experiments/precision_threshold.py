"""Danh gia do phan giai luoi nguong phan ky."""

import math

from collections.abc import Mapping, Sequence

from ..experiment import run_experiment
from .adam_common import ExperimentCase


def estimate_threshold_interval(
    samples: Sequence[tuple[float, str]],
    theoretical_alpha: float | None = None,
) -> dict:
    """Uoc luong khoang nguong tu trang thai thuc nghiem."""

    if not samples:
        raise ValueError("Danh sach buoc hoc rong.")

    stable_statuses = {
        "converged",
        "contracting",
    }

    uncertain_statuses = {
        "oscillating",
        "unresolved",
        "numerical_failure",
    }

    allowed_statuses = (
        stable_statuses
        | uncertain_statuses
        | {"diverged"}
    )

    alphas = [
        alpha for alpha, _ in samples
    ]

    if any(
        not math.isfinite(alpha) or alpha <= 0
        for alpha in alphas
    ):
        raise ValueError("Buoc hoc khong hop le.")

    if len(set(alphas)) != len(alphas):
        raise ValueError("Buoc hoc bi trung lap.")

    if any(
        status not in allowed_statuses
        for _, status in samples
    ):
        raise ValueError("Trang thai khong hop le.")

    if theoretical_alpha is not None:

        if (
            not math.isfinite(theoretical_alpha)
            or theoretical_alpha <= 0
        ):
            raise ValueError(
                "Nguong ly thuyet khong hop le."
            )

    stable = [
        alpha
        for alpha, status in samples
        if status in stable_statuses
    ]

    diverged = [
        alpha
        for alpha, status in samples
        if status == "diverged"
    ]

    stable_max = max(stable) if stable else None

    diverged_min = (
        min(diverged) if diverged else None
    )

    result = {
        "interval_status": "unresolved",
        "stable_max": stable_max,
        "diverged_min": diverged_min,
        "alpha_minus": None,
        "alpha_plus": None,
        "alpha_midpoint": None,
        "grid_half_width": None,
        "unknown_inside": None,
        "theoretical_alpha": theoretical_alpha,
        "relative_threshold_error": None,
        "theory_inside_interval": None,
    }

    # Chua du bang chung de xac dinh khoang nguong
    if stable_max is None or diverged_min is None:
        return result

    # Phat hien hanh vi khong don dieu
    if stable_max >= diverged_min:

        result["interval_status"] = "nonmonotone"

        return result

    alpha_minus = stable_max
    alpha_plus = diverged_min

    half_width = (
        alpha_plus - alpha_minus
    ) / 2.0

    midpoint = alpha_minus + half_width

    unknown_inside = sum(
        alpha_minus < alpha < alpha_plus
        and status in uncertain_statuses
        for alpha, status in samples
    )

    result.update({
        "interval_status": "resolved",
        "alpha_minus": alpha_minus,
        "alpha_plus": alpha_plus,
        "alpha_midpoint": midpoint,
        "grid_half_width": half_width,
        "unknown_inside": unknown_inside,
    })

    if theoretical_alpha is not None:

        result["relative_threshold_error"] = (
            abs(midpoint - theoretical_alpha)
            / theoretical_alpha
        )

        result["theory_inside_interval"] = (
            alpha_minus
            <= theoretical_alpha
            <= alpha_plus
        )

    return result


def run_gd_threshold_precision(
    config: Mapping,
    case: ExperimentCase,
) -> tuple[list[dict], list[dict]]:
    """Do do phan giai nguong GD tren Quadratic."""

    from ..optimizers.gd import GradientDescent

    if case.family != "P1":
        raise ValueError("Thi nghiem nay chi ap dung P1.")

    if config["runtime"]["dtype"] != "float64":
        raise ValueError("Thi nghiem nay dung float64.")

    problem = case.problem

    L = problem.lipschitz_constant()

    if not math.isfinite(L) or L <= 0:
        raise ValueError("Hang so L khong hop le.")

    theoretical_alpha = 2.0 / L

    alpha_L_grid = config["optimizers"][
        "gd"
    ]["alpha_L_grid"]

    seeds = config["seeds"]["initialization"]

    owner_key = config["optimizers"][
        "gd"
    ]["owner_key"]

    raw_rows = []
    summary_rows = []

    for seed in seeds:

        x0 = case.initial_point(seed)

        samples = []

        sweep_id = (
            f"threshold_precision_"
            f"{problem.name}_s{seed}"
        )

        for alpha_L in alpha_L_grid:

            alpha = alpha_L / L

            optimizer = GradientDescent(
                alpha=alpha
            )

            run_id = (
                f"{sweep_id}_a{alpha:g}"
            )

            result = run_experiment(
                problem=problem,
                optimizer=optimizer,
                x0=x0,
                config=config,
                seed=seed,
                owner_key=owner_key,
                run_id=run_id,
                boundary=True,
            )

            samples.append(
                (alpha, result.status)
            )

            raw_rows.append({
                "problem": problem.name,
                "seed": seed,
                "L": L,
                "alpha_L": alpha_L,
                "alpha": alpha,
                "solution_error": result.solution_error,
                "iterations": result.iterations,
                "status": result.status,
                "sweep_id": sweep_id,
                "run_id": run_id,
            })

        interval = estimate_threshold_interval(
            samples,
            theoretical_alpha=theoretical_alpha,
        )

        summary_rows.append({
            "problem": problem.name,
            "seed": seed,
            "L": L,
            "sweep_id": sweep_id,
            **interval,
        })

    return raw_rows, summary_rows
