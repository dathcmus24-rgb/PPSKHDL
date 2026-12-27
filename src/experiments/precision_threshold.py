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
