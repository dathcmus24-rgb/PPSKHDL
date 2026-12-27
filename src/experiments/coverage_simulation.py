"""Mo phong kiem tra do bao phu khoang tin cay."""

import math

from collections.abc import Mapping

import numpy as np

from ..uncertainty import (
    student_mean_interval,
    bootstrap_mean_interval,
    wilson_interval,
)


def draw_simulation_sample(
    distribution: str,
    n: int,
    rng: np.random.Generator,
    settings: Mapping,
) -> tuple[np.ndarray, float]:
    """Sinh mau va tra ve trung binh tong the."""

    if (
        isinstance(n, bool)
        or not isinstance(n, int)
        or n < 2
    ):
        raise ValueError("Co mau khong hop le.")

    if distribution == "normal":

        return rng.normal(
            loc=0.0,
            scale=1.0,
            size=n,
        ), 0.0

    if distribution == "exponential":

        return rng.exponential(
            scale=1.0,
            size=n,
        ), 1.0

    if distribution == "contaminated_normal":

        probability = settings[
            "coverage_outlier_probability"
        ]

        shift = settings[
            "coverage_outlier_shift"
        ]

        if (
            not 0 < probability < 1
            or not math.isfinite(shift)
        ):
            raise ValueError(
                "Cau hinh ngoai lai khong hop le."
            )

        base = rng.normal(
            loc=0.0,
            scale=1.0,
            size=n,
        )

        outliers = rng.binomial(
            1,
            probability,
            size=n,
        )

        sample = base + shift * outliers

        true_mean = probability * shift

        return sample, true_mean

    if distribution == "bernoulli":

        probability = settings[
            "coverage_bernoulli_probability"
        ]

        if not 0 < probability < 1:

            raise ValueError(
                "Xac suat Bernoulli khong hop le."
            )

        return rng.binomial(
            1,
            probability,
            size=n,
        ), probability

    raise ValueError(
        "Phan phoi khong duoc ho tro."
    )
    
    
def _coverage_summary(
    distribution: str,
    method: str,
    sample_size: int,
    true_value: float,
    covered: int,
    widths: list[float],
    confidence_level: float,
) -> dict:
    """Tong hop ket qua mo phong do bao phu."""

    trials = len(widths)

    coverage = covered / trials

    monte_carlo_se = math.sqrt(
        coverage * (1 - coverage) / trials
    )

    monte_carlo_ci = wilson_interval(
        covered,
        trials,
        confidence_level,
    )

    return {
        "distribution": distribution,
        "ci_method": method,
        "sample_size": sample_size,
        "true_value": true_value,
        "trials": trials,
        "covered": covered,
        "not_covered": trials - covered,
        "target_coverage": confidence_level,
        "empirical_coverage": coverage,
        "coverage_difference": (
            coverage - confidence_level
        ),
        "mean_interval_width": float(
            np.mean(widths)
        ),
        "monte_carlo_se": monte_carlo_se,
        "monte_carlo_lower": (
            monte_carlo_ci.lower
        ),
        "monte_carlo_upper": (
            monte_carlo_ci.upper
        ),
    }
    
    
def run_coverage_simulation(
    config: Mapping,
) -> list[dict]:
    """Kiem chung do bao phu cua cac phuong phap CI."""

    settings = config[
        "experiments"
    ]["uncertainty"]

    confidence_level = settings[
        "confidence_level"
    ]

    trials = settings["coverage_trials"]

    if (
        isinstance(trials, bool)
        or not isinstance(trials, int)
        or trials < 1
    ):
        raise ValueError(
            "So lan mo phong khong hop le."
        )

    # Tach luong ngau nhien sinh mau va Bootstrap
    seed_sequence = np.random.SeedSequence(
        config["seeds"]["ci_coverage_sim"]
    )

    sample_seed, bootstrap_seed = (
        seed_sequence.spawn(2)
    )

    sample_rng = np.random.default_rng(
        sample_seed
    )

    bootstrap_rng = np.random.default_rng(
        bootstrap_seed
    )

    rows = []

    for n in settings["coverage_sample_sizes"]:

        for distribution in (
            "normal",
            "exponential",
            "contaminated_normal",
        ):

            hits = {
                "student": 0,
                "bootstrap": 0,
            }

            widths = {
                "student": [],
                "bootstrap": [],
            }

            for _ in range(trials):

                sample, true_value = (
                    draw_simulation_sample(
                        distribution,
                        n,
                        sample_rng,
                        settings,
                    )
                )

                intervals = {
                    "student": student_mean_interval(
                        sample,
                        confidence_level,
                    ),
                    "bootstrap": bootstrap_mean_interval(
                        values=sample,
                        confidence_level=confidence_level,
                        n_resamples=settings[
                            "bootstrap_resamples"
                        ],
                        rng=bootstrap_rng,
                    ),
                }

                for method, interval in intervals.items():

                    if (
                        interval.lower
                        <= true_value
                        <= interval.upper
                    ):

                        hits[method] += 1

                    widths[method].append(
                        interval.upper
                        - interval.lower
                    )

            for method in hits:

                rows.append(
                    _coverage_summary(
                        distribution=distribution,
                        method=method,
                        sample_size=n,
                        true_value=true_value,
                        covered=hits[method],
                        widths=widths[method],
                        confidence_level=confidence_level,
                    )
                )

        # Mo phong do bao phu Wilson
        covered = 0
        widths = []

        for _ in range(trials):

            sample, true_value = (
                draw_simulation_sample(
                    "bernoulli",
                    n,
                    sample_rng,
                    settings,
                )
            )

            interval = wilson_interval(
                successes=int(np.sum(sample)),
                total=n,
                confidence_level=confidence_level,
            )

            if (
                interval.lower
                <= true_value
                <= interval.upper
            ):

                covered += 1

            widths.append(
                interval.upper
                - interval.lower
            )

        rows.append(
            _coverage_summary(
                distribution="bernoulli",
                method="wilson",
                sample_size=n,
                true_value=true_value,
                covered=covered,
                widths=widths,
                confidence_level=confidence_level,
            )
        )

    return rows
