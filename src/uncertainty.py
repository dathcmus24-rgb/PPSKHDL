"""Thong ke mo ta va khoang tin cay dung chung."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, t


@dataclass(frozen=True)
class ConfidenceInterval:
    """Luu ket qua uoc luong khoang tin cay."""

    estimate: float
    lower: float
    upper: float
    n: int
    confidence_level: float
    
    
def _as_sample(values: Sequence[float]) -> np.ndarray:
    """Chuyen du lieu thanh mau so thuc huu han."""

    sample = np.asarray(
        values,
        dtype=np.float64,
    )

    if sample.ndim != 1:

        raise ValueError(
            "Mau phai la mang mot chieu."
        )

    if not np.all(np.isfinite(sample)):

        raise ValueError(
            "Mau chua NaN hoac Inf."
        )

    return sample


def _validate_confidence_level(
    confidence_level: float,
) -> None:
    """Kiem tra muc tin cay."""

    if (
        not math.isfinite(confidence_level)
        or not 0 < confidence_level < 1
    ):
        raise ValueError(
            "Muc tin cay phai nam trong (0, 1)."
        )
        
        
def summarize_sample(
    values: Sequence[float],
) -> dict:
    """Tinh cac thong ke mo ta cua mau."""

    sample = _as_sample(values)

    n = len(sample)

    if n == 0:

        return {
            "sample_size": 0,
            "mean": None,
            "std": None,
            "median": None,
            "q1": None,
            "q3": None,
            "iqr": None,
        }

    q1, q3 = np.quantile(
        sample,
        [0.25, 0.75],
    )

    return {
        "sample_size": n,
        "mean": float(np.mean(sample)),
        "std": (
            float(np.std(sample, ddof=1))
            if n >= 2
            else None
        ),
        "median": float(np.median(sample)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
    }
    
    
def student_mean_interval(
    values: Sequence[float],
    confidence_level: float = 0.95,
) -> ConfidenceInterval:
    """Tinh khoang tin cay Student cho trung binh."""

    _validate_confidence_level(
        confidence_level
    )

    sample = _as_sample(values)

    n = len(sample)

    if n < 2:

        raise ValueError(
            "Khoang Student can it nhat 2 quan sat."
        )

    mean = float(np.mean(sample))

    std = float(
        np.std(sample, ddof=1)
    )

    standard_error = std / math.sqrt(n)

    probability = (
        1 + confidence_level
    ) / 2

    critical_value = float(
        t.ppf(
            probability,
            df=n - 1,
        )
    )

    margin = critical_value * standard_error

    return ConfidenceInterval(
        estimate=mean,
        lower=mean - margin,
        upper=mean + margin,
        n=n,
        confidence_level=confidence_level,
    )
    
    
def bootstrap_mean_interval(
    values: Sequence[float],
    confidence_level: float,
    n_resamples: int,
    rng: np.random.Generator,
) -> ConfidenceInterval:
    """Tinh khoang tin cay Bootstrap cho trung binh."""

    _validate_confidence_level(
        confidence_level
    )

    sample = _as_sample(values)

    n = len(sample)

    if n < 2:

        raise ValueError(
            "Bootstrap can it nhat 2 quan sat."
        )

    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, int)
        or n_resamples < 2
    ):
        raise ValueError(
            "So lan lay mau lai khong hop le."
        )

    indices = rng.integers(
        0,
        n,
        size=(n_resamples, n),
    )

    bootstrap_samples = sample[indices]

    bootstrap_means = np.mean(
        bootstrap_samples,
        axis=1,
    )

    alpha = 1 - confidence_level

    lower, upper = np.quantile(
        bootstrap_means,
        [
            alpha / 2,
            1 - alpha / 2,
        ],
    )

    return ConfidenceInterval(
        estimate=float(np.mean(sample)),
        lower=float(lower),
        upper=float(upper),
        n=n,
        confidence_level=confidence_level,
    )
    
    
def paired_differences(
    values_a: Mapping[int, float],
    values_b: Mapping[int, float],
) -> np.ndarray:
    """Tinh hieu hai mau ghep cap theo seed."""

    if set(values_a) != set(values_b):

        raise ValueError(
            "Hai mau khong co cung tap seed."
        )

    seeds = sorted(values_a)

    sample_a = _as_sample([
        values_a[seed]
        for seed in seeds
    ])

    sample_b = _as_sample([
        values_b[seed]
        for seed in seeds
    ])

    return sample_a - sample_b


def wilson_interval(
    successes: int,
    total: int,
    confidence_level: float = 0.95,
) -> ConfidenceInterval:
    """Tinh khoang tin cay Wilson cho ty le."""

    _validate_confidence_level(
        confidence_level
    )

    if (
        isinstance(successes, bool)
        or isinstance(total, bool)
        or not isinstance(successes, int)
        or not isinstance(total, int)
        or total <= 0
        or not 0 <= successes <= total
    ):
        raise ValueError(
            "So luot thanh cong hoac tong mau khong hop le."
        )

    p = successes / total

    z = float(
        norm.ppf(
            (1 + confidence_level) / 2
        )
    )

    z_squared = z ** 2

    denominator = (
        1 + z_squared / total
    )

    center = (
        p + z_squared / (2 * total)
    ) / denominator

    margin = (
        z
        * math.sqrt(
            p * (1 - p) / total
            + z_squared / (4 * total ** 2)
        )
        / denominator
    )

    lower = max(
        0.0,
        center - margin,
    )

    upper = min(
        1.0,
        center + margin,
    )

    if successes == 0:
        lower = 0.0

    if successes == total:
        upper = 1.0

    return ConfidenceInterval(
        estimate=p,
        lower=lower,
        upper=upper,
        n=total,
        confidence_level=confidence_level,
    )   
