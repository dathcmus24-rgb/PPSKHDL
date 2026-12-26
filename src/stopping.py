"""Tieu chuan dung va phan loai quy dao toi uu."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .interfaces import IterationRecord, RunStatus


@dataclass(frozen=True)
class StoppingConfig:
    """Luu va kiem tra tham so dung chung."""

    absolute_tolerance: float
    relative_tolerance: float
    max_iterations: int
    boundary_max_iterations: int
    divergence_factor: float
    regression_window: int
    slope_tolerance: float

    def __post_init__(self) -> None:
        for value in (
            self.absolute_tolerance,
            self.relative_tolerance,
            self.divergence_factor,
            self.slope_tolerance,
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
            ):
                raise ValueError("Tham so so thuc phai huu han.")

        if self.absolute_tolerance < 0 or self.relative_tolerance < 0:
            raise ValueError("Dung sai khong duoc am.")

        if self.divergence_factor <= 1 or self.slope_tolerance <= 0:
            raise ValueError(
                "Nguong phan ky hoac dung sai do doc khong hop le."
            )

        for value in (
            self.max_iterations,
            self.boundary_max_iterations,
            self.regression_window,
        ):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(
                    "So vong lap va cua so phai la so nguyen."
                )

        if self.max_iterations < 1:
            raise ValueError("max_iterations phai duong.")

        if self.boundary_max_iterations < self.max_iterations:
            raise ValueError(
                "Ngan sach sat bien khong duoc nho hon mac dinh."
            )

        if self.regression_window < 4:
            raise ValueError(
                "Cua so hoi quy phai co it nhat 4 diem."
            )

    @classmethod
    def from_mapping(cls, config: Mapping) -> "StoppingConfig":
        """Doc cac tham so tu khoi stopping trong YAML."""

        return cls(
            absolute_tolerance=config["absolute_tolerance"],
            relative_tolerance=config["relative_tolerance"],
            max_iterations=config["max_iterations"],
            boundary_max_iterations=config["boundary_max_iterations"],
            divergence_factor=config["divergence_factor"],
            regression_window=config["regression_window"],
            slope_tolerance=config["slope_tolerance"],
        )

    def iteration_limit(self, boundary: bool = False) -> int:
        """Chon ngan sach thong thuong hoac sat bien."""

        return (
            self.boundary_max_iterations
            if boundary
            else self.max_iterations
        )


def gradient_converged(
    current_norm: float,
    initial_norm: float,
    config: StoppingConfig,
) -> bool:
    """Kiem tra dieu kien dung dua tren chuan gradient."""

    if not all(math.isfinite(v) for v in (current_norm, initial_norm)):
        raise FloatingPointError("Chuan gradient khong huu han.")

    if current_norm < 0 or initial_norm < 0:
        raise ValueError("Chuan gradient khong duoc am.")

    threshold = (
        config.absolute_tolerance
        + config.relative_tolerance * initial_norm
    )

    return current_norm <= threshold


def log_error_slope(
    errors: Sequence[float],
    iterations: Sequence[int] | None = None,
) -> float | None:
    """Hoi quy log sai so theo chi so vong lap."""

    values = np.asarray(errors, dtype=np.float64)

    if values.ndim != 1:
        raise ValueError("Sai so phai la day mot chieu.")

    if not np.all(np.isfinite(values)):
        raise FloatingPointError("Sai so khong huu han.")

    if np.any(values < 0):
        raise ValueError("Sai so khong duoc am.")

    k = (
        np.arange(values.size, dtype=np.float64)
        if iterations is None
        else np.asarray(iterations, dtype=np.float64)
    )

    if k.shape != values.shape:
        raise ValueError("So chi so vong lap khong khop so sai so.")

    if not np.all(np.isfinite(k)) or np.any(np.diff(k) <= 0):
        raise ValueError("Chi so vong lap phai huu han va tang dan.")

    # Khong lay log cua 0 hoac hoi quy voi qua it diem
    if values.size < 2 or np.any(values == 0):
        return None

    y = np.log(values)
    centered_k = k - np.mean(k)
    centered_y = y - np.mean(y)

    return float(
        np.dot(centered_k, centered_y)
        / np.dot(centered_k, centered_k)
    )


def _valid_record(record: IterationRecord) -> bool:
    """Kiem tra cac phep do tai mot diem lap."""

    if any(
        value is None or not math.isfinite(value)
        for value in (
            record.loss,
            record.solution_error,
            record.gradient_norm,
        )
    ):
        return False

    return record.solution_error >= 0 and record.gradient_norm >= 0


def _fit_records(
    records: Sequence[IterationRecord],
) -> float | None:
    """Tinh do doc tu cac ban ghi cua quy dao."""

    if not all(_valid_record(record) for record in records):
        return None

    return log_error_slope(
        [record.solution_error for record in records],
        [record.iteration for record in records],
    )


def is_diverging(
    history: Sequence[IterationRecord],
    config: StoppingConfig,
) -> bool:
    """Nhan dien sai so tang manh va keo dai."""

    if len(history) < config.regression_window:
        return False

    recent = history[-config.regression_window:]

    if not _valid_record(history[0]) or not _valid_record(recent[-1]):
        return False

    initial_error = history[0].solution_error
    final_error = recent[-1].solution_error

    # Chia truoc de tranh tran so khi nhan nguong voi sai so
    if final_error / max(1.0, initial_error) <= config.divergence_factor:
        return False

    middle = len(recent) // 2

    slopes = (
        _fit_records(recent),
        _fit_records(recent[:middle]),
        _fit_records(recent[middle:]),
    )

    return all(
        slope is not None and slope > config.slope_tolerance
        for slope in slopes
    )


def check_termination(
    history: Sequence[IterationRecord],
    config: StoppingConfig,
    failure_reason: str | None = None,
) -> RunStatus | None:
    """Kiem tra trang thai can dung ngay sau moi diem lap."""

    if failure_reason is not None:
        return "numerical_failure"

    if not history:
        return None

    initial = history[0]
    current = history[-1]

    if initial.iteration != 0:
        raise ValueError("Lich su phai bat dau tu vong lap 0.")

    if not _valid_record(initial) or not _valid_record(current):
        return "numerical_failure"

    if gradient_converged(
        current.gradient_norm,
        initial.gradient_norm,
        config,
    ):
        return "converged"

    if is_diverging(history, config):
        return "diverged"

    return None


def classify_status(
    history: Sequence[IterationRecord],
    config: StoppingConfig,
    failure_reason: str | None = None,
) -> RunStatus:
    """Phan loai trang thai cuoi cung cua mot luot chay."""

    if failure_reason is not None:
        return "numerical_failure"

    if not history:
        return "unresolved"

    if not all(_valid_record(record) for record in history):
        return "numerical_failure"

    terminal = check_termination(history, config)

    if terminal is not None:
        return terminal

    if len(history) < config.regression_window:
        return "unresolved"

    slope = _fit_records(history[-config.regression_window:])

    if slope is None:
        return "unresolved"

    if slope < -config.slope_tolerance:
        return "contracting"

    if abs(slope) <= config.slope_tolerance:
        return "oscillating"

    return "unresolved"