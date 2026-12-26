"""Cac phep do sai so va chi phi tinh toan dung chung."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .interfaces import Objective, Vector


@dataclass(frozen=True)
class SolutionErrors:
    """Luu cac phep do sai so cua nghiem."""

    absolute: float
    relative: float | None
    normalized: float


def _as_float64_vector(x: Vector) -> Vector:
    """Chuyen vector sang float64 de do sai so on dinh."""

    values = np.asarray(x)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("Vector phai la mang mot chieu khong rong.")

    if values.dtype.kind not in "fiu":
        raise ValueError("Vector phai chua cac gia tri so thuc.")

    values = np.asarray(values, dtype=np.float64)

    if not np.all(np.isfinite(values)):
        raise FloatingPointError("Vector chua NaN hoac Inf.")

    return values


def _norm2(x: Vector) -> float:
    """Tinh chuan Euclid theo cach han che tran so."""

    values = _as_float64_vector(x)
    result = math.hypot(*values)

    if not math.isfinite(result):
        raise FloatingPointError("Chuan vector vuot gioi han bieu dien.")

    return result


def solution_errors(
    x: Vector,
    x_ref: Vector,
) -> SolutionErrors:
    """Tinh sai so tuyet doi, tuong doi va chuan hoa."""

    x = _as_float64_vector(x)
    x_ref = _as_float64_vector(x_ref)

    if x.shape != x_ref.shape:
        raise ValueError("Hai vector phai co cung kich thuoc.")

    with np.errstate(over="ignore", invalid="ignore"):
        difference = x - x_ref

    absolute = _norm2(difference)
    reference_norm = _norm2(x_ref)

    # Khong tinh sai so tuong doi neu mau so bang 0
    relative = None

    if reference_norm > 0.0:
        relative_value = absolute / reference_norm

        if math.isfinite(relative_value):
            relative = relative_value

    # Chuan hoa de tranh chia cho mot so qua nho
    normalized = absolute / max(1.0, reference_norm)

    return SolutionErrors(
        absolute=absolute,
        relative=relative,
        normalized=normalized,
    )


def objective_gap(
    loss_value: float,
    reference_loss: float,
) -> float:
    """Tinh chenh lech gia tri ham muc tieu."""

    loss_value = float(loss_value)
    reference_loss = float(reference_loss)

    if not math.isfinite(loss_value):
        raise FloatingPointError("Gia tri ham muc tieu khong huu han.")

    if not math.isfinite(reference_loss):
        raise FloatingPointError("Gia tri tham chieu khong huu han.")

    gap = loss_value - reference_loss

    if not math.isfinite(gap):
        raise FloatingPointError("Objective gap vuot gioi han bieu dien.")

    return gap


def gradient_norm(grad: Vector) -> float:
    """Tinh chuan Euclid cua gradient."""

    return _norm2(grad)


class CountedObjective:
    """Bao boc ham muc tieu de dem so lan tinh loss va gradient."""

    def __init__(self, objective: Objective) -> None:
        self._objective = objective

        self.function_calls = 0
        self.gradient_calls = 0

    def loss(self, x: Vector) -> float:
        """Tinh ham muc tieu va tang bo dem."""

        self.function_calls += 1

        return self._objective.loss(x)

    def grad(self, x: Vector) -> Vector:
        """Tinh gradient va tang bo dem."""

        self.gradient_calls += 1

        return self._objective.grad(x)

    def reset_counts(self) -> None:
        """Dat lai hai bo dem ve 0."""

        self.function_calls = 0
        self.gradient_calls = 0


CSV_COLUMNS = (
    "phuong_an",
    "bai_toan",
    "kich_co",
    "sai_so",
    "thoi_gian_s",
    "bo_nho_byte",
    "ghi_chu",
)


def _validate_nonnegative_float(
    value: str,
    column: str,
    line_number: int,
) -> None:
    """Kiem tra gia tri so thuc huu han khong am."""

    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(
            f"Dong {line_number}: {column} khong phai so."
        ) from exc

    if not math.isfinite(number) or number < 0.0:
        raise ValueError(
            f"Dong {line_number}: {column} phai huu han va khong am."
        )


def validate_results_csv(path: str | Path) -> int:
    """Kiem tra file ket qua va tra ve so dong du lieu hop le."""

    path = Path(path)
    row_count = 0

    with path.open(
        mode="r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.reader(file, strict=True)
        header = next(reader, None)

        # Kiem tra dung ten, so luong va thu tu cac cot
        if header != list(CSV_COLUMNS):
            raise ValueError(
                f"Header khong hop le. Can cac cot: {CSV_COLUMNS}"
            )

        for row in reader:
            line_number = reader.line_num

            if len(row) != len(CSV_COLUMNS):
                raise ValueError(
                    f"Dong {line_number}: sai so luong cot."
                )

            record = dict(zip(CSV_COLUMNS, row))

            # Kiem tra cac truong bat buoc
            for column in (
                "phuong_an",
                "bai_toan",
                "kich_co",
                "ghi_chu",
            ):
                if not record[column].strip():
                    raise ValueError(
                        f"Dong {line_number}: {column} bi rong."
                    )

            # Chi cho phep thieu sai so khi that bai ve mat so hoc
            notes = record["ghi_chu"].split(";")

            is_numerical_failure = any(
                note.strip() == "status=numerical_failure"
                for note in notes
            )

            error_value = record["sai_so"].strip()

            if error_value or not is_numerical_failure:
                _validate_nonnegative_float(
                    error_value,
                    "sai_so",
                    line_number,
                )

            _validate_nonnegative_float(
                record["thoi_gian_s"],
                "thoi_gian_s",
                line_number,
            )

            # Chi cho phep thieu bo nho khi ghi ro khong do bo nho
            is_memory_unmeasured = any(
                note.strip() == "memory_measured=false"
                for note in notes
            )

            memory_value = record["bo_nho_byte"].strip()

            if memory_value or not is_memory_unmeasured:
                try:
                    memory = int(memory_value)
                except ValueError as exc:
                    raise ValueError(
                        f"Dong {line_number}: bo_nho_byte phai la so nguyen."
                    ) from exc

                if memory < 0:
                    raise ValueError(
                        f"Dong {line_number}: bo_nho_byte khong duoc am."
                    )

            row_count += 1

    if row_count == 0:
        raise ValueError("File ket qua chua co du lieu.")

    return row_count