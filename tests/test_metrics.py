"""Kiem thu cac phep do sai so va bo dem loi goi ham."""

import csv

import numpy as np
import pytest

from src.metrics import (
    CSV_COLUMNS,
    CountedObjective,
    gradient_norm,
    objective_gap,
    solution_errors,
    validate_results_csv,
)


class MockObjective:
    """Ham muc tieu gia lap dung cho kiem thu."""

    def loss(self, x: np.ndarray) -> float:
        return float(0.5 * np.dot(x, x))

    def grad(self, x: np.ndarray) -> np.ndarray:
        return x.copy()


# Kiem thu sai so nghiem

def test_solution_errors():
    x = np.array([6.0, 8.0])
    x_ref = np.array([3.0, 4.0])

    errors = solution_errors(x, x_ref)

    assert errors.absolute == pytest.approx(5.0)
    assert errors.relative == pytest.approx(1.0)
    assert errors.normalized == pytest.approx(1.0)


def test_solution_errors_zero_reference():
    x = np.array([3.0, 4.0])
    x_ref = np.zeros(2)

    errors = solution_errors(x, x_ref)

    assert errors.absolute == pytest.approx(5.0)
    assert errors.relative is None
    assert errors.normalized == pytest.approx(5.0)


def test_solution_errors_small_reference():
    x = np.array([1.5, 0.0])
    x_ref = np.array([0.5, 0.0])

    errors = solution_errors(x, x_ref)

    assert errors.absolute == pytest.approx(1.0)
    assert errors.relative == pytest.approx(2.0)
    assert errors.normalized == pytest.approx(1.0)


def test_solution_errors_exact_solution():
    x = np.array([3.0, 4.0])

    errors = solution_errors(x, x)

    assert errors.absolute == 0.0
    assert errors.relative == 0.0
    assert errors.normalized == 0.0


@pytest.mark.parametrize(
    "x, x_ref",
    [
        (np.array([1.0]), np.array([1.0, 2.0])),
        (np.array([]), np.array([])),
        (np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]])),
    ],
)
def test_solution_errors_invalid_shape(x, x_ref):
    with pytest.raises(ValueError):
        solution_errors(x, x_ref)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_solution_errors_nonfinite(invalid_value):
    x = np.array([1.0, invalid_value])
    x_ref = np.zeros(2)

    with pytest.raises(FloatingPointError):
        solution_errors(x, x_ref)


# Kiem thu objective gap

def test_objective_gap():
    objective = MockObjective()

    x = np.array([6.0, 8.0])
    x_ref = np.array([3.0, 4.0])

    gap = objective_gap(
        objective.loss(x),
        objective.loss(x_ref),
    )

    assert gap == pytest.approx(37.5)


def test_objective_gap_negative():
    assert objective_gap(0.9, 1.0) == pytest.approx(-0.1)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_objective_gap_nonfinite(value):
    with pytest.raises(FloatingPointError):
        objective_gap(value, 0.0)


# Kiem thu chuan gradient

def test_gradient_norm():
    grad = np.array([3.0, 4.0])

    assert gradient_norm(grad) == pytest.approx(5.0)


def test_gradient_norm_large_float32():
    grad = np.array([3e20, 4e20], dtype=np.float32)

    result = gradient_norm(grad)

    assert np.isfinite(result)
    assert result == pytest.approx(5e20)
    assert grad.dtype == np.float32


def test_gradient_norm_zero():
    assert gradient_norm(np.zeros(3)) == 0.0


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_gradient_norm_nonfinite(invalid_value):
    grad = np.array([1.0, invalid_value])

    with pytest.raises(FloatingPointError):
        gradient_norm(grad)


# Kiem thu bo dem loi goi ham

def test_counted_objective():
    objective = CountedObjective(MockObjective())
    x = np.array([3.0, 4.0])

    assert objective.function_calls == 0
    assert objective.gradient_calls == 0

    loss = objective.loss(x)
    grad = objective.grad(x)

    assert loss == pytest.approx(12.5)
    np.testing.assert_allclose(grad, x)

    objective.loss(x)
    objective.loss(x)
    objective.grad(x)

    assert objective.function_calls == 3
    assert objective.gradient_calls == 2

    objective.reset_counts()

    assert objective.function_calls == 0
    assert objective.gradient_calls == 0


def test_counted_objective_preserves_dtype():
    objective = CountedObjective(MockObjective())
    x = np.array([1.0, 2.0], dtype=np.float32)

    grad = objective.grad(x)

    assert grad.dtype == np.float32
    assert objective.gradient_calls == 1


def test_counted_objective_failed_call():
    class BrokenObjective(MockObjective):
        def loss(self, x: np.ndarray) -> float:
            raise FloatingPointError("Loi tinh toan.")

    objective = CountedObjective(BrokenObjective())

    with pytest.raises(FloatingPointError):
        objective.loss(np.array([1.0, 2.0]))

    assert objective.function_calls == 1


# Du lieu mau cho kiem thu CSV

VALID_ROW = [
    "Adam",
    "Quadratic",
    "d=20",
    "0.00001",
    "0.012",
    "4096",
    "owner=TV4;seed=11;iters=100;status=converged;run_id=E12_001",
]


def _write_csv(path, header, rows):
    """Tao file CSV tam de kiem thu."""

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def test_validate_results_csv_valid(tmp_path):
    path = tmp_path / "ket_qua.csv"

    _write_csv(
        path,
        CSV_COLUMNS,
        [VALID_ROW, VALID_ROW],
    )

    assert validate_results_csv(path) == 2


@pytest.mark.parametrize(
    "header",
    [
        CSV_COLUMNS[:-1],
        CSV_COLUMNS + ("cot_thua",),
        tuple(reversed(CSV_COLUMNS)),
    ],
)
def test_validate_results_csv_invalid_header(tmp_path, header):
    path = tmp_path / "ket_qua.csv"

    _write_csv(path, header, [VALID_ROW])

    with pytest.raises(ValueError):
        validate_results_csv(path)


@pytest.mark.parametrize(
    "column_index, invalid_value",
    [
        (0, ""),
        (3, "-0.01"),
        (3, "NaN"),
        (3, "Inf"),
        (3, ""),
        (4, "-1"),
        (4, "NaN"),
        (5, "-100"),
        (5, "12.5"),
        (6, ""),
    ],
)
def test_validate_results_csv_invalid_value(
    tmp_path,
    column_index,
    invalid_value,
):
    path = tmp_path / "ket_qua.csv"

    row = VALID_ROW.copy()
    row[column_index] = invalid_value

    _write_csv(path, CSV_COLUMNS, [row])

    with pytest.raises(ValueError):
        validate_results_csv(path)


def test_validate_results_csv_missing_column(tmp_path):
    path = tmp_path / "ket_qua.csv"

    _write_csv(
        path,
        CSV_COLUMNS,
        [VALID_ROW[:-1]],
    )

    with pytest.raises(ValueError):
        validate_results_csv(path)


def test_validate_results_csv_numerical_failure(tmp_path):
    path = tmp_path / "ket_qua.csv"

    row = VALID_ROW.copy()
    row[3] = ""
    row[6] = (
        "owner=TV4;seed=11;iters=10;"
        "status=numerical_failure;run_id=E12_002"
    )

    _write_csv(path, CSV_COLUMNS, [row])

    assert validate_results_csv(path) == 1


def test_validate_results_csv_no_data(tmp_path):
    path = tmp_path / "ket_qua.csv"

    _write_csv(path, CSV_COLUMNS, [])

    with pytest.raises(ValueError):
        validate_results_csv(path)


def test_validate_results_csv_unmeasured_memory_allowed(tmp_path):
    path = tmp_path / "ket_qua.csv"

    row = VALID_ROW.copy()
    row[5] = ""
    row[6] = (
        "owner=TV2;seed=11;iters=10;"
        "status=converged;run_id=E5_001;memory_measured=false"
    )

    _write_csv(path, CSV_COLUMNS, [row])

    assert validate_results_csv(path) == 1


@pytest.mark.parametrize(
    "memory_value, notes",
    [
        ("", "owner=TV2;seed=11;iters=10;status=converged;run_id=E5_002"),
        ("-1", "owner=TV2;seed=11;iters=10;status=converged;run_id=E5_003;memory_measured=false"),
    ],
)
def test_validate_results_csv_unmeasured_memory_rejected(
    tmp_path,
    memory_value,
    notes,
):
    path = tmp_path / "ket_qua.csv"

    row = VALID_ROW.copy()
    row[5] = memory_value
    row[6] = notes

    _write_csv(path, CSV_COLUMNS, [row])

    with pytest.raises(ValueError):
        validate_results_csv(path)
