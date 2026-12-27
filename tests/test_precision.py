"""Kiem thu cac phep do sai so so hoc."""

import csv

from decimal import Decimal

import numpy as np
import pytest

from src.runtime import load_config

from src.experiments.precision import (
    get_active_reference,
    run_precision_comparison,
    write_precision_csv,
)

from src.experiments.precision_reference import (
    decimal_distance,
    decimal_adam_path,
    typed_adam_path,
    run_decimal_comparison,
    strong_convexity_error_bound,
    logistic_reference_row,
)

from src.experiments.precision_threshold import (
    estimate_threshold_interval,
)


@pytest.fixture
def config():
    """Tao cau hinh nho de kiem thu nhanh."""

    config = load_config()

    config["runtime"]["dtype"] = "float64"

    config["runtime"]["comparison_dtypes"] = [
        "float32",
        "float64",
    ]

    config["runtime"]["warmup_runs"] = 0
    config["runtime"]["timing_repeats"] = 1

    config["seeds"]["initialization"] = [11]

    config["problems"]["quadratic"]["dim"] = 3

    config["problems"]["ridge"]["dim"] = 3
    config["problems"]["ridge"]["n_samples"] = 10

    config["stopping"]["max_iterations"] = 5

    settings = config["experiments"]["precision"]

    settings["relative_tolerances"] = [
        1e-3,
        1e-6,
    ]

    settings["decimal_steps"] = [1, 5]

    return config


class MockReference:
    """Bai toan mau co nghiem tham chieu goc."""

    name = "MockReference"

    def reference_solution(self):

        return np.array([1.0, 2.0])


class MockActiveReference(MockReference):
    """Bai toan mau co nghiem tham chieu thuc te."""

    def active_reference_solution(self):

        return np.array([1.0, 3.0])


class MockLogisticReference(MockReference):
    """Bai toan mau de kiem thu can sai so."""

    def grad(self, x):

        return np.array(
            [3.0, 4.0],
            dtype=np.float64,
        )


# Kiem thu nghiem tham chieu


def test_get_active_reference():

    problem = MockActiveReference()

    result = get_active_reference(problem)

    np.testing.assert_array_equal(
        result,
        [1.0, 3.0],
    )


def test_get_active_reference_fallback():

    problem = MockReference()

    result = get_active_reference(problem)

    np.testing.assert_array_equal(
        result,
        [1.0, 2.0],
    )


# Kiem thu doi chieu kieu so


def test_precision_comparison(config):

    rows = run_precision_comparison(config)

    assert len(rows) == 8

    assert {
        row["dtype"]
        for row in rows
    } == {
        "float32",
        "float64",
    }

    for row in rows:

        if row["dtype"] == "float64":

            assert row["initial_cast_error_absolute"] == 0

            assert row["data_cast_error_absolute"] == (
                pytest.approx(0.0, abs=1e-12)
            )


# Kiem thu so hoc Decimal


def test_decimal_distance():

    x = [
        Decimal("3"),
        Decimal("4"),
    ]

    y = [
        Decimal("0"),
        Decimal("0"),
    ]

    result = decimal_distance(x, y)

    assert result == Decimal("5")


def test_decimal_first_adam_step(config):

    settings = config["experiments"]["precision"]

    alpha = settings["alpha"]

    epsilon = config[
        "optimizers"
    ]["adam"]["epsilon"]

    eigenvalue = min(
        settings["decimal_eigenvalues"]
    )

    x0 = settings["decimal_x0"][0]
    reference = settings["decimal_x_star"][0]

    grad = eigenvalue * (x0 - reference)

    expected = (
        x0
        - alpha * grad / (abs(grad) + epsilon)
    )

    path = decimal_adam_path(
        config,
        digits=60,
    )

    actual = float(path[1][0])

    assert actual == pytest.approx(expected)


def test_typed_adam_checkpoints(config):

    path = typed_adam_path(
        config,
        dtype="float32",
    )

    assert set(path) == {1, 5}

    assert all(
        x.dtype == np.float32
        for x in path.values()
    )


def test_decimal_triangle_bound(config):

    rows = run_decimal_comparison(config)

    assert len(rows) == 4

    for row in rows:

        assert row["truncation_error"] >= 0
        assert row["precision_error"] >= 0
        assert row["total_error"] >= 0

        assert row["total_error"] <= (
            row["triangle_bound"] + 1e-15
        )

        assert row[
            "high_precision_discrepancy"
        ] < 1e-40


# Kiem thu can sai so loi manh


def test_strong_convexity_error_bound():

    grad = np.array([3.0, 4.0])

    result = strong_convexity_error_bound(
        grad,
        mu=2.0,
    )

    assert result == pytest.approx(2.5)


@pytest.mark.parametrize(
    "mu",
    [0.0, -1.0, np.inf],
)
def test_invalid_strong_convexity(mu):

    grad = np.ones(2)

    with pytest.raises(ValueError):

        strong_convexity_error_bound(
            grad,
            mu,
        )


def test_logistic_reference_row(config):

    problem = MockLogisticReference()

    reg_lambda = config["problems"][
        "logistic"
    ]["reg_lambda"]

    row = logistic_reference_row(
        problem,
        config,
    )

    assert row[
        "gradient_norm_reference"
    ] == pytest.approx(5.0)

    assert row[
        "reference_error_bound"
    ] == pytest.approx(
        5.0 / reg_lambda
    )


# Kiem thu do phan giai luoi


def test_threshold_interval_resolved():

    samples = [
        (0.199, "contracting"),
        (0.200, "oscillating"),
        (0.201, "diverged"),
    ]

    result = estimate_threshold_interval(
        samples,
        theoretical_alpha=0.2,
    )

    assert result["interval_status"] == "resolved"

    assert result["alpha_midpoint"] == (
        pytest.approx(0.2)
    )

    assert result["grid_half_width"] == (
        pytest.approx(0.001)
    )

    assert result["unknown_inside"] == 1

    assert result["theory_inside_interval"]


def test_threshold_interval_unresolved():

    samples = [
        (0.10, "converged"),
        (0.20, "unresolved"),
        (0.30, "numerical_failure"),
    ]

    result = estimate_threshold_interval(
        samples
    )

    assert result["interval_status"] == "unresolved"

    assert result["alpha_plus"] is None

    assert result["grid_half_width"] is None


def test_threshold_interval_nonmonotone():

    samples = [
        (0.10, "converged"),
        (0.20, "diverged"),
        (0.30, "contracting"),
    ]

    result = estimate_threshold_interval(
        samples
    )

    assert result[
        "interval_status"
    ] == "nonmonotone"

    assert result["alpha_midpoint"] is None


# Kiem thu xuat ket qua


def test_write_precision_csv(tmp_path):

    rows = [
        {
            "dtype": "float32",
            "error": 1e-6,
        },
        {
            "dtype": "float64",
            "error": 1e-12,
        },
    ]

    path = tmp_path / "precision.csv"

    count = write_precision_csv(
        rows,
        path,
    )

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        actual = list(csv.DictReader(file))

    assert path.exists()

    assert count == 2

    assert len(actual) == 2

    assert actual[0]["dtype"] == "float32"

    assert float(actual[1]["error"]) == (
        pytest.approx(1e-12)
    )
    