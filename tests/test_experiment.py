"""Kiem thu he thong dieu phoi thuc nghiem."""

import numpy as np
import pytest

from src.interfaces import StepResult
from src.metrics import validate_results_csv
from src.optimizers.adam import Adam
from src.runtime import load_config

from src.experiment import (
    run_experiment,
    result_to_row,
    write_results_csv,
)


class MockQuadratic:
    """Bai toan f(x) = 0.5 * ||x||^2."""

    name = "MockQuadratic"

    def loss(self, x):
        return float(0.5 * np.dot(x, x))

    def grad(self, x):
        return x.copy()

    def hessian(self, x):
        return np.eye(x.size, dtype=x.dtype)

    def reference_solution(self):
        return np.zeros(2, dtype=np.float64)

    def lipschitz_constant(self):
        return 1.0

    def condition_number(self):
        return 1.0


class MockGD:
    """GD don gian de kiem thu Runner."""

    name = "MockGD"

    def __init__(
        self,
        alpha=1.0,
        extra_calls=False,
    ):
        self.alpha = alpha
        self.extra_calls = extra_calls

    def reset(self, x0):
        pass

    def step(self, objective, x, grad, loss):
        x_next = x - x.dtype.type(self.alpha) * grad

        if self.extra_calls:
            objective.loss(x_next)
            objective.grad(x_next)

        return StepResult(
            x_next=x_next,
            initial_step=self.alpha,
            accepted_step=self.alpha,
        )


class MockFailingOptimizer(MockGD):
    """Gia lap buoc cap nhat that bai."""

    def step(self, objective, x, grad, loss):
        objective.loss(x)

        return StepResult(
            x_next=None,
            initial_step=self.alpha,
            backtracks=1,
            failure_reason="line_search_failed",
        )


class MockInvalidLoss(MockQuadratic):
    """Gia lap loss khong huu han tai diem khoi tao."""

    def loss(self, x):
        if np.any(x != 0):
            return np.inf

        return super().loss(x)


@pytest.fixture
def config():
    """Doc va thu nho ngan sach cho kiem thu."""

    settings = load_config()

    settings["runtime"].update({
        "dtype": "float64",
        "warmup_runs": 0,
        "timing_repeats": 1,
    })

    settings["stopping"].update({
        "max_iterations": 5,
        "boundary_max_iterations": 8,
        "regression_window": 4,
    })

    return settings


RUN_INFO = {
    "seed": 11,
    "owner_key": "TV4",
    "run_id": "test_run",
}


# Kiem thu hoi tu

def test_runner_initial_convergence(config):
    # Arrange
    problem = MockQuadratic()
    optimizer = MockGD()
    x0 = np.zeros(2)

    # Act
    result = run_experiment(
        problem,
        optimizer,
        x0,
        config,
        **RUN_INFO,
    )

    # Assert
    assert result.status == "converged"
    assert result.iterations == 0
    assert result.solution_error == 0.0
    assert result.function_calls == 1
    assert result.gradient_calls == 1
    assert len(result.history) == 1


def test_runner_one_step_convergence(config):
    # Arrange
    problem = MockQuadratic()
    optimizer = MockGD(alpha=1.0)
    x0 = np.array([3., 4.])

    # Act
    result = run_experiment(
        problem,
        optimizer,
        x0,
        config,
        **RUN_INFO,
    )

    # Assert
    assert result.status == "converged"
    assert result.iterations == 1
    assert result.function_calls == 2
    assert result.gradient_calls == 2
    assert len(result.history) == 2

    np.testing.assert_array_equal(
        result.x_final,
        np.zeros(2),
    )


# Kiem thu ngan sach vong lap

@pytest.mark.parametrize(
    "boundary, expected_iterations",
    [(False, 5), (True, 8)],
)
def test_runner_iteration_budget(
    config,
    boundary,
    expected_iterations,
):
    # Arrange
    problem = MockQuadratic()
    optimizer = MockGD(alpha=0.1)
    x0 = np.array([3., 4.])

    # Act
    result = run_experiment(
        problem,
        optimizer,
        x0,
        config,
        boundary=boundary,
        **RUN_INFO,
    )

    # Assert
    assert result.iterations == expected_iterations
    assert len(result.history) == expected_iterations + 1

    assert result.function_calls == expected_iterations + 1
    assert result.gradient_calls == expected_iterations + 1


# Kiem thu bo dem loi goi ham

def test_runner_extra_evaluations(config):
    # Arrange
    problem = MockQuadratic()

    optimizer = MockGD(
        alpha=1.0,
        extra_calls=True,
    )

    x0 = np.array([3., 4.])

    # Act
    result = run_experiment(
        problem,
        optimizer,
        x0,
        config,
        **RUN_INFO,
    )

    # Assert
    assert result.status == "converged"
    assert result.iterations == 1

    assert result.function_calls == 3
    assert result.gradient_calls == 3


# Kiem thu loi so hoc

def test_runner_failed_step(config):
    # Arrange
    problem = MockQuadratic()
    optimizer = MockFailingOptimizer()
    x0 = np.array([3., 4.])

    # Act
    result = run_experiment(
        problem,
        optimizer,
        x0,
        config,
        **RUN_INFO,
    )

    # Assert
    assert result.status == "numerical_failure"
    assert result.failure_reason == "line_search_failed"
    assert result.iterations == 0

    assert result.function_calls == 2
    assert result.gradient_calls == 1

    assert result.history[-1].backtracks == 1

    np.testing.assert_array_equal(
        result.x_final,
        x0,
    )

    assert result.solution_error == pytest.approx(5.0)


def test_runner_nonfinite_loss(config):
    # Arrange
    problem = MockInvalidLoss()
    optimizer = MockGD()
    x0 = np.array([3., 4.])

    # Act
    result = run_experiment(
        problem,
        optimizer,
        x0,
        config,
        **RUN_INFO,
    )

    # Assert
    assert result.status == "numerical_failure"
    assert result.failure_reason is not None
    assert result.solution_error is None
    assert result.loss_final is None

    assert result.function_calls == 1
    assert result.gradient_calls == 0
    assert result.history == []


# Kiem thu Adam voi Runner

@pytest.mark.parametrize(
    "dtype",
    ["float32", "float64"],
)
def test_runner_adam_dtype(config, dtype):
    # Arrange
    config["runtime"]["dtype"] = dtype

    problem = MockQuadratic()

    optimizer = Adam.from_config(
        config["optimizers"]["adam"],
        alpha=0.1,
    )

    x0 = np.array([3., 4.])
    original = x0.copy()

    # Act
    result = run_experiment(
        problem,
        optimizer,
        x0,
        config,
        **RUN_INFO,
    )

    # Assert
    assert result.failure_reason is None
    assert result.x_final.dtype == np.dtype(dtype)

    assert result.iterations == 5
    assert result.function_calls == 6
    assert result.gradient_calls == 6

    assert result.solution_error is not None
    assert result.solution_error < 5.0

    np.testing.assert_array_equal(x0, original)


# Kiem thu kha nang tai lap

def test_runner_reproducibility(config):
    # Arrange
    problem = MockQuadratic()

    optimizer = Adam.from_config(
        config["optimizers"]["adam"],
        alpha=0.1,
    )

    x0 = np.array([3., 4.])

    # Act
    result1 = run_experiment(
        problem,
        optimizer,
        x0,
        config,
        **RUN_INFO,
    )

    result2 = run_experiment(
        problem,
        optimizer,
        x0,
        config,
        **RUN_INFO,
    )

    # Assert
    np.testing.assert_array_equal(
        result1.x_final,
        result2.x_final,
    )

    assert result1.solution_error == result2.solution_error
    assert result1.status == result2.status
    assert result1.iterations == result2.iterations
    assert result1.history == result2.history

    assert result1.function_calls == result2.function_calls
    assert result1.gradient_calls == result2.gradient_calls

    assert result1.elapsed_time >= 0
    assert result1.memory_bytes >= 0


# Kiem thu xuat du lieu CSV

def test_runner_export_csv(config, tmp_path):
    # Arrange
    problem = MockQuadratic()
    optimizer = MockGD()
    x0 = np.array([3., 4.])

    result = run_experiment(
        problem,
        optimizer,
        x0,
        config,
        **RUN_INFO,
    )

    row = result_to_row(
        result,
        optimizer_name=optimizer.name,
        problem_name=problem.name,
        size="d=2",
    )

    path = tmp_path / "ket_qua.csv"

    # Act
    count = write_results_csv([row], path)

    # Assert
    assert count == 1
    assert path.exists()
    assert validate_results_csv(path) == 1

    assert "status=converged" in row["ghi_chu"]
    assert "run_id=test_run" in row["ghi_chu"]


def test_export_invalid_csv_preserves_file(config, tmp_path):
    # Arrange
    problem = MockQuadratic()
    optimizer = MockGD()
    x0 = np.array([3., 4.])

    result = run_experiment(
        problem,
        optimizer,
        x0,
        config,
        **RUN_INFO,
    )

    row = result_to_row(
        result,
        optimizer_name=optimizer.name,
        problem_name=problem.name,
        size="d=2",
    )

    path = tmp_path / "ket_qua.csv"

    write_results_csv([row], path)

    original = path.read_bytes()

    # Act va Assert
    with pytest.raises(ValueError):
        write_results_csv([{"invalid": 1}], path)

    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "problem_cls, optimizer_cls, alpha, x0",
    [
        (MockQuadratic, MockGD, 1.0, np.array([3.0, 4.0])),
        (MockQuadratic, MockGD, 0.1, np.array([3.0, 4.0])),
        (MockQuadratic, MockFailingOptimizer, 1.0, np.array([3.0, 4.0])),
        (MockInvalidLoss, MockGD, 1.0, np.array([3.0, 4.0])),
    ],
)
def test_runner_measure_memory_false_matches_full_benchmark(
    config,
    tmp_path,
    problem_cls,
    optimizer_cls,
    alpha,
    x0,
):
    fast_cfg = {
        **config,
        "runtime": {**config["runtime"], "warmup_runs": 0, "timing_repeats": 1},
    }
    full_cfg = {
        **config,
        "runtime": {**config["runtime"], "warmup_runs": 1, "timing_repeats": 3},
    }

    fast = run_experiment(
        problem_cls(),
        optimizer_cls(alpha=alpha),
        x0,
        fast_cfg,
        measure_memory=False,
        **RUN_INFO,
    )
    full = run_experiment(
        problem_cls(),
        optimizer_cls(alpha=alpha),
        x0,
        full_cfg,
        measure_memory=True,
        **RUN_INFO,
    )

    assert fast.status == full.status
    assert fast.iterations == full.iterations
    np.testing.assert_array_equal(fast.x_final, full.x_final)
    assert fast.solution_error == full.solution_error
    assert fast.objective_gap == full.objective_gap
    assert fast.function_calls == full.function_calls
    assert fast.gradient_calls == full.gradient_calls
    assert fast.history == full.history
    assert fast.failure_reason == full.failure_reason

    assert fast.memory_bytes is None
    assert full.memory_bytes is not None and full.memory_bytes >= 0

    row = result_to_row(
        fast,
        optimizer_name="MockOpt",
        problem_name=problem_cls.name,
        size="d=2",
    )
    assert row["bo_nho_byte"] == ""
    assert "memory_measured=false" in row["ghi_chu"]

    path = tmp_path / "ket_qua_fast.csv"
    assert write_results_csv([row], path) == 1
    assert validate_results_csv(path) == 1


def test_runner_invalid_measure_memory(config):
    with pytest.raises(ValueError):
        run_experiment(
            MockQuadratic(),
            MockGD(),
            np.array([1.0, 2.0]),
            config,
            measure_memory="no",
            **RUN_INFO,
        )
