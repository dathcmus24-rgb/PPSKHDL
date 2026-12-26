"""Kiểm thử Nesterov hệ số cố định và phản ví dụ E10 của TV3."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.experiment import run_experiment
from src.interfaces import Optimizer
from src.metrics import CountedObjective
from src.optimizers.gd import GradientDescent
from src.optimizers.momentum import HeavyBallMomentum
from src.optimizers.nesterov import Nesterov, nesterov_from_config
from src.problems.quadratic import QuadraticProblem


@pytest.fixture
def config():
    path = Path(__file__).resolve().parents[1] / "config.yaml"
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def quadratic(L, dtype="float64"):
    return QuadraticProblem(
        rotation="diagonal",
        eigenvalues_override=[1.0, L],
        x_star_override=[0.0, 0.0],
        dtype=dtype,
    )


def advance(optimizer, objective, x):
    result = optimizer.step(objective, x, objective.grad(x), objective.loss(x))
    assert result.failure_reason is None
    assert result.accepted_step == optimizer.alpha
    assert result.backtracks == 0
    assert result.x_next is not None
    assert result.x_next.dtype == x.dtype
    return result.x_next


def test_config_and_optimizer_interface(config):
    optimizer = nesterov_from_config(config, alpha=0.01)
    assert isinstance(optimizer, Optimizer)
    assert optimizer.name == "nesterov"
    assert optimizer.beta == config["optimizers"]["nesterov"]["default_beta"]
    custom = nesterov_from_config(config, alpha=0.01, beta=0.0, name="custom")
    assert custom.beta == 0.0
    assert custom.name == "custom"


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_zero_beta_matches_gd_at_every_step(dtype):
    objective = CountedObjective(quadratic(100.0, dtype))
    gd = GradientDescent(alpha=0.008)
    nag = Nesterov(alpha=0.008, beta=0.0)
    x_gd = np.array([1.0, -2.0], dtype=dtype)
    x_nag = x_gd.copy()
    gd.reset(x_gd)
    nag.reset(x_nag)

    for _ in range(100):
        x_gd = advance(gd, objective, x_gd)
        x_nag = advance(nag, objective, x_nag)
        np.testing.assert_array_equal(x_nag, x_gd)

    assert objective.gradient_calls == objective.function_calls == 200


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_narrow_valley_by_hand_and_gradient_counts(dtype, monkeypatch):
    problem = quadratic(100.0, dtype)
    points = []
    original_grad = problem.grad

    def record_grad(x):
        points.append(x.copy())
        return original_grad(x)

    monkeypatch.setattr(problem, "grad", record_grad)
    objective = CountedObjective(problem)
    nag = Nesterov(alpha=0.005, beta=0.5)
    x0 = np.ones(2, dtype=dtype)
    nag.reset(x0)
    x1 = advance(nag, objective, x0)
    np.testing.assert_allclose(x1, [0.995, 0.5], rtol=1e-6)
    assert objective.gradient_calls == 1

    # y1 = x1 + 0.5(x1 - x0) = (0.9925, 0.25), grad(y1) = (0.9925, 25).
    x2 = advance(nag, objective, x1)
    np.testing.assert_allclose(x2, [0.9875375, 0.125], rtol=1e-6)
    assert objective.gradient_calls == 3
    assert objective.function_calls == 2
    np.testing.assert_allclose(points, [x0, x1, [0.9925, 0.25]], rtol=1e-6)

    nag.reset(x0)
    np.testing.assert_array_equal(advance(nag, objective, x0), x1)
    assert objective.gradient_calls == 4


def test_narrow_valley_converges_with_project_runner(config):
    problem = quadratic(100.0)
    nag = nesterov_from_config(config, alpha=0.01)
    result = run_experiment(
        problem, nag, np.ones(2), config, seed=11, owner_key="TV3", run_id="test_nag_valley"
    )
    assert result.status == "converged"
    assert result.solution_error < 1e-4
    # Một gradient tại mỗi x_k, thêm một tại y_k từ bước thứ hai.
    assert result.gradient_calls == 2 * result.iterations
    assert result.function_calls == result.iterations + 1


def test_e10_counterexample(config):
    problem = quadratic(10.0)
    alpha, beta = 0.16, 0.9
    optimizers = [
        GradientDescent(alpha),
        HeavyBallMomentum(alpha, beta),
        Nesterov(alpha, beta),
    ]
    gd, hb, nag = [
        run_experiment(
            problem, optimizer, np.ones(2), config,
            seed=11, owner_key="TV3", run_id=f"test_e10_{optimizer.name}",
        )
        for optimizer in optimizers
    ]
    assert gd.status == hb.status == "converged"
    assert nag.status == "diverged"
    assert gd.solution_error < 1e-4
    assert hb.solution_error < 1e-4
    assert abs(nag.x_final[1]) > 1e6
    assert nag.gradient_calls == 2 * nag.iterations
    for result in (gd, hb):
        assert result.gradient_calls == result.iterations + 1


@pytest.mark.parametrize("alpha, beta", [
    (0.0, 0.9), (-1.0, 0.9), (np.inf, 0.9), (np.nan, 0.9),
    (0.01, -0.1), (0.01, 1.0), (0.01, np.nan), (0.01, np.inf),
])
def test_invalid_parameters(alpha, beta):
    with pytest.raises(ValueError):
        Nesterov(alpha, beta)


def test_step_requires_reset_and_matching_vectors():
    nag = Nesterov(0.01)
    problem = quadratic(10.0)
    x = np.ones(2)
    with pytest.raises(RuntimeError):
        nag.step(problem, x, x, 0.0)
    nag.reset(x)
    with pytest.raises(ValueError):
        nag.step(problem, x, x[:1], 0.0)
    with pytest.raises(ValueError):
        nag.step(problem, x, x.astype(np.float32), 0.0)


def test_failed_step_preserves_previous_point(monkeypatch):
    problem = quadratic(10.0)
    nag = Nesterov(0.05, 0.5)
    x0 = np.ones(2)
    nag.reset(x0)
    x1 = advance(nag, problem, x0)
    grad = problem.grad(x1)
    loss = problem.loss(x1)
    invalid = nag.step(problem, x1, grad, np.nan)
    assert invalid.failure_reason == "non_finite_input"
    with monkeypatch.context() as patch:
        patch.setattr(problem, "grad", lambda y: np.full_like(y, np.inf))
        failed = nag.step(problem, x1, grad, loss)
    assert failed.x_next is None
    assert failed.failure_reason == "non_finite_step"
    np.testing.assert_allclose(advance(nag, problem, x1), [0.87875, 0.125])
