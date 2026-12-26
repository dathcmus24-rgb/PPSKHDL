"""Kiểm thử P3 Logistic L2 của TV3."""

import numpy as np
import pytest

from src.interfaces import Problem
from src.problems.logistic import LogisticProblem, generate_logistic_problem, sigmoid


def test_large_logits_and_column_labels():
    problem = LogisticProblem(np.eye(2), [[0], [1]], 0.1)
    w = np.array([500.0, -500.0])
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_allclose(sigmoid(w), [1, np.exp(-500.0)])
        assert problem.loss(w) == pytest.approx(25500)
        np.testing.assert_allclose(problem.grad(w), [50.5, -50.5])
        np.testing.assert_allclose(problem.hessian(w), 0.1 * np.eye(2))
    with pytest.raises(ValueError):
        problem.grad(w[:, None])


def test_derivatives_and_lipschitz_bound():
    problem = LogisticProblem([[1, 0], [1, 2], [-2, 1]], [0, 1, 1], 0.1)
    w = np.array([0.3, -0.7])
    step = 1e-5
    directions = step * np.eye(2)
    numerical_grad = [(problem.loss(w + v) - problem.loss(w - v)) / (2 * step)
                      for v in directions]
    numerical_hessian = np.column_stack([
        (problem.grad(w + v) - problem.grad(w - v)) / (2 * step)
        for v in directions
    ])
    np.testing.assert_allclose(problem.grad(w), numerical_grad, atol=1e-9)
    np.testing.assert_allclose(problem.hessian(w), numerical_hessian, atol=1e-9)
    # Tại w = 0, mọi phần tử đường chéo của D đều bằng 1/4.
    assert problem.lipschitz_constant() == pytest.approx(
        np.linalg.eigvalsh(problem.hessian(np.zeros(2)))[-1]
    )


@pytest.mark.parametrize("solver", ["Newton", "L-BFGS-B"])
def test_reference_solution(solver):
    problem = generate_logistic_problem(
        300, 20, 0.01, seed=2026, feature_scale=100, correlation=0.99, ref_solver=solver
    )
    assert isinstance(problem, Problem)
    w = problem.reference_solution()
    norm = np.linalg.norm(problem.grad(w))
    assert norm <= problem.ref_gtol
    assert problem.reference_error_bound() == pytest.approx(norm / problem.reg_lambda)
    assert problem.condition_number() == pytest.approx(np.linalg.cond(problem.hessian(w)))
    w[:] = 0
    assert np.linalg.norm(problem.grad(problem.reference_solution())) <= problem.ref_gtol


def test_reproducibility():
    options = dict(seed=11, feature_scale=10, correlation=0.9)
    first = generate_logistic_problem(300, 20, 0.01, **options)
    second = generate_logistic_problem(300, 20, 0.01, **options)
    np.testing.assert_array_equal(first.X, second.X)
    np.testing.assert_array_equal(first.y, second.y)
    np.testing.assert_array_equal(first.reference_solution(), second.reference_solution())


def test_feature_scale_preserves_labels():
    options = dict(seed=2026, correlation=0.0)
    base = generate_logistic_problem(300, 20, 0.01, feature_scale=1, **options)

    for scale in (10, 100):
        scaled = generate_logistic_problem(300, 20, 0.01, feature_scale=scale, **options)
        np.testing.assert_array_equal(scaled.y, base.y)

        factors = np.geomspace(1.0, scale, 20)
        np.testing.assert_allclose(scaled.X, base.X * factors)
