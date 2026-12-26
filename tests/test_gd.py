"""Kiem thu Gradient Descent buoc co dinh"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces import Optimizer, StepResult
from src.optimizers.gd import GradientDescent
from src.problems.quadratic import QuadraticProblem


@pytest.fixture
def problem():
    """Tao bai toan tren slide voi nghiem (0, 0) va L = 5."""
    # A = diag(1, 5), f(x) = 0.5 * x_1^2 + 2.5 * x_2^2
    return QuadraticProblem(
        rotation="diagonal",
        eigenvalues_override=[1, 5],
        x_star_override=[0, 0],
        dtype="float64",
    )


@pytest.mark.parametrize("alpha, expected_x, expected_loss", [
    (0.20, [4.0, 0.0], 8.00),
    (0.38, [3.1, -0.9], 6.83),
    (0.42, [2.9, -1.1], 7.23),
])
def test_one_step(problem, alpha, expected_x, expected_loss):
    """Doi chieu buoc dau tien voi vi du tinh tay."""
    gd = GradientDescent(alpha)
    assert isinstance(gd, Optimizer)
    x0 = np.array([5.0, 1.0])
    gd.reset(x0)

    # grad f(x0) = (5, 5), x1 = x0 - alpha * grad f(x0)
    result = gd.step(problem, x0, problem.grad(x0), problem.loss(x0))

    assert isinstance(result, StepResult)
    assert result.failure_reason is None
    assert result.initial_step == result.accepted_step == alpha
    assert result.backtracks == 0
    np.testing.assert_array_equal(x0, [5.0, 1.0])
    np.testing.assert_allclose(result.x_next, expected_x, atol=1e-12)
    assert problem.loss(result.x_next) == pytest.approx(expected_loss)


@pytest.mark.parametrize("alpha, expected_x, expected_loss", [
    (0.20, [2.048, 0.0], 2.10),
    (0.38, [0.7388168, 0.6561], 1.35),
    (0.42, [0.5658248, 1.4641], 5.52),
])
def test_four_steps(problem, alpha, expected_x, expected_loss):
    """Doi chieu toa do va gia tri ham sau 4 buoc GD."""
    gd = GradientDescent(alpha)
    x = np.array([5.0, 1.0])

    for _ in range(4):
        result = gd.step(problem, x, problem.grad(x), problem.loss(x))
        assert result.failure_reason is None
        x = result.x_next

    # x_4 = (5 * (1 - alpha)^4, (1 - 5 * alpha)^4)
    np.testing.assert_allclose(x, expected_x, rtol=0, atol=1e-12)
    # Slide lam tron gia tri ham den 2 chu so thap phan.
    assert round(problem.loss(x), 2) == expected_loss


@pytest.mark.parametrize("alpha_L, factor", [
    (1.9, -0.9),  # Dao dong tat dan
    (2.0, -1.0),  # Dao dong khong tat
    (2.1, -1.1),  # Dao dong phan ky
])
def test_gd_threshold(problem, alpha_L, factor):
    """Kiem tra tung buoc theo huong rieng ung voi L o hai phia va tai bien."""
    L = problem.lipschitz_constant()
    gd = GradientDescent(alpha=alpha_L / L)

    # Chi dat sai so tren truc thu hai, ung voi tri rieng L = 5.
    x = np.array([0.0, 1.0])
    for k in range(1, 51):
        result = gd.step(problem, x, problem.grad(x), problem.loss(x))
        assert result.failure_reason is None
        x = result.x_next

        # x_k = (0, (1 - alpha * L)^k)
        assert x[0] == pytest.approx(0.0)
        assert x[1] == pytest.approx(factor ** k, rel=1e-10)


def test_from_config():
    """Kiem tra cach doi tu alpha * L sang buoc hoc alpha."""
    config = {"optimizers": {"gd": {"alpha_L_grid": [1.0, 1.9, 2.1]}}}
    # alpha = 1.9 / 5 = 0.38
    gd = GradientDescent.from_config(config, L=5.0, index=1)
    assert gd.alpha == pytest.approx(0.38)


@pytest.mark.parametrize("alpha", [0, -0.1, np.nan, np.inf])
def test_invalid_alpha(alpha):
    """Tu choi buoc hoc khong duong hoac khong huu han."""
    with pytest.raises(ValueError):
        GradientDescent(alpha)
