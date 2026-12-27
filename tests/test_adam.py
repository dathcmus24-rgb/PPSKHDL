"""Kiem thu thuat toan Adam full-batch."""

import numpy as np
import pytest

from src.interfaces import Optimizer, StepResult
from src.metrics import CountedObjective
from src.optimizers.adam import Adam

class MockQuadratic:
    """Bai toan toan phuong dung cho kiem thu."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def loss(self, x):
        return float(
            self.scale * (
                0.5 * x[0] ** 2 + 2.5 * x[1] ** 2
            )
        )

    def grad(self, x):
        return np.array(
            [
                self.scale * x[0],
                self.scale * 5 * x[1],
            ],
            dtype=x.dtype,
        )


@pytest.fixture
def adam():
    """Tao Adam voi tham so kiem thu."""

    return Adam(
        alpha=0.1,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    )


def take_step(adam, problem, x):
    """Thuc hien mot buoc cap nhat de kiem thu."""

    result = adam.step(
        objective=problem,
        x=x,
        grad=problem.grad(x),
        loss=problem.loss(x),
    )

    assert result.failure_reason is None
    assert result.x_next is not None

    return result.x_next


# Kiem thu khoi tao

def test_adam_optimizer_protocol(adam):
    assert isinstance(adam, Optimizer)


def test_adam_reset(adam):
    x0 = np.array([5., 1.])

    adam.reset(x0)

    np.testing.assert_array_equal(adam.m, np.zeros(2))

    np.testing.assert_array_equal(adam.v, np.zeros(2))

    assert adam.t == 0


def test_adam_from_config():
    config = {
        "beta1": 0.9,
        "beta2": 0.999,
        "epsilon": 1e-8,
    }

    optimizer = Adam.from_config(config, alpha=0.01)

    assert optimizer.alpha == 0.01
    assert optimizer.beta1 == 0.9
    assert optimizer.beta2 == 0.999
    assert optimizer.epsilon == 1e-8


def test_adam_epsilon_override():
    config = {
        "beta1": 0.9,
        "beta2": 0.999,
        "epsilon": 1e-8,
    }

    optimizer = Adam.from_config(
        config,
        alpha=0.01,
        epsilon=1e-4,
    )

    assert optimizer.epsilon == 1e-4
    assert config["epsilon"] == 1e-8


@pytest.mark.parametrize(
    "changes",
    [
        {"alpha": 0},
        {"alpha": -0.1},
        {"alpha": np.inf},
        {"beta1": -0.1},
        {"beta1": 1.0},
        {"beta2": -0.1},
        {"beta2": 1.0},
        {"epsilon": 0},
        {"epsilon": -1e-8},
        {"epsilon": np.nan},
    ],
)


def test_adam_invalid_parameters(changes):
    params = {
        "alpha": 0.1,
        "beta1": 0.9,
        "beta2": 0.999,
        "epsilon": 1e-8,
    }

    params.update(changes)

    with pytest.raises(ValueError):
        Adam(**params)


# Kiem thu cong thuc Adam

def test_adam_first_step(adam):
    problem = MockQuadratic()
    x0 = np.array([5., 1.])

    adam.reset(x0)

    result = adam.step(
        problem,
        x0,
        problem.grad(x0),
        problem.loss(x0),
    )

    assert isinstance(result, StepResult)
    assert result.failure_reason is None

    np.testing.assert_allclose(adam.m, [0.5, 0.5])

    np.testing.assert_allclose(adam.v, [0.025, 0.025])

    np.testing.assert_allclose(
        result.x_next,
        [4.9, 0.9],
        atol=1e-8,
    )

    assert adam.t == 1
    assert result.backtracks == 0
    assert result.accepted_step == pytest.approx(0.1)


def test_adam_second_step(adam):
    problem = MockQuadratic()
    x0 = np.array([5., 1.])

    adam.reset(x0)

    x1 = take_step(adam, problem, x0)
    x2 = take_step(adam, problem, x1)

    np.testing.assert_allclose(adam.m, [0.94, 0.9])

    np.testing.assert_allclose(adam.v, [0.048985, 0.045225])

    np.testing.assert_allclose(
        x2,
        [4.80005776, 0.80041223],
        atol=1e-8,
    )

    assert adam.t == 2


def test_adam_zero_gradient(adam):
    problem = MockQuadratic()
    x0 = np.zeros(2)

    adam.reset(x0)

    x1 = take_step(adam, problem, x0)

    np.testing.assert_array_equal(x1, x0)
    np.testing.assert_array_equal(adam.m, np.zeros(2))
    np.testing.assert_array_equal(adam.v, np.zeros(2))


# Kiem thu tinh bat bien xap xi

def test_adam_positive_scaling():
    adam1 = Adam(
        alpha=0.1,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-12,
    )

    adam2 = Adam(
        alpha=0.1,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-12,
    )

    problem1 = MockQuadratic(scale=1.0)
    problem2 = MockQuadratic(scale=100.0)

    x1 = np.array([5., 1.])
    x2 = x1.copy()

    adam1.reset(x1)
    adam2.reset(x2)

    for _ in range(5):
        x1 = take_step(adam1, problem1, x1)
        x2 = take_step(adam2, problem2, x2)

    np.testing.assert_allclose(
        x1,
        x2,
        rtol=0,
        atol=1e-10,
    )


# Kiem thu kieu du lieu va trang thai

@pytest.mark.parametrize(
    "dtype",
    [np.float32, np.float64],
)


def test_adam_preserves_dtype(adam, dtype):
    problem = MockQuadratic()

    x0 = np.array([5., 1.], dtype=dtype)

    adam.reset(x0)

    x1 = take_step(adam, problem, x0)

    assert x1.dtype == dtype
    assert adam.m.dtype == dtype
    assert adam.v.dtype == dtype


def test_adam_reset_reproducibility(adam):
    problem = MockQuadratic()
    x0 = np.array([5., 1.])

    adam.reset(x0)
    x1 = take_step(adam, problem, x0)

    adam.reset(x0)
    x2 = take_step(adam, problem, x0)

    np.testing.assert_array_equal(x1, x2)
    assert adam.t == 1


def test_adam_does_not_modify_input(adam):
    problem = MockQuadratic()

    x0 = np.array([5., 1.])
    original = x0.copy()

    adam.reset(x0)
    take_step(adam, problem, x0)

    np.testing.assert_array_equal(x0, original)


def test_adam_step_before_reset(adam):
    problem = MockQuadratic()
    x0 = np.array([5., 1.])

    with pytest.raises(RuntimeError):
        take_step(adam, problem, x0)


def test_adam_invalid_gradient_shape(adam):
    problem = MockQuadratic()
    x0 = np.array([5., 1.])

    adam.reset(x0)

    with pytest.raises(ValueError):
        adam.step(
            problem,
            x0,
            np.array([1.]),
            15.0,
        )


# Kiem thu loi so hoc

@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)


def test_adam_nonfinite_gradient(adam, value):
    problem = MockQuadratic()
    x0 = np.array([5., 1.])

    adam.reset(x0)

    result = adam.step(
        problem,
        x0,
        np.array([1., value]),
        15.0,
    )

    assert result.x_next is None
    assert result.failure_reason is not None
    assert adam.t == 0


def test_adam_overflow(adam):
    problem = MockQuadratic()
    x0 = np.array([5., 1.], dtype=np.float32)

    adam.reset(x0)

    grad = np.array(
        [1e30, 1e30],
        dtype=np.float32,
    )

    result = adam.step(
        problem,
        x0,
        grad,
        15.0,
    )

    assert result.x_next is None
    assert result.failure_reason is not None
    assert adam.t == 0


def test_adam_failure_preserves_state(adam):
    problem = MockQuadratic()
    x0 = np.array([5., 1.])

    adam.reset(x0)
    x1 = take_step(adam, problem, x0)

    old_m = adam.m.copy()
    old_v = adam.v.copy()
    old_t = adam.t

    result = adam.step(
        problem,
        x1,
        np.array([np.nan, 1.]),
        1.0,
    )

    assert result.failure_reason is not None

    np.testing.assert_array_equal(adam.m, old_m)
    np.testing.assert_array_equal(adam.v, old_v)

    assert adam.t == old_t


# Kiem thu bo dem loi goi ham

def test_adam_no_extra_evaluations(adam):
    problem = CountedObjective(MockQuadratic())
    x0 = np.array([5., 1.])

    adam.reset(x0)

    loss = problem.loss(x0)
    grad = problem.grad(x0)

    result = adam.step(
        problem,
        x0,
        grad,
        loss,
    )
    assert result.failure_reason is None
    assert result.x_next is not None

    assert problem.function_calls == 1
    assert problem.gradient_calls == 1
    