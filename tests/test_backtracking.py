"""Kiem thu GD voi do lui Armijo va bo dem so lan goi ham."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces import Optimizer, StepResult
from src.optimizers.backtracking import ArmijoBacktracking
from src.problems.quadratic import QuadraticProblem


def tao_armijo(alpha0=1.0, c=1e-4, tau=0.5, max_backtracks=60):
    """Truyen du bon tham so cho Armijo trong tung ca kiem thu."""
    return ArmijoBacktracking(
        alpha0=alpha0,
        c=c,
        tau=tau,
        max_backtracks=max_backtracks,
    )

@pytest.fixture
def problem():
    """Tao bai toan f(x) = (x_1 - 1)^2 + 4 * (x_2 - 1)^2."""
    return QuadraticProblem(
        rotation="diagonal",
        eigenvalues_override=[2, 8],
        x_star_override=[1, 1],
        dtype="float64",
    )


class BoDem:
    """Ghi lai gia tri loss va dem so lan goi gradient trong test."""

    def __init__(self, problem):
        self.problem = problem
        self.loss_values = []
        self.gradient_calls = 0

    def loss(self, x):
        value = self.problem.loss(x)
        self.loss_values.append(value)
        return value

    def grad(self, x):
        self.gradient_calls += 1
        return self.problem.grad(x)


def kiem_tra_bo_dem(so_lan_goi, so_lan_co, so_lan_dau_vong):
    """Kiem tra cac buoc thanh cong co tat ca diem thu huu han."""
    # Moi vong co m lan bi loai va 1 lan duoc chap nhan.
    expected = so_lan_dau_vong + sum(m + 1 for m in so_lan_co)
    if so_lan_goi != expected:
        raise ValueError(f"Sai so lan goi loss: dem duoc {so_lan_goi}, can {expected}.")


def test_manual_example(problem):
    """Thu alpha = 1, 0.5, 0.25 va chap nhan lan thu ba."""
    opt = tao_armijo(alpha0=1.0, c=1e-4, tau=0.5, max_backtracks=2)
    assert isinstance(opt, Optimizer)
    x = np.array([0.0, 0.0])
    obj = BoDem(problem)

    # f(x) = 5, g = (-2, -8), ||g||^2 = 68
    loss = obj.loss(x)
    grad = obj.grad(x)
    result = opt.step(obj, x, grad, loss)

    assert isinstance(result, StepResult)
    assert result.failure_reason is None
    assert result.initial_step == 1.0
    assert result.accepted_step == 0.25
    assert result.backtracks == 2
    # x_moi = (0, 0) - 0.25 * (-2, -8) = (0.5, 2)
    np.testing.assert_allclose(result.x_next, [0.5, 2.0])
    np.testing.assert_array_equal(x, [0.0, 0.0])
    assert obj.loss_values == [5.0, 197.0, 36.0, 4.25]
    assert obj.gradient_calls == 1


def test_sufficient_decrease(problem):
    """Kiem tra giam loss thoi chua du de chap nhan buoc thu."""
    x = np.zeros(2)
    # Tai alpha = 0.25, f_thu = 4.25 < 5 nhung lon hon can 5 - 0.1 * 0.25 * 68 = 3.3.
    opt = tao_armijo(alpha0=0.25, c=0.1, tau=0.5)
    result = opt.step(problem, x, problem.grad(x), problem.loss(x))
    assert result.backtracks == 1
    assert result.accepted_step == 0.125
    np.testing.assert_allclose(result.x_next, [0.25, 1.0])


@pytest.mark.parametrize("rotation", ["diagonal", "orthogonal"])
def test_armijo_and_call_counts(rotation):
    """Kiem tra dieu kien Armijo va tong chi phi sau 10 vong GD."""
    prob = QuadraticProblem(dim=20, L=10, kappa=10, rotation=rotation, seed=2026,
                            dtype="float64")
    obj = BoDem(prob)
    opt = tao_armijo()
    x = prob.sample_initial_point(11)
    opt.reset(x)
    so_lan_co = []

    for _ in range(10):
        # Tinh loss va gradient mot lan o dau moi vong.
        loss = obj.loss(x)
        grad = obj.grad(x)
        result = opt.step(obj, x, grad, loss)
        assert result.failure_reason is None
        assert result.initial_step == opt.alpha0
        alpha = result.accepted_step
        # alpha_k = alpha0 * tau^m
        assert alpha == pytest.approx(opt.alpha0 * opt.tau ** result.backtracks)
        np.testing.assert_allclose(result.x_next, x - alpha * grad)

        # Goi prob truc tiep de phep kiem tra khong lam tang bo dem.
        bound = loss - opt.c * alpha * (grad @ grad)
        assert prob.loss(result.x_next) <= bound
        so_lan_co.append(result.backtracks)
        x = result.x_next

    assert obj.gradient_calls == 10
    kiem_tra_bo_dem(len(obj.loss_values), so_lan_co, so_lan_dau_vong=10)


def test_detect_missing_calls(problem):
    """Co y bo sot cac lan thu bi loai va kiem tra bo dem phat hien loi."""
    obj = BoDem(problem)
    x = np.zeros(2)
    opt = tao_armijo()
    result = opt.step(obj, x, obj.grad(x), obj.loss(x))
    assert result.backtracks == 2

    # Dem dung: 1 lan dau vong + 3 lan thu = 4 lan.
    so_lan_dung = len(obj.loss_values)
    kiem_tra_bo_dem(so_lan_dung, [result.backtracks], 1)

    # Dem sai: chi dem dau vong va buoc duoc chap nhan.
    so_lan_sai = so_lan_dung - result.backtracks
    with pytest.raises(ValueError, match="Sai so lan goi loss"):
        kiem_tra_bo_dem(so_lan_sai, [result.backtracks], 1)


@pytest.mark.parametrize("alpha0, limit, expected", [
    (0.125, 0, 0.125),
    (1.0, 0, None),
    (1.0, 1, None),
])
def test_backtrack_limit(problem, alpha0, limit, expected):
    """Lan thu dau khong tinh la mot lan co buoc."""
    x = np.zeros(2)
    obj = BoDem(problem)
    opt = tao_armijo(alpha0=alpha0, max_backtracks=limit)
    result = opt.step(obj, x, problem.grad(x), problem.loss(x))
    assert result.accepted_step == expected
    assert result.backtracks == limit
    assert len(obj.loss_values) == limit + 1
    if expected is None:
        assert result.x_next is None
        assert result.failure_reason
    else:
        assert result.failure_reason is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_epsilon_and_dtype(problem, dtype):
    """Kiem tra kieu so va dung khi buoc thu nho hon epsilon may."""
    x = np.zeros(2, dtype=dtype)
    grad = problem.grad(x)
    loss = problem.loss(x)
    result = tao_armijo().step(problem, x, grad, loss)
    assert result.x_next.dtype == dtype
    opt = tao_armijo(alpha0=np.finfo(dtype).eps / 2)
    result = opt.step(problem, x, grad, loss)
    assert result.x_next is None
    assert "epsilon" in result.failure_reason


def test_rounding_stagnation(problem):
    """Khong chap nhan buoc bi lam tron ve chinh diem cu khi gradient khac 0."""
    x = np.array([1.0 + 1e-10, 1.0])
    opt = tao_armijo(alpha0=1e-10)
    result = opt.step(problem, x, problem.grad(x), problem.loss(x))
    assert result.x_next is None
    assert "lam tron" in result.failure_reason


def test_from_config():
    """Doi ti so alpha0 * L thanh buoc thu ban dau."""
    config = {"optimizers": {"backtracking": {
        "alpha0_L_grid": [1, 10], "armijo_c": 0.01,
        "shrink_factor": 0.4, "max_backtracks": 12,
    }}}
    opt = ArmijoBacktracking.from_config(config, L=5, index=1)
    assert opt.alpha0 == 2
    assert opt.c == 0.01
    assert opt.tau == 0.4
    assert opt.max_backtracks == 12


@pytest.mark.parametrize("kwargs", [
    {"alpha0": 0}, {"alpha0": np.inf}, {"alpha0": 1, "tau": 1},
    {"alpha0": 1, "c": 0}, {"alpha0": 1, "max_backtracks": -1},
])
def test_invalid_parameters(kwargs):
    """Tu choi tham so khong hop le."""
    with pytest.raises(ValueError):
        tao_armijo(**kwargs)
