"""Kiem thu bai toan P1 Quadratic SPD bang pytest."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from src.interfaces import Objective, Problem
from src.problems.quadratic import QuadraticProblem


def test_problem_protocol():
    """Kiem tra bai toan co du cac thanh phan cua Objective va Problem."""
    prob = QuadraticProblem()

    assert isinstance(prob, Objective)
    assert isinstance(prob, Problem)

def test_same_seed():
    """Kiem tra cung seed thi thu duoc cung ma tran, nghiem va diem dau."""
    p1 = QuadraticProblem(rotation="orthogonal", seed=2026)
    p2 = QuadraticProblem(rotation="orthogonal", seed=2026)

    assert np.array_equal(p1.A, p2.A)
    assert np.array_equal(p1.reference_solution(), p2.reference_solution())

    x1 = p1.sample_initial_point(11)
    x2 = p2.sample_initial_point(11)
    assert np.array_equal(x1, x2)

def test_initial_point():
    """Kiem tra thanh phan cua sai so ban dau theo huong tri rieng lon nhat."""
    prob = QuadraticProblem(dim=2, L=8, kappa=4, rotation="orthogonal", seed=2026)
    x0 = prob.sample_initial_point(init_seed=11)
    x_star = prob.reference_solution()

    q_max = prob.Q[:, -1]

    projection = q_max @ (x0 - x_star)
    assert projection == pytest.approx(prob.dominant_mode_weight)

@pytest.mark.parametrize("rotation", ["diagonal", "orthogonal"])
@pytest.mark.parametrize("kappa", [1, 10, 100, 1000])

def test_spd_spectrum(rotation, kappa):
    """Kiem tra tinh truc giao cua Q, tinh SPD cua A va cac tri rieng."""
    dim = 20
    L = 10.0
    mu = L / kappa
    prob = QuadraticProblem(dim=dim, L=L, kappa=kappa, rotation=rotation, dtype="float64")

    # Q^T @ Q = I
    Q = prob.Q
    assert np.allclose(Q.T @ Q, np.eye(dim), rtol=0, atol=1e-12)

    # H(x) = A va A = A^T
    A = prob.A
    assert np.allclose(prob.hessian(np.zeros(dim)), A)
    assert np.allclose(A, A.T, rtol=0, atol=1e-12)

    # Ma tran doi xung xac dinh duong co tat ca tri rieng duong.
    eigs = np.linalg.eigvalsh(A)
    assert np.all(eigs > 0)

    # Cac tri rieng trai deu tren thang log tu mu den L.
    expected = np.geomspace(mu, L, dim)
    assert np.allclose(eigs, expected, rtol=1e-10, atol=1e-12)

    # L = lambda_max, kappa = lambda_max / lambda_min
    assert prob.lipschitz_constant() == pytest.approx(eigs[-1])
    assert prob.condition_number() == pytest.approx(eigs[-1] / eigs[0])
    assert prob.reference_details()["theoretical_gd_threshold"] == pytest.approx(2 / L)


def test_reference_solution():
    """Kiem tra nghiem doi chung va so sanh voi nghiem cua he A@x = b."""
    prob = QuadraticProblem(dim=15, L=80, kappa=40, rotation="orthogonal", dtype="float64")
    x_star = prob.reference_solution()

    # Tai nghiem toi uu, f(x_star) = 0 va grad f(x_star) = 0.
    assert prob.loss(x_star) == pytest.approx(0, abs=1e-15)
    assert np.linalg.norm(prob.grad(x_star)) < 1e-13

    # Giai he A @ x = b va tinh chuan sai lech giua hai nghiem.
    x_solve = np.linalg.solve(prob.A, prob.b)
    assert np.linalg.norm(x_solve - x_star) < 1e-12


def test_manual_example():
    """Kiem tra vi du tinh tay f(x) = (x1 - 1)^2 + 4 * (x2 - 1)^2."""
    prob = QuadraticProblem(
        rotation="diagonal",
        eigenvalues_override=[2, 8],
        x_star_override=[1, 1],
    )

    # A = diag(2, 8), b = A @ x_star = (2, 8)
    assert np.array_equal(prob.A, np.diag([2, 8]))
    assert np.array_equal(prob.b, [2, 8])

    # f(0, 0) = 1 + 4 = 5, grad f(0, 0) = (-2, -8)
    x = np.array([0.0, 0.0])
    assert prob.loss(x) == 5
    assert np.array_equal(prob.grad(x), [-2, -8])

    # f(0.5, 2) = 0.25 + 4 = 4.25
    assert prob.loss([0.5, 2]) == 4.25
  

def test_gradient_matches_central_difference():
    """So sanh gradient giai tich voi gradient tinh bang sai phan trung tam."""
    prob = QuadraticProblem(dim=8, L=25, kappa=10, rotation="orthogonal", seed=7, dtype="float64")
    x = prob.sample_initial_point(init_seed=22)
    h = 1e-6
    
    # Tinh gradient giai tich bang cong thuc A @ (x - x_star).
    g_ana = prob.grad(x)

    # Lan luot tang va giam tung toa do cua x mot luong h.
    g_num = np.zeros_like(x)
    for i in range(x.size):
        delta = np.zeros_like(x)
        delta[i] = h
    
        # g_i gan bang (f(x + h * e_i) - f(x - h * e_i)) / (2 * h).
        g_num[i] = (prob.loss(x + delta) - prob.loss(x - delta)) / (2 * h)
   
    assert np.allclose(g_ana, g_num, rtol=1e-7, atol=1e-8)
