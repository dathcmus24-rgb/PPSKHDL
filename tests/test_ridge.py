"""Kiểm thử họ bài toán P2 Ridge Regression.

Phụ trách: TV2 — Trần Tấn Đạt (24110141).

Các nhóm kiểm thử:
1. Tuân thủ giao diện `Objective` / `Problem` và không làm rò rỉ trạng thái nội bộ.
2. Tính tái lập theo hạt giống trong cùng môi trường (lưu ý `lstsq`/`eigvalsh` có
   thể lệch vài ULP giữa các phiên bản thư viện/BLAS khác nhau).
3. Tính đúng giải tích: gradient khớp sai phân trung tâm; Hessian đối xứng SPD,
   bất biến theo `w` và khớp `L`, `mu`, `kappa`, `eigenvalues`.
4. Chứng chỉ nghiệm tham chiếu (tính trong `float64`) trên toàn bộ lưới
   `feature_scales` và `correlations` của `config.yaml`.
5. Đo đặc tính số học trên cấu hình đã chốt (không áp đặt tính đơn điệu toàn cục
   cho mọi hạt giống hữu hạn).
6. Phân tách `float32` và `float64`: nghiệm gốc chung, nghiệm thực tế, cận sai số
   đánh giá ở `float64`, bất đẳng thức tam giác và bảo toàn `dtype`.
7. Tích hợp `ridge_from_config` với `config.yaml` thật và kiểm lỗi đầu vào.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.interfaces import Objective, Problem
from src.problems.ridge import RidgeProblem, generate_ridge_problem, ridge_from_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def _load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _central_diff_grad(problem: RidgeProblem, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad_fd = np.zeros_like(w, dtype=np.float64)
    for i in range(w.size):
        step = np.zeros_like(w, dtype=np.float64)
        step[i] = eps
        grad_fd[i] = (problem.loss(w + step) - problem.loss(w - step)) / (2.0 * eps)
    return grad_fd


# 1. Giao diện chuẩn và bất biến nội bộ
def test_ridge_conforms_to_problem_interface():
    config = _load_config()
    problem = ridge_from_config(config)

    assert isinstance(problem, Objective)
    assert isinstance(problem, Problem)

    w = np.zeros(problem.dim, dtype=np.float64)
    np.testing.assert_array_equal(problem.hessian(w), problem.hessian())

    # Sửa mảng trả về không được làm thay đổi trạng thái nội bộ
    h_copy = problem.hessian(w)
    h_copy[0, 0] = -999.0
    assert problem.hessian(w)[0, 0] > 0.0

    ref_copy = problem.reference_solution()
    ref_copy[0] += 100.0
    assert not np.array_equal(ref_copy, problem.reference_solution())

    eig_copy = problem.eigenvalues()
    eig_copy[0] = -1.0
    assert problem.eigenvalues()[0] > 0.0


# 2. Tính tái lập theo seed trong cùng môi trường
def test_ridge_reproducibility_by_seed():
    p1 = generate_ridge_problem(
        n_samples=120,
        dim=10,
        reg_lambda=0.01,
        feature_scale=10.0,
        correlation=0.9,
        noise_std=0.1,
        seed=2026,
    )
    p2 = generate_ridge_problem(
        n_samples=120,
        dim=10,
        reg_lambda=0.01,
        feature_scale=10.0,
        correlation=0.9,
        noise_std=0.1,
        seed=2026,
    )
    p_other = generate_ridge_problem(
        n_samples=120,
        dim=10,
        reg_lambda=0.01,
        feature_scale=10.0,
        correlation=0.9,
        noise_std=0.1,
        seed=2027,
    )

    np.testing.assert_array_equal(p1.X, p2.X)
    np.testing.assert_array_equal(p1.y, p2.y)
    # Dùng allclose với dung sai rất nhỏ (phòng sai khác vài ULP giữa các BLAS/thư viện)
    np.testing.assert_allclose(p1.reference_solution(), p2.reference_solution(), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(p1.lipschitz_constant(), p2.lipschitz_constant(), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(p1.condition_number(), p2.condition_number(), rtol=1e-14, atol=1e-14)

    assert not np.array_equal(p1.X, p_other.X)
    assert not np.array_equal(p1.y, p_other.y)


# 3. Gradient giải tích và Hessian SPD
def test_ridge_gradient_and_hessian_properties():
    problem = generate_ridge_problem(
        n_samples=150,
        dim=12,
        reg_lambda=0.05,
        feature_scale=10.0,
        correlation=0.9,
        noise_std=0.1,
        seed=42,
    )
    rng = np.random.default_rng(7)
    for _ in range(3):
        w = rng.standard_normal(problem.dim)
        grad_analytic = problem.grad(w)
        grad_fd = _central_diff_grad(problem, w, eps=1e-6)
        np.testing.assert_allclose(grad_analytic, grad_fd, rtol=1e-6, atol=1e-6)

    w1 = rng.standard_normal(problem.dim)
    w2 = rng.standard_normal(problem.dim)
    H1 = problem.hessian(w1)
    H2 = problem.hessian(w2)
    np.testing.assert_array_equal(H1, H2)
    np.testing.assert_allclose(H1, H1.T, rtol=0.0, atol=1e-14)

    eigvals = np.linalg.eigvalsh(H1)
    assert np.all(eigvals > 0.0)
    np.testing.assert_allclose(problem.eigenvalues(), eigvals, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(problem.lipschitz_constant(), float(eigvals[-1]), rtol=1e-13)
    np.testing.assert_allclose(problem.strong_convexity(), float(eigvals[0]), rtol=1e-13)
    np.testing.assert_allclose(
        problem.condition_number(),
        float(eigvals[-1] / eigvals[0]),
        rtol=1e-13,
    )


# 4. Chứng chỉ nghiệm tham chiếu trên toàn bộ lưới thang đo & tương quan trong config.yaml
def test_ridge_reference_solution_certificate_on_config_grid():
    config = _load_config()
    ridge_cfg = config["problems"]["ridge"]
    rng = np.random.default_rng(123)

    for scale in ridge_cfg["feature_scales"]:
        for rho in ridge_cfg["correlations"]:
            problem = ridge_from_config(config, feature_scale=scale, correlation=rho)
            w_ref = problem.reference_solution()

            # Cận sai số ||g||_2 / mu tăng theo điều kiện bài toán và thang nghiệm;
            # với hệ mở rộng giải bằng QR/SVD ở float64, cận luôn rất nhỏ kể cả khi kappa ~ 1.5e6.
            eps64 = np.finfo(np.float64).eps
            scale_factor = problem.condition_number() * eps64 * (1.0 + float(np.linalg.norm(w_ref)))
            assert problem.reference_error_bound() < max(1e-12, 1e3 * scale_factor)
            assert problem.reference_error_bound() < 1e-8
            assert problem.active_reference_error_bound() == problem.reference_error_bound()

            loss_ref = problem.loss(w_ref)
            # Cực tiểu nghiêm ngặt so với điểm nhiễu lân cận
            delta = rng.standard_normal(problem.dim)
            delta = delta / np.linalg.norm(delta) * 1e-2
            assert loss_ref < problem.loss(w_ref + delta)
            assert loss_ref < problem.loss(w_ref - delta)

            # Dưới nhiễu & chính quy hóa, w_ref tối ưu hàm mục tiêu hơn trọng số sinh dữ liệu
            assert problem.w_true is not None
            assert loss_ref < problem.loss(problem.w_true)


# 5. Đặc tính số học đo được trên cấu hình & seed đã chốt trong config.yaml
# Lưu ý: không áp đặt tính đơn điệu toàn cục của kappa cho mọi mẫu hữu hạn / mọi seed.
def test_ridge_conditioning_invariants_and_agreed_config():
    config = _load_config()
    ridge_cfg = config["problems"]["ridge"]
    reg_lambda = float(ridge_cfg["reg_lambda"])

    kappas_by_scale = {}
    for scale in ridge_cfg["feature_scales"]:
        p = ridge_from_config(config, feature_scale=scale, correlation=0.0)
        assert p.lipschitz_constant() >= p.strong_convexity() >= reg_lambda > 0.0
        assert p.condition_number() >= 1.0
        kappas_by_scale[float(scale)] = p.condition_number()

    kappas_by_corr = {}
    for rho in ridge_cfg["correlations"]:
        p = ridge_from_config(config, feature_scale=1.0, correlation=rho)
        assert p.lipschitz_constant() >= p.strong_convexity() >= reg_lambda > 0.0
        assert p.condition_number() >= 1.0
        kappas_by_corr[float(rho)] = p.condition_number()

    assert kappas_by_scale[100.0] > kappas_by_scale[10.0] > kappas_by_scale[1.0]
    assert kappas_by_corr[0.99] > kappas_by_corr[0.9] > kappas_by_corr[0.0]


# 6. Phân tách bài toán gốc float64 và dữ liệu thực tế float32
def test_ridge_float32_and_float64_separation():
    config = _load_config()
    p64 = ridge_from_config(config, feature_scale=10.0, correlation=0.9, dtype="float64")
    p32 = ridge_from_config(config, feature_scale=10.0, correlation=0.9, dtype="float32")

    # Nghiệm tham chiếu gốc float64 dùng chung
    np.testing.assert_allclose(p32.reference_solution(), p64.reference_solution(), rtol=0.0, atol=0.0)

    # Sai số chuyển đổi dữ liệu: 0 với float64, > 0 với float32
    assert p64.data_cast_solution_error() == 0.0
    e_cast = p32.data_cast_solution_error()
    assert 0.0 < e_cast < 1e-4

    # Cận sai số thực tế của bản float32 vẫn đạt độ chính xác float64 (vì đánh giá trên X_32/y_32 nâng lên float64)
    assert p32.active_reference_error_bound() < 1e-10

    # Bất đẳng thức tam giác: E_total <= E_active + E_cast
    rng = np.random.default_rng(99)
    w_test = p32.active_reference_solution() + 0.05 * rng.standard_normal(p32.dim)
    e_total = float(np.linalg.norm(w_test - p32.reference_solution()))
    e_active = float(np.linalg.norm(w_test - p32.active_reference_solution()))
    assert e_total <= e_active + e_cast + 1e-12

    # Bảo toàn dtype của dữ liệu, gradient và Hessian
    w32 = np.zeros(p32.dim, dtype=np.float32)
    w64 = np.zeros(p64.dim, dtype=np.float64)
    assert p32.X.dtype == np.float32
    assert p32.y.dtype == np.float32
    assert p32.grad(w32).dtype == np.float32
    assert p32.hessian(w32).dtype == np.float32
    assert isinstance(p32.loss(w32), float)
    assert p64.grad(w64).dtype == np.float64
    assert p64.hessian(w64).dtype == np.float64


# 7. Kiểm tra tích hợp config.yaml và kiểm lỗi đầu vào
def test_ridge_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError):
        generate_ridge_problem(n_samples=0, dim=5, reg_lambda=0.01)
    with pytest.raises(ValueError):
        generate_ridge_problem(n_samples=20, dim=0, reg_lambda=0.01)
    with pytest.raises(ValueError):
        generate_ridge_problem(n_samples=20, dim=5, reg_lambda=0.0)
    with pytest.raises(ValueError):
        generate_ridge_problem(n_samples=20, dim=5, reg_lambda=-1.0)
    with pytest.raises(ValueError):
        generate_ridge_problem(n_samples=20, dim=5, reg_lambda=0.01, feature_scale=0.5)
    with pytest.raises(ValueError):
        generate_ridge_problem(n_samples=20, dim=5, reg_lambda=0.01, correlation=1.0)
    with pytest.raises(ValueError):
        generate_ridge_problem(n_samples=20, dim=5, reg_lambda=0.01, correlation=-1.0)
    with pytest.raises(ValueError):
        generate_ridge_problem(n_samples=20, dim=5, reg_lambda=0.01, noise_std=-0.1)
    with pytest.raises(ValueError):
        generate_ridge_problem(n_samples=20, dim=5, reg_lambda=0.01, dtype="float16")

    problem = generate_ridge_problem(n_samples=20, dim=5, reg_lambda=0.01)
    with pytest.raises(ValueError):
        problem.loss(np.zeros(4))
    with pytest.raises(ValueError):
        problem.grad(np.zeros((5, 1)))
    with pytest.raises(ValueError):
        problem.hessian(np.zeros(3))
