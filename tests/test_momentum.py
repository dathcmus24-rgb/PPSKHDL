"""Kiểm thử thuật toán Heavy-ball Momentum và mô-đun phân tích bán kính phổ.

Phụ trách: TV2 — Trần Tấn Đạt (24110141).

Bảy nhóm kiểm thử:
1. Giao diện `Optimizer`, quản lý trạng thái `_x_prev`, kiểm tra `dtype`, tính hữu hạn
   sau khi ép kiểu `float32`/`float64`, xử lý `non_finite_input`/`non_finite_step`,
   và 0 lời gọi bổ sung tới `objective.loss()` / `objective.grad()`.
2. Khi `beta = 0.0`, Heavy-ball khớp tuyệt đối từng bit với GD thuần trên `P2 Ridge`
   ở cả `float64` và `float32`.
3. Đối chiếu 3 bước tính tay trong Slide Bài 6, trang 26 và bán kính phổ `sqrt(0.5)`.
4. Phương trình đặc trưng (kể cả nghiệm suy biến), biên ổn định GD/HB/NAG trên
   `beta_grid` của `config.yaml`, và giá trị lý thuyết đóng của phản ví dụ `E10`.
5. Tám chế độ động lực học (kể cả `beta = 0`, `beta = 0.50`, `beta` rất gần `1`),
   tham số tối ưu Polyak (so bằng `assert_allclose` với công thức đầy đủ), và kiểm
   chứng `max_i rho(T(lambda_i)) = max(rho(T(mu)), rho(T(L)))` trên phổ Ridge thực tế.
6. Đối chiếu quỹ đạo thực nghiệm trên `P2 Ridge`: vùng `2 < alpha*L < 2(1+beta)` nơi
   Heavy-ball hội tụ còn GD phân kỳ, và vùng `alpha*L > 2(1+beta)` nơi Heavy-ball phân kỳ.
7. Xuất hình lý thuyết `plot_hb_spectral_radius()` vào `tmp_path` (không chạm `results/`).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.experiments.spectral_analysis import (
    _build_hb_spectral_radius_figure,
    classify_heavy_ball_mode,
    compute_hb_spectral_radius_grid,
    gd_spectral_radius,
    gd_stability_boundary_alpha,
    gd_stability_boundary_alpha_L,
    heavy_ball_roots,
    heavy_ball_spectral_radius,
    heavy_ball_stability_boundary_alpha,
    heavy_ball_stability_boundary_alpha_L,
    nesterov_roots,
    nesterov_spectral_radius,
    nesterov_stability_boundary_alpha,
    nesterov_stability_boundary_alpha_L,
    plot_hb_spectral_radius,
    polyak_optimal_params,
)
from src.interfaces import Optimizer, StepResult
from src.optimizers.momentum import HeavyBallMomentum, heavy_ball_from_config
from src.problems.ridge import ridge_from_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def _load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class _CountingObjective:
    """Bọc objective để kiểm chứng optimizer không gọi thêm loss/grad trong step()."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.loss_calls = 0
        self.grad_calls = 0

    def loss(self, x: np.ndarray) -> float:
        self.loss_calls += 1
        return self._inner.loss(x)

    def grad(self, x: np.ndarray) -> np.ndarray:
        self.grad_calls += 1
        return self._inner.grad(x)


class _Quadratic2D:
    """Hàm f(x) = 0.5*x1^2 + 2.5*x2^2 (Slide Bài 6, trang 26)."""

    def loss(self, x: np.ndarray) -> float:
        return float(0.5 * x[0] ** 2 + 2.5 * x[1] ** 2)

    def grad(self, x: np.ndarray) -> np.ndarray:
        return np.array([x[0], 5.0 * x[1]], dtype=x.dtype)


def _assert_bitwise_equal(a: np.ndarray, b: np.ndarray) -> None:
    assert a.dtype == b.dtype
    assert a.shape == b.shape
    np.testing.assert_array_equal(a, b)
    uint_dtype = np.uint32 if a.dtype == np.float32 else np.uint64
    np.testing.assert_array_equal(a.view(uint_dtype), b.view(uint_dtype))


# 1. Giao diện Optimizer, trạng thái, dtype, tính hữu hạn và xử lý lỗi
def test_heavy_ball_interface_state_and_guards():
    config = _load_config()
    opt = heavy_ball_from_config(config, alpha=0.05)
    assert isinstance(opt, Optimizer)
    assert opt.beta == pytest.approx(float(config["optimizers"]["momentum"]["default_beta"]))

    problem = ridge_from_config(config)
    counted = _CountingObjective(problem)
    x0 = np.ones(problem.dim, dtype=np.float64)

    # Gọi step trước reset phải ném RuntimeError
    with pytest.raises(RuntimeError):
        opt.step(counted, x0, problem.grad(x0), problem.loss(x0))

    # reset không làm thay đổi x0 khi sửa bên ngoài
    x0_input = x0.copy()
    opt.reset(x0_input)
    x0_input[0] = 999.0
    np.testing.assert_array_equal(opt._x_prev, x0)

    # step không được gọi thêm objective.loss / objective.grad
    g0 = problem.grad(x0)
    f0 = problem.loss(x0)
    res = opt.step(counted, x0, g0, f0)
    assert isinstance(res, StepResult)
    assert res.x_next is not None
    assert res.failure_reason is None
    assert res.initial_step == opt.alpha
    assert res.accepted_step == opt.alpha
    assert res.backtracks == 0
    assert counted.loss_calls == 0
    assert counted.grad_calls == 0

    # Sai dtype hoặc shape phải ném ValueError (không tự nâng kiểu float32 -> float64)
    x32 = x0.astype(np.float32)
    g32 = g0.astype(np.float32)
    with pytest.raises(ValueError):
        opt.step(counted, x32, g32, f0)
    with pytest.raises(ValueError):
        opt.step(counted, x0, g32, f0)
    with pytest.raises(ValueError):
        opt.step(counted, x0[:-1], g0[:-1], f0)

    # Kiểm tra ép kiểu tham số sang float32 (underflow, overflow, làm tròn thành 1.0)
    for bad_alpha, bad_beta in [
        (1e-46, 0.5),         # alpha underflow về 0.0 trong float32
        (1e40, 0.5),          # alpha overflow về +inf trong float32
        (0.01, 1.0 - 1e-8),   # beta làm tròn lên 1.0 trong float32
    ]:
        bad_opt = HeavyBallMomentum(alpha=bad_alpha, beta=bad_beta)
        bad_opt.reset(x32)
        with pytest.raises(ValueError):
            bad_opt.step(counted, x32, g32, f0)

    # non_finite_input và non_finite_step không làm hỏng _x_prev
    prev_before = opt._x_prev.copy()
    g_nan = g0.copy()
    g_nan[0] = np.nan
    fail_in = opt.step(counted, x0, g_nan, f0)
    assert fail_in.x_next is None
    assert fail_in.failure_reason == "non_finite_input"
    np.testing.assert_array_equal(opt._x_prev, prev_before)

    fail_loss = opt.step(counted, x0, g0, float("inf"))
    assert fail_loss.x_next is None
    assert fail_loss.failure_reason == "non_finite_input"
    np.testing.assert_array_equal(opt._x_prev, prev_before)

    big_opt = HeavyBallMomentum(alpha=1e30, beta=0.5)
    big_opt.reset(np.ones(2, dtype=np.float32))
    fail_step = big_opt.step(
        counted,
        np.ones(2, dtype=np.float32),
        np.full(2, 1e15, dtype=np.float32),
        1.0,
    )
    assert fail_step.x_next is None
    assert fail_step.failure_reason == "non_finite_step"
    np.testing.assert_array_equal(big_opt._x_prev, np.ones(2, dtype=np.float32))

    # Nhánh beta = 0 tránh phép nhân 0 * Inf khi x_prev lớn (kiểm trên đầu vào hữu hạn)
    for bad_alpha in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            HeavyBallMomentum(alpha=bad_alpha, beta=0.5)  # type: ignore[arg-type]
    for bad_beta in (-0.01, 1.0, 1.5, float("nan"), float("inf"), False):
        with pytest.raises(ValueError):
            HeavyBallMomentum(alpha=0.1, beta=bad_beta)  # type: ignore[arg-type]


# 2. Khi beta = 0.0, Heavy-ball khớp tuyệt đối từng bit với GD thuần trên P2 Ridge
@pytest.mark.parametrize("dtype_str", ["float64", "float32"])
def test_heavy_ball_beta_zero_matches_gd_bitwise(dtype_str: str):
    config = _load_config()
    problem = ridge_from_config(config, feature_scale=10.0, correlation=0.9, dtype=dtype_str)
    np_dtype = np.dtype(dtype_str)
    alpha = float(1.0 / problem.lipschitz_constant())
    alpha_t = np_dtype.type(alpha)

    rng = np.random.default_rng(11)
    x_hb = rng.standard_normal(problem.dim).astype(np_dtype)
    x_gd = x_hb.copy()

    opt = HeavyBallMomentum(alpha=alpha, beta=0.0)
    opt.reset(x_hb)

    for _ in range(50):
        g_hb = problem.grad(x_hb)
        f_hb = problem.loss(x_hb)
        step_res = opt.step(problem, x_hb, g_hb, f_hb)
        assert step_res.x_next is not None

        g_gd = problem.grad(x_gd)
        x_gd = np.asarray(x_gd - alpha_t * g_gd, dtype=np_dtype)
        x_hb = step_res.x_next

        _assert_bitwise_equal(x_hb, x_gd)


# 3. Đối chiếu 3 bước tính tay từ Slide Bài 6, trang 26
def test_heavy_ball_slide_hand_example():
    quad = _Quadratic2D()
    x = np.array([5.0, 1.0], dtype=np.float64)
    opt = HeavyBallMomentum(alpha=0.2, beta=0.5)
    opt.reset(x)

    expected = [
        np.array([4.0, 0.0], dtype=np.float64),
        np.array([2.7, -0.5], dtype=np.float64),
        np.array([1.51, -0.25], dtype=np.float64),
    ]
    for target in expected:
        res = opt.step(quad, x, quad.grad(x), quad.loss(x))
        assert res.x_next is not None
        x = res.x_next
        np.testing.assert_allclose(x, target, rtol=1e-14, atol=1e-14)

    rho = heavy_ball_spectral_radius(0.2, 0.5, [1.0, 5.0])
    np.testing.assert_allclose(rho, math.sqrt(0.5), rtol=1e-14, atol=1e-14)


# 4. Nghiệm suy biến, biên ổn định trên beta_grid và phản ví dụ E10
def test_characteristic_roots_boundaries_and_e10():
    # Các trường hợp suy biến (tuyệt đối không phát sinh 0/0 hay NaN)
    r1, r2 = heavy_ball_roots(alpha=0.2, beta=0.0, eigval=5.0)  # alpha * lambda = 1
    assert r1 == 0.0j and r2 == 0.0j

    for beta in (0.0, 0.5, 0.9):
        nr1, nr2 = nesterov_roots(alpha=0.1, beta=beta, eigval=10.0)  # alpha * lambda = 1
        assert nr1 == 0.0j and nr2 == 0.0j

    # Biên ổn định GD / Heavy-ball / NAG trên toàn bộ beta_grid trong config.yaml
    config = _load_config()
    L = 10.0
    eps_step = 1e-3
    assert gd_stability_boundary_alpha_L() == 2.0
    assert gd_stability_boundary_alpha(L) == pytest.approx(0.2)

    for beta in config["optimizers"]["momentum"]["beta_grid"]:
        b_hb = heavy_ball_stability_boundary_alpha(beta, L)
        b_nag = nesterov_stability_boundary_alpha(beta, L)

        assert heavy_ball_stability_boundary_alpha_L(beta) == pytest.approx(2.0 * (1.0 + beta))
        assert nesterov_stability_boundary_alpha_L(beta) == pytest.approx(
            2.0 * (1.0 + beta) / (1.0 + 2.0 * beta)
        )

        # Kiểm chứng dưới biên (< 1), tại biên (≈ 1), trên biên (> 1)
        assert heavy_ball_spectral_radius(b_hb - eps_step / L, beta, [L]) < 1.0
        np.testing.assert_allclose(heavy_ball_spectral_radius(b_hb, beta, [L]), 1.0, atol=1e-12)
        assert heavy_ball_spectral_radius(b_hb + eps_step / L, beta, [L]) > 1.0

        assert nesterov_spectral_radius(b_nag - eps_step / L, beta, [L]) < 1.0
        np.testing.assert_allclose(nesterov_spectral_radius(b_nag, beta, [L]), 1.0, atol=1e-12)
        assert nesterov_spectral_radius(b_nag + eps_step / L, beta, [L]) > 1.0

    # Phản ví dụ E10 từ config.yaml
    e10 = config["experiments"]["counterexample_e10"]
    eigs = e10["eigenvalues"]
    alpha = float(e10["alpha"])
    beta = float(e10["beta"])

    rho_gd = gd_spectral_radius(alpha, eigs)
    rho_hb = heavy_ball_spectral_radius(alpha, beta, eigs)
    rho_nag = nesterov_spectral_radius(alpha, beta, eigs)

    np.testing.assert_allclose(rho_gd, 0.84, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rho_hb, math.sqrt(0.9), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rho_nag, 1.5, rtol=1e-13, atol=1e-13)
    assert rho_gd < 1.0
    assert rho_hb < 1.0
    assert rho_nag > 1.0


# 5. Tám chế độ động lực học, tham số tối ưu Polyak và tính giả lồi trên phổ Ridge
def test_modes_polyak_and_endpoint_property():
    # Tám chế độ tại beta = 0.50 (a ≈ 0.0858, c ≈ 2.9142, b = 3.0)
    a = (1.0 - math.sqrt(0.5)) ** 2
    c = (1.0 + math.sqrt(0.5)) ** 2
    b = 3.0
    assert classify_heavy_ball_mode(0.0, 0.5) == "zero_step"
    assert classify_heavy_ball_mode(0.05, 0.5) == "overdamped_positive"
    assert classify_heavy_ball_mode(a, 0.5) == "critical_positive"
    assert classify_heavy_ball_mode(1.0, 0.5) == "underdamped_complex"
    assert classify_heavy_ball_mode(c, 0.5) == "critical_negative"
    assert classify_heavy_ball_mode(2.96, 0.5) == "overdamped_negative"
    assert classify_heavy_ball_mode(b, 0.5) == "boundary"
    assert classify_heavy_ball_mode(3.2, 0.5) == "unstable"

    # Trường hợp suy biến beta = 0.0 (quy ước duy nhất critical_positive tại s = 1)
    assert classify_heavy_ball_mode(0.0, 0.0) == "zero_step"
    assert classify_heavy_ball_mode(0.5, 0.0) == "overdamped_positive"
    assert classify_heavy_ball_mode(1.0, 0.0) == "critical_positive"
    assert classify_heavy_ball_mode(1.5, 0.0) == "overdamped_negative"
    assert classify_heavy_ball_mode(2.0, 0.0) == "boundary"
    assert classify_heavy_ball_mode(2.5, 0.0) == "unstable"

    # Trường hợp beta rất gần 1 (không chồng lấn vùng dung sai quanh a, c, b)
    for beta in (0.99, 0.9999):
        sqrt_b = math.sqrt(beta)
        a_hi = ((1.0 - beta) / (1.0 + sqrt_b)) ** 2
        c_hi = (1.0 + sqrt_b) ** 2
        b_hi = 2.0 * (1.0 + beta)
        assert classify_heavy_ball_mode(a_hi, beta, tol=1e-6) == "critical_positive"
        assert classify_heavy_ball_mode(c_hi, beta, tol=1e-6) == "critical_negative"
        assert classify_heavy_ball_mode(b_hi, beta, tol=1e-6) == "boundary"
        assert classify_heavy_ball_mode(0.5 * (c_hi + b_hi), beta, tol=1e-6) == "overdamped_negative"

    # Tham số tối ưu Polyak (kiểm bằng assert_allclose với công thức đầy đủ, không dùng ==)
    for kappa in (10.0, 100.0, 1000.0, 10000.0):
        mu, L = 1.0, kappa
        opt = polyak_optimal_params(mu, L)
        expected_rho = (math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)
        expected_gd = (kappa - 1.0) / (kappa + 1.0)

        np.testing.assert_allclose(opt["rho_star"], expected_rho, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(opt["rho_gd_star"], expected_gd, rtol=1e-13, atol=1e-13)
        # Tại nghiệm kép Polyak (Delta = 0), sai số làm tròn O(eps_mach) trong Delta
        # bị lấy căn thành O(sqrt(eps_mach)) ~ 1e-8 (đúng như dự báo mục 4.3).
        rho_actual = heavy_ball_spectral_radius(opt["alpha_star"], opt["beta_star"], [mu, L])
        np.testing.assert_allclose(rho_actual, expected_rho, rtol=1e-6, atol=1e-7)

    # Kiểm chứng max_i rho(T(lambda_i)) = max(rho(T(mu)), rho(T(L))) trên phổ Ridge 20 trị riêng
    config = _load_config()
    problem = ridge_from_config(config, feature_scale=10.0, correlation=0.9)
    eigs = problem.eigenvalues()
    L_val = problem.lipschitz_constant()
    mu_val = problem.strong_convexity()
    kappa_val = problem.condition_number()

    alpha_L_vals = np.linspace(0.1, 4.2, 15)
    beta_vals = np.array([0.0, 0.3, 0.6, 0.9, 0.95])
    grid = compute_hb_spectral_radius_grid(alpha_L_vals, beta_vals, kappa_val)
    assert grid.shape == (len(beta_vals), len(alpha_L_vals))

    for i, beta in enumerate(beta_vals):
        for j, alpha_L in enumerate(alpha_L_vals):
            alpha = float(alpha_L / L_val)
            rho_full = heavy_ball_spectral_radius(alpha, float(beta), eigs)
            rho_ends = heavy_ball_spectral_radius(alpha, float(beta), [mu_val, L_val])
            np.testing.assert_allclose(rho_full, rho_ends, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(grid[i, j], rho_ends, rtol=1e-13, atol=1e-13)


# 6. Đối chiếu quỹ đạo thực nghiệm trên P2 Ridge với biên lý thuyết
def test_heavy_ball_empirical_trajectory_vs_gd_on_ridge():
    config = _load_config()
    problem = ridge_from_config(config, feature_scale=1.0, correlation=0.9)
    L = problem.lipschitz_constant()
    w_ref = problem.reference_solution()

    # Kích hoạt rõ hướng riêng lambda_max
    _, eigvecs = np.linalg.eigh(problem.hessian())
    v_max = eigvecs[:, -1]
    x0 = w_ref + v_max

    beta = 0.9
    # Vùng 2 < alpha*L = 2.8 < 2*(1 + 0.9) = 3.8: HB hội tụ còn GD phân kỳ
    alpha_mid = 2.8 / L
    opt_hb = HeavyBallMomentum(alpha=alpha_mid, beta=beta)
    opt_hb.reset(x0)
    x_hb = x0.copy()
    x_gd = x0.copy()
    for _ in range(300):
        step_res = opt_hb.step(problem, x_hb, problem.grad(x_hb), problem.loss(x_hb))
        assert step_res.x_next is not None
        x_hb = step_res.x_next
        x_gd = x_gd - alpha_mid * problem.grad(x_gd)

    err_hb = float(np.linalg.norm(x_hb - w_ref))
    err_gd = float(np.linalg.norm(x_gd - w_ref))
    assert err_hb < 1e-4
    assert err_gd > 1e6

    # Vùng alpha*L = 4.0 > 3.8: Heavy-ball cũng phân kỳ
    alpha_hi = 4.0 / L
    opt_div = HeavyBallMomentum(alpha=alpha_hi, beta=beta)
    opt_div.reset(x0)
    x_div = x0.copy()
    diverged = False
    for _ in range(250):
        step_res = opt_div.step(problem, x_div, problem.grad(x_div), problem.loss(x_div))
        if step_res.x_next is None:
            diverged = True
            break
        x_div = step_res.x_next
        if float(np.linalg.norm(x_div - w_ref)) > 1e6:
            diverged = True
            break
    assert diverged


# 7. Xuất hình lý thuyết vào tmp_path (không chạm thư mục results/)
def test_plot_hb_spectral_radius_writes_png(tmp_path: Path):
    out_file = tmp_path / "hb_spectral_radius.png"
    returned = plot_hb_spectral_radius(
        out_file,
        alpha_L_points=25,
        beta_points=20,
        kappas=(10.0, 100.0),
    )
    assert returned == out_file
    assert out_file.is_file()
    assert out_file.stat().st_size > 1000
    assert out_file.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_hb_spectral_radius_layout_no_colorbar_overlap():
    fig = _build_hb_spectral_radius_figure(
        alpha_L_points=25,
        beta_points=20,
        kappas=(10.0, 100.0),
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    assert len(fig.axes) == 3
    ax_left, ax_right, cax = fig.axes
    bb_left = ax_left.get_window_extent(renderer)
    bb_right = ax_right.get_window_extent(renderer)
    bb_cax = cax.get_window_extent(renderer)

    assert bb_left.x1 < bb_right.x0
    assert bb_right.x1 < bb_cax.x0
    for ax in (ax_left, ax_right):
        leg = ax.get_legend()
        assert leg is not None
        assert leg.get_window_extent(renderer).x1 < bb_cax.x0
