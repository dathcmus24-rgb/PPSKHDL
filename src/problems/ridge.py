"""Họ bài toán P2 — Hồi quy tuyến tính có chính quy hóa L2 (Ridge Regression).

Phụ trách chính: TV2 — Trần Tấn Đạt (24110141).

Công thức chuẩn hóa 1/m (theo Slide Bài 6, trang 7, 13 & 18):
    f(w)      = (1 / (2m)) * ||X w - y||_2^2 + (lambda / 2) * ||w||_2^2
    grad f(w) = (1 / m) * X^T (X w - y) + lambda * w
    Hessian   = (1 / m) * X^T X + lambda * I_d
    L         = lambda_max(H) = lambda_max(X^T X) / m + lambda
    mu        = lambda_min(H) = lambda_min(X^T X) / m + lambda
    kappa     = L / mu

Lưu ý phân tách `float64` gốc và dữ liệu thực tế `float32` (phục vụ T3 & TV4):
- Bài toán gốc `(X_64, y_64)` luôn được sinh và giải nghiệm tham chiếu
  `w_ref_64` hoàn toàn trong `float64` bằng `scipy.linalg.lstsq` trên hệ bình
  phương tối tiểu mở rộng `B = [X / sqrt(m); sqrt(lambda) * I_d]`,
  `b = [y / sqrt(m); 0_d]` (giữ `kappa_2(B) = sqrt(kappa_2(H))`).
- Khi chạy với `dtype="float32"`, dữ liệu thực tế `(X_32, y_32)` đã chịu sai số
  chuyển đổi. Lớp này nâng `(X_32, y_32)` lên `float64` để tính riêng nghiệm
  tham chiếu thực tế `w_ref_active`, Hessian/phổ `H_active, L_active, mu_active`
  và cận sai số `||g_active||_2 / mu_active` (không dùng gradient `float32` để
  đánh giá nghiệm tham chiếu `float64`).
- `reference_solution()` luôn trả về nghiệm tham chiếu chung `w_ref_64` của bài
  toán gốc, KHÔNG nhất thiết là cực tiểu của hàm mục tiêu `float32` đang tối ưu.
  Do đó, khi chạy `float32`, runner của TV4 nên tính `objective_gap` của bài toán
  thực tế so với `active_reference_solution()`, và tổng sai số nghiệm tuân theo
  bất đẳng thức tam giác:
      ||w - w_ref_64||_2 <= ||w - w_ref_active||_2 + ||w_ref_active - w_ref_64||_2.
- Cả `reference_error_bound()` và `active_reference_error_bound()` đều là xấp xỉ
  số trong `float64` của cận lý thuyết lồi mạnh `||grad f(w_ref)||_2 / mu`.
- Lưu ý tái lập: cùng môi trường và cùng `seed` sẽ sinh lại cùng dữ liệu; tuy
  nhiên `lstsq` và `eigvalsh` có thể sai khác vài ULP giữa các phiên bản thư
  viện hoặc BLAS khác nhau.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import linalg

from ..interfaces import Matrix, Vector

_ALLOWED_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))


def _validate_dtype(dtype: str | np.dtype[Any] | type[np.floating[Any]]) -> np.dtype[Any]:
    """Chỉ cho phép `float32` hoặc `float64` theo giao thức thực nghiệm B3."""
    if isinstance(dtype, bool):
        raise ValueError("dtype phải là 'float32' hoặc 'float64'.")
    try:
        resolved = np.dtype(dtype)
    except TypeError as exc:
        raise ValueError(f"dtype không hợp lệ: {dtype!r}") from exc
    if resolved not in _ALLOWED_DTYPES:
        raise ValueError(f"Chỉ hỗ trợ float32 hoặc float64, nhận được {resolved}.")
    return resolved


def _validate_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{field_name} phải là số nguyên dương, nhận được {value!r}.")
    return int(value)


def _validate_vector(x: Vector, dim: int, target_dtype: np.dtype[Any]) -> Vector:
    arr = np.asarray(x)
    if arr.ndim != 1 or arr.shape[0] != dim:
        raise ValueError(f"Vector w phải có kích thước ({dim},), nhận được {arr.shape}.")
    if arr.dtype.kind not in "fiu":
        raise ValueError("Vector w phải chứa giá trị số thực.")
    return np.asarray(arr, dtype=target_dtype)


def _solve_ridge_reference_float64(
    X_64: NDArray[np.float64],
    y_64: NDArray[np.float64],
    reg_lambda: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Giải nghiệm tham chiếu và đặc tính phổ Ridge hoàn toàn trong `float64`."""
    m, d = X_64.shape
    m_float = float(m)
    sqrt_m = float(np.sqrt(m_float))

    eye_d = np.eye(d, dtype=np.float64)
    augmented_matrix = np.vstack([X_64 / sqrt_m, np.sqrt(reg_lambda) * eye_d])
    augmented_rhs = np.concatenate([y_64 / sqrt_m, np.zeros(d, dtype=np.float64)])

    w_ref, _, _, _ = linalg.lstsq(augmented_matrix, augmented_rhs)
    w_ref = np.asarray(w_ref, dtype=np.float64)

    hessian_64 = (X_64.T @ X_64) / m_float + reg_lambda * eye_d
    hessian_64 = 0.5 * (hessian_64 + hessian_64.T)
    eigvals = np.asarray(np.linalg.eigvalsh(hessian_64), dtype=np.float64)

    residual = X_64 @ w_ref - y_64
    grad_ref = (X_64.T @ residual) / m_float + reg_lambda * w_ref
    mu = float(eigvals[0])
    error_bound = float(np.linalg.norm(grad_ref) / mu)

    return w_ref, hessian_64, eigvals, error_bound


class RidgeProblem:
    """Bài toán hồi quy Ridge chuẩn hóa `1/m` tuân thủ giao diện `src.interfaces.Problem`.

    Cung cấp cả nghiệm tham chiếu chung `float64` (`reference_solution()`) lẫn
    nghiệm tham chiếu của dữ liệu thực tế (`active_reference_solution()`) để tách
    sai số chuyển đổi dữ liệu khỏi sai số tối ưu/làm tròn khi chạy `float32`.
    """

    def __init__(
        self,
        X: NDArray[np.floating[Any]],
        y: NDArray[np.floating[Any]],
        reg_lambda: float,
        *,
        feature_scale: float = 1.0,
        correlation: float = 0.0,
        noise_std: float = 0.0,
        seed: int | None = None,
        dtype: str | np.dtype[Any] | type[np.floating[Any]] = "float64",
        w_true: NDArray[np.floating[Any]] | None = None,
        name: str | None = None,
    ) -> None:
        self.dtype = _validate_dtype(dtype)

        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError(f"Ma trận X phải 2 chiều và không rỗng, nhận được {X_arr.shape}.")
        if X_arr.dtype.kind not in "fiu" or y_arr.dtype.kind not in "fiu":
            raise ValueError("X và y phải chứa giá trị số thực.")
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"Vector y phải có kích thước ({X_arr.shape[0]},), nhận được {y_arr.shape}."
            )

        X_64 = np.asarray(X_arr, dtype=np.float64)
        y_64 = np.asarray(y_arr, dtype=np.float64)
        if not np.all(np.isfinite(X_64)) or not np.all(np.isfinite(y_64)):
            raise ValueError("X và y không được chứa NaN hoặc Inf.")

        if isinstance(reg_lambda, bool) or not np.isfinite(reg_lambda) or reg_lambda <= 0.0:
            raise ValueError(f"reg_lambda phải hữu hạn và dương, nhận được {reg_lambda!r}.")
        self.reg_lambda = float(reg_lambda)

        m, d = X_64.shape
        self.n_samples = int(m)
        self.dim = int(d)
        self.feature_scale = float(feature_scale)
        self.correlation = float(correlation)
        self.noise_std = float(noise_std)
        self.seed = seed

        if w_true is not None:
            w_true_arr = np.asarray(w_true, dtype=np.float64)
            if w_true_arr.ndim != 1 or w_true_arr.shape[0] != self.dim:
                raise ValueError(
                    f"w_true phải có kích thước ({self.dim},), nhận được {w_true_arr.shape}."
                )
            self.w_true: NDArray[np.float64] | None = w_true_arr.copy()
        else:
            self.w_true = None

        self.name = (
            name
            if name is not None
            else (
                f"ridge_m{self.n_samples}_d{self.dim}"
                f"_s{self.feature_scale:g}_r{self.correlation:g}"
                f"_l{self.reg_lambda:g}"
            )
        )

        # Nghiệm tham chiếu gốc và cận sai số luôn được tính trong float64.
        (
            self._w_ref_64,
            hessian_64,
            eigvals_64,
            self._ref_error_bound_64,
        ) = _solve_ridge_reference_float64(X_64, y_64, self.reg_lambda)

        # Dữ liệu thực tế dùng khi chạy thuật toán theo self.dtype.
        self.X: Matrix = X_64.astype(self.dtype, copy=True)
        self.y: Vector = y_64.astype(self.dtype, copy=True)

        self._m_typed = self.dtype.type(self.n_samples)
        self._half_over_m_typed = self.dtype.type(0.5 / self.n_samples)
        self._lambda_typed = self.dtype.type(self.reg_lambda)
        self._half_lambda_typed = self.dtype.type(0.5 * self.reg_lambda)

        if self.dtype == np.dtype(np.float64):
            self._w_ref_active = self._w_ref_64
            hessian_active_64 = hessian_64
            self._eigvals_active = eigvals_64
            self._active_ref_error_bound = self._ref_error_bound_64
            self._data_cast_error = 0.0
        else:
            # Nâng dữ liệu đã ép kiểu lên float64 để tính nghiệm/phổ/cận sai số thực tế.
            X_active_64 = self.X.astype(np.float64)
            y_active_64 = self.y.astype(np.float64)
            (
                self._w_ref_active,
                hessian_active_64,
                self._eigvals_active,
                self._active_ref_error_bound,
            ) = _solve_ridge_reference_float64(X_active_64, y_active_64, self.reg_lambda)
            self._data_cast_error = float(np.linalg.norm(self._w_ref_active - self._w_ref_64))

        hessian_active_typed = hessian_active_64.astype(self.dtype, copy=True)
        self._H_active_typed: Matrix = 0.5 * (hessian_active_typed + hessian_active_typed.T)

    def loss(self, x: Vector) -> float:
        """Tính `f(w) = (1/(2m))||Xw - y||_2^2 + (lambda/2)||w||_2^2` trên dữ liệu thực tế."""
        w = _validate_vector(x, self.dim, self.dtype)
        residual = self.X @ w - self.y
        data_term = self._half_over_m_typed * np.dot(residual, residual)
        reg_term = self._half_lambda_typed * np.dot(w, w)
        return float(data_term + reg_term)

    def grad(self, x: Vector) -> Vector:
        """Tính `grad f(w) = (1/m) X^T (Xw - y) + lambda w` trên dữ liệu thực tế."""
        w = _validate_vector(x, self.dim, self.dtype)
        residual = self.X @ w - self.y
        g = (self.X.T @ residual) / self._m_typed + self._lambda_typed * w
        return np.asarray(g, dtype=self.dtype)

    def hessian(self, x: Vector | None = None) -> Matrix:
        """Trả về Hessian của bài toán thực tế (không đổi theo `x`, chấp nhận `x` theo Protocol)."""
        if x is not None:
            _validate_vector(x, self.dim, self.dtype)
        return self._H_active_typed.copy()

    def reference_solution(self) -> Vector:
        """Trả về nghiệm tham chiếu chung `w_ref_64` của bài toán gốc `float64`.

        Lưu ý cho TV4: khi `self.dtype == float32`, `w_ref_64` không nhất thiết là
        nghiệm cực tiểu của hàm mục tiêu `float32` đang tối ưu; nên dùng
        `active_reference_solution()` khi tính `objective_gap` của bài toán thực tế.
        """
        return self._w_ref_64.copy()

    def active_reference_solution(self) -> Vector:
        """Trả về nghiệm tham chiếu `w_ref_active` của dữ liệu thực tế (tính trong `float64`)."""
        return self._w_ref_active.copy()

    def reference_error_bound(self) -> float:
        """Xấp xỉ số (trong `float64`) của cận sai số `||grad f_64(w_ref_64)||_2 / mu_64`."""
        return self._ref_error_bound_64

    def active_reference_error_bound(self) -> float:
        """Xấp xỉ số (trong `float64`) của cận sai số `||grad f_active(w_ref_active)||_2 / mu_active`."""
        return self._active_ref_error_bound

    def data_cast_solution_error(self) -> float:
        """Sai số nghiệm do chuyển đổi dữ liệu: `||w_ref_active - w_ref_64||_2`."""
        return self._data_cast_error

    def lipschitz_constant(self) -> float:
        """Trả về `L_active = lambda_max(H_active)`."""
        return float(self._eigvals_active[-1])

    def strong_convexity(self) -> float:
        """Trả về `mu_active = lambda_min(H_active)`."""
        return float(self._eigvals_active[0])

    def condition_number(self) -> float:
        """Trả về `kappa_active = L_active / mu_active`."""
        return float(self._eigvals_active[-1] / self._eigvals_active[0])

    def eigenvalues(self) -> NDArray[np.float64]:
        """Trả về bản sao phổ trị riêng tăng dần của `H_active` (phục vụ phân tích phổ)."""
        return self._eigvals_active.copy()


def generate_ridge_problem(
    n_samples: int,
    dim: int,
    reg_lambda: float,
    feature_scale: float = 1.0,
    correlation: float = 0.0,
    noise_std: float = 0.1,
    seed: int = 2026,
    dtype: str | np.dtype[Any] | type[np.floating[Any]] = "float64",
    name: str | None = None,
) -> RidgeProblem:
    """Sinh bài toán P2 Ridge tất định với hiệp phương sai Toeplitz và thang đo cột kiểm soát."""
    m = _validate_positive_int(n_samples, "n_samples")
    d = _validate_positive_int(dim, "dim")
    resolved_dtype = _validate_dtype(dtype)

    if isinstance(reg_lambda, bool) or not np.isfinite(reg_lambda) or reg_lambda <= 0.0:
        raise ValueError(f"reg_lambda phải hữu hạn và dương, nhận được {reg_lambda!r}.")
    if isinstance(feature_scale, bool) or not np.isfinite(feature_scale) or feature_scale < 1.0:
        raise ValueError(f"feature_scale phải hữu hạn và >= 1.0, nhận được {feature_scale!r}.")
    if isinstance(correlation, bool) or not np.isfinite(correlation) or not (-1.0 < correlation < 1.0):
        raise ValueError(f"correlation phải nằm trong khoảng (-1, 1), nhận được {correlation!r}.")
    if isinstance(noise_std, bool) or not np.isfinite(noise_std) or noise_std < 0.0:
        raise ValueError(f"noise_std phải hữu hạn và >= 0.0, nhận được {noise_std!r}.")

    rng = np.random.default_rng(seed)
    z_mat = rng.standard_normal((m, d))

    rho = float(correlation)
    if rho == 0.0:
        X_base = z_mat
    else:
        idx = np.arange(d)
        cov = rho ** np.abs(idx[:, None] - idx[None, :])
        chol = linalg.cholesky(cov, lower=True)
        X_base = z_mat @ chol.T

    if d == 1:
        scales = np.array([float(feature_scale)], dtype=np.float64)
    else:
        scales = np.geomspace(1.0, float(feature_scale), d, dtype=np.float64)

    X_64 = X_base * scales
    w_true = rng.standard_normal(d)
    noise = (
        rng.normal(0.0, float(noise_std), size=m)
        if noise_std > 0.0
        else np.zeros(m, dtype=np.float64)
    )
    y_64 = X_64 @ w_true + noise

    return RidgeProblem(
        X=X_64,
        y=y_64,
        reg_lambda=float(reg_lambda),
        feature_scale=float(feature_scale),
        correlation=rho,
        noise_std=float(noise_std),
        seed=seed,
        dtype=resolved_dtype,
        w_true=w_true,
        name=name,
    )


def ridge_from_config(
    config: Mapping[str, Any],
    *,
    feature_scale: float | None = None,
    correlation: float | None = None,
    reg_lambda: float | None = None,
    n_samples: int | None = None,
    dim: int | None = None,
    noise_std: float | None = None,
    seed: int | None = None,
    dtype: str | np.dtype[Any] | type[np.floating[Any]] | None = None,
    name: str | None = None,
) -> RidgeProblem:
    """Khởi tạo bài toán P2 Ridge trực tiếp từ dict cấu hình đọc từ `config.yaml`."""
    ridge_cfg = config["problems"]["ridge"]
    seeds_cfg = config["seeds"]
    runtime_cfg = config["runtime"]

    resolved_scale = (
        float(ridge_cfg["feature_scales"][0]) if feature_scale is None else float(feature_scale)
    )
    resolved_corr = (
        float(ridge_cfg["correlations"][0]) if correlation is None else float(correlation)
    )
    resolved_lambda = float(ridge_cfg["reg_lambda"]) if reg_lambda is None else float(reg_lambda)
    resolved_m = int(ridge_cfg["n_samples"]) if n_samples is None else int(n_samples)
    resolved_d = int(ridge_cfg["dim"]) if dim is None else int(dim)
    resolved_noise = float(ridge_cfg["noise_std"]) if noise_std is None else float(noise_std)
    resolved_seed = int(seeds_cfg["data_generation"]) if seed is None else int(seed)
    resolved_dtype = runtime_cfg["dtype"] if dtype is None else dtype

    return generate_ridge_problem(
        n_samples=resolved_m,
        dim=resolved_d,
        reg_lambda=resolved_lambda,
        feature_scale=resolved_scale,
        correlation=resolved_corr,
        noise_std=resolved_noise,
        seed=resolved_seed,
        dtype=resolved_dtype,
        name=name,
    )
