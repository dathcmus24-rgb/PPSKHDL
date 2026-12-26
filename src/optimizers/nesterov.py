"""Phương án 3 — Gia tốc Nesterov hệ số cố định (Nesterov Accelerated Gradient - NAG).

Phụ trách chính: TV3 (Giai đoạn 3).

Công thức cập nhật cố định toàn dự án (Slide Bài 6, trang 35):
    Khởi tạo: x_{-1} = x_0
    Với k >= 0:
        y_k     = x_k + beta * (x_k - x_{k-1})
        x_{k+1} = y_k - alpha * grad f(y_k),      beta in [0, 1)
Biên ổn định lý thuyết trên hàm bậc hai SPD: `0 < alpha < 2 * (1 + beta) / ((1 + 2 * beta) * L)`.

Nhiệm vụ cần cài đặt:
1. Tính gradient tại điểm đẩy trước `y_k`, đồng thời minh bạch số lần gọi gradient nếu cần
   đánh giá `grad f(x_k)` để kiểm tra tiêu chuẩn dừng chung tại `x_k` (tránh thiên vị bộ đếm).
2. Đảm bảo khi `beta = 0` trùng khít với GD bước cố định.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from typing import Any

import numpy as np

from ..interfaces import Objective, StepResult, Vector

_ALLOWED_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))


def _validate_positive_real(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} phải là số thực, nhận được {value!r}.")
    converted = float(value)
    if not math.isfinite(converted) or converted <= 0.0:
        raise ValueError(f"{field_name} phải hữu hạn và dương, nhận được {value!r}.")
    return converted


def _validate_beta(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"beta phải là số thực, nhận được {value!r}.")
    converted = float(value)
    if not math.isfinite(converted) or not (0.0 <= converted < 1.0):
        raise ValueError(f"beta phải hữu hạn và nằm trong [0, 1), nhận được {value!r}.")
    return converted


class Nesterov:
    """Thuật toán Nesterov hệ số cố định (NAG) tuân thủ `src.interfaces.Optimizer`."""

    def __init__(
        self,
        alpha: float,
        beta: float = 0.9,
        name: str | None = None,
    ) -> None:
        self.alpha = _validate_positive_real(alpha, "alpha")
        self.beta = _validate_beta(beta)
        self.name = "nesterov" if name is None else str(name)
        self._x_prev: Vector | None = None

    def reset(self, x0: Vector) -> None:
        """Khởi tạo trạng thái `x_{-1} = x_0` (không làm thay đổi mảng đầu vào)."""
        arr = np.asarray(x0)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(f"x0 phải là vector 1 chiều không rỗng, nhận được shape {arr.shape}.")
        if arr.dtype not in _ALLOWED_DTYPES:
            raise ValueError(f"x0 phải có dtype float32 hoặc float64, nhận được {arr.dtype}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("x0 không được chứa NaN hoặc Inf.")
        self._x_prev = arr.copy()

    def step(
        self,
        objective: Objective,
        x: Vector,
        grad: Vector,
        loss: float,
    ) -> StepResult:
        """Tính gradient tại điểm nhìn trước, dùng lại grad nếu điểm đó trùng x."""

        if self._x_prev is None:
            raise RuntimeError("Phải gọi reset(x0) trước khi gọi step().")

        x_arr = np.asarray(x)
        g_arr = np.asarray(grad)

        if x_arr.ndim != 1 or x_arr.shape != self._x_prev.shape:
            raise ValueError(
                f"x phải có shape {self._x_prev.shape}, nhận được {x_arr.shape}."
            )
        if g_arr.ndim != 1 or g_arr.shape != x_arr.shape:
            raise ValueError(
                f"grad phải có shape {x_arr.shape}, nhận được {g_arr.shape}."
            )
        if x_arr.dtype not in _ALLOWED_DTYPES:
            raise ValueError(f"x phải có dtype float32 hoặc float64, nhận được {x_arr.dtype}.")
        if g_arr.dtype != x_arr.dtype or self._x_prev.dtype != x_arr.dtype:
            raise ValueError(
                "x, grad và trạng thái _x_prev phải cùng dtype "
                f"(x={x_arr.dtype}, grad={g_arr.dtype}, _x_prev={self._x_prev.dtype})."
            )

        scalar_type = x_arr.dtype.type
        zero_t = scalar_type(0.0)
        one_t = scalar_type(1.0)

        with np.errstate(over="ignore", invalid="ignore"):
            alpha_t = scalar_type(self.alpha)
            beta_t = scalar_type(self.beta)

        # Kiểm tra cả tính hữu hạn và miền hợp lệ sau khi ép kiểu (chống underflow/overflow/rounding ở float32).
        if not np.isfinite(alpha_t) or alpha_t <= zero_t:
            raise ValueError(
                f"alpha={self.alpha!r} không còn hữu hạn và dương sau khi ép sang {x_arr.dtype} "
                f"(giá trị sau ép: {alpha_t!r})."
            )
        if not np.isfinite(beta_t) or beta_t < zero_t or beta_t >= one_t:
            raise ValueError(
                f"beta={self.beta!r} không còn hữu hạn và trong [0, 1) sau khi ép sang {x_arr.dtype} "
                f"(giá trị sau ép: {beta_t!r})."
            )

        loss_finite = (
            not isinstance(loss, bool)
            and isinstance(loss, Real)
            and math.isfinite(float(loss))
        )
        if not loss_finite or not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(g_arr)):
            return StepResult(
                x_next=None,
                initial_step=self.alpha,
                accepted_step=None,
                backtracks=0,
                failure_reason="non_finite_input",
            )

        # Bước đầu có x_{-1} = x_0. Khi beta = 0, phép cập nhật trùng GD.
        with np.errstate(over="ignore", invalid="ignore"):
            if beta_t == zero_t or np.array_equal(x_arr, self._x_prev):
                y = x_arr
            else:
                y = x_arr + beta_t * (x_arr - self._x_prev)

        if not np.all(np.isfinite(y)):
            return StepResult(None, initial_step=self.alpha, failure_reason="non_finite_step")

        # Runner đếm lần gọi bổ sung qua objective.grad, kể cả khi bước thất bại.
        if not np.array_equal(y, x_arr):
            g_arr = np.asarray(objective.grad(y))
            if g_arr.shape != y.shape or g_arr.dtype != y.dtype:
                raise ValueError("Gradient tại y phải cùng shape và dtype với x.")
            if not np.all(np.isfinite(g_arr)):
                return StepResult(None, initial_step=self.alpha, failure_reason="non_finite_step")

        with np.errstate(over="ignore", invalid="ignore"):
            x_next = y - alpha_t * g_arr

        if not np.all(np.isfinite(x_next)):
            return StepResult(
                x_next=None,
                initial_step=self.alpha,
                accepted_step=None,
                backtracks=0,
                failure_reason="non_finite_step",
            )

        self._x_prev = x_arr.copy()
        return StepResult(
            x_next=x_next,
            initial_step=self.alpha,
            accepted_step=self.alpha,
            backtracks=0,
            failure_reason=None,
        )


def nesterov_from_config(
    config: Mapping[str, Any],
    alpha: float,
    beta: float | None = None,
    name: str | None = None,
) -> Nesterov:
    """Khởi tạo `Nesterov` từ dict cấu hình đọc từ `config.yaml`."""
    nag_cfg = config["optimizers"]["nesterov"]
    resolved_beta = float(nag_cfg["default_beta"]) if beta is None else beta
    return Nesterov(alpha=alpha, beta=resolved_beta, name=name)
