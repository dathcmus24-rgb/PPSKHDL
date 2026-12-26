"""Phương án 2 — Hạ gradient có mômen quả cầu nặng (Heavy-ball Momentum / Polyak).

Phụ trách chính: TV2 — Trần Tấn Đạt (24110141).

Công thức cập nhật cố định toàn dự án (Slide Bài 6, trang 25):
    Khởi tạo: x_{-1} = x_0
    Với k >= 0: x_{k+1} = x_k - alpha * grad f(x_k) + beta * (x_k - x_{k-1}),  beta in [0, 1)

Nguyên tắc cài đặt:
- Tuân thủ giao diện `src.interfaces.Optimizer` và `StepResult`.
- KHÔNG gọi thêm `objective.loss()` hay `objective.grad()` bên trong `step()`
  (sử dụng trực tiếp `grad` do runner truyền vào).
- KHÔNG dùng bán kính phổ lý thuyết trong optimizer để gán nhãn trạng thái.
- Kiểm tra chặt `dtype` (`float32` / `float64`) giữa `x`, `grad`, `_x_prev`, đồng
  thời kiểm tra tính hữu hạn và miền hợp lệ của `alpha`, `beta` sau khi ép kiểu.
- Tách nhánh riêng khi `beta == 0.0` (`x_next = x - alpha_t * grad`) để tránh
  phép nhân `0 * Inf` và bảo toàn chính xác hành vi GD bước cố định.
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


class HeavyBallMomentum:
    """Thuật toán Heavy-ball Momentum (Polyak) tuân thủ `src.interfaces.Optimizer`."""

    def __init__(
        self,
        alpha: float,
        beta: float = 0.9,
        name: str | None = None,
    ) -> None:
        self.alpha = _validate_positive_real(alpha, "alpha")
        self.beta = _validate_beta(beta)
        self.name = "heavy_ball" if name is None else str(name)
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
        """Thực hiện đúng một bước cập nhật Heavy-ball mà không gọi thêm `objective`."""
        del objective  # Chỉ dùng gradient đã được runner tính và truyền vào.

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

        with np.errstate(over="ignore", invalid="ignore"):
            if self.beta == 0.0:
                # Nhánh riêng cho beta = 0: tránh 0 * Inf và bảo toàn đúng công thức GD.
                x_next = x_arr - alpha_t * g_arr
            else:
                x_next = x_arr - alpha_t * g_arr + beta_t * (x_arr - self._x_prev)

        x_next = np.asarray(x_next, dtype=x_arr.dtype)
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


def heavy_ball_from_config(
    config: Mapping[str, Any],
    alpha: float,
    beta: float | None = None,
    name: str | None = None,
) -> HeavyBallMomentum:
    """Khởi tạo `HeavyBallMomentum` từ dict cấu hình đọc từ `config.yaml`."""
    hb_cfg = config["optimizers"]["momentum"]
    resolved_beta = float(hb_cfg["default_beta"]) if beta is None else beta
    return HeavyBallMomentum(alpha=alpha, beta=resolved_beta, name=name)
