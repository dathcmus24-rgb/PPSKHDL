"""Gradient Descent voi buoc hoc co dinh.

Tren ham bac hai SPD, GD hoi tu voi moi x0 khi 0 < alpha < 2/L.
Van cho phep alpha >= 2/L de khao sat nguong phan ky trong E1.
"""

import numpy as np

from src.interfaces import Objective, StepResult, Vector

class GradientDescent:
    """Ha gradient voi cung mot buoc hoc alpha o moi vong lap."""

    name = "gd"

    def __init__(self, alpha: float) -> None:
        """Kiem tra va luu buoc hoc co dinh."""
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Buoc hoc alpha phai huu han va lon hon 0.")
        self.alpha = float(alpha)

    @classmethod
    def from_config(cls, config: dict, L: float, index: int) -> "GradientDescent":
        """Chon mot gia tri alpha * L trong config.yaml, index bat dau tu 0."""
        if not np.isfinite(L) or L <= 0:
            raise ValueError("L phai huu han va lon hon 0.")

        grid = config["optimizers"]["gd"]["alpha_L_grid"]
        # alpha = (alpha * L) / L
        return cls(alpha=float(grid[index]) / float(L))

    def reset(self, x0: Vector) -> None:
        """GD khong luu trang thai giua cac buoc nen khong can khoi tao lai."""
        arr = np.asarray(x0)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("x0 phai la vector 1D khac rong.")

    def step(
        self,
        objective: Objective,
        x: Vector,
        grad: Vector,
        loss: float,
    ) -> StepResult:
        """Cap nhat mot buoc voi gradient da tinh tai x."""
        del objective, loss
        x_arr = np.asarray(x)
        g_arr = np.asarray(grad)
        if x_arr.ndim != 1 or g_arr.shape != x_arr.shape:
            raise ValueError("x va grad phai la hai vector 1D cung kich thuoc.")

        dtype = np.float32 if x_arr.dtype == np.float32 else np.float64
        x_cast = x_arr.astype(dtype, copy=False)
        g_cast = g_arr.astype(dtype, copy=False)
        alpha_cast = dtype(self.alpha)

        with np.errstate(over="ignore", invalid="ignore"):
            # x_{k+1} = x_k - alpha * grad_f(x_k)
            x_next = (x_cast - alpha_cast * g_cast).astype(dtype, copy=False)

        if not np.isfinite(x_next).all():
            return StepResult(
                x_next=None,
                initial_step=self.alpha,
                failure_reason="Diem cap nhat GD chua NaN hoac vo cuc.",
            )

        return StepResult(
            x_next=x_next,
            initial_step=self.alpha,
            accepted_step=self.alpha,
            backtracks=0,
        )
