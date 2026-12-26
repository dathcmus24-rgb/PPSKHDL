"""Gradient Descent voi do lui Armijo.

Tai moi vong lap, thu lai tu alpha0 va co buoc cho den khi ham giam du.
Moi diem thu huu han duoc danh gia qua objective.loss, ke ca khi bi loai.
"""

import numpy as np

from src.interfaces import Objective, StepResult, Vector

class ArmijoBacktracking:
    """Chon buoc hoc theo dieu kien giam du Armijo."""

    name = "backtracking"

    def __init__(
        self,
        alpha0: float,
        c: float = 1.0e-4,
        tau: float = 0.5,
        max_backtracks: int = 60,
    ) -> None:
        """Khoi tao cac tham so cua thuat toan Armijo."""
        if not np.isfinite(alpha0) or alpha0 <= 0:
            raise ValueError("alpha0 phai huu han va lon hon 0.")
        if not np.isfinite(c) or not 0 < c < 1:
            raise ValueError("He so giam du c phai nam trong (0, 1).")
        if not np.isfinite(tau) or not 0 < tau < 1:
            raise ValueError("He so co tau phai nam trong (0, 1).")
        if type(max_backtracks) is not int or max_backtracks < 0:
            raise ValueError("max_backtracks phai la so nguyen khong am.")

        self.alpha0 = float(alpha0)
        self.c = float(c)
        self.tau = float(tau)
        self.max_backtracks = max_backtracks

    @classmethod
    def from_config(cls, config: dict, L: float, index: int) -> "ArmijoBacktracking":
        """Chon mot gia tri alpha0 * L trong config.yaml, index bat dau tu 0."""
        if not np.isfinite(L) or L <= 0:
            raise ValueError("L phai huu han va lon hon 0.")

        cfg = config["optimizers"]["backtracking"]
        # alpha0 = (alpha0 * L) / L
        return cls(
            alpha0=float(cfg["alpha0_L_grid"][index]) / float(L),
            c=cfg["armijo_c"],
            tau=cfg["shrink_factor"],
            max_backtracks=cfg["max_backtracks"],
        )

    def reset(self, x0: Vector) -> None:
        """Moi vong deu thu tu alpha0 nen khong can luu buoc hoc truoc."""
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
        """Dung loss va grad tai x de tim buoc dau tien thoa Armijo."""
        x_arr = np.asarray(x)
        g_arr = np.asarray(grad)
        if x_arr.ndim != 1 or g_arr.shape != x_arr.shape:
            raise ValueError("x va grad phai la hai vector 1D cung kich thuoc.")

        dtype = np.float32 if x_arr.dtype == np.float32 else np.float64
        x_cast = x_arr.astype(dtype, copy=False)
        g_cast = g_arr.astype(dtype, copy=False)
        g_64 = g_arr.astype(np.float64, copy=False)

        with np.errstate(over="ignore", invalid="ignore"):
            # ||g_k||_2^2 = g_k^T @ g_k
            grad_sq = float(g_64 @ g_64)

        if not np.isfinite(loss) or not np.isfinite(grad_sq) or not np.isfinite(x_cast).all():
            return StepResult(
                x_next=None,
                initial_step=self.alpha0,
                failure_reason="x, loss hoac binh phuong chuan gradient khong huu han.",
            )

        # Bat dau lai tu alpha0 o moi vong GD.
        alpha = self.alpha0
        eps = np.finfo(dtype).eps
        reason = "Da het so lan co buoc ma chua thoa Armijo."
        backtracks = 0

        # m lan co tuong ung voi m + 1 lan thu, ke ca lan thu dau.
        for backtracks in range(self.max_backtracks + 1):
            if alpha < eps:
                reason = "Buoc thu nho hon epsilon may."
                break

            with np.errstate(over = "ignore"):
                alpha_cast = dtype(alpha)
            if not np.isfinite(alpha_cast) or alpha_cast <= 0:
                reason = "Buoc thu bi tran hoac co ve 0."
                break
            with np.errstate(over="ignore", invalid="ignore"):
                # x_thu = x_k - alpha * g_k
                x_trial = (x_cast - alpha_cast * g_cast).astype(dtype, copy=False)

            # Chi tinh loss tai diem huu han. Neu tran so, thu buoc nho hon.
            if np.isfinite(x_trial).all():
                # Tranh chap nhan buoc khong lam thay doi x do lam tron so.
                if grad_sq > 0.0 and np.array_equal(x_trial, x_cast):
                    reason = "Buoc thu khong lam thay doi x do lam tron so."
                    break

                with np.errstate(over="ignore", invalid="ignore"):
                    # f_thu = f(x_thu)
                    trial_loss = float(objective.loss(x_trial))
                    # can_tren_armijo = f(x_k) - c * alpha * ||g_k||_2^2
                    bound = float(loss) - self.c * alpha * grad_sq

                if np.isfinite(trial_loss) and trial_loss <= bound:
                    return StepResult(
                        x_next=x_trial,
                        initial_step=self.alpha0,
                        accepted_step=alpha,
                        backtracks=backtracks,
                    )

            # Lan thu dau tien chua tinh la mot lan co buoc.
            if backtracks == self.max_backtracks:
                reason = "Da het so lan co buoc ma chua thoa Armijo."
                break

            # alpha <- tau * alpha
            alpha = self.tau * alpha

        # Bao cho runner biet buoc cap nhat that bai.
        return StepResult(
            x_next=None,
            initial_step=self.alpha0,
            backtracks=backtracks,
            failure_reason=reason,
        )
