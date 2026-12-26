"""Thuat toan Adam full-batch voi buoc hoc thich nghi."""

import math
from collections.abc import Mapping
from numbers import Real

import numpy as np

from ..interfaces import Objective, StepResult, Vector


class Adam:
    """Adam voi hieu chinh do chech cua hai momen."""

    name = "Adam"

    def __init__(
        self,
        alpha: float,
        beta1: float,
        beta2: float,
        epsilon: float,
    ) -> None:
        for name, value in (
            ("alpha", alpha),
            ("beta1", beta1),
            ("beta2", beta2),
            ("epsilon", epsilon),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} phai la so thuc huu han.")

        if alpha <= 0:
            raise ValueError("alpha phai duong.")

        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError("beta1 va beta2 phai thuoc [0, 1).")

        if epsilon <= 0:
            raise ValueError("epsilon phai duong.")

        self.alpha = float(alpha)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)

        self.m: Vector | None = None
        self.v: Vector | None = None
        self.t = 0

    @classmethod
    def from_config(
        cls,
        config: Mapping,
        alpha: float,
        epsilon: float | None = None,
    ) -> "Adam":
        """Tao Adam tu khoi cau hinh va buoc hoc da chon."""

        return cls(
            alpha=alpha,
            beta1=config["beta1"],
            beta2=config["beta2"],
            epsilon=config["epsilon"] if epsilon is None else epsilon,
        )

    @staticmethod
    def _validate_vector(x: Vector) -> Vector:
        """Kiem tra kich thuoc va kieu du lieu vector."""

        x = np.asarray(x)

        if x.ndim != 1 or x.size == 0:
            raise ValueError("Vector phai la mang mot chieu khong rong.")

        if x.dtype not in (
            np.dtype("float32"),
            np.dtype("float64"),
        ):
            raise ValueError(
                "Vector phai co dtype float32 hoac float64."
            )

        return x

    def reset(self, x0: Vector) -> None:
        """Khoi tao lai trang thai cho mot luot chay moi."""

        x0 = self._validate_vector(x0)

        if not np.all(np.isfinite(x0)):
            raise FloatingPointError(
                "Diem khoi tao khong huu han."
            )

        cast = x0.dtype.type

        try:
            with np.errstate(
                over="raise",
                invalid="raise",
                under="ignore",
            ):
                alpha = cast(self.alpha)
                beta1 = cast(self.beta1)
                beta2 = cast(self.beta2)
                epsilon = cast(self.epsilon)

        except FloatingPointError as exc:
            raise ValueError(
                "Tham so Adam khong bieu dien duoc."
            ) from exc

        if (
            not all(
                math.isfinite(float(v))
                for v in (alpha, beta1, beta2, epsilon)
            )
            or alpha <= 0
            or epsilon <= 0
            or not 0 <= beta1 < 1
            or not 0 <= beta2 < 1
        ):
            raise ValueError(
                "Tham so Adam khong hop le trong dtype da chon."
            )

        self._alpha = alpha
        self._beta1 = beta1
        self._beta2 = beta2
        self._epsilon = epsilon

        self.m = np.zeros_like(x0)
        self.v = np.zeros_like(x0)
        self.t = 0

    def _failure(self, reason: str) -> StepResult:
        """Tra ve ket qua buoc cap nhat that bai."""

        return StepResult(
            x_next=None,
            initial_step=self.alpha,
            failure_reason=reason,
        )

    def step(
        self,
        objective: Objective,
        x: Vector,
        grad: Vector,
        loss: float,
    ) -> StepResult:
        """Thuc hien mot buoc Adam voi gradient da tinh."""

        if self.m is None or self.v is None:
            raise RuntimeError(
                "Can goi reset(x0) truoc khi step()."
            )

        x = self._validate_vector(x)
        grad = self._validate_vector(grad)

        if x.shape != self.m.shape or grad.shape != x.shape:
            raise ValueError(
                "Kich thuoc vector khong khop trang thai Adam."
            )

        if x.dtype != self.m.dtype or grad.dtype != x.dtype:
            raise ValueError(
                "x, gradient va momen phai cung dtype."
            )

        if (
            not math.isfinite(loss)
            or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(grad))
        ):
            return self._failure(
                "Adam nhan du lieu NaN hoac Inf."
            )

        t_next = self.t + 1
        cast = x.dtype.type
        one = cast(1.0)

        try:
            with np.errstate(
                over="raise",
                invalid="raise",
                divide="raise",
                under="ignore",
            ):
                # Cap nhat momen
                m_next = (
                    self._beta1 * self.m
                    + (one - self._beta1) * grad
                )

                v_next = (
                    self._beta2 * self.v
                    + (one - self._beta2) * np.square(grad)
                )

                # Hieu chinh do chech
                bias1 = cast(
                    1.0 - float(self._beta1) ** t_next
                )

                bias2 = cast(
                    1.0 - float(self._beta2) ** t_next
                )

                m_hat = m_next / bias1
                v_hat = v_next / bias2

                # Cap nhat nghiem
                direction = (
                    m_hat / (np.sqrt(v_hat) + self._epsilon)
                )

                x_next = x - self._alpha * direction

        except FloatingPointError as exc:
            return self._failure(
                f"Adam gap loi so hoc: {exc}"
            )

        if not all(
            np.all(np.isfinite(values))
            for values in (m_next, v_next, x_next)
        ):
            return self._failure(
                "Adam tao ra gia tri khong huu han."
            )

        # Chi ghi nhan trang thai khi buoc cap nhat thanh cong
        self.m = m_next
        self.v = v_next
        self.t = t_next

        return StepResult(
            x_next=x_next,
            initial_step=self.alpha,
            accepted_step=self.alpha,
            backtracks=0,
        )
        