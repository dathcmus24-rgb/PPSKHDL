"""Doi chung do chinh xac cao va sai so nghiem tham chieu."""

import math

from collections.abc import Mapping, Sequence

from decimal import Decimal, localcontext

import numpy as np

from ..interfaces import Problem, Vector
from ..metrics import gradient_norm
from ..optimizers.adam import Adam
from ..problems.quadratic import QuadraticProblem


def decimal_distance(
    x: Sequence[Decimal],
    y: Sequence[Decimal],
) -> Decimal:
    """Tinh khoang cach Euclid trong so hoc Decimal."""

    if len(x) != len(y) or len(x) == 0:
        raise ValueError("Hai vector khong hop le.")

    squared_error = sum(
        (a - b) ** 2
        for a, b in zip(x, y)
    )

    return squared_error.sqrt()


def decimal_adam_path(
    config: Mapping,
    digits: int,
) -> dict[int, tuple[Decimal, ...]]:
    """Tinh quy dao Adam trong so hoc Decimal."""

    settings = config["experiments"]["precision"]
    adam_cfg = config["optimizers"]["adam"]

    steps = sorted(set(settings["decimal_steps"]))

    if not steps or steps[0] < 1:
        raise ValueError("So vong lap phai duong.")

    if digits < 20:
        raise ValueError("Do chinh xac Decimal qua thap.")

    with localcontext() as context:

        context.prec = digits

        eigenvalues = sorted(
            Decimal(str(v))
            for v in settings["decimal_eigenvalues"]
        )

        reference = [
            Decimal(str(v))
            for v in settings["decimal_x_star"]
        ]

        x = [
            Decimal(str(v))
            for v in settings["decimal_x0"]
        ]

        if not (
            len(x) == len(reference) == len(eigenvalues)
            and len(x) > 0
        ):
            raise ValueError("Kich thuoc bai toan khong hop le.")

        if any(value <= 0 for value in eigenvalues):
            raise ValueError("Tri rieng phai duong.")

        alpha = Decimal(str(settings["alpha"]))

        beta1 = Decimal(str(adam_cfg["beta1"]))
        beta2 = Decimal(str(adam_cfg["beta2"]))
        epsilon = Decimal(str(adam_cfg["epsilon"]))

        one = Decimal(1)
        zero = Decimal(0)

        m = [zero] * len(x)
        v = [zero] * len(x)

        checkpoints = {}

        for t in range(1, steps[-1] + 1):

            grad = [
                eig * (value - target)
                for eig, value, target in zip(
                    eigenvalues,
                    x,
                    reference,
                )
            ]

            bias1 = one - beta1 ** t
            bias2 = one - beta2 ** t

            for i in range(len(x)):

                m[i] = (
                    beta1 * m[i]
                    + (one - beta1) * grad[i]
                )

                v[i] = (
                    beta2 * v[i]
                    + (one - beta2) * grad[i] ** 2
                )

                m_hat = m[i] / bias1
                v_hat = v[i] / bias2

                direction = (
                    m_hat
                    / (v_hat.sqrt() + epsilon)
                )

                x[i] -= alpha * direction

            if t in steps:
                checkpoints[t] = tuple(x)

        return checkpoints
    
    
def typed_adam_path(
    config: Mapping,
    dtype: str,
) -> dict[int, Vector]:
    """Tinh quy dao Adam theo kieu so chi dinh."""

    settings = config["experiments"]["precision"]
    adam_cfg = config["optimizers"]["adam"]

    if dtype not in ("float32", "float64"):
        raise ValueError("Kieu so khong hop le.")

    steps = sorted(set(settings["decimal_steps"]))

    if not steps or steps[0] < 1:
        raise ValueError("So vong lap phai duong.")

    problem = QuadraticProblem(
        eigenvalues_override=settings[
            "decimal_eigenvalues"
        ],
        x_star_override=settings["decimal_x_star"],
        rotation="diagonal",
        seed=config["seeds"]["data_generation"],
        dtype=dtype,
    )

    x = np.asarray(
        settings["decimal_x0"],
        dtype=dtype,
    )

    optimizer = Adam.from_config(
        adam_cfg,
        alpha=settings["alpha"],
    )

    optimizer.reset(x)

    checkpoints = {}

    for t in range(1, steps[-1] + 1):

        result = optimizer.step(
            objective=problem,
            x=x,
            grad=problem.grad(x),
            loss=problem.loss(x),
        )

        if (
            result.failure_reason is not None
            or result.x_next is None
        ):
            raise FloatingPointError(
                result.failure_reason
                or "Adam khong tra ve nghiem."
            )

        x = result.x_next

        if t in steps:
            checkpoints[t] = x.copy()

    return checkpoints


def run_decimal_comparison(
    config: Mapping,
) -> list[dict]:
    """Tach sai so toi uu va anh huong do chinh xac so."""

    settings = config["experiments"]["precision"]

    digits = settings["decimal_digits"]
    check_digits = settings["decimal_check_digits"]

    if check_digits <= digits:
        raise ValueError(
            "Do chinh xac kiem tra phai lon hon muc goc."
        )

    base_path = decimal_adam_path(
        config,
        digits,
    )

    high_precision_path = decimal_adam_path(
        config,
        check_digits,
    )

    rows = []

    with localcontext() as context:

        context.prec = check_digits

        reference = tuple(
            Decimal(str(value))
            for value in settings["decimal_x_star"]
        )

        for dtype in config["runtime"][
            "comparison_dtypes"
        ]:

            typed_path = typed_adam_path(
                config,
                dtype,
            )

            for steps, high_x in high_precision_path.items():

                # Giu gia tri nhi phan that su cua float
                typed_x = tuple(
                    Decimal.from_float(float(value))
                    for value in typed_path[steps]
                )

                truncation_error = decimal_distance(
                    high_x,
                    reference,
                )

                precision_error = decimal_distance(
                    typed_x,
                    high_x,
                )

                total_error = decimal_distance(
                    typed_x,
                    reference,
                )

                high_precision_discrepancy = decimal_distance(
                    base_path[steps],
                    high_x,
                )

                triangle_bound = (
                    truncation_error
                    + precision_error
                )

                rows.append({
                    "dtype": dtype,
                    "iterations": steps,
                    "alpha": settings["alpha"],
                    "decimal_digits": check_digits,
                    "truncation_error": float(
                        truncation_error
                    ),
                    "precision_error": float(
                        precision_error
                    ),
                    "total_error": float(
                        total_error
                    ),
                    "triangle_bound": float(
                        triangle_bound
                    ),
                    "high_precision_discrepancy": float(
                        high_precision_discrepancy
                    ),
                })

    return rows


def strong_convexity_error_bound(
    grad: Vector,
    mu: float,
) -> float:
    """Tinh can sai so nghiem tu tinh loi manh."""

    if (
        isinstance(mu, bool)
        or not math.isfinite(mu)
        or mu <= 0
    ):
        raise ValueError("He so loi manh phai duong.")

    return gradient_norm(grad) / mu


def logistic_reference_row(
    problem: Problem,
    config: Mapping,
) -> dict:
    """Danh gia can sai so cua nghiem Logistic."""

    reg_lambda = config["problems"][
        "logistic"
    ]["reg_lambda"]

    reference = np.asarray(
        problem.reference_solution()
    )

    if reference.dtype != np.dtype("float64"):
        raise ValueError(
            "Nghiem tham chieu phai dung float64."
        )

    grad = np.asarray(problem.grad(reference))

    if (
        grad.dtype != np.dtype("float64")
        or grad.shape != reference.shape
    ):
        raise ValueError(
            "Gradient tham chieu phai dung float64."
        )

    error_bound = strong_convexity_error_bound(
        grad,
        reg_lambda,
    )

    return {
        "family": "P3",
        "problem": problem.name,
        "dtype": "float64",
        "reg_lambda": reg_lambda,
        "gradient_norm_reference": gradient_norm(grad),
        "reference_error_bound": error_bound,
    }
