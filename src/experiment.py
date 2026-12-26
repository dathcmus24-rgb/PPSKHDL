"""Dieu phoi thuc nghiem toi uu va xuat ket qua dung chung."""

import csv
import math
import tracemalloc
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from .interfaces import (
    ExperimentResult,
    IterationRecord,
    Optimizer,
    Problem,
    Vector,
)

from .metrics import (
    CSV_COLUMNS,
    CountedObjective,
    gradient_norm,
    objective_gap,
    solution_errors,
    validate_results_csv,
)

from .stopping import (
    StoppingConfig,
    check_termination,
    classify_status,
)


def _prepare_vector(
    values: Vector,
    dtype: np.dtype,
) -> Vector:
    """Tao ban sao vector theo dtype duoc chon."""

    values = np.asarray(values)

    if (
        values.ndim != 1
        or values.size == 0
        or values.dtype.kind not in "fiu"
    ):
        raise ValueError(
            "Vector phai la mang so thuc mot chieu khong rong."
        )

    with np.errstate(
        over="raise",
        invalid="raise",
        under="ignore",
    ):
        result = values.astype(dtype, copy=True)

    if not np.all(np.isfinite(result)):
        raise FloatingPointError("Vector khong huu han.")

    return result


def _check_vector(
    values: Vector,
    shape: tuple,
    dtype: np.dtype,
) -> Vector:
    """Kiem tra dau ra cua problem hoac optimizer."""

    values = np.asarray(values)

    if values.shape != shape or values.dtype != dtype:
        raise ValueError(
            "Vector tra ve sai kich thuoc hoac dtype."
        )

    if not np.all(np.isfinite(values)):
        raise FloatingPointError(
            "Vector tra ve chua NaN hoac Inf."
        )

    return values


def _run_once(
    problem: Problem,
    optimizer: Optimizer,
    x0: Vector,
    x_ref: Vector,
    reference_loss: float,
    settings: StoppingConfig,
    limit: int,
    run_id: str,
    seed: int,
    owner: str,
) -> ExperimentResult:
    """Thuc hien mot luot toi uu chua do chi phi."""

    objective = CountedObjective(problem)

    x = x0.copy()
    x_final = x.copy()

    history: list[IterationRecord] = []

    last_errors = None
    last_gap = None
    failure_reason = None

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):
            optimizer.reset(x)

            for k in range(limit + 1):
                loss = float(objective.loss(x))

                if not math.isfinite(loss):
                    raise FloatingPointError(
                        "Loss khong huu han."
                    )

                grad = _check_vector(
                    objective.grad(x),
                    x.shape,
                    x.dtype,
                )

                errors = solution_errors(x, x_ref)
                grad_norm = gradient_norm(grad)
                gap = objective_gap(loss, reference_loss)

                record = IterationRecord(
                    iteration=k,
                    loss=loss,
                    solution_error=errors.normalized,
                    gradient_norm=grad_norm,
                    function_calls=objective.function_calls,
                    gradient_calls=objective.gradient_calls,
                )

                history.append(record)

                # Luu diem lap cuoi co du phep do hop le
                x_final = x.copy()
                last_errors = errors
                last_gap = gap

                if (
                    check_termination(history, settings)
                    is not None
                    or k == limit
                ):
                    break

                # Optimizer dung gradient va loss da tinh
                try:
                    step = optimizer.step(
                        objective,
                        x,
                        grad,
                        loss,
                    )

                finally:
                    record.function_calls = (
                        objective.function_calls
                    )

                    record.gradient_calls = (
                        objective.gradient_calls
                    )

                # Ghi thong tin buoc di tu diem x_k
                record.initial_step = step.initial_step
                record.accepted_step = step.accepted_step
                record.backtracks = step.backtracks

                if (
                    step.failure_reason is not None
                    or step.x_next is None
                ):
                    failure_reason = (
                        step.failure_reason
                        or "Optimizer khong tra ve nghiem moi."
                    )

                    break

                x = _check_vector(
                    step.x_next,
                    x.shape,
                    x.dtype,
                )

    except (
        FloatingPointError,
        OverflowError,
        ZeroDivisionError,
    ) as exc:

        failure_reason = f"{type(exc).__name__}: {exc}"

    status = classify_status(
        history,
        settings,
        failure_reason,
    )

    last = history[-1] if history else None

    return ExperimentResult(
        x_final=x_final,
        loss_final=last.loss if last else None,
        solution_error=last.solution_error if last else None,
        objective_gap=last_gap,
        gradient_norm=last.gradient_norm if last else None,
        iterations=last.iteration if last else 0,
        function_calls=objective.function_calls,
        gradient_calls=objective.gradient_calls,
        elapsed_time=0.0,
        memory_bytes=0,
        status=status,
        history=history,
        run_id=run_id,
        seed=seed,
        owner=owner,
        absolute_error=(
            last_errors.absolute
            if last_errors else None
        ),
        relative_error=(
            last_errors.relative
            if last_errors else None
        ),
        failure_reason=failure_reason,
    )


def _verify_repeat(
    first: ExperimentResult,
    other: ExperimentResult,
) -> None:
    """Kiem tra cac ket qua xac dinh giua hai luot chay."""

    fields = (
        "loss_final",
        "solution_error",
        "objective_gap",
        "gradient_norm",
        "iterations",
        "function_calls",
        "gradient_calls",
        "status",
        "history",
        "absolute_error",
        "relative_error",
        "failure_reason",
        "run_id",
        "seed",
        "owner",
    )

    if not np.array_equal(
        first.x_final,
        other.x_final,
    ) or any(
        getattr(first, field) != getattr(other, field)
        for field in fields
    ):
        raise RuntimeError(
            "Ket qua thay doi giua cac luot chay lap lai."
        )


def run_experiment(
    problem: Problem,
    optimizer: Optimizer,
    x0: Vector,
    config: Mapping,
    *,
    seed: int,
    owner_key: str,
    run_id: str,
    boundary: bool = False,
    measure_memory: bool = True,
) -> ExperimentResult:
    """Chay, do chi phi va tra ve ket qua thuc nghiem."""

    if not isinstance(measure_memory, bool):
        raise ValueError("measure_memory phai la gia tri bool.")

    runtime = config["runtime"]

    settings = StoppingConfig.from_mapping(
        config["stopping"]
    )

    limit = settings.iteration_limit(boundary)

    dtype = np.dtype(runtime["dtype"])

    if dtype not in (
        np.dtype("float32"),
        np.dtype("float64"),
    ):
        raise ValueError(
            "runtime.dtype phai la float32 hoac float64."
        )

    warmups = runtime["warmup_runs"]
    repeats = runtime["timing_repeats"]

    for value, minimum in (
        (warmups, 0),
        (repeats, 1),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < minimum
        ):
            raise ValueError(
                "So luot warmup hoac timing khong hop le."
            )

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < 0
    ):
        raise ValueError("Seed phai la so nguyen khong am.")

    if (
        not isinstance(run_id, str)
        or not run_id.strip()
        or any(c in run_id for c in ";\r\n")
    ):
        raise ValueError("run_id khong hop le.")

    owner = config["project"]["owners"][owner_key]

    if measure_memory and tracemalloc.is_tracing():
        raise RuntimeError(
            "Can tat tracemalloc truoc khi do chi phi."
        )

    x0 = _prepare_vector(x0, dtype)

    # Doi chung duoc tinh ngoai pham vi do chi phi
    x_ref = _prepare_vector(
        problem.reference_solution(),
        np.dtype("float64"),
    )

    if x_ref.shape != x0.shape:
        raise ValueError("Nghiem tham chieu sai kich thuoc.")

    reference_loss = float(
        problem.loss(_prepare_vector(x_ref, dtype))
    )

    if not math.isfinite(reference_loss):
        raise FloatingPointError(
            "Loss tham chieu khong huu han."
        )

    args = (
        problem,
        optimizer,
        x0,
        x_ref,
        reference_loss,
        settings,
        limit,
        run_id,
        seed,
        owner,
    )

    # Chay khoi dong
    for _ in range(warmups):
        _run_once(*args)

    times = []
    result = None

    # Do thoi gian
    for _ in range(repeats):
        start = perf_counter()

        current = _run_once(*args)

        times.append(perf_counter() - start)

        if result is None:
            result = current
        else:
            _verify_repeat(result, current)

    result.elapsed_time = float(median(times))

    # Do bo nho rieng de khong anh huong phep do thoi gian
    if measure_memory:
        tracemalloc.start()

        try:
            memory_result = _run_once(*args)
            _, peak = tracemalloc.get_traced_memory()

        finally:
            tracemalloc.stop()

        _verify_repeat(result, memory_result)

        result.memory_bytes = peak
    else:
        result.memory_bytes = None

    return result


def result_to_row(
    result: ExperimentResult,
    *,
    optimizer_name: str,
    problem_name: str,
    size: str,
    extra_notes: Mapping | None = None,
) -> dict:
    """Chuyen ket qua thanh mot dong CSV dung chuan."""

    notes = {
        "owner": result.owner,
        "seed": result.seed,
        "iters": result.iterations,
        "status": result.status,
        "run_id": result.run_id,
    }

    if result.failure_reason is not None:
        notes["failure_reason"] = (
            result.failure_reason
            .replace(";", ",")
            .replace("\r", " ")
            .replace("\n", " ")
        )

    if result.memory_bytes is None:
        notes["memory_measured"] = "false"

    if extra_notes:
        for key, value in sorted(extra_notes.items()):
            if (
                not isinstance(key, str)
                or not key.isidentifier()
                or key in notes
            ):
                raise ValueError(
                    "Khoa ghi chu khong hop le hoac bi trung."
                )

            notes[key] = value

    if any(
        any(c in str(value) for c in ";\r\n")
        for value in notes.values()
    ):
        raise ValueError(
            "Gia tri ghi chu chua ky tu phan cach."
        )

    return {
        "phuong_an": optimizer_name,
        "bai_toan": problem_name,
        "kich_co": size,
        "sai_so": (
            result.solution_error
            if result.solution_error is not None
            else ""
        ),
        "thoi_gian_s": result.elapsed_time,
        "bo_nho_byte": (
            result.memory_bytes
            if result.memory_bytes is not None
            else ""
        ),
        "ghi_chu": ";".join(
            f"{key}={value}"
            for key, value in notes.items()
        ),
    }


def write_results_csv(
    rows: Iterable[Mapping],
    path: str | Path,
) -> int:
    """Kiem tra va ghi de bang ket qua tu dong."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            suffix=".csv",
            delete=False,
        ) as file:

            temp_path = Path(file.name)

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_COLUMNS,
            )

            writer.writeheader()

            for row in rows:
                if set(row) != set(CSV_COLUMNS):
                    raise ValueError(
                        "Dong du lieu sai schema."
                    )

                writer.writerow(row)

        count = validate_results_csv(temp_path)

        temp_path.replace(path)

        return count

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
            