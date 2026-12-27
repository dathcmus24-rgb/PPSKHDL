"""Tong hop thong ke va doi chung ghep cap theo seed."""

import csv
import math

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ..uncertainty import (
    summarize_sample,
    student_mean_interval,
    bootstrap_mean_interval,
    paired_differences,
    wilson_interval,
)


CONTEXT_COLUMNS = (
    "experiment",
    "family",
    "problem",
    "size",
    "dtype",
    "data_seed",
)


GROUP_COLUMNS = (
    *CONTEXT_COLUMNS,
    "method",
    "alpha",
    "epsilon",
)


STATUSES = (
    "converged",
    "contracting",
    "oscillating",
    "unresolved",
    "diverged",
    "numerical_failure",
)


ERROR_METRICS = {
    "solution_error",
    "budget_error",
    "absolute_error",
    "relative_error",
}


def read_trial_rows(
    path: str | Path,
) -> list[dict]:
    """Doc du lieu thuc nghiem tu CSV."""

    path = Path(path)

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    if not rows:

        raise ValueError(
            "File thuc nghiem khong co du lieu."
        )

    return rows


def _group_key(
    row: Mapping,
    columns: Sequence[str],
) -> tuple[str, ...]:
    """Tao khoa phan nhom cho mot dong du lieu."""

    return tuple(
        "" if row[column] is None
        else str(row[column])
        for column in columns
    )


def _index_by_seed(
    rows: Sequence[Mapping],
    expected_seeds: set[int],
) -> dict[int, Mapping]:
    """Lap chi muc du lieu theo seed."""

    indexed = {}

    for row in rows:

        seed = int(row["seed"])

        if seed not in expected_seeds:

            raise ValueError(
                f"Seed {seed} khong thuoc tap danh gia."
            )

        if seed in indexed:

            raise ValueError(
                f"Seed {seed} bi trung lap."
            )

        if row["status"] not in STATUSES:

            raise ValueError(
                "Trang thai thuc nghiem khong hop le."
            )

        indexed[seed] = row

    return indexed


def _metric_value(
    row: Mapping,
    metric: str,
) -> float | None:
    """Lay gia tri thong ke theo quy tac da cong bo."""

    # Sai so cua luot loi so hoc co the la sai so
    # tai diem lap hop le cuoi cung
    if (
        metric in ERROR_METRICS
        and row["status"] == "numerical_failure"
    ):
        return None

    value = row[metric]

    if value is None or value == "":

        return None

    value = float(value)

    if not math.isfinite(value):

        raise ValueError(
            f"Gia tri {metric} khong huu han."
        )

    return value


def _statistics_with_intervals(
    values: Sequence[float],
    config: Mapping,
    rng: np.random.Generator,
) -> dict:
    """Tinh thong ke mo ta va cac khoang tin cay."""

    settings = config["experiments"]["uncertainty"]

    confidence_level = settings[
        "confidence_level"
    ]

    stats = summarize_sample(values)

    stats.update({
        "student_lower": None,
        "student_upper": None,
        "bootstrap_lower": None,
        "bootstrap_upper": None,
    })

    if stats["sample_size"] >= 2:

        student_ci = student_mean_interval(
            values,
            confidence_level,
        )

        bootstrap_ci = bootstrap_mean_interval(
            values=values,
            confidence_level=confidence_level,
            n_resamples=settings[
                "bootstrap_resamples"
            ],
            rng=rng,
        )

        stats.update({
            "student_lower": student_ci.lower,
            "student_upper": student_ci.upper,
            "bootstrap_lower": bootstrap_ci.lower,
            "bootstrap_upper": bootstrap_ci.upper,
        })

    return stats


def summarize_trial_rows(
    rows: Sequence[Mapping],
    config: Mapping,
    metrics: Sequence[str] = (
        "solution_error",
        "iterations",
        "elapsed_time_s",
        "function_calls",
        "gradient_calls",
        "memory_bytes",
    ),
    *,
    experiments: Sequence[str] = (
        "E12",
        "E13",
        "E14",
        "E15",
    ),
    extra_group_columns: Sequence[str] = (),
) -> list[dict]:
    """Tong hop ket qua cua tung cau hinh thuc nghiem."""

    group_columns = (
        *GROUP_COLUMNS,
        *extra_group_columns,
    )

    if len(set(group_columns)) != len(group_columns):
        raise ValueError(
            "Cot phan nhom bi trung lap."
        )
    
    expected_seeds = set(
        config["seeds"]["initialization"]
    )

    if not expected_seeds:

        raise ValueError(
            "Tap seed danh gia rong."
        )

    confidence_level = config[
        "experiments"
    ]["uncertainty"]["confidence_level"]

    rng = np.random.default_rng(
        config["seeds"]["bootstrap"]
    )

    groups = defaultdict(list)

    for row in rows:

        # Khong su dung luot tuning de danh gia
        if row["experiment"] == "E15_tuning":

            continue

        if row["experiment"] not in experiments:
            raise ValueError(
                "Ma thuc nghiem khong hop le."
            )

        key = _group_key(
            row,
            group_columns,
        )

        groups[key].append(row)

    summaries = []

    for key in sorted(groups):

        group = groups[key]

        indexed = _index_by_seed(
            group,
            expected_seeds,
        )

        ordered_rows = [
            indexed[seed]
            for seed in sorted(indexed)
        ]

        counts = {
            status: sum(
                row["status"] == status
                for row in ordered_rows
            )
            for status in STATUSES
        }

        n_total = len(ordered_rows)

        successes = counts["converged"]

        success_ci = wilson_interval(
            successes,
            n_total,
            confidence_level,
        )

        for metric in metrics:

            values = []

            for row in ordered_rows:

                value = _metric_value(
                    row,
                    metric,
                )

                if value is not None:

                    values.append(value)

            stats = _statistics_with_intervals(
                values,
                config,
                rng,
            )

            summaries.append({
                **dict(zip(group_columns, key)),
                "metric": metric,
                "confidence_level": confidence_level,
                "n_expected": len(expected_seeds),
                "n_observed": n_total,
                "n_missing": (
                    len(expected_seeds) - n_total
                ),
                "n_excluded": (
                    n_total - len(values)
                ),
                **{
                    f"n_{status}": count
                    for status, count in counts.items()
                },
                "n_not_converged": (
                    n_total - successes
                ),
                "convergence_rate": (
                    success_ci.estimate
                ),
                "wilson_lower": success_ci.lower,
                "wilson_upper": success_ci.upper,
                **stats,
            })

    return summaries


def summarize_paired_comparison(
    rows: Sequence[Mapping],
    config: Mapping,
    metrics: Sequence[str] = (
        "solution_error",
        "budget_error",
        "elapsed_time_s",
        "iterations",
    ),
    baseline_method: str = "adam",
) -> list[dict]:
    """Tong hop hieu ghep cap giua cac thuat toan."""

    expected_seeds = set(
        config["seeds"]["initialization"]
    )

    if not expected_seeds:

        raise ValueError(
            "Tap seed danh gia rong."
        )

    confidence_level = config[
        "experiments"
    ]["uncertainty"]["confidence_level"]

    rng = np.random.default_rng(
        config["seeds"]["bootstrap"]
    )

    groups = defaultdict(
        lambda: defaultdict(list)
    )

    for row in rows:

        if row["experiment"] != "E15":

            continue

        key = _group_key(
            row,
            CONTEXT_COLUMNS,
        )

        groups[key][row["method"]].append(row)

    summaries = []

    for key in sorted(groups):

        methods = groups[key]

        if baseline_method not in methods:

            raise ValueError(
                "Thieu thuat toan doi chieu."
            )

        for method_rows in methods.values():

            parameters = {
                _group_key(
                    row,
                    ("alpha", "epsilon"),
                )
                for row in method_rows
            }

            if len(parameters) != 1:

                raise ValueError(
                    "Mot thuat toan co nhieu cau hinh."
                )

        rows_a = _index_by_seed(
            methods[baseline_method],
            expected_seeds,
        )

        for method in sorted(methods):

            if method == baseline_method:

                continue

            rows_b = _index_by_seed(
                methods[method],
                expected_seeds,
            )

            matched_seeds = sorted(
                set(rows_a) & set(rows_b)
            )

            for metric in metrics:

                values_a = {}
                values_b = {}

                for seed in matched_seeds:

                    value_a = _metric_value(
                        rows_a[seed],
                        metric,
                    )

                    value_b = _metric_value(
                        rows_b[seed],
                        metric,
                    )

                    if (
                        value_a is not None
                        and value_b is not None
                    ):

                        values_a[seed] = value_a
                        values_b[seed] = value_b

                differences = paired_differences(
                    values_a,
                    values_b,
                )

                stats = _statistics_with_intervals(
                    differences,
                    config,
                    rng,
                )

                first_a = methods[
                    baseline_method
                ][0]

                first_b = methods[method][0]

                summaries.append({
                    **dict(zip(
                        CONTEXT_COLUMNS,
                        key,
                    )),
                    "method_a": baseline_method,
                    "method_b": method,
                    "alpha_a": first_a["alpha"],
                    "alpha_b": first_b["alpha"],
                    "epsilon_a": first_a["epsilon"],
                    "epsilon_b": first_b["epsilon"],
                    "metric": metric,
                    "confidence_level": confidence_level,
                    "n_expected": len(expected_seeds),
                    "n_observed_a": len(rows_a),
                    "n_observed_b": len(rows_b),
                    "n_matched": len(matched_seeds),
                    "n_missing_pairs": (
                        len(expected_seeds)
                        - len(matched_seeds)
                    ),
                    "n_excluded_pairs": (
                        len(matched_seeds)
                        - len(differences)
                    ),
                    "n_not_converged_a": sum(
                        row["status"] != "converged"
                        for row in rows_a.values()
                    ),
                    "n_not_converged_b": sum(
                        row["status"] != "converged"
                        for row in rows_b.values()
                    ),
                    "n_numerical_failure_a": sum(
                        row["status"] == "numerical_failure"
                        for row in rows_a.values()
                    ),
                    "n_numerical_failure_b": sum(
                        row["status"] == "numerical_failure"
                        for row in rows_b.values()
                    ),
                    "paired_seeds": "|".join(
                        str(seed)
                        for seed in sorted(values_a)
                    ),
                    **stats,
                })

    return summaries
