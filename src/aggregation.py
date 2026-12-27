"""Tong hop du lieu va kiem tra tinh tai lap."""

import csv
from collections.abc import Iterable, Mapping
from pathlib import Path, PureWindowsPath
from typing import get_args

from .experiment import write_results_csv
from .interfaces import RunStatus
from .metrics import CSV_COLUMNS, validate_results_csv


REQUIRED_NOTES = (
    "owner",
    "seed",
    "iters",
    "status",
    "run_id",
)

VARIABLE_COLUMNS = (
    "thoi_gian_s",
    "bo_nho_byte",
)

DETERMINISTIC_COLUMNS = tuple(
    column
    for column in CSV_COLUMNS
    if column not in VARIABLE_COLUMNS
)

VALID_STATUSES = get_args(RunStatus)


def parse_notes(notes: str) -> dict[str, str]:
    """Tach thong tin ghi chu theo cap khoa va gia tri."""

    if not isinstance(notes, str) or not notes.strip():
        raise ValueError("Ghi chu khong hop le.")

    result = {}

    for item in notes.split(";"):

        key, separator, value = item.partition("=")

        key = key.strip()
        value = value.strip()

        if (
            not separator
            or not key.isidentifier()
            or not value
        ):
            raise ValueError(
                f"Ghi chu khong hop le: {item}"
            )

        if key in result:
            raise ValueError(
                f"Khoa ghi chu bi trung: {key}"
            )

        result[key] = value

    return result


def validate_relative_paths(config: Mapping) -> None:
    """Kiem tra cac duong dan trong config la tuong doi."""

    for name, value in config["paths"].items():

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Duong dan {name} khong hop le."
            )

        path = Path(value)
        windows_path = PureWindowsPath(value)

        if (
            path.is_absolute()
            or windows_path.drive
            or windows_path.root
            or ".." in path.parts
            or ".." in windows_path.parts
        ):
            raise ValueError(
                f"{name} phai la duong dan tuong doi trong du an."
            )


def merge_result_rows(
    batches: Iterable[Iterable[Mapping]],
    config: Mapping,
) -> list[dict]:
    """Hop nhat va kiem tra cac nhom ket qua."""

    valid_owners = set(
        config["project"]["owners"].values()
    )

    indexed_rows = {}

    for batch in batches:

        for row in batch:

            # Kiem tra schema chung
            if set(row) != set(CSV_COLUMNS):
                raise ValueError(
                    "Dong du lieu sai schema."
                )

            notes = parse_notes(row["ghi_chu"])

            # Kiem tra cac thong tin bat buoc
            missing = [
                key
                for key in REQUIRED_NOTES
                if key not in notes
            ]

            if missing:
                raise ValueError(
                    f"Thieu thong tin ghi chu: {missing}"
                )

            if notes["owner"] not in valid_owners:
                raise ValueError(
                    f"Owner khong hop le: {notes['owner']}"
                )

            if notes["status"] not in VALID_STATUSES:
                raise ValueError(
                    f"Trang thai khong hop le: {notes['status']}"
                )

            # Kiem tra seed va so vong lap
            for key in ("seed", "iters"):

                try:
                    number = int(notes[key])

                except ValueError as exc:
                    raise ValueError(
                        f"{key} phai la so nguyen."
                    ) from exc

                if number < 0:
                    raise ValueError(
                        f"{key} khong duoc am."
                    )

            run_id = notes["run_id"]

            # Khong cho phep trung luot chay
            if run_id in indexed_rows:
                raise ValueError(
                    f"Trung run_id: {run_id}"
                )

            indexed_rows[run_id] = dict(row)

    if not indexed_rows:
        raise ValueError(
            "Khong co du lieu de tong hop."
        )

    # Sap xep theo run_id de co thu tu xac dinh
    return [
        indexed_rows[run_id]
        for run_id in sorted(indexed_rows)
    ]


def read_results_csv(
    path: str | Path,
) -> list[dict[str, str]]:
    """Doc file CSV sau khi kiem tra schema."""

    path = Path(path)

    validate_results_csv(path)

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        return list(
            csv.DictReader(file)
        )


def write_aggregated_results(
    batches: Iterable[Iterable[Mapping]],
    config: Mapping,
    path: str | Path,
) -> int:
    """Tong hop va xuat bang ket qua chung."""

    rows = merge_result_rows(
        batches,
        config,
    )

    return write_results_csv(
        rows,
        path,
    )


def assert_reproducible(
    first_path: str | Path,
    second_path: str | Path,
    config: Mapping,
) -> int:
    """Kiem tra cac cot xac dinh cua hai lan chay."""

    first_rows = read_results_csv(first_path)
    second_rows = read_results_csv(second_path)

    # Kiem tra metadata va run_id cua tung file
    merge_result_rows([first_rows], config)
    merge_result_rows([second_rows], config)

    if len(first_rows) != len(second_rows):
        raise AssertionError(
            "Hai lan chay khac so dong du lieu."
        )

    for index, (first, second) in enumerate(
        zip(first_rows, second_rows),
        start=2,
    ):

        for column in DETERMINISTIC_COLUMNS:

            if first[column] != second[column]:
                raise AssertionError(
                    f"Dong {index}, cot {column}: "
                    f"{first[column]!r} != "
                    f"{second[column]!r}"
                )

    return len(first_rows)
