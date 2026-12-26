"""Kiem thu tong hop du lieu va tinh tai lap."""

import pytest

from src.runtime import load_config

from src.aggregation import (
    parse_notes,
    validate_relative_paths,
    merge_result_rows,
    read_results_csv,
    write_aggregated_results,
    assert_reproducible,
)

from src.experiments.adam_common import build_cases

from src.experiments.adam_sensitivity import (
    run_learning_rate_sensitivity,
)

from src.experiments.adam_reporting import (
    trials_to_main_rows,
)


@pytest.fixture
def config():
    """Tao cau hinh thu nho de kiem thu nhanh."""

    config = load_config()

    config["problems"]["quadratic"]["dim"] = 3
    config["problems"]["ridge"]["dim"] = 3
    config["problems"]["ridge"]["n_samples"] = 10

    config["runtime"]["dtype"] = "float64"
    config["runtime"]["warmup_runs"] = 0
    config["runtime"]["timing_repeats"] = 1

    config["stopping"]["max_iterations"] = 5

    config["seeds"]["initialization"] = [11, 22]

    config["optimizers"]["adam"]["lr_grid"] = [
        0.01,
        0.1,
    ]

    return config


def make_row(config, run_id):
    """Tao mot dong CSV mau de kiem thu."""

    owner = config["project"]["owners"]["TV4"]

    return {
        "phuong_an": "Adam",
        "bai_toan": "Quadratic",
        "kich_co": "d=3",
        "sai_so": 0.01,
        "thoi_gian_s": 0.05,
        "bo_nho_byte": 1024,
        "ghi_chu": (
            f"owner={owner};"
            "seed=11;"
            "iters=10;"
            "status=contracting;"
            f"run_id={run_id}"
        ),
    }


# Kiem thu tach ghi chu


def test_parse_notes():

    notes = "seed=11;iters=100;status=converged"

    result = parse_notes(notes)

    assert result == {
        "seed": "11",
        "iters": "100",
        "status": "converged",
    }


def test_parse_notes_duplicate_key():

    notes = "seed=11;seed=22"

    with pytest.raises(ValueError):
        parse_notes(notes)


@pytest.mark.parametrize(
    "notes",
    [
        "",
        "seed",
        "seed=",
        "=11",
    ],
)
def test_parse_notes_invalid(notes):

    with pytest.raises(ValueError):
        parse_notes(notes)


# Kiem thu duong dan


def test_relative_paths(config):

    validate_relative_paths(config)


@pytest.mark.parametrize(
    "path",
    [
        "D:/results/ket_qua.csv",
        "/home/student/ket_qua.csv",
        "../results/ket_qua.csv",
        r"C:\results\ket_qua.csv",
    ],
)
def test_invalid_paths(config, path):

    config["paths"]["main_csv"] = path

    with pytest.raises(ValueError):
        validate_relative_paths(config)


# Kiem thu tong hop du lieu


def test_merge_result_rows(config):

    first = make_row(config, "run_02")
    second = make_row(config, "run_01")

    rows = merge_result_rows(
        [[first], [second]],
        config,
    )

    assert rows == [second, first]


def test_merge_duplicate_run_id(config):

    first = make_row(config, "run_01")
    second = first.copy()

    with pytest.raises(
        ValueError,
        match="run_id",
    ):

        merge_result_rows(
            [[first], [second]],
            config,
        )


def test_merge_invalid_schema(config):

    row = make_row(config, "run_01")

    del row["sai_so"]

    with pytest.raises(ValueError):
        merge_result_rows([[row]], config)


def test_merge_missing_metadata(config):

    row = make_row(config, "run_01")

    row["ghi_chu"] = "seed=11;run_id=run_01"

    with pytest.raises(ValueError):
        merge_result_rows([[row]], config)


def test_merge_invalid_owner(config):

    row = make_row(config, "run_01")

    owner = config["project"]["owners"]["TV4"]

    row["ghi_chu"] = row["ghi_chu"].replace(
        owner,
        "Unknown",
    )

    with pytest.raises(ValueError):
        merge_result_rows([[row]], config)


def test_merge_invalid_status(config):

    row = make_row(config, "run_01")

    row["ghi_chu"] = row["ghi_chu"].replace(
        "contracting",
        "unknown",
    )

    with pytest.raises(ValueError):
        merge_result_rows([[row]], config)


def test_merge_invalid_seed(config):

    row = make_row(config, "run_01")

    row["ghi_chu"] = row["ghi_chu"].replace(
        "seed=11",
        "seed=-1",
    )

    with pytest.raises(ValueError):
        merge_result_rows([[row]], config)


# Kiem thu ghi va doc CSV


def test_write_and_read_results(config, tmp_path):

    rows = [
        make_row(config, "run_02"),
        make_row(config, "run_01"),
    ]

    path = tmp_path / "ket_qua.csv"

    count = write_aggregated_results(
        [rows],
        config,
        path,
    )

    actual = read_results_csv(path)

    assert path.exists()
    assert count == 2
    assert len(actual) == 2

    assert parse_notes(
        actual[0]["ghi_chu"]
    )["run_id"] == "run_01"


def test_write_invalid_error(config, tmp_path):

    row = make_row(config, "run_01")
    row["sai_so"] = -0.01

    path = tmp_path / "ket_qua.csv"

    with pytest.raises(ValueError):

        write_aggregated_results(
            [[row]],
            config,
            path,
        )

    assert not path.exists()


# Kiem thu tinh tai lap


def test_reproducibility_ignores_cost(
    config,
    tmp_path,
):

    first = make_row(config, "run_01")
    second = first.copy()

    second["thoi_gian_s"] = 0.07
    second["bo_nho_byte"] = 2048

    first_path = tmp_path / "first.csv"
    second_path = tmp_path / "second.csv"

    write_aggregated_results(
        [[first]],
        config,
        first_path,
    )

    write_aggregated_results(
        [[second]],
        config,
        second_path,
    )

    count = assert_reproducible(
        first_path,
        second_path,
        config,
    )

    assert count == 1


@pytest.mark.parametrize(
    "column, value",
    [
        ("phuong_an", "GD"),
        ("bai_toan", "Ridge"),
        ("kich_co", "d=5"),
        ("sai_so", 0.02),
    ],
)
def test_reproducibility_detects_changes(
    config,
    tmp_path,
    column,
    value,
):

    first = make_row(config, "run_01")
    second = first.copy()

    second[column] = value

    first_path = tmp_path / "first.csv"
    second_path = tmp_path / "second.csv"

    write_aggregated_results(
        [[first]],
        config,
        first_path,
    )

    write_aggregated_results(
        [[second]],
        config,
        second_path,
    )

    with pytest.raises(
        AssertionError,
        match=column,
    ):

        assert_reproducible(
            first_path,
            second_path,
            config,
        )


def test_reproducibility_detects_metadata_change(
    config,
    tmp_path,
):

    first = make_row(config, "run_01")
    second = first.copy()

    second["ghi_chu"] = second["ghi_chu"].replace(
        "seed=11",
        "seed=22",
    )

    first_path = tmp_path / "first.csv"
    second_path = tmp_path / "second.csv"

    write_aggregated_results(
        [[first]],
        config,
        first_path,
    )

    write_aggregated_results(
        [[second]],
        config,
        second_path,
    )

    with pytest.raises(
        AssertionError,
        match="ghi_chu",
    ):

        assert_reproducible(
            first_path,
            second_path,
            config,
        )


def test_reproducibility_different_row_count(
    config,
    tmp_path,
):

    first = make_row(config, "run_01")
    second = make_row(config, "run_02")

    first_path = tmp_path / "first.csv"
    second_path = tmp_path / "second.csv"

    write_aggregated_results(
        [[first]],
        config,
        first_path,
    )

    write_aggregated_results(
        [[first, second]],
        config,
        second_path,
    )

    with pytest.raises(AssertionError):

        assert_reproducible(
            first_path,
            second_path,
            config,
        )


# Kiem thu tich hop voi thuc nghiem that


def run_small_experiment(config, path):
    """Chay thuc nghiem Adam thu nho va ghi CSV."""

    cases = build_cases(config)

    trials = run_learning_rate_sensitivity(
        config,
        cases[:1],
    )

    rows = trials_to_main_rows(
        trials,
        config,
    )

    return write_aggregated_results(
        [rows],
        config,
        path,
    )


def test_experiment_reproducibility(
    config,
    tmp_path,
):

    first_path = tmp_path / "first.csv"
    second_path = tmp_path / "second.csv"

    first_count = run_small_experiment(
        config,
        first_path,
    )

    second_count = run_small_experiment(
        config,
        second_path,
    )

    count = assert_reproducible(
        first_path,
        second_path,
        config,
    )

    expected = (
        len(config["seeds"]["initialization"])
        * len(config["optimizers"]["adam"]["lr_grid"])
    )

    assert first_count == expected
    assert second_count == expected
    assert count == expected

    assert str(tmp_path) not in first_path.read_text(
        encoding="utf-8",
    )
    