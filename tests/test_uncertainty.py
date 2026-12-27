"""Kiem thu thong ke va khoang tin cay."""

import numpy as np
import pytest

from src.runtime import load_config

from src.uncertainty import (
    summarize_sample,
    student_mean_interval,
    bootstrap_mean_interval,
    paired_differences,
    wilson_interval,
)

from src.experiments.uncertainty_analysis import (
    read_trial_rows,
    summarize_trial_rows,
    summarize_paired_comparison,
)

from src.experiments.coverage_simulation import (
    draw_simulation_sample,
    run_coverage_simulation,
)


@pytest.fixture
def config():
    """Tao cau hinh thong ke nho de kiem thu."""

    config = load_config()

    config["seeds"]["initialization"] = [
        11, 22, 33, 44, 55,
    ]

    settings = config[
        "experiments"
    ]["uncertainty"]

    settings["bootstrap_resamples"] = 50

    settings["coverage_trials"] = 10

    settings["coverage_sample_sizes"] = [5]

    return config


@pytest.fixture
def comparison_rows():
    """Tao du lieu mau kiem thu doi chung."""

    seeds = [11, 22, 33, 44, 55]

    adam_errors = [
        0.020, 0.018, 0.030, 0.025, None
    ]

    momentum_errors = [
        0.025, 0.020, 0.027, 0.032, 0.018
    ]

    rows = []

    for method, errors in (
        ("adam", adam_errors),
        ("momentum", momentum_errors),
    ):

        for seed, error in zip(seeds, errors):

            status = (
                "numerical_failure"
                if error is None
                else "converged"
            )

            rows.append({
                "experiment": "E15",
                "family": "P1",
                "problem": "MockQuadratic",
                "method": method,
                "size": "d=2",
                "dtype": "float64",
                "data_seed": 2026,
                "seed": seed,
                "alpha": 0.01,
                "epsilon": (
                    1e-8
                    if method == "adam"
                    else None
                ),
                "solution_error": error,
                "budget_error": error,
                "elapsed_time_s": 0.01,
                "iterations": 100,
                "status": status,
            })

    return rows


# Kiem thu thong ke mo ta


def test_summarize_sample():

    sample = [1., 2., 3., 4., 5.]

    result = summarize_sample(sample)

    assert result["sample_size"] == 5

    assert result["mean"] == pytest.approx(3.0)

    assert result["std"] == pytest.approx(
        np.sqrt(2.5)
    )

    assert result["median"] == 3.0

    assert result["iqr"] == 2.0


def test_summarize_empty_sample():

    result = summarize_sample([])

    assert result["sample_size"] == 0

    assert result["mean"] is None

    assert result["std"] is None


# Kiem thu khoang Student


def test_student_mean_interval():

    sample = [1., 2., 3., 4., 5.]

    result = student_mean_interval(
        sample,
        confidence_level=0.95,
    )

    assert result.estimate == pytest.approx(3.0)

    assert result.lower == pytest.approx(
        1.036757,
        abs=1e-6,
    )

    assert result.upper == pytest.approx(
        4.963243,
        abs=1e-6,
    )


def test_student_insufficient_sample():

    with pytest.raises(ValueError):

        student_mean_interval([1.0])


# Kiem thu Bootstrap


def test_bootstrap_reproducibility():

    sample = [1., 2., 3., 4., 5.]

    result1 = bootstrap_mean_interval(
        sample,
        0.95,
        2000,
        np.random.default_rng(404),
    )

    result2 = bootstrap_mean_interval(
        sample,
        0.95,
        2000,
        np.random.default_rng(404),
    )

    assert result1 == result2

    assert result1.lower <= result1.upper


# Kiem thu hieu ghep cap


def test_paired_differences():

    values_a = {
        11: 5.0,
        22: 8.0,
        33: 4.0,
    }

    values_b = {
        33: 3.0,
        11: 2.0,
        22: 6.0,
    }

    result = paired_differences(
        values_a,
        values_b,
    )

    np.testing.assert_array_equal(
        result,
        [3.0, 2.0, 1.0],
    )


def test_paired_seed_mismatch():

    values_a = {11: 1.0}

    values_b = {22: 1.0}

    with pytest.raises(ValueError):

        paired_differences(
            values_a,
            values_b,
        )


# Kiem thu khoang Wilson


def test_wilson_full_success():

    result = wilson_interval(5, 5)

    assert result.estimate == 1.0

    assert result.upper == 1.0

    assert result.lower == pytest.approx(
        0.5655,
        abs=1e-4,
    )


def test_wilson_no_success():

    result = wilson_interval(0, 5)

    assert result.estimate == 0.0

    assert result.lower == 0.0

    assert result.upper == pytest.approx(
        0.4345,
        abs=1e-4,
    )


# Kiem thu tong hop ket qua


def test_summary_failure_accounting(
    config,
    comparison_rows,
):

    results = summarize_trial_rows(
        comparison_rows,
        config,
        metrics=(
            "solution_error",
            "elapsed_time_s",
        ),
    )

    adam_error = next(
        row for row in results
        if row["method"] == "adam"
        and row["metric"] == "solution_error"
    )

    adam_time = next(
        row for row in results
        if row["method"] == "adam"
        and row["metric"] == "elapsed_time_s"
    )

    assert adam_error["n_observed"] == 5

    assert adam_error["sample_size"] == 4

    assert adam_error["n_excluded"] == 1

    assert adam_error[
        "n_numerical_failure"
    ] == 1

    assert adam_error[
        "convergence_rate"
    ] == pytest.approx(0.8)

    assert adam_time["sample_size"] == 5


def test_summary_missing_seed(
    config,
    comparison_rows,
):

    rows = [
        row for row in comparison_rows
        if row["seed"] != 55
    ]

    results = summarize_trial_rows(
        rows,
        config,
        metrics=("solution_error",),
    )

    assert all(
        row["n_missing"] == 1
        for row in results
    )


def test_duplicate_seed_rejected(
    config,
    comparison_rows,
):

    rows = (
        comparison_rows
        + [comparison_rows[0]]
    )

    with pytest.raises(ValueError):

        summarize_trial_rows(
            rows,
            config,
            metrics=("solution_error",),
        )


def test_paired_comparison_failure_accounting(
    config,
    comparison_rows,
):

    results = summarize_paired_comparison(
        comparison_rows,
        config,
        metrics=("solution_error",),
    )

    assert len(results) == 1

    row = results[0]

    assert row["method_a"] == "adam"

    assert row["method_b"] == "momentum"

    assert row["n_matched"] == 5

    assert row["sample_size"] == 4

    assert row["n_excluded_pairs"] == 1

    assert row["mean"] == pytest.approx(
        -0.00275
    )

    assert row["paired_seeds"] == (
        "11|22|33|44"
    )


# Kiem thu mo phong do bao phu


def test_contaminated_normal_true_mean(config):

    settings = config[
        "experiments"
    ]["uncertainty"]

    sample, true_mean = draw_simulation_sample(
        "contaminated_normal",
        5,
        np.random.default_rng(303),
        settings,
    )

    expected = (
        settings["coverage_outlier_probability"]
        * settings["coverage_outlier_shift"]
    )

    assert len(sample) == 5

    assert true_mean == pytest.approx(expected)


def test_coverage_reproducibility(config):

    results1 = run_coverage_simulation(config)

    results2 = run_coverage_simulation(config)

    assert results1 == results2

    assert len(results1) == 7

    for row in results1:

        assert (
            0 <= row["empirical_coverage"] <= 1
        )

        assert (
            row["covered"] + row["not_covered"]
            == row["trials"]
        )

        assert row["mean_interval_width"] >= 0


# Kiem thu doc CSV


def test_read_trial_rows(tmp_path):

    path = tmp_path / "trials.csv"

    path.write_text(
        "method,seed,solution_error\n"
        "adam,11,0.01\n",
        encoding="utf-8",
    )

    rows = read_trial_rows(path)

    assert len(rows) == 1

    assert rows[0]["method"] == "adam"

    assert rows[0]["seed"] == "11"

    assert float(
        rows[0]["solution_error"]
    ) == pytest.approx(0.01)
    
    
def test_summary_separates_momentum_beta(
    config,
    comparison_rows,
):

    rows = []

    for beta in (0.3, 0.9):

        for row in comparison_rows:

            if row["method"] != "momentum":
                continue

            new_row = dict(row)

            new_row["experiment"] = "E4"
            new_row["beta"] = beta

            rows.append(new_row)

    summaries = summarize_trial_rows(
        rows,
        config,
        metrics=("solution_error",),
        experiments=("E4",),
        extra_group_columns=("beta",),
    )

    assert len(summaries) == 2

    assert {
        row["beta"]
        for row in summaries
    } == {"0.3", "0.9"}

    assert all(
        row["sample_size"] == 5
        for row in summaries
    )

    assert all(
        row["n_missing"] == 0
        for row in summaries
    )
    