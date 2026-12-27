"""Kiem thu quy trinh tich hop TV4."""

from copy import deepcopy

from src.runtime import load_config

from src.aggregation import write_aggregated_results
from src.metrics import validate_results_csv

from scripts.run_all import preview_config

from src.experiments.tv4_pipeline import (
    build_all_cases,
    build_optimizer_factories,
    add_iteration_cost,
    run_tv4_pipeline,
)


def test_build_all_cases():

    # Arrange
    config = preview_config(load_config())

    # Act
    cases = build_all_cases(config)

    # Assert
    assert len(cases) == 3

    assert {
        case.family
        for case in cases
    } == {"P1", "P2", "P3"}
    
    
def test_build_optimizer_factories():

    # Arrange
    config = load_config()

    # Act
    factories = build_optimizer_factories(config)

    # Assert
    assert set(factories) == {
        "gd",
        "backtracking",
        "momentum",
        "nesterov",
    }

    assert all(
        callable(factory)
        for factory in factories.values()
    )
    
    
def test_add_iteration_cost():

    # Arrange
    rows = [
        {
            "elapsed_time_s": 4.0,
            "iterations": 20,
        },
        {
            "elapsed_time_s": 0.0,
            "iterations": 0,
        },
    ]

    # Act
    result = add_iteration_cost(rows)

    # Assert
    assert result[0]["time_per_iteration_s"] == 0.2

    assert result[1]["time_per_iteration_s"] is None

    assert "time_per_iteration_s" not in rows[0]
    
    
def test_preview_config_preserves_original():

    # Arrange
    config = load_config()

    original = deepcopy(config)

    # Act
    preview = preview_config(config)

    # Assert
    assert config == original

    assert preview["stopping"]["max_iterations"] == 20

    assert len(
        preview["seeds"]["initialization"]
    ) == 2
    
    
def test_run_tv4_pipeline(tmp_path):

    # Arrange
    config = preview_config(load_config())

    # Act
    result = run_tv4_pipeline(
        config,
        tmp_path,
    )

    path = tmp_path / "ket_qua.csv"

    count = write_aggregated_results(
        [result["ket_qua_rows"]],
        config,
        path,
    )

    # Assert
    assert count == sum(
        result["counts"].values()
    )

    assert count == 104

    assert validate_results_csv(path) == count

    expected_files = [
        "adam_trials.csv",
        "adam_tuning.csv",
        "precision.csv",
        "precision_decimal.csv",
        "logistic_reference.csv",
        "uncertainty.csv",
        "paired_comparison.csv",
        "ci_coverage.csv",
        "figures/adam_convergence.png",
        "figures/adam_sensitivity.png",
    ]

    for filename in expected_files:

        assert (
            tmp_path / filename
        ).is_file()
        