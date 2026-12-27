"""Kiem thu phan tong hop ket qua ca nhom."""

import pytest

from src.runtime import load_config

from src.experiments.group_reporting import (
    summarize_gd_thresholds,
    standardize_trial,
)

# Kiem tra khoang nguong GD

def test_summarize_gd_thresholds():

    # Arrange

    rows = []

    for alpha, status in (
        (0.19, "contracting"),
        (0.20, "oscillating"),
        (0.21, "diverged"),
    ):

        rows.append({
            "experiment": "E1",
            "problem": "P1",
            "name": "quadratic",
            "seed": "11",
            "L": "10",
            "kappa": "10",
            "alpha": str(alpha),
            "status": status,
        })

    # Act

    result = summarize_gd_thresholds(rows)

    # Assert

    assert len(result) == 1

    assert result[0]["interval_status"] == "resolved"

    assert result[0]["alpha_minus"] == pytest.approx(0.19)

    assert result[0]["alpha_plus"] == pytest.approx(0.21)

    assert result[0]["alpha_midpoint"] == pytest.approx(0.2)

    assert result[0]["grid_half_width"] == pytest.approx(0.01)
    
    
# Kiem tra chuan hoa du lieu tv2

def test_standardize_hb_trial():

    # Arrange

    config = load_config()

    row = {
        "run_id": "E5_test",
        "experiment": "E5",
        "init_seed": "11",
        "status": "converged",
        "iterations": "10",
        "method": "heavy_ball",
        "problem_family": "P1_quadratic",
        "problem": "quadratic",
        "alpha": "0.1",
        "beta": "0.9",
        "comparison_protocol": "stability_heatmap",
        "sweep_stage": "grid",
        "measurement_mode": "phase_scan",
        "function_calls": "11",
        "gradient_calls": "11",
    }

    physical = {
        "phuong_an": "heavy_ball",
        "bai_toan": "quadratic",
        "kich_co": "d=20",
        "sai_so": "0.0001",
        "thoi_gian_s": "0.02",
        "bo_nho_byte": "",
        "ghi_chu": (
            "seed=11;iters=10;"
            "status=converged;"
            "run_id=E5_test;"
            "memory_measured=false"
        ),
    }

    # Act

    result = standardize_trial(
        row,
        "hb",
        physical,
        config,
    )

    # Assert

    assert result["family"] == "P1"

    assert result["seed"] == 11

    assert result["beta"] == "0.9"

    assert result["mode"] == "phase_scan"

    assert result["time_per_iteration_s"] == pytest.approx(
        0.002
    )

    assert result["memory_bytes"] == ""
    