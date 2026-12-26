"""Kiem thu tieu chuan dung va phan loai quy dao."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.interfaces import IterationRecord

from src.stopping import (
    StoppingConfig,
    gradient_converged,
    log_error_slope,
    is_diverging,
    check_termination,
    classify_status,
)


@pytest.fixture
def settings():
    """Doc cau hinh dung chung cho kiem thu."""

    root = Path(__file__).resolve().parents[1]

    config = yaml.safe_load(
        (root / "config.yaml").read_text(encoding="utf-8")
    )

    return StoppingConfig.from_mapping(config["stopping"])


def make_history(errors, gradients=None):
    """Tao quy dao gia lap."""

    if gradients is None:
        gradients = np.ones(len(errors))

    assert len(errors) == len(gradients)

    return [
        IterationRecord(
            iteration=k,
            loss=1.0,
            solution_error=float(error),
            gradient_norm=float(grad),
            function_calls=k + 1,
            gradient_calls=k + 1,
        )
        for k, (error, grad) in enumerate(zip(errors, gradients))
    ]


# Kiem thu cau hinh

def test_stopping_config(settings):
    assert settings.absolute_tolerance == pytest.approx(1e-10)
    assert settings.relative_tolerance == pytest.approx(1e-6)
    assert settings.divergence_factor == pytest.approx(1e6)

    assert settings.iteration_limit() == 2000
    assert settings.iteration_limit(boundary=True) == 4000


@pytest.mark.parametrize(
    "changes",
    [
        {"absolute_tolerance": -1.0},
        {"relative_tolerance": -1.0},
        {"max_iterations": 0},
        {"boundary_max_iterations": 1000},
        {"divergence_factor": "1.0e6"},
        {"regression_window": 3},
        {"slope_tolerance": 0.0},
    ],
)
def test_invalid_config(settings, changes):
    with pytest.raises(ValueError):
        replace(settings, **changes)


# Kiem thu tieu chuan dung gradient

def test_gradient_converged(settings):
    initial_norm = 100.0

    threshold = (
        settings.absolute_tolerance
        + settings.relative_tolerance * initial_norm
    )

    assert gradient_converged(0.0, initial_norm, settings)

    assert gradient_converged(
        threshold,
        initial_norm,
        settings,
    )

    assert not gradient_converged(
        2 * threshold,
        initial_norm,
        settings,
    )

    assert gradient_converged(0.0, 0.0, settings)


@pytest.mark.parametrize(
    "value, expected_error",
    [
        (np.nan, FloatingPointError),
        (np.inf, FloatingPointError),
        (-1.0, ValueError),
    ],
)
def test_gradient_invalid(settings, value, expected_error):
    with pytest.raises(expected_error):
        gradient_converged(value, 1.0, settings)


# Kiem thu hoi quy log sai so

@pytest.mark.parametrize("q", [0.9, 1.0, 1.4])
def test_log_error_slope(q):
    k = np.arange(60)
    errors = q ** k

    result = log_error_slope(errors)

    assert result == pytest.approx(
        math.log(q),
        abs=1e-12,
    )


def test_log_error_slope_iteration_indices():
    iterations = [0, 2, 5]
    errors = [0.9 ** k for k in iterations]

    result = log_error_slope(errors, iterations)

    assert result == pytest.approx(math.log(0.9))


@pytest.mark.parametrize(
    "errors",
    [
        [],
        [1.0],
        [1.0, 0.0],
    ],
)
def test_log_error_slope_unavailable(errors):
    assert log_error_slope(errors) is None


@pytest.mark.parametrize(
    "errors, expected_error",
    [
        ([1.0, -1.0], ValueError),
        ([1.0, np.nan], FloatingPointError),
        ([1.0, np.inf], FloatingPointError),
    ],
)
def test_log_error_slope_invalid(errors, expected_error):
    with pytest.raises(expected_error):
        log_error_slope(errors)


# Kiem thu nhan dien phan ky

def test_is_diverging(settings):
    k = np.arange(60)

    history = make_history(1.4 ** k)

    assert is_diverging(history, settings)


def test_divergence_threshold_equal(settings):
    errors = np.geomspace(
        1.0,
        settings.divergence_factor,
        60,
    )

    history = make_history(errors)

    assert not is_diverging(history, settings)


def test_divergence_single_spike(settings):
    errors = np.ones(60)
    errors[-1] = 2e6

    history = make_history(errors)

    assert not is_diverging(history, settings)


# Kiem thu phan loai trang thai

K = np.arange(60)


@pytest.mark.parametrize(
    "errors, gradients, expected",
    [
        (
            [1.0, 0.1],
            [1.0, 0.0],
            "converged",
        ),
        (
            0.95 ** K,
            None,
            "contracting",
        ),
        (
            np.ones(60),
            None,
            "oscillating",
        ),
        (
            1.4 ** K,
            None,
            "diverged",
        ),
        (
            1.001 ** K,
            None,
            "unresolved",
        ),
        (
            [1.0, np.inf],
            None,
            "numerical_failure",
        ),
        (
            [1.0, 0.5, 0.25],
            None,
            "unresolved",
        ),
        (
            np.r_[np.ones(59), 2e6],
            None,
            "unresolved",
        ),
        (
            np.r_[np.ones(59), 0.0],
            None,
            "unresolved",
        ),
    ],
)
def test_classify_status(
    settings,
    errors,
    gradients,
    expected,
):
    history = make_history(errors, gradients)

    assert classify_status(history, settings) == expected


def test_classify_empty_history(settings):
    assert classify_status([], settings) == "unresolved"


def test_classify_failure_reason(settings):
    assert classify_status(
        [],
        settings,
        failure_reason="Armijo failed",
    ) == "numerical_failure"


def test_classify_previous_invalid_record(settings):
    history = make_history([1.0, 0.5, 0.25])

    history[1] = replace(
        history[1],
        loss=None,
    )

    assert classify_status(
        history,
        settings,
    ) == "numerical_failure"


# Kiem thu quyet dinh dung ngay

def test_check_termination(settings):
    k = np.arange(60)

    converged = make_history(
        [1.0, 0.1],
        [1.0, 0.0],
    )

    contracting = make_history(0.95 ** k)
    diverged = make_history(1.4 ** k)
    failed = make_history([1.0, np.nan])

    assert check_termination(
        converged,
        settings,
    ) == "converged"

    assert check_termination(
        contracting,
        settings,
    ) is None

    assert check_termination(
        diverged,
        settings,
    ) == "diverged"

    assert check_termination(
        failed,
        settings,
    ) == "numerical_failure"