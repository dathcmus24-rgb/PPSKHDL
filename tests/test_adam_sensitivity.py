"""Kiem thu cac thuc nghiem do nhay Adam."""

import csv

import numpy as np
import pytest

from src.runtime import load_config

from src.optimizers.momentum import HeavyBallMomentum

from src.experiments.adam_common import (
    build_cases,
    build_rotation_cases,
)
from src.experiments.adam_sensitivity import (
    run_learning_rate_sensitivity,
    run_epsilon_sensitivity,
    run_rotation_comparison,
)
from src.experiments.adam_comparison import (
    run_optimizer_comparison,
    error_at_budget,
)
from src.experiments.adam_reporting import (
    write_trial_csv,
    trials_to_main_rows,
)


@pytest.fixture
def config():
    """Tao cau hinh nho de kiem thu nhanh."""

    config = load_config()

    config["problems"]["quadratic"]["dim"] = 3

    config["problems"]["ridge"]["dim"] = 3
    config["problems"]["ridge"]["n_samples"] = 10

    config["runtime"]["dtype"] = "float64"
    config["runtime"]["warmup_runs"] = 0
    config["runtime"]["timing_repeats"] = 1

    config["seeds"]["initialization"] = [11, 22]

    config["stopping"]["max_iterations"] = 5

    config["experiments"][
        "adam_comparison"
    ]["tuning_iterations"] = 5

    return config


@pytest.fixture
def cases(config):
    """Tao cac bai toan dung cho kiem thu."""

    return build_cases(config)


# Kiem thu bai toan


def test_build_cases(cases):

    assert len(cases) == 2

    assert cases[0].family == "P1"
    assert cases[1].family == "P2"


def test_initial_point_reproducibility(cases):

    case = cases[0]

    x1 = case.initial_point(11)
    x2 = case.initial_point(11)

    np.testing.assert_array_equal(x1, x2)


# Kiem thu do nhay buoc hoc (E12)


def test_learning_rate_trial_count(config, cases):

    expected = (
        len(cases)
        * len(config["seeds"]["initialization"])
        * len(config["optimizers"]["adam"]["lr_grid"])
    )

    trials = run_learning_rate_sensitivity(config, cases)

    assert len(trials) == expected


def test_learning_rate_unique_run_ids(config, cases):

    trials = run_learning_rate_sensitivity(config, cases[:1])

    run_ids = [
        trial.result.run_id
        for trial in trials
    ]

    assert len(set(run_ids)) == len(run_ids)


def test_learning_rate_grid(config, cases):

    trials = run_learning_rate_sensitivity(config, cases[:1])

    actual = {
        trial.alpha
        for trial in trials
    }

    expected = set(
        config["optimizers"]["adam"]["lr_grid"]
    )

    assert actual == expected


# Kiem thu do nhay epsilon (E13)


def test_epsilon_grid(config, cases):

    trials = run_epsilon_sensitivity(config, cases[0])

    actual = {
        trial.epsilon
        for trial in trials
    }

    expected = set(
        config["optimizers"]["adam"]["epsilon_grid"]
    )

    assert actual == expected


def test_epsilon_sensitivity_fixed_alpha(config, cases):

    expected = config["experiments"][
        "adam_sensitivity"
    ]["representative_alpha"]

    trials = run_epsilon_sensitivity(config, cases[0])

    assert all(
        trial.alpha == expected
        for trial in trials
    )


# Kiem thu so sanh he toa do (E14)


def test_rotation_preserves_eigenvalues(config):

    diagonal, rotated = build_rotation_cases(config)

    eigenvalues1 = np.linalg.eigvalsh(
        diagonal.problem.hessian()
    )

    eigenvalues2 = np.linalg.eigvalsh(
        rotated.problem.hessian()
    )

    np.testing.assert_allclose(
        eigenvalues1,
        eigenvalues2,
    )


def test_rotation_preserves_initial_loss(config):

    diagonal, rotated = build_rotation_cases(config)

    x0 = diagonal.initial_point(11)
    y0 = rotated.initial_point(11)

    loss1 = diagonal.problem.loss(x0)
    loss2 = rotated.problem.loss(y0)

    assert loss1 == pytest.approx(loss2)


def test_rotation_transforms_gradient(config):

    diagonal, rotated = build_rotation_cases(config)

    Q = rotated.problem.Q

    x0 = diagonal.initial_point(11)
    y0 = rotated.initial_point(11)

    grad1 = diagonal.problem.grad(x0)
    grad2 = rotated.problem.grad(y0)

    np.testing.assert_allclose(
        grad2,
        Q @ grad1,
        atol=1e-10,
    )


def test_rotation_trial_count(config):

    trials = run_rotation_comparison(config)

    expected = (
        2 * len(config["seeds"]["initialization"])
    )

    assert len(trials) == expected


# Kiem thu ngan sach va doi chung thuat toan (E15)


def test_error_at_budget(config, cases):

    trials = run_learning_rate_sensitivity(config, cases[:1])

    result = trials[0].result

    assert error_at_budget(result, 1) is None

    assert error_at_budget(
        result, 2
    ) == result.history[0].solution_error


def test_optimizer_comparison_separates_seeds(config, cases):

    factories = {
        "momentum": lambda alpha: HeavyBallMomentum(
            alpha=alpha,
            beta=config["optimizers"][
                "momentum"
            ]["default_beta"],
        ),
    }

    evaluation, tuning = run_optimizer_comparison(
        config,
        cases[:1],
        factories,
    )

    tuning_seeds = {
        trial.result.seed
        for trial in tuning
    }

    evaluation_seeds = {
        trial.result.seed
        for trial in evaluation
    }

    assert tuning_seeds == {
        config["seeds"]["step_tuning"]
    }

    assert evaluation_seeds == set(
        config["seeds"]["initialization"]
    )

    assert tuning_seeds.isdisjoint(
        evaluation_seeds
    )

    assert sum(
        trial.selected
        for trial in tuning
    ) == 2


# Kiem thu xuat du lieu


def test_write_trial_csv(
    config,
    cases,
    tmp_path,
):

    trials = run_learning_rate_sensitivity(config, cases[:1])

    path = tmp_path / "adam_sensitivity.csv"

    count = write_trial_csv(
        trials,
        config,
        path,
    )

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        rows = list(csv.DictReader(file))

    assert path.exists()
    assert count == len(trials)
    assert len(rows) == len(trials)

    assert "solution_error" in rows[0]
    assert "function_calls" in rows[0]
    assert "run_id" in rows[0]


def test_main_rows_schema(config, cases):

    trials = run_learning_rate_sensitivity(config, cases[:1])

    rows = trials_to_main_rows(
        trials,
        config,
    )

    expected = {
        "phuong_an",
        "bai_toan",
        "kich_co",
        "sai_so",
        "thoi_gian_s",
        "bo_nho_byte",
        "ghi_chu",
    }

    assert len(rows) == len(trials)

    assert all(
        set(row) == expected
        for row in rows
    )
