"""Thuc nghiem do nhay cua Adam."""

from collections.abc import Mapping

from ..optimizers.adam import Adam
from .adam_common import (
    ExperimentCase,
    Trial,
    build_rotation_cases,
    run_trial,
)


def run_learning_rate_sensitivity(
    config: Mapping,
    cases: list[ExperimentCase],
) -> list[Trial]:
    """Khao sat do nhay buoc hoc cua Adam (E12)."""

    adam_cfg = config["optimizers"]["adam"]
    seeds = config["seeds"]["initialization"]

    trials = []

    for case in cases:
        for seed in seeds:

            x0 = case.initial_point(seed)

            for alpha in adam_cfg["lr_grid"]:

                optimizer = Adam.from_config(
                    adam_cfg,
                    alpha=alpha,
                )

                trial = run_trial(
                    config=config,
                    case=case,
                    method="adam",
                    optimizer=optimizer,
                    experiment="E12",
                    x0=x0,
                    seed=seed,
                    alpha=alpha,
                    epsilon=optimizer.epsilon,
                )

                trials.append(trial)

    return trials


def run_epsilon_sensitivity(
    config: Mapping,
    case: ExperimentCase,
) -> list[Trial]:
    """Khao sat anh huong cua epsilon trong Adam (E13)."""

    adam_cfg = config["optimizers"]["adam"]

    alpha = config["experiments"][
        "adam_sensitivity"
    ]["representative_alpha"]

    seeds = config["seeds"]["initialization"]

    trials = []

    for seed in seeds:

        x0 = case.initial_point(seed)

        for epsilon in adam_cfg["epsilon_grid"]:

            optimizer = Adam.from_config(
                adam_cfg,
                alpha=alpha,
                epsilon=epsilon,
            )

            trial = run_trial(
                config=config,
                case=case,
                method="adam",
                optimizer=optimizer,
                experiment="E13",
                x0=x0,
                seed=seed,
                alpha=alpha,
                epsilon=epsilon,
            )

            trials.append(trial)

    return trials


def run_rotation_comparison(config: Mapping) -> list[Trial]:
    """So sanh Adam tren hai he toa do (E14)."""

    cases = build_rotation_cases(config)

    adam_cfg = config["optimizers"]["adam"]

    alpha = config["experiments"][
        "adam_sensitivity"
    ]["representative_alpha"]

    trials = []

    for case in cases:
        for seed in config["seeds"]["initialization"]:

            optimizer = Adam.from_config(
                adam_cfg,
                alpha=alpha,
            )

            trial = run_trial(
                config=config,
                case=case,
                method="adam",
                optimizer=optimizer,
                experiment="E14",
                x0=case.initial_point(seed),
                seed=seed,
                alpha=alpha,
                epsilon=optimizer.epsilon,
            )

            trials.append(trial)

    return trials
