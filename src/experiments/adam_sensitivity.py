"""Thuc nghiem do nhay cua Adam."""

from collections.abc import Mapping

from ..optimizers.adam import Adam
from .adam_common import (
    ExperimentCase,
    Trial,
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
                    measurement_mode="timing",
                )

                trials.append(trial)

    return trials
