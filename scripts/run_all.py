"""Chay quy trinh thuc nghiem va tong hop ket qua."""

import argparse
import sys

from copy import deepcopy
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.runtime import load_config, configure_blas


def preview_config(config: dict) -> dict:
    """Giam kich co chi de kiem tra tich hop."""

    cfg = deepcopy(config)

    for family in (
        "quadratic",
        "ridge",
        "logistic",
    ):
        cfg["problems"][family]["dim"] = 3

    for family in ("ridge", "logistic"):
        cfg["problems"][family]["n_samples"] = 30

    cfg["runtime"]["warmup_runs"] = 0
    cfg["runtime"]["timing_repeats"] = 1

    cfg["seeds"]["initialization"] = (
        cfg["seeds"]["initialization"][:2]
    )

    cfg["stopping"]["max_iterations"] = 20

    exp = cfg["experiments"]

    exp["adam_sensitivity"]["quadratic_kappa"] = 10.0
    exp["adam_sensitivity"]["ridge_feature_scale"] = 10.0
    exp["adam_sensitivity"]["logistic_feature_scale"] = 10.0

    cfg["optimizers"]["adam"]["lr_grid"] = [
        0.001,
        0.01,
    ]

    exp["adam_comparison"]["alpha_L_grid"] = [
        0.1,
        0.5,
    ]

    exp["adam_comparison"]["tuning_iterations"] = 10

    exp["adam_comparison"]["evaluation_budget"] = 20

    exp["precision"]["decimal_steps"] = [1, 20]

    exp["uncertainty"]["bootstrap_resamples"] = 100
    exp["uncertainty"]["coverage_trials"] = 20

    return cfg
  
  
def timed_run(
    label,
    runner,
    *args,
    **kwargs,
):
    """Chay mot nhom thuc nghiem va hien thi thoi gian."""

    print(f"Starting: {label}", flush=True)

    start = perf_counter()

    result = runner(*args, **kwargs)

    elapsed = perf_counter() - start

    print(
        f"Completed: {label} ({elapsed:.2f} s)",
        flush=True,
    )

    return result


def run_team_experiments(
    config: dict,
    stage: Path,
    include_all: bool = True,
    preview: bool = False,
) -> list[list[dict]]:
    """Chay cac thuc nghiem cua bon thanh vien."""

    from src.experiments.tv4_pipeline import (
        run_tv4_pipeline,
    )

    batches = []

    if not preview:

        from src.experiments.gd_threshold import (
            run_gd_threshold,
        )

        from src.experiments.backtracking_cost import (
            run_backtracking_cost,
        )

        from src.experiments.hb_stability import (
            run_all_hb_experiments,
        )

        from src.experiments.complexity import (
            run_all_complexity_experiments,
        )

        from src.experiments.nag_stability import (
            run_all_nag_experiments,
        )

        # Chuyen duong dan TV1 sang thu muc tam

        effective = deepcopy(config)

        relative_stage = stage.relative_to(ROOT)

        effective["paths"]["results_dir"] = (
            relative_stage.as_posix()
        )

        effective["paths"]["figures_dir"] = (
            relative_stage / "figures"
        ).as_posix()

        effective["paths"]["main_csv"] = (
            relative_stage / "ket_qua.csv"
        ).as_posix()

        # TV1

        if include_all:

            gd_rows = timed_run(
                "TV1 - GD threshold",
                run_gd_threshold,
                effective,
            )

            batches.append(gd_rows)

            armijo_rows = timed_run(
                "TV1 - Armijo cost",
                run_backtracking_cost,
                effective,
            )

            batches.append(armijo_rows)

        # TV2

        hb = timed_run(
            "TV2 - Heavy Ball",
            run_all_hb_experiments,
            config,
            stage,
            write_ket_qua=False,
        )

        batches.append(hb["ket_qua_rows"])

        complexity = timed_run(
            "TV2 - Complexity benchmark",
            run_all_complexity_experiments,
            config,
            stage,
            include_extended=False,
            write_ket_qua=False,
        )

        batches.append(complexity["ket_qua_rows"])

        # TV3

        if include_all:

            nag = timed_run(
                "TV3 - Nesterov and counterexamples",
                run_all_nag_experiments,
                config,
                stage,
            )

            batches.append(nag["ket_qua_rows"])

    # TV4

    tv4 = timed_run(
        "TV4 - Adam, precision and uncertainty",
        run_tv4_pipeline,
        config,
        stage,
    )

    batches.append(tv4["ket_qua_rows"])

    return batches


def main() -> None:
    """Dieu phoi toan bo quy trinh thuc nghiem cua nhom."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config.yaml",
    )

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--preview",
        action="store_true",
    )

    modes.add_argument(
        "--available",
        action="store_true",
    )

    args = parser.parse_args()

    # Doc cau hinh va thiet lap BLAS

    config = load_config(args.config)

    configure_blas(config)

    import matplotlib

    matplotlib.use("Agg")

    from src.aggregation import (
        validate_relative_paths,
        write_aggregated_results,
    )

    from src.experiments.group_reporting import (
        write_group_reports,
    )

    validate_relative_paths(config)

    # Xac dinh thu muc ket qua

    relative_results = Path(
        config["paths"]["results_dir"]
    )

    output_dir = ROOT / relative_results

    main_csv = Path(config["paths"]["main_csv"])

    if main_csv != relative_results / "ket_qua.csv":

        raise ValueError(
            "main_csv phai nam trong results_dir."
        )

    figures_dir = Path(
        config["paths"]["figures_dir"]
    )

    if figures_dir != relative_results / "figures":

        raise ValueError(
            "figures_dir phai nam trong results_dir."
        )

    # Chon che do chay

    if args.preview:

        config = preview_config(config)

        output_dir /= "m12_preview"

    elif args.available:

        output_dir /= "m12_available"

    # Chay thuc nghiem

    start = perf_counter()

    with TemporaryDirectory(
        prefix="ppskhdl-m12-",
        dir=ROOT,
    ) as temp:

        stage = Path(temp)

        # Chay thuc nghiem cua bon thanh vien

        batches = run_team_experiments(
            config=config,
            stage=stage,
            include_all=not args.available,
            preview=args.preview,
        )

        # Tong hop du lieu chung

        count = write_aggregated_results(
            batches,
            config,
            stage / "ket_qua.csv",
        )

        # Phan tich toan nhom

        if not args.preview and not args.available:

            summary_count = timed_run(
                "Group confidence intervals",
                write_group_reports,
                stage,
                config,
            )

            print(
                f"Confidence rows: {summary_count}"
            )

        # Xuat ket qua sau khi kiem tra thanh cong

        copytree(
            stage,
            output_dir,
            dirs_exist_ok=True,
        )

    print(f"Rows: {count}")

    print(
        f"Output: {output_dir.relative_to(ROOT)}"
    )

    print(
        f"Elapsed: {perf_counter() - start:.2f} s"
    )


if __name__ == "__main__":
    main()