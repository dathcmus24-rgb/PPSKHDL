"""Tong hop sai so nguong GD va do tin cay cua ca nhom."""

from collections import defaultdict
from pathlib import Path

from ..aggregation import (
    parse_notes,
    read_results_csv,
)

from .precision import write_precision_csv

from .precision_threshold import (
    estimate_threshold_interval,
)

from .uncertainty_analysis import (
    read_trial_rows,
    summarize_trial_rows,
)


def summarize_gd_thresholds(
    rows: list[dict],
) -> list[dict]:
    """Tinh khoang nguong GD cho tung cau hinh P1 va seed."""

    groups = defaultdict(list)

    for row in rows:

        if row["problem"] != "P1":
            continue

        key = (
            row["experiment"],
            row["name"],
            int(row["seed"]),
            float(row["L"]),
            float(row["kappa"]),
        )

        groups[key].append((
            float(row["alpha"]),
            row["status"],
        ))

    summaries = []

    for key, samples in sorted(groups.items()):

        experiment, problem, seed, L, kappa = key

        interval = estimate_threshold_interval(
            samples,
            theoretical_alpha=2.0 / L,
        )

        summaries.append({
            "experiment": experiment,
            "problem": problem,
            "seed": seed,
            "L": L,
            "kappa": kappa,
            **interval,
        })

    return summaries


SOURCES = {
    "thresholds_gd.csv": "gd",
    "backtracking_cost.csv": "armijo",

    "hb_thresholds_raw.csv": "hb",
    "hb_stability.csv": "hb",
    "hb_convergence.csv": "hb",

    "nag_stability.csv": "nag",
    "nag_comparison.csv": "nag",
    "counterexample.csv": "nag",

    "adam_trials.csv": "adam",
    "precision.csv": "precision",
}

GROUP_COLUMNS = (
    "source",
    "protocol",
    "stage",
    "mode",
    "beta",
)


def standardize_trial(
    row: dict,
    source: str,
    physical: dict,
    config: dict,
) -> dict:
    """Chuyen dong chi tiet ve schema cua phan tich CI."""

    notes = parse_notes(physical["ghi_chu"])

    seed = int(
        row.get("seed", row.get("init_seed"))
    )

    iterations = int(notes["iters"])

    # Kiem tra du lieu chi tiet khop voi bang chung

    if (
        seed != int(notes["seed"])
        or row["status"] != notes["status"]
        or int(row["iterations"]) != iterations
    ):
        raise ValueError(
            f"Du lieu khong khop: {row['run_id']}"
        )

    experiment = row.get("experiment", "E3")

    dtype = row.get(
        "dtype",
        config["runtime"]["dtype"],
    )

    protocol = ""
    stage = ""
    mode = (
        row.get("measurement_mode")
        or notes.get("mode", "full_runner")
    )

    beta = row.get("beta", "")
    epsilon = row.get("epsilon", "")

    alpha = row.get(
        "alpha",
        row.get("initial_step"),
    )

    method = row.get(
        "method",
        physical["phuong_an"],
    )

    # Chuan hoa TV1

    if source in ("gd", "armijo"):

        family = row["problem"]
        problem = row["name"]

        protocol = (
            "threshold"
            if source == "gd"
            else "initial_step"
        )

    # Chuan hoa TV2

    elif source == "hb":

        family = row["problem_family"].split("_")[0]
        problem = row["problem"]

        protocol = row["comparison_protocol"]
        stage = row["sweep_stage"]
        mode = row["measurement_mode"]

    # Chuan hoa TV3

    elif source == "nag":

        family = row["case"].split("_")[0]
        problem = row["case"]

        protocol = row["protocol"]
        mode = row["mode"]

    # Chuan hoa TV4

    else:

        family = row["family"]
        problem = row["problem"]

        if source == "precision":

            experiment = "precision"

            protocol = (
                f"atol={row['absolute_tolerance']},"
                f"rtol={row['relative_tolerance']}"
            )

    return {
        "run_id": row["run_id"],

        "source_run_id": (
            row.get("source_run_id")
            or row["run_id"]
        ),

        "experiment": experiment,
        "family": family,
        "problem": problem,
        "size": physical["kich_co"],
        "dtype": dtype,

        "data_seed": row.get(
            "data_seed",
            config["seeds"]["data_generation"],
        ),

        "method": method,
        "alpha": alpha,
        "epsilon": epsilon,

        "source": source,
        "protocol": protocol,
        "stage": stage,
        "mode": mode,
        "beta": beta,

        "seed": seed,
        "status": notes["status"],

        "solution_error": physical["sai_so"],
        "iterations": iterations,

        "elapsed_time_s": physical["thoi_gian_s"],

        "function_calls": row.get(
            "function_calls",
            notes.get("function_calls"),
        ),

        "gradient_calls": row.get(
            "gradient_calls",
            notes.get("gradient_calls"),
        ),

        "memory_bytes": physical["bo_nho_byte"],

        "time_per_iteration_s": (
            float(physical["thoi_gian_s"]) / iterations
            if iterations > 0
            else None
        ),
    }
    
    
def collect_confidence_rows(
    output_dir: str | Path,
    config: dict,
) -> list[dict]:
    """Thu thap cac luot danh gia hop le theo giao thuc rieng."""

    out = Path(output_dir)

    index = {
        parse_notes(row["ghi_chu"])["run_id"]: row

        for row in read_results_csv(
            out / "ket_qua.csv"
        )
    }

    rows = []

    for filename, source in SOURCES.items():

        for row in read_trial_rows(out / filename):

            if source == "nag":

                protocol = row["protocol"]

                if (
                    protocol in ("tune", "fixed")
                    or protocol.endswith("_extended")
                ):
                    continue

            run_id = (
                row.get("source_run_id")
                or row["run_id"]
            )

            normalized = standardize_trial(
                row,
                source,
                index[run_id],
                config,
            )

            rows.append(normalized)

    return rows


def write_group_reports(
    output_dir: str | Path,
    config: dict,
) -> int:
    """Xuat khoang nguong va khoang tin cay tu du lieu da do."""

    out = Path(output_dir)

    # Phan tich nguong GD

    thresholds = summarize_gd_thresholds(
        read_trial_rows(
            out / "thresholds_gd.csv"
        )
    )

    write_precision_csv(
        thresholds,
        out / "gd_threshold_precision.csv",
    )

    # Chuan hoa du lieu ca nhom

    rows = collect_confidence_rows(
        out,
        config,
    )

    write_precision_csv(
        rows,
        out / "confidence_trials.csv",
    )

    # Tinh khoang tin cay

    summaries = []

    for is_scan in (True, False):

        subset = [
            row for row in rows
            if (row["mode"] == "phase_scan") == is_scan
        ]

        if not subset:
            continue

        metrics = (
            "solution_error",
            "iterations",
        )

        if not is_scan:

            metrics += (
                "elapsed_time_s",
                "time_per_iteration_s",
                "function_calls",
                "gradient_calls",
                "memory_bytes",
            )

        experiments = sorted({
            row["experiment"]
            for row in subset
        })

        summaries.extend(
            summarize_trial_rows(
                subset,
                config,
                metrics=metrics,
                experiments=experiments,
                extra_group_columns=GROUP_COLUMNS,
            )
        )

    write_precision_csv(
        summaries,
        out / "confidence_intervals.csv",
    )

    return len(summaries)
