"""Đo chi phí tính toán và ước lượng bậc độ phức tạp thực nghiệm (Tiêu chí T4).

Phụ trách chính: TV2 — Trần Tấn Đạt (24110141).

Nguyên tắc thiết kế & phân tách bộ nhớ (khớp `report/ly_thuyet_momentum.md` Mục 5.3
và `H2.5` trong `report/du_doan.md`):
- Bài toán nền: `P2 Ridge` sinh qua `generate_ridge_problem()` với cùng `(m, d)`,
  cùng dữ liệu và cùng điểm khởi tạo ghép cặp (tối thiểu 5 seed) cho cả 5 thuật toán:
  `gd`, `backtracking`, `heavy_ball`, `nesterov`, `adam`.
- Chế độ đo chuẩn `benchmark`: chạy qua `src.experiment.run_experiment(..., measure_memory=True)`
  với `warmup_runs`, `timing_repeats` và `blas_threads` đọc từ `config.yaml`.
  Tắt dừng sớm theo dung sai (`absolute_tolerance = relative_tolerance = 0.0`) và
  ghi rõ cờ `completed_fixed_iterations` cho từng lượt; không trộn lượt dừng sớm
  vào hồi quy `log-log`.
- Phân tách rõ 4 thành phần bộ nhớ, TUYỆT ĐỐI không cộng trùng:
  * `data_bytes_analytic`: kích thước mảng tĩnh `X, y` (`O(md)`), cấp phát trước runner.
  * `state_bytes_analytic`: trạng thái riêng của optimizer (`0`, `d*s`, hoặc `2d*s`).
  * `grad_workspace_bytes_analytic`: kích thước tối thiểu của vectơ phần dư
    `r = Xw - y` (`m*s`, `O(m)`).
  * `runner_peak_memory_bytes`: đỉnh bộ nhớ Python/NumPy đo trực tiếp bằng `tracemalloc`
    bên trong `run_experiment()` (có thể đã bao gồm trạng thái optimizer, workspace
    gradient, lịch sử `IterationRecord` vô hướng `O(K)` và overhead Python).
  Do `state` và `grad_workspace` có thể đã nằm trong `runner_peak_memory_bytes`, ta chỉ
  ước lượng `estimated_total_memory_bytes = data_bytes_analytic + runner_peak_memory_bytes`
  (KHÔNG phải tổng RSS toàn tiến trình vì `RidgeProblem` còn lưu Hessian/nghiệm tham chiếu).
- Vì bộ kích cỡ giữ tỷ lệ `m = 16d`, hai hồi quy theo `log(md)` và `log(d)` là hai cách
  biểu diễn tương đương (`slope_d = 2 * slope_md`, cùng `R^2`), không phải hai kiểm
  chứng độc lập.
- Mọi hàm vẽ dùng `FigureCanvasAgg`, `constrained_layout=True` và nhận `output_path`
  từ bên gọi (không khóa cứng thư mục `results/`).
"""

from __future__ import annotations

import copy
import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..experiment import result_to_row, run_experiment, write_results_csv
from ..interfaces import ExperimentResult, Optimizer
from ..optimizers.adam import Adam
from ..optimizers.backtracking import ArmijoBacktracking
from ..optimizers.gd import GradientDescent
from ..optimizers.momentum import HeavyBallMomentum
from ..optimizers.nesterov import nesterov_from_config
from ..problems.ridge import RidgeProblem, generate_ridge_problem
from .hb_stability import sample_problem_initial_point

BENCHMARK_METHODS: tuple[str, ...] = (
    "gd",
    "backtracking",
    "heavy_ball",
    "nesterov",
    "adam",
)

METHOD_LABELS: dict[str, str] = {
    "gd": "GD (α=0.5/L)",
    "backtracking": "Armijo (α₀=2/L)",
    "heavy_ball": "Heavy-ball (α=0.5/L)",
    "nesterov": "Nesterov (α=0.5/L)",
    "adam": "Adam",
}

METHOD_STYLES: dict[str, tuple[str, str]] = {
    "gd": ("#1f77b4", "o"),
    "backtracking": ("#9467bd", "s"),
    "heavy_ball": ("#ff7f0e", "^"),
    "nesterov": ("#2ca02c", "D"),
    "adam": ("#d62728", "v"),
}

SCALING_METRICS: tuple[tuple[str, float], ...] = (
    ("elapsed_time", 1.0),
    ("time_per_iteration", 1.0),
    ("runner_peak_memory_bytes", 0.5),
    ("estimated_total_memory_bytes", 1.0),
)

COMPLEXITY_CSV_COLUMNS: list[str] = [
    "run_id",
    "method",
    "owner",
    "problem",
    "m",
    "d",
    "n_elements_md",
    "feature_scale",
    "correlation",
    "reg_lambda",
    "noise_std",
    "kappa",
    "L",
    "mu",
    "alpha",
    "beta",
    "dtype",
    "data_seed",
    "init_seed",
    "warmup_runs",
    "timing_repeats",
    "blas_threads",
    "measurement_mode",
    "fixed_iterations",
    "iterations",
    "completed_fixed_iterations",
    "status",
    "elapsed_time",
    "time_per_iteration",
    "time_ratio_vs_gd",
    "function_calls",
    "gradient_calls",
    "function_calls_per_iter",
    "gradient_calls_per_iter",
    "avg_backtracks_per_iter",
    "runner_peak_memory_bytes",
    "data_bytes_analytic",
    "state_bytes_analytic",
    "grad_workspace_bytes_analytic",
    "estimated_total_memory_bytes",
    "solution_error",
    "gradient_norm",
    "failure_reason",
]

COMPLEXITY_SUMMARY_CSV_COLUMNS: list[str] = [
    "method",
    "metric",
    "n_sizes_total",
    "n_sizes_complete",
    "n_seeds_per_size",
    "all_completed_fixed_iterations",
    "slope_vs_md",
    "intercept_vs_md",
    "slope_std_err_vs_md",
    "r_squared_vs_md",
    "slope_vs_d",
    "r_squared_vs_d",
    "theoretical_slope_vs_md",
    "theoretical_slope_vs_d",
    "median_ratio_vs_gd_min_size",
    "median_ratio_vs_gd_max_size",
    "iqr_ratio_vs_gd_max_size",
]


@dataclass(frozen=True)
class MeasuredComplexityRecord:
    """Cặp bản ghi CSV chi tiết và `ExperimentResult` gốc của TV4."""

    row: dict[str, Any]
    result: ExperimentResult


def fit_loglog_scaling(
    x_values: Sequence[float] | np.ndarray,
    y_values: Sequence[float] | np.ndarray,
) -> dict[str, float | int | None]:
    """Hồi quy OLS trên thang `log-log`: `log(y) = intercept + slope * log(x)`.

    Từ chối đầu vào không 1 chiều, khác độ dài, `< 2` điểm, chứa `NaN`/`Inf`/`<= 0`,
    hoặc mọi giá trị `x` trùng nhau. `slope_std_err` chỉ tính khi `n >= 3`.
    """
    x_arr = np.asarray(x_values, dtype=np.float64)
    y_arr = np.asarray(y_values, dtype=np.float64)

    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("x_values và y_values phải là mảng một chiều.")
    if x_arr.size != y_arr.size:
        raise ValueError("x_values và y_values phải có cùng độ dài.")
    if x_arr.size < 2:
        raise ValueError("Cần ít nhất 2 điểm dữ liệu để hồi quy log-log.")
    if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(y_arr)):
        raise ValueError("x_values và y_values không được chứa NaN hoặc Inf.")
    if np.any(x_arr <= 0.0) or np.any(y_arr <= 0.0):
        raise ValueError("Mọi giá trị x và y phải dương để lấy logarit.")

    log_x = np.log(x_arr)
    log_y = np.log(y_arr)
    if float(np.ptp(log_x)) == 0.0:
        raise ValueError("Các giá trị x phải có ít nhất hai mức phân biệt.")

    x_mean = float(np.mean(log_x))
    y_mean = float(np.mean(log_y))
    dx = log_x - x_mean
    dy = log_y - y_mean
    ss_x = float(np.dot(dx, dx))
    ss_xy = float(np.dot(dx, dy))
    ss_y = float(np.dot(dy, dy))

    slope = ss_xy / ss_x
    intercept = y_mean - slope * x_mean
    residuals = log_y - (intercept + slope * log_x)
    ss_res = float(np.dot(residuals, residuals))

    r_squared = 1.0 if ss_y == 0.0 else float(1.0 - ss_res / ss_y)
    r_squared = float(min(1.0, max(0.0, r_squared)))

    n_points = int(x_arr.size)
    slope_std_err: float | None = None
    if n_points >= 3:
        variance = max(0.0, ss_res / float(n_points - 2))
        slope_std_err = float(math.sqrt(variance / ss_x))

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": r_squared,
        "slope_std_err": slope_std_err,
        "n_points": n_points,
    }


def estimate_analytic_memory_bytes(problem: RidgeProblem, method: str) -> dict[str, int]:
    """Ước lượng giải tích các thành phần bộ nhớ của `P2 Ridge` và optimizer.

    Lưu ý: `state_bytes_analytic` và `grad_workspace_bytes_analytic` là kích thước
    giải tích tối thiểu, có thể đã nằm bên trong `runner_peak_memory_bytes` do
    `tracemalloc` đo; KHÔNG cộng cả bốn đại lượng này với nhau.
    """
    itemsize = int(problem.X.dtype.itemsize)
    data_bytes = int(problem.X.nbytes + problem.y.nbytes)
    grad_workspace_bytes = int(problem.n_samples * itemsize)

    if method in ("gd", "backtracking"):
        state_vectors = 0
    elif method in ("heavy_ball", "nesterov"):
        state_vectors = 1
    elif method == "adam":
        state_vectors = 2
    else:
        raise ValueError(f"Thuật toán benchmark không hợp lệ: {method!r}.")

    state_bytes = int(state_vectors * problem.dim * itemsize)
    return {
        "data_bytes_analytic": data_bytes,
        "state_bytes_analytic": state_bytes,
        "grad_workspace_bytes_analytic": grad_workspace_bytes,
    }


def _resolve_benchmark_seeds(
    config: Mapping[str, Any],
    *,
    data_seed: int | None = None,
    init_seeds: Sequence[int] | None = None,
) -> tuple[int, list[int]]:
    """Đọc `(data_seed, init_seeds)` từ `config.yaml` mà không cần sửa file cấu hình."""
    seeds_cfg = config["seeds"]
    raw_bench = seeds_cfg.get("benchmark")

    if isinstance(raw_bench, Sequence) and not isinstance(raw_bench, (str, bytes)):
        resolved_data = int(seeds_cfg["data_generation"]) if data_seed is None else int(data_seed)
        resolved_inits = [int(s) for s in (raw_bench if init_seeds is None else init_seeds)]
    else:
        default_data = int(seeds_cfg["data_generation"]) if raw_bench is None else int(raw_bench)
        resolved_data = default_data if data_seed is None else int(data_seed)
        default_inits = seeds_cfg["initialization"]
        resolved_inits = [int(s) for s in (default_inits if init_seeds is None else init_seeds)]

    if not resolved_inits:
        raise ValueError("Danh sách init_seeds cho benchmark không được rỗng.")
    return resolved_data, resolved_inits


def _build_benchmark_optimizers(
    config: Mapping[str, Any],
    L: float,
    *,
    adam_lr_index: int = 3,
) -> list[tuple[str, str, float, float | None, Optimizer]]:
    """Khởi tạo đồng bộ 5 thuật toán từ `config.yaml` tại hằng số `L` thực tế."""
    bt_cfg = config["optimizers"]["backtracking"]
    hb_cfg = config["optimizers"]["momentum"]
    nag_cfg = config["optimizers"]["nesterov"]
    adam_cfg = config["optimizers"]["adam"]

    alpha_fixed = 0.5 / float(L)
    alpha0_bt = 2.0 / float(L)
    hb_beta = float(hb_cfg["default_beta"])
    nag_beta = float(nag_cfg["default_beta"])
    adam_alpha = float(adam_cfg["lr_grid"][int(adam_lr_index)])

    return [
        ("gd", "TV1", alpha_fixed, None, GradientDescent(alpha=alpha_fixed)),
        (
            "backtracking",
            "TV1",
            alpha0_bt,
            None,
            ArmijoBacktracking(
                alpha0=alpha0_bt,
                c=float(bt_cfg["armijo_c"]),
                tau=float(bt_cfg["shrink_factor"]),
                max_backtracks=int(bt_cfg["max_backtracks"]),
            ),
        ),
        (
            "heavy_ball",
            "TV2",
            alpha_fixed,
            hb_beta,
            HeavyBallMomentum(alpha=alpha_fixed, beta=hb_beta, name="heavy_ball"),
        ),
        (
            "nesterov",
            "TV3",
            alpha_fixed,
            nag_beta,
            nesterov_from_config(config, alpha=alpha_fixed, beta=nag_beta, name="nesterov"),
        ),
        (
            "adam",
            "TV4",
            adam_alpha,
            None,
            Adam.from_config(adam_cfg, alpha=adam_alpha),
        ),
    ]


def _make_benchmark_config(config: Mapping[str, Any], fixed_iterations: int) -> dict[str, Any]:
    """Tạo bản sao cấu hình tắt dừng sớm theo dung sai để chạy cố định `fixed_iterations`."""
    if isinstance(fixed_iterations, bool) or not isinstance(fixed_iterations, int) or fixed_iterations <= 0:
        raise ValueError(f"fixed_iterations phải là số nguyên dương, nhận được {fixed_iterations!r}.")
    cfg = copy.deepcopy(dict(config))
    cfg["stopping"]["absolute_tolerance"] = 0.0
    cfg["stopping"]["relative_tolerance"] = 0.0
    cfg["stopping"]["max_iterations"] = int(fixed_iterations)
    cfg["stopping"]["boundary_max_iterations"] = max(
        int(fixed_iterations),
        int(cfg["stopping"].get("boundary_max_iterations", fixed_iterations)),
    )
    return cfg


def _attach_time_ratios_vs_gd(rows: list[dict[str, Any]]) -> None:
    """Tính `time_ratio_vs_gd` ghép cặp chính xác theo `(m, d, init_seed)`."""
    gd_tpi: dict[tuple[int, int, int], float | None] = {}
    for row in rows:
        if row["method"] == "gd":
            key = (int(row["m"]), int(row["d"]), int(row["init_seed"]))
            tpi = row["time_per_iteration"]
            gd_tpi[key] = (
                float(tpi)
                if row["completed_fixed_iterations"] and tpi is not None and float(tpi) > 0.0
                else None
            )

    for row in rows:
        if not row["completed_fixed_iterations"]:
            row["time_ratio_vs_gd"] = None
            continue
        if row["method"] == "gd":
            row["time_ratio_vs_gd"] = 1.0
            continue
        key = (int(row["m"]), int(row["d"]), int(row["init_seed"]))
        base = gd_tpi.get(key)
        tpi = row["time_per_iteration"]
        if base is not None and base > 0.0 and tpi is not None:
            row["time_ratio_vs_gd"] = float(float(tpi) / base)
        else:
            row["time_ratio_vs_gd"] = None


def run_complexity_benchmark(
    config: Mapping[str, Any],
    *,
    sizes: Sequence[tuple[int, int]] | None = None,
    include_extended: bool = False,
    fixed_iterations: int | None = None,
    feature_scale: float = 1.0,
    correlation: float = 0.9,
    adam_lr_index: int = 3,
    data_seed: int | None = None,
    init_seeds: Sequence[int] | None = None,
) -> tuple[list[dict[str, Any]], list[MeasuredComplexityRecord]]:
    """Chạy benchmark thời gian và bộ nhớ đỉnh của 5 thuật toán trên `P2 Ridge`."""
    bench_cfg = config["experiments"]["complexity_benchmark"]
    ridge_cfg = config["problems"]["ridge"]
    q_cfg = config["problems"]["quadratic"]

    if sizes is None:
        size_list = [(int(m), int(d)) for m, d in bench_cfg["sizes_m_d"]]
        if include_extended:
            size_list.extend((int(m), int(d)) for m, d in bench_cfg.get("extended_sizes_m_d", ()))
    else:
        size_list = [(int(m), int(d)) for m, d in sizes]

    if not size_list:
        raise ValueError("Danh sách kích cỡ (m, d) cho benchmark không được rỗng.")

    n_iters = int(bench_cfg["fixed_iterations"]) if fixed_iterations is None else int(fixed_iterations)
    eff_cfg = _make_benchmark_config(config, n_iters)

    resolved_data_seed, resolved_init_seeds = _resolve_benchmark_seeds(
        config,
        data_seed=data_seed,
        init_seeds=init_seeds,
    )

    dtype_str = str(eff_cfg["runtime"]["dtype"])
    warmups = int(eff_cfg["runtime"]["warmup_runs"])
    repeats = int(eff_cfg["runtime"]["timing_repeats"])
    blas_threads = int(eff_cfg["runtime"]["blas_threads"])
    reg_lambda = float(ridge_cfg["reg_lambda"])
    noise_std = float(ridge_cfg["noise_std"])
    dom_weight = float(q_cfg.get("dominant_mode_init_weight", 0.2))

    rows: list[dict[str, Any]] = []
    records: list[MeasuredComplexityRecord] = []

    for m, d in size_list:
        problem = generate_ridge_problem(
            n_samples=m,
            dim=d,
            reg_lambda=reg_lambda,
            feature_scale=float(feature_scale),
            correlation=float(correlation),
            noise_std=noise_std,
            seed=resolved_data_seed,
            dtype=dtype_str,
        )
        L = float(problem.lipschitz_constant())
        mu = float(problem.strong_convexity())
        kappa = float(problem.condition_number())

        x0_map = {
            seed: sample_problem_initial_point(
                problem,
                seed,
                dominant_mode_weight=dom_weight,
                dtype=dtype_str,
            )
            for seed in resolved_init_seeds
        }

        for seed in resolved_init_seeds:
            optimizers = _build_benchmark_optimizers(eff_cfg, L, adam_lr_index=adam_lr_index)
            for method, owner_key, alpha, beta, optimizer in optimizers:
                run_id = (
                    f"T4_bench_{method}_m{m}_d{d}"
                    f"_s{feature_scale:g}_r{correlation:g}"
                    f"_ds{resolved_data_seed}_is{seed}"
                )
                result = run_experiment(
                    problem=problem,
                    optimizer=optimizer,
                    x0=x0_map[seed].copy(),
                    config=eff_cfg,
                    seed=seed,
                    owner_key=owner_key,
                    run_id=run_id,
                    boundary=False,
                    measure_memory=True,
                )

                iters = int(result.iterations)
                completed = bool(iters == n_iters and result.status != "numerical_failure")
                tpi = float(result.elapsed_time / iters) if iters > 0 else None
                f_per_iter = float(result.function_calls / iters) if iters > 0 else None
                g_per_iter = float(result.gradient_calls / iters) if iters > 0 else None
                total_bt = sum(int(rec.backtracks) for rec in result.history)
                avg_bt = float(total_bt / iters) if iters > 0 else None

                analytic = estimate_analytic_memory_bytes(problem, method)
                runner_peak = int(result.memory_bytes) if result.memory_bytes is not None else None
                estimated_total = (
                    int(analytic["data_bytes_analytic"] + runner_peak)
                    if runner_peak is not None
                    else None
                )

                row: dict[str, Any] = {
                    "run_id": run_id,
                    "method": method,
                    "owner": result.owner,
                    "problem": problem.name,
                    "m": int(m),
                    "d": int(d),
                    "n_elements_md": int(m * d),
                    "feature_scale": float(feature_scale),
                    "correlation": float(correlation),
                    "reg_lambda": reg_lambda,
                    "noise_std": noise_std,
                    "kappa": kappa,
                    "L": L,
                    "mu": mu,
                    "alpha": float(alpha),
                    "beta": beta,
                    "dtype": dtype_str,
                    "data_seed": resolved_data_seed,
                    "init_seed": int(seed),
                    "warmup_runs": warmups,
                    "timing_repeats": repeats,
                    "blas_threads": blas_threads,
                    "measurement_mode": "benchmark",
                    "fixed_iterations": n_iters,
                    "iterations": iters,
                    "completed_fixed_iterations": completed,
                    "status": result.status,
                    "elapsed_time": float(result.elapsed_time),
                    "time_per_iteration": tpi,
                    "time_ratio_vs_gd": None,
                    "function_calls": int(result.function_calls),
                    "gradient_calls": int(result.gradient_calls),
                    "function_calls_per_iter": f_per_iter,
                    "gradient_calls_per_iter": g_per_iter,
                    "avg_backtracks_per_iter": avg_bt,
                    "runner_peak_memory_bytes": runner_peak,
                    "data_bytes_analytic": analytic["data_bytes_analytic"],
                    "state_bytes_analytic": analytic["state_bytes_analytic"],
                    "grad_workspace_bytes_analytic": analytic["grad_workspace_bytes_analytic"],
                    "estimated_total_memory_bytes": estimated_total,
                    "solution_error": result.solution_error,
                    "gradient_norm": result.gradient_norm,
                    "failure_reason": result.failure_reason if result.failure_reason is not None else "",
                }
                rows.append(row)
                records.append(MeasuredComplexityRecord(row=row, result=result))

    _attach_time_ratios_vs_gd(rows)
    return rows, records


def _stats_summary(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "q25": None, "q75": None, "iqr": None, "std": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return {
        "median": float(np.median(arr)),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "std": float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def aggregate_complexity_by_size(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Tổng hợp trung vị và độ phân tán qua các seed tại từng `(method, m, d)`.

    Chỉ đưa các lượt `completed_fixed_iterations == True` vào các thống kê thời gian/bộ nhớ.
    """
    buckets: dict[tuple[str, int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[(str(row["method"]), int(row["m"]), int(row["d"]))].append(row)

    order_map = {m: idx for idx, m in enumerate(BENCHMARK_METHODS)}
    sorted_keys = sorted(buckets, key=lambda k: (order_map.get(k[0], 99), k[1] * k[2], k[1], k[2]))

    out: list[dict[str, Any]] = []
    for method, m, d in sorted_keys:
        group = buckets[(method, m, d)]
        completed = [r for r in group if bool(r["completed_fixed_iterations"])]

        entry: dict[str, Any] = {
            "method": method,
            "m": m,
            "d": d,
            "n_elements_md": m * d,
            "n_seeds": len(group),
            "n_completed_fixed_iterations": len(completed),
            "data_bytes_analytic": int(group[0]["data_bytes_analytic"]),
            "state_bytes_analytic": int(group[0]["state_bytes_analytic"]),
            "grad_workspace_bytes_analytic": int(group[0]["grad_workspace_bytes_analytic"]),
        }
        for col in (
            "elapsed_time",
            "time_per_iteration",
            "time_ratio_vs_gd",
            "runner_peak_memory_bytes",
            "estimated_total_memory_bytes",
            "function_calls_per_iter",
            "gradient_calls_per_iter",
            "avg_backtracks_per_iter",
        ):
            vals = [float(r[col]) for r in completed if r.get(col) is not None and math.isfinite(float(r[col]))]
            st = _stats_summary(vals)
            for k, v in st.items():
                entry[f"{col}_{k}"] = v
        out.append(entry)
    return out


def summarize_complexity_scaling(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Hồi quy `log-log` trên trung vị theo từng kích cỡ (chỉ các kích cỡ đủ vòng lặp)."""
    agg = aggregate_complexity_by_size(rows)
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in agg:
        by_method[item["method"]].append(item)

    order_map = {m: idx for idx, m in enumerate(BENCHMARK_METHODS)}
    methods = sorted(by_method, key=lambda m: (order_map.get(m, 99), m))

    summary_rows: list[dict[str, Any]] = []
    for method in methods:
        items = sorted(by_method[method], key=lambda it: (it["n_elements_md"], it["d"]))
        n_sizes_total = len(items)
        n_seeds_per_size = max((int(it["n_seeds"]) for it in items), default=0)
        all_complete = all(int(it["n_completed_fixed_iterations"]) == int(it["n_seeds"]) for it in items)

        ratio_items = [it for it in items if it.get("time_ratio_vs_gd_median") is not None]
        med_ratio_min = float(ratio_items[0]["time_ratio_vs_gd_median"]) if ratio_items else None
        med_ratio_max = float(ratio_items[-1]["time_ratio_vs_gd_median"]) if ratio_items else None
        iqr_ratio_max = (
            float(ratio_items[-1]["time_ratio_vs_gd_iqr"])
            if ratio_items and ratio_items[-1].get("time_ratio_vs_gd_iqr") is not None
            else None
        )

        for metric, theo_md in SCALING_METRICS:
            med_key = f"{metric}_median"
            usable = [
                it
                for it in items
                if int(it["n_completed_fixed_iterations"]) > 0
                and it.get(med_key) is not None
                and float(it[med_key]) > 0.0
            ]
            n_sizes_complete = len(usable)
            fit_md: dict[str, float | int | None] | None = None
            fit_d: dict[str, float | int | None] | None = None
            if n_sizes_complete >= 2:
                xs_md = [float(it["n_elements_md"]) for it in usable]
                xs_d = [float(it["d"]) for it in usable]
                ys = [float(it[med_key]) for it in usable]
                if len(set(xs_md)) >= 2:
                    fit_md = fit_loglog_scaling(xs_md, ys)
                if len(set(xs_d)) >= 2:
                    fit_d = fit_loglog_scaling(xs_d, ys)

            summary_rows.append({
                "method": method,
                "metric": metric,
                "n_sizes_total": n_sizes_total,
                "n_sizes_complete": n_sizes_complete,
                "n_seeds_per_size": n_seeds_per_size,
                "all_completed_fixed_iterations": all_complete,
                "slope_vs_md": fit_md["slope"] if fit_md else None,
                "intercept_vs_md": fit_md["intercept"] if fit_md else None,
                "slope_std_err_vs_md": fit_md["slope_std_err"] if fit_md else None,
                "r_squared_vs_md": fit_md["r_squared"] if fit_md else None,
                "slope_vs_d": fit_d["slope"] if fit_d else None,
                "r_squared_vs_d": fit_d["r_squared"] if fit_d else None,
                "theoretical_slope_vs_md": float(theo_md),
                "theoretical_slope_vs_d": float(2.0 * theo_md),
                "median_ratio_vs_gd_min_size": med_ratio_min,
                "median_ratio_vs_gd_max_size": med_ratio_max,
                "iqr_ratio_vs_gd_max_size": iqr_ratio_max,
            })

    return summary_rows


def write_complexity_csv(
    rows: Iterable[Mapping[str, Any]],
    path: str | Path,
    fieldnames: Sequence[str],
) -> int:
    """Ghi bảng CSV với thứ tự cột cố định và mã hóa UTF-8."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: ("" if row.get(col) is None else row.get(col)) for col in fieldnames})
            count += 1
    return count


def collect_complexity_ket_qua_rows(
    records: Sequence[MeasuredComplexityRecord],
) -> list[dict[str, Any]]:
    """Ánh xạ toàn bộ lượt benchmark sang chuẩn 7 cột TV4 (`bo_nho_byte` là `runner_peak`)."""
    out: list[dict[str, Any]] = []
    for rec in records:
        r = rec.row
        size_label = f"m{r['m']}_d{r['d']}"
        extra = {
            "experiment": "T4_complexity",
            "mode": "benchmark",
            "m": r["m"],
            "d": r["d"],
        }
        out.append(
            result_to_row(
                rec.result,
                optimizer_name=str(r["method"]),
                problem_name=str(r["problem"]),
                size=size_label,
                extra_notes=extra,
            )
        )
    return out


def _build_complexity_loglog_figure(
    rows: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]] | None = None,
) -> Figure:
    """Dựng Figure lưới 2×2 cho T4 (cột nhóm ở panel bộ nhớ, tuyệt đối không cột chồng)."""
    if not rows:
        raise ValueError("Không có dữ liệu rows để vẽ complexity_loglog.")

    agg = aggregate_complexity_by_size(rows)
    if summary_rows is None:
        summary_rows = summarize_complexity_scaling(rows)

    summary_map = {
        (str(s["method"]), str(s["metric"])): s
        for s in summary_rows
    }
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in agg:
        by_method[str(item["method"])].append(item)

    order_map = {m: idx for idx, m in enumerate(BENCHMARK_METHODS)}
    methods = sorted(by_method, key=lambda m: (order_map.get(m, 99), m))

    fig = Figure(figsize=(14.0, 9.6), dpi=150, constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    ax_time = axes[0, 0]
    ax_ratio = axes[0, 1]
    ax_mem = axes[1, 0]
    ax_comp = axes[1, 1]

    # Panel (a): log-log thời gian mỗi vòng (ms) theo N = md
    ref_xs: list[float] = []
    ref_ys: list[float] = []
    for method in methods:
        items = sorted(by_method[method], key=lambda it: it["n_elements_md"])
        usable = [it for it in items if it.get("time_per_iteration_median") is not None]
        if not usable:
            continue
        xs = np.array([float(it["n_elements_md"]) for it in usable], dtype=np.float64)
        ys_ms = np.array([float(it["time_per_iteration_median"]) * 1000.0 for it in usable], dtype=np.float64)
        q25_ms = np.array(
            [float(it["time_per_iteration_q25"] if it.get("time_per_iteration_q25") is not None else it["time_per_iteration_median"]) * 1000.0 for it in usable],
            dtype=np.float64,
        )
        q75_ms = np.array(
            [float(it["time_per_iteration_q75"] if it.get("time_per_iteration_q75") is not None else it["time_per_iteration_median"]) * 1000.0 for it in usable],
            dtype=np.float64,
        )
        yerr_ms = np.vstack([np.maximum(0.0, ys_ms - q25_ms), np.maximum(0.0, q75_ms - ys_ms)])
        color, marker = METHOD_STYLES.get(method, ("#333333", "o"))
        s_info = summary_map.get((method, "time_per_iteration"))
        slope_str = (
            f"p={s_info['slope_vs_md']:.2f}, R²={s_info['r_squared_vs_md']:.3f}"
            if s_info and s_info.get("slope_vs_md") is not None
            else "p=N/A"
        )
        ax_time.errorbar(
            xs,
            ys_ms,
            yerr=yerr_ms if np.any(yerr_ms > 0.0) else None,
            marker=marker,
            color=color,
            linewidth=1.7,
            capsize=3,
            label=f"{METHOD_LABELS.get(method, method)} ({slope_str})",
        )
        if method == "gd":
            ref_xs = list(xs)
            ref_ys = list(ys_ms)

    if len(ref_xs) >= 2:
        x_line = np.array([min(ref_xs), max(ref_xs)], dtype=np.float64)
        y_line = ref_ys[0] * (x_line / ref_xs[0]) ** 1.0
        ax_time.plot(x_line, y_line, linestyle="--", color="#555555", linewidth=1.3, label="Tham chiếu O(md), p=1.0")

    ax_time.set_xscale("log")
    ax_time.set_yscale("log")
    ax_time.set_xlabel("Kích thước dữ liệu N = m · d")
    ax_time.set_ylabel("Thời gian mỗi vòng trung vị (ms)")
    ax_time.set_title("(a) Độ phức tạp thời gian mỗi vòng (log-log theo md)")
    ax_time.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_time.legend(fontsize=7.3, loc="upper left")

    # Panel (b): tỷ số thời gian mỗi vòng ghép cặp so với GD
    all_sizes = sorted({(int(it["m"]), int(it["d"]), int(it["n_elements_md"])) for it in agg}, key=lambda t: t[2])
    size_pos = { (m, d): idx for idx, (m, d, _) in enumerate(all_sizes) }
    ax_ratio.axhspan(0.9, 1.1, color="#cccccc", alpha=0.35, label="Dải ±10% quanh GD")
    ax_ratio.axhline(1.0, color="#111111", linestyle="--", linewidth=1.2)
    for method in methods:
        items = sorted(by_method[method], key=lambda it: it["n_elements_md"])
        usable = [it for it in items if it.get("time_ratio_vs_gd_median") is not None]
        if not usable:
            continue
        xs = np.array([size_pos[(it["m"], it["d"])] for it in usable], dtype=np.float64)
        ys = np.array([float(it["time_ratio_vs_gd_median"]) for it in usable], dtype=np.float64)
        q25 = np.array(
            [float(it["time_ratio_vs_gd_q25"] if it.get("time_ratio_vs_gd_q25") is not None else it["time_ratio_vs_gd_median"]) for it in usable],
            dtype=np.float64,
        )
        q75 = np.array(
            [float(it["time_ratio_vs_gd_q75"] if it.get("time_ratio_vs_gd_q75") is not None else it["time_ratio_vs_gd_median"]) for it in usable],
            dtype=np.float64,
        )
        yerr_ratio = np.vstack([np.maximum(0.0, ys - q25), np.maximum(0.0, q75 - ys)])
        color, marker = METHOD_STYLES.get(method, ("#333333", "o"))
        ax_ratio.errorbar(
            xs,
            ys,
            yerr=yerr_ratio if np.any(yerr_ratio > 0.0) else None,
            marker=marker,
            color=color,
            linewidth=1.7,
            capsize=3,
            label=METHOD_LABELS.get(method, method),
        )
    ax_ratio.set_xticks(range(len(all_sizes)))
    ax_ratio.set_xticklabels([f"({m},{d})" for m, d, _ in all_sizes], fontsize=8)
    ax_ratio.set_xlabel("Kích cỡ bài toán (m, d)")
    ax_ratio.set_ylabel("Tỷ số thời gian mỗi vòng / GD (ghép cặp seed)")
    ax_ratio.set_title("(b) Chi phí tương đối so với GD (trung vị & [Q1, Q3])")
    ax_ratio.grid(True, linestyle=":", alpha=0.5)
    ax_ratio.legend(fontsize=7.3, loc="best")

    # Panel (c): log-log bộ nhớ runner peak (liền) và tổng ước lượng (nét đứt)
    mem_ref_xs: list[float] = []
    peak_ref_y: float | None = None
    total_ref_y: float | None = None
    for method in methods:
        items = sorted(by_method[method], key=lambda it: it["n_elements_md"])
        usable_p = [it for it in items if it.get("runner_peak_memory_bytes_median") is not None]
        usable_t = [it for it in items if it.get("estimated_total_memory_bytes_median") is not None]
        color, marker = METHOD_STYLES.get(method, ("#333333", "o"))
        if usable_p:
            xs_p = np.array([float(it["n_elements_md"]) for it in usable_p], dtype=np.float64)
            ys_p = np.array([float(it["runner_peak_memory_bytes_median"]) / 1024.0 for it in usable_p], dtype=np.float64)
            ax_mem.plot(xs_p, ys_p, marker=marker, color=color, linewidth=1.6, label=f"{method} (runner peak)")
            if method == "gd":
                mem_ref_xs = list(xs_p)
                peak_ref_y = float(ys_p[0])
        if usable_t:
            xs_t = np.array([float(it["n_elements_md"]) for it in usable_t], dtype=np.float64)
            ys_t = np.array([float(it["estimated_total_memory_bytes_median"]) / 1024.0 for it in usable_t], dtype=np.float64)
            ax_mem.plot(xs_t, ys_t, marker=marker, linestyle="--", color=color, alpha=0.75, linewidth=1.3, label=f"{method} (data + peak)")
            if method == "gd":
                total_ref_y = float(ys_t[0])

    if len(mem_ref_xs) >= 2:
        x_line = np.array([min(mem_ref_xs), max(mem_ref_xs)], dtype=np.float64)
        if peak_ref_y is not None:
            ax_mem.plot(
                x_line,
                peak_ref_y * (x_line / mem_ref_xs[0]) ** 0.5,
                linestyle=":",
                color="#222222",
                linewidth=1.5,
                label="Tham chiếu O(m)=O(√md)",
            )
        if total_ref_y is not None:
            ax_mem.plot(
                x_line,
                total_ref_y * (x_line / mem_ref_xs[0]) ** 1.0,
                linestyle="-.",
                color="#666666",
                linewidth=1.5,
                label="Tham chiếu O(md)",
            )

    ax_mem.set_xscale("log")
    ax_mem.set_yscale("log")
    ax_mem.set_xlabel("Kích thước dữ liệu N = m · d")
    ax_mem.set_ylabel("Bộ nhớ trung vị (KiB)")
    ax_mem.set_title("(c) Tăng trưởng bộ nhớ (nét liền: tracemalloc, đứt: data + peak)")
    ax_mem.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_mem.legend(fontsize=6.5, ncol=2, loc="upper left")

    # Panel (d): biểu đồ cột nhóm tại kích cỡ lớn nhất (tách bạch giải tích vs đo trực tiếp)
    largest_m, largest_d, _ = all_sizes[-1]
    largest_items = {
        str(it["method"]): it
        for it in agg
        if int(it["m"]) == largest_m and int(it["d"]) == largest_d
    }
    present_methods = [m for m in methods if m in largest_items]
    pos = np.arange(len(present_methods), dtype=np.float64)
    width = 0.20

    bar_specs = [
        ("state_bytes_analytic", "Trạng thái O(d) (giải tích)", "#4daf4a"),
        ("grad_workspace_bytes_analytic", "Phần dư r O(m) (giải tích)", "#377eb8"),
        ("runner_peak_memory_bytes_median", "Runner peak (tracemalloc)", "#ff7f00"),
        ("data_bytes_analytic", "Dữ liệu X, y O(md) (giải tích)", "#984ea3"),
    ]
    for b_idx, (key, label, color) in enumerate(bar_specs):
        offset = (b_idx - 1.5) * width
        xs_draw: list[float] = []
        ys_draw: list[float] = []
        for idx, m in enumerate(present_methods):
            raw_val = largest_items[m].get(key)
            val_kib = float(raw_val) / 1024.0 if raw_val is not None else 0.0
            if val_kib > 0.0:
                xs_draw.append(float(pos[idx] + offset))
                ys_draw.append(val_kib)
        if xs_draw:
            ax_comp.bar(xs_draw, ys_draw, width=width, color=color, label=label)

    ax_comp.set_yscale("log")
    ax_comp.set_xticks(pos)
    ax_comp.set_xticklabels([m for m in present_methods], fontsize=8)
    ax_comp.set_ylabel("Bộ nhớ (KiB, thang log)")
    ax_comp.set_title(f"(d) Thành phần giải tích vs đo trực tiếp tại ({largest_m}, {largest_d}) — không cộng trùng")
    ax_comp.grid(True, axis="y", which="both", linestyle=":", alpha=0.5)
    ax_comp.legend(fontsize=7.2, loc="upper left")

    fig.suptitle(
        "Tiêu chí T4: Độ phức tạp thời gian và bộ nhớ thực nghiệm trên P2 Ridge (5 thuật toán)",
        fontsize=12,
    )
    return fig


def plot_complexity_loglog(
    rows: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    *,
    summary_rows: Sequence[Mapping[str, Any]] | None = None,
) -> Path:
    """Xuất đồ thị `complexity_loglog.png` (backend Agg, không khóa cứng `results/`)."""
    fig = _build_complexity_loglog_figure(rows, summary_rows=summary_rows)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


def run_all_complexity_experiments(
    config: Mapping[str, Any],
    output_dir: str | Path,
    *,
    include_extended: bool = False,
    write_ket_qua: bool = False,
) -> dict[str, Any]:
    """Chạy trọn bộ benchmark T4, ghi CSV chi tiết, bảng hồi quy và đồ thị 2×2."""
    out_dir = Path(output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows, records = run_complexity_benchmark(config, include_extended=include_extended)
    summary_rows = summarize_complexity_scaling(rows)

    paths: dict[str, Path] = {}
    paths["complexity_csv"] = out_dir / "complexity.csv"
    write_complexity_csv(rows, paths["complexity_csv"], COMPLEXITY_CSV_COLUMNS)

    paths["complexity_summary_csv"] = out_dir / "complexity_summary.csv"
    write_complexity_csv(summary_rows, paths["complexity_summary_csv"], COMPLEXITY_SUMMARY_CSV_COLUMNS)

    paths["complexity_loglog_png"] = plot_complexity_loglog(
        rows,
        fig_dir / "complexity_loglog.png",
        summary_rows=summary_rows,
    )

    ket_qua_rows = collect_complexity_ket_qua_rows(records)
    if write_ket_qua:
        paths["ket_qua_csv"] = out_dir / "ket_qua.csv"
        write_results_csv(ket_qua_rows, paths["ket_qua_csv"])

    return {
        "paths": paths,
        "rows": rows,
        "summary_rows": summary_rows,
        "ket_qua_rows": ket_qua_rows,
        "counts": {
            "total_trials": len(rows),
            "completed_trials": sum(1 for r in rows if r["completed_fixed_iterations"]),
            "summary_rows": len(summary_rows),
        },
    }
