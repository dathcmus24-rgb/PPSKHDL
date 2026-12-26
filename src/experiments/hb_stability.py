"""Thí nghiệm E4–E7 — Bản đồ miền ổn định Heavy-ball Momentum & Hình kết quả chính.

Phụ trách chính: TV2 — Trần Tấn Đạt (24110141).

Nguyên tắc thiết kế:
- Sử dụng trực tiếp runner chung `run_experiment()` / `result_to_row()` của TV4,
  `QuadraticProblem` & `GradientDescent` của TV1, `RidgeProblem` & `HeavyBallMomentum`
  của TV2, và `LogisticProblem` của TV3.
- TÁCH BIỆT TUYỆT ĐỐI THỰC NGHIỆM VÀ LÝ THUYẾT:
  Mọi bước gán nhãn trạng thái, tổng hợp tỷ lệ theo seed, trích khoảng ngưỡng
  `extract_threshold_interval()` và chọn khoảng tinh chỉnh E4 hoàn toàn KHÔNG
  gọi `spectral_analysis.py`. Đường biên lý thuyết chỉ được gắn thêm ở bước hậu
  kiểm `attach_theoretical_comparison()` và chồng lên đồ thị để đối chiếu.
- Bảo toàn nguyên vẹn 6 trạng thái gốc (`converged`, `contracting`, `oscillating`,
  `unresolved`, `diverged`, `numerical_failure`) trong dữ liệu CSV.
- Trong E7b (`P3 Logistic`), `2(1+beta)/L_local` chỉ là mốc tuyến tính hóa cục bộ
  quanh nghiệm tham chiếu, KHÔNG phải định lý ổn định toàn cục cho hàm phi tuyến.
- Mọi hàm vẽ sử dụng `FigureCanvasAgg` và nhận `output_path` từ bên gọi (không
  khóa cứng thư mục `results/`).
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from ..experiment import result_to_row, write_results_csv
from ..interfaces import ExperimentResult, Problem, Vector
from ..optimizers.gd import GradientDescent
from ..optimizers.momentum import HeavyBallMomentum
from ..problems.logistic import LogisticProblem, logistic_from_config
from ..problems.quadratic import QuadraticProblem
from ..problems.ridge import RidgeProblem, ridge_from_config
from ..stopping import StoppingConfig, log_error_slope
from .spectral_analysis import (
    gd_stability_boundary_alpha_L,
    heavy_ball_stability_boundary_alpha_L,
    nesterov_stability_boundary_alpha_L,
    plot_hb_spectral_radius,
    polyak_optimal_params,
)

# Quy ước nhóm trạng thái thực nghiệm (không phụ thuộc lý thuyết phổ).
STABLE_STATUSES = frozenset({"converged", "contracting"})
TRANSITIONAL_STATUSES = frozenset({"oscillating", "unresolved"})
UNSTABLE_STATUSES = frozenset({"diverged", "numerical_failure"})
ALL_STATUSES = (
    "converged",
    "contracting",
    "oscillating",
    "unresolved",
    "diverged",
    "numerical_failure",
)

TRIAL_CSV_COLUMNS = [
    "run_id",
    "experiment",
    "sweep_stage",
    "comparison_protocol",
    "method",
    "problem",
    "problem_family",
    "dim",
    "kappa",
    "L",
    "mu",
    "L_global",
    "L_local",
    "L_local_over_L_global",
    "alpha",
    "alpha_L",
    "beta",
    "data_seed",
    "init_seed",
    "dtype",
    "max_iterations",
    "status",
    "hit_budget",
    "iterations",
    "converged_iterations",
    "solution_error",
    "objective_gap",
    "gradient_norm",
    "observed_contraction_factor",
    "function_calls",
    "gradient_calls",
    "elapsed_time",
    "time_per_iteration",
    "memory_bytes",
    "owner",
    "failure_reason",
]

THRESHOLD_CSV_COLUMNS = [
    "experiment",
    "problem",
    "problem_family",
    "kappa",
    "L",
    "beta",
    "sweep_stage",
    "max_iterations",
    "rule",
    "n_seeds",
    "n_grid_points",
    "alpha_L_minus",
    "alpha_L_plus",
    "midpoint",
    "half_width",
    "n_transitional_between",
    "is_monotone",
    "resolved",
    "status_note",
    "theory_alpha_L",
    "theory_in_interval",
    "relative_error",
]


@dataclass(frozen=True)
class MeasuredRecord:
    """Cặp dữ liệu gồm bản ghi CSV mở rộng và `ExperimentResult` gốc của TV4."""

    row: dict[str, Any]
    result: ExperimentResult


def _sanitize_token(value: Any) -> str:
    text = str(value).strip()
    for ch in (";", "\r", "\n", " ", "/"):
        text = text.replace(ch, "_")
    return text


def _build_run_id(*parts: Any) -> str:
    return "_".join(_sanitize_token(p) for p in parts if p is not None and str(p) != "")


def _problem_spectral_info(problem: Problem) -> tuple[float, float, float, float | None, float | None]:
    """Trích `(L, mu, kappa, L_global, L_local)` theo đúng họ bài toán."""
    if isinstance(problem, QuadraticProblem):
        L = float(problem.lipschitz_constant())
        mu = float(problem.mu_val)
        kappa = float(problem.condition_number())
        return L, mu, kappa, L, L
    if isinstance(problem, RidgeProblem):
        L = float(problem.lipschitz_constant())
        mu = float(problem.strong_convexity())
        kappa = float(problem.condition_number())
        return L, mu, kappa, L, L
    if isinstance(problem, LogisticProblem):
        L_global = float(problem.lipschitz_constant())
        local_eigs = problem.local_eigenvalues()
        mu_local = float(local_eigs[0])
        L_local = float(local_eigs[-1])
        kappa_local = float(L_local / mu_local)
        return L_global, mu_local, kappa_local, L_global, L_local
    L = float(problem.lipschitz_constant())
    kappa = float(problem.condition_number())
    mu = float(L / kappa) if kappa > 0.0 else float("nan")
    return L, mu, kappa, None, None


def sample_problem_initial_point(
    problem: Problem,
    init_seed: int,
    *,
    dominant_mode_weight: float = 0.2,
    initial_radius: float = 1.0,
    dtype: str | np.dtype[Any] = "float64",
) -> Vector:
    """Sinh điểm khởi tạo tất định có thành phần dọc mode `lambda_max` và kiểm soát độ lớn."""
    np_dtype = np.dtype(dtype)
    if isinstance(problem, QuadraticProblem):
        return problem.sample_initial_point(
            int(init_seed),
            dominant_mode_weight=float(dominant_mode_weight),
        ).astype(np_dtype, copy=False)

    w_ref = np.asarray(problem.reference_solution(), dtype=np.float64)
    hess = np.asarray(problem.hessian(w_ref), dtype=np.float64)
    _, eigvecs = np.linalg.eigh(0.5 * (hess + hess.T))
    v_max = eigvecs[:, -1]

    rng = np.random.default_rng(int(init_seed))
    z = rng.standard_normal(w_ref.size)
    z_perp = z - np.dot(z, v_max) * v_max
    perp_norm = float(np.linalg.norm(z_perp))
    if perp_norm > 0.0:
        z_perp = z_perp / perp_norm

    weight = float(np.clip(dominant_mode_weight, -0.99, 0.99))
    perp_scale = math.sqrt(max(0.0, 1.0 - weight * weight))
    direction = perp_scale * z_perp + weight * v_max
    direction = direction / float(np.linalg.norm(direction))

    x0 = w_ref + float(initial_radius) * direction
    return x0.astype(np_dtype)


def _compute_observed_contraction_factor(
    result: ExperimentResult,
    regression_window: int,
) -> float | None:
    """Ước lượng hệ số co quan sát `exp(slope)` từ lịch sử sai số dương ở cửa sổ cuối."""
    valid_errors: list[float] = []
    valid_iters: list[int] = []
    for rec in result.history:
        err = rec.solution_error
        if err is not None and math.isfinite(err) and err > 0.0:
            valid_errors.append(float(err))
            valid_iters.append(int(rec.iteration))
    if len(valid_errors) < 4:
        return None
    window = max(4, int(regression_window))
    slope = log_error_slope(valid_errors[-window:], valid_iters[-window:])
    if slope is None or not math.isfinite(slope):
        return None
    try:
        factor = math.exp(slope)
    except OverflowError:
        return None
    return factor if math.isfinite(factor) else None


def _build_quadratic_problem(config: Mapping[str, Any], kappa: float, *, L: float | None = None) -> QuadraticProblem:
    q_cfg = config["problems"]["quadratic"]
    data_seed = int(config["seeds"]["data_generation"])
    dtype_str = str(config["runtime"]["dtype"])
    return QuadraticProblem(
        dim=int(q_cfg["dim"]),
        L=float(q_cfg["default_L"] if L is None else L),
        kappa=float(kappa),
        rotation=str(q_cfg["rotations"][0]),
        seed=data_seed,
        dtype=dtype_str,
    )


def _execute_trial(
    *,
    problem: Problem,
    problem_family: str,
    optimizer: HeavyBallMomentum | GradientDescent,
    x0: Vector,
    config: Mapping[str, Any],
    experiment: str,
    sweep_stage: str,
    comparison_protocol: str,
    method: str,
    alpha: float,
    alpha_L: float,
    beta: float,
    data_seed: int,
    init_seed: int,
    owner_key: str,
    run_id: str,
    boundary: bool = False,
) -> MeasuredRecord:
    """Chạy một lượt đo qua `src.experiment.run_experiment()` của TV4."""
    from ..experiment import run_experiment

    stopping_cfg = StoppingConfig.from_mapping(config["stopping"])
    max_iters = int(stopping_cfg.iteration_limit(boundary=boundary))
    dtype_str = str(config["runtime"]["dtype"])

    result = run_experiment(
        problem=problem,
        optimizer=optimizer,
        x0=x0.copy(),
        config=config,
        seed=int(init_seed),
        owner_key=owner_key,
        run_id=run_id,
        boundary=boundary,
    )

    L, mu, kappa, L_global, L_local = _problem_spectral_info(problem)
    L_ratio = (
        float(L_local / L_global)
        if (L_global is not None and L_local is not None and L_global > 0.0)
        else None
    )
    time_per_iter = (
        float(result.elapsed_time / result.iterations)
        if result.iterations > 0
        else None
    )
    hit_budget = bool(result.iterations >= max_iters and result.status != "converged")
    converged_iters = int(result.iterations) if result.status == "converged" else None
    contraction_factor = _compute_observed_contraction_factor(
        result,
        stopping_cfg.regression_window,
    )

    row: dict[str, Any] = {
        "run_id": run_id,
        "experiment": experiment,
        "sweep_stage": sweep_stage,
        "comparison_protocol": comparison_protocol,
        "method": method,
        "problem": problem.name,
        "problem_family": problem_family,
        "dim": int(x0.size),
        "kappa": float(kappa),
        "L": float(L),
        "mu": float(mu),
        "L_global": L_global,
        "L_local": L_local,
        "L_local_over_L_global": L_ratio,
        "alpha": float(alpha),
        "alpha_L": float(alpha_L),
        "beta": float(beta),
        "data_seed": int(data_seed),
        "init_seed": int(init_seed),
        "dtype": dtype_str,
        "max_iterations": max_iters,
        "status": result.status,
        "hit_budget": hit_budget,
        "iterations": int(result.iterations),
        "converged_iterations": converged_iters,
        "solution_error": result.solution_error,
        "objective_gap": result.objective_gap,
        "gradient_norm": result.gradient_norm,
        "observed_contraction_factor": contraction_factor,
        "function_calls": int(result.function_calls),
        "gradient_calls": int(result.gradient_calls),
        "elapsed_time": float(result.elapsed_time),
        "time_per_iteration": time_per_iter,
        "memory_bytes": int(result.memory_bytes),
        "owner": result.owner,
        "failure_reason": result.failure_reason if result.failure_reason is not None else "",
    }
    return MeasuredRecord(row=row, result=result)


def summarize_alpha_L_point(statuses: Sequence[str]) -> dict[str, Any]:
    """Tổng hợp số lượng và tỷ lệ 6 trạng thái cùng 2 quy ước đối xứng theo `N` động."""
    n_total = len(statuses)
    if n_total == 0:
        raise ValueError("Danh sách trạng thái tại một điểm lưới không được rỗng.")

    counts = {s: 0 for s in ALL_STATUSES}
    for status in statuses:
        if status not in counts:
            raise ValueError(f"Trạng thái không hợp lệ: {status!r}.")
        counts[status] += 1

    n_S = counts["converged"] + counts["contracting"]
    n_U = counts["oscillating"] + counts["unresolved"]
    n_D = counts["diverged"] + counts["numerical_failure"]

    maj_req = (n_total // 2) + 1
    if n_S >= maj_req:
        majority_class = "stable"
    elif n_D >= maj_req:
        majority_class = "unstable"
    else:
        majority_class = "transitional"

    if n_S == n_total:
        unanimous_class = "stable"
    elif n_D == n_total:
        unanimous_class = "unstable"
    else:
        unanimous_class = "transitional"

    return {
        "n_total": n_total,
        "n_S": n_S,
        "n_U": n_U,
        "n_D": n_D,
        "n_converged": counts["converged"],
        "n_contracting": counts["contracting"],
        "n_oscillating": counts["oscillating"],
        "n_unresolved": counts["unresolved"],
        "n_diverged": counts["diverged"],
        "n_numerical_failure": counts["numerical_failure"],
        "stable_rate": n_S / n_total,
        "converged_rate": counts["converged"] / n_total,
        "contracting_rate": counts["contracting"] / n_total,
        "transitional_rate": n_U / n_total,
        "unstable_rate": n_D / n_total,
        "majority_class": majority_class,
        "unanimous_class": unanimous_class,
    }


def _extract_single_rule_bracket(
    points: Sequence[dict[str, Any]],
    rule: str,
) -> dict[str, Any]:
    """Trích khoảng chuyển pha thực nghiệm cho một quy ước (`majority` hoặc `unanimous`).

    Lưu ý: `half_width = (alpha_plus - alpha_minus) / 2` chỉ là nửa độ rộng khoảng
    ngưỡng quan sát được, KHÔNG phải khoảng tin cậy thống kê hay cận sai số tuyệt đối.
    """
    class_key = f"{rule}_class"
    stable_vals = [float(p["alpha_L"]) for p in points if p[class_key] == "stable"]
    unstable_vals = [float(p["alpha_L"]) for p in points if p[class_key] == "unstable"]

    if not stable_vals and not unstable_vals:
        return {
            "rule": rule,
            "n_grid_points": len(points),
            "alpha_L_minus": None,
            "alpha_L_plus": None,
            "midpoint": None,
            "half_width": None,
            "n_transitional_between": len(points),
            "is_monotone": True,
            "resolved": False,
            "status_note": "all_unresolved",
        }

    if not unstable_vals:
        return {
            "rule": rule,
            "n_grid_points": len(points),
            "alpha_L_minus": max(stable_vals),
            "alpha_L_plus": None,
            "midpoint": None,
            "half_width": None,
            "n_transitional_between": 0,
            "is_monotone": True,
            "resolved": False,
            "status_note": "no_unstable_upper_bound",
        }

    if not stable_vals:
        return {
            "rule": rule,
            "n_grid_points": len(points),
            "alpha_L_minus": None,
            "alpha_L_plus": min(unstable_vals),
            "midpoint": None,
            "half_width": None,
            "n_transitional_between": 0,
            "is_monotone": True,
            "resolved": False,
            "status_note": "no_stable_lower_bound",
        }

    max_stable = max(stable_vals)
    min_unstable = min(unstable_vals)
    if max_stable > min_unstable:
        stable_below = [v for v in stable_vals if v < min_unstable]
        alpha_minus = max(stable_below) if stable_below else None
        n_between = (
            sum(
                1
                for p in points
                if alpha_minus < float(p["alpha_L"]) < min_unstable
                and p[class_key] == "transitional"
            )
            if alpha_minus is not None
            else 0
        )
        return {
            "rule": rule,
            "n_grid_points": len(points),
            "alpha_L_minus": alpha_minus,
            "alpha_L_plus": min_unstable,
            "midpoint": None,
            "half_width": None,
            "n_transitional_between": n_between,
            "is_monotone": False,
            "resolved": False,
            "status_note": "non_monotone_transition",
        }

    n_between = sum(
        1
        for p in points
        if max_stable < float(p["alpha_L"]) < min_unstable
        and p[class_key] == "transitional"
    )
    midpoint = 0.5 * (max_stable + min_unstable)
    half_width = 0.5 * (min_unstable - max_stable)
    note = "clear_boundary" if n_between == 0 else "unresolved_band"
    return {
        "rule": rule,
        "n_grid_points": len(points),
        "alpha_L_minus": max_stable,
        "alpha_L_plus": min_unstable,
        "midpoint": midpoint,
        "half_width": half_width,
        "n_transitional_between": n_between,
        "is_monotone": True,
        "resolved": True,
        "status_note": note,
    }


def extract_threshold_interval(
    alpha_L_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Trích khoảng ngưỡng thực nghiệm cho một mức `beta` (HOÀN TOÀN độc lập lý thuyết).

    `alpha_L_records`: dãy bản ghi có khóa `alpha_L` và `status`. Trả về dict gồm
    `points` (từng mốc đã tổng hợp), `n_seeds`, `majority` và `unanimous`.
    """
    if not alpha_L_records:
        raise ValueError("alpha_L_records không được rỗng.")

    grouped: dict[float, list[str]] = defaultdict(list)
    for rec in alpha_L_records:
        grouped[float(rec["alpha_L"])].append(str(rec["status"]))

    points: list[dict[str, Any]] = []
    for alpha_L in sorted(grouped):
        summary = summarize_alpha_L_point(grouped[alpha_L])
        summary["alpha_L"] = alpha_L
        points.append(summary)

    seed_counts = {p["n_total"] for p in points}
    n_seeds = max(seed_counts)
    return {
        "n_seeds": n_seeds,
        "points": points,
        "majority": _extract_single_rule_bracket(points, "majority"),
        "unanimous": _extract_single_rule_bracket(points, "unanimous"),
    }


def attach_theoretical_comparison(
    bracket_row: Mapping[str, Any],
    beta: float,
) -> dict[str, Any]:
    """Hậu kiểm đối chiếu khoảng ngưỡng thực nghiệm với đường biên lý thuyết `2*(1 + beta)`.

    Chỉ được gọi SAU KHI `extract_threshold_interval()` đã hoàn thành độc lập.
    """
    out = dict(bracket_row)
    theory = float(heavy_ball_stability_boundary_alpha_L(float(beta)))
    out["theory_alpha_L"] = theory

    a_minus = out.get("alpha_L_minus")
    a_plus = out.get("alpha_L_plus")
    midpoint = out.get("midpoint")

    if a_minus is not None and a_plus is not None:
        out["theory_in_interval"] = bool(float(a_minus) <= theory <= float(a_plus))
    else:
        out["theory_in_interval"] = None

    if out.get("resolved") and midpoint is not None and theory > 0.0:
        out["relative_error"] = abs(float(midpoint) - theory) / theory
    else:
        out["relative_error"] = None

    return out


def _get_cached_init_points(
    problem: Problem,
    init_seeds: Sequence[int],
    dominant_mode_weight: float,
    dtype_str: str,
) -> dict[int, Vector]:
    return {
        int(seed): sample_problem_initial_point(
            problem,
            int(seed),
            dominant_mode_weight=dominant_mode_weight,
            dtype=dtype_str,
        )
        for seed in init_seeds
    }


def run_e4_beta_thresholds(
    config: Mapping[str, Any],
    *,
    coarse_alpha_L_values: Sequence[float] | None = None,
    refined_points: int = 9,
    beta_grid: Sequence[float] | None = None,
    quadratic_kappas: Sequence[float] | None = None,
    ridge_configs: Sequence[tuple[float, float]] | None = None,
    init_seeds: Sequence[int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[MeasuredRecord]]:
    """E4 — Quét hai tầng (`coarse` và `refined`) độc lập để trích ngưỡng theo `beta`.

    Không trộn trạng thái giữa tầng thô (`max_iterations`) và tầng tinh chỉnh
    (`boundary_max_iterations`). Không sử dụng biên lý thuyết để chọn khoảng tinh chỉnh.
    """
    hb_cfg = config["optimizers"]["momentum"]
    q_cfg = config["problems"]["quadratic"]
    data_seed = int(config["seeds"]["data_generation"])
    dtype_str = str(config["runtime"]["dtype"])
    dom_weight = float(q_cfg.get("dominant_mode_init_weight", 0.2))
    stopping_cfg = StoppingConfig.from_mapping(config["stopping"])

    seeds = [int(s) for s in (config["seeds"]["initialization"] if init_seeds is None else init_seeds)]
    betas = [float(b) for b in (hb_cfg["beta_grid"] if beta_grid is None else beta_grid)]

    if coarse_alpha_L_values is None:
        coarse_vals = np.linspace(
            float(hb_cfg["heatmap_alpha_L_min"]),
            float(hb_cfg["heatmap_alpha_L_max"]),
            int(hb_cfg["heatmap_alpha_L_points"]),
        )
    else:
        coarse_vals = np.asarray(coarse_alpha_L_values, dtype=np.float64)

    q_kappas = (
        [float(k) for k in hb_cfg["heatmap_kappas"]]
        if quadratic_kappas is None
        else [float(k) for k in quadratic_kappas]
    )
    r_configs = (
        [(1.0, 0.9)]
        if ridge_configs is None
        else [(float(s), float(r)) for s, r in ridge_configs]
    )

    problems: list[tuple[str, str, Problem]] = []
    for kappa in q_kappas:
        problems.append(("P1_quadratic", f"p1_k{kappa:g}", _build_quadratic_problem(config, kappa)))
    for scale, rho in r_configs:
        problems.append(
            (
                "P2_ridge",
                f"p2_s{scale:g}_r{rho:g}",
                ridge_from_config(config, feature_scale=scale, correlation=rho),
            )
        )

    raw_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    records: list[MeasuredRecord] = []

    for family, tag, problem in problems:
        L, _, kappa, _, _ = _problem_spectral_info(problem)
        x0_map = _get_cached_init_points(problem, seeds, dom_weight, dtype_str)

        for beta in betas:
            # Tầng 1: quét thô với ngân sách mặc định (boundary=False)
            coarse_records: list[dict[str, Any]] = []
            for alpha_L in coarse_vals:
                alpha_L_f = float(alpha_L)
                alpha = alpha_L_f / L
                for seed in seeds:
                    run_id = _build_run_id("E4", "coarse", "hb", tag, f"b{beta:g}", f"aL{alpha_L_f:.6g}", f"ds{data_seed}", f"is{seed}")
                    opt = HeavyBallMomentum(alpha=alpha, beta=beta)
                    rec = _execute_trial(
                        problem=problem,
                        problem_family=family,
                        optimizer=opt,
                        x0=x0_map[seed],
                        config=config,
                        experiment="E4",
                        sweep_stage="coarse",
                        comparison_protocol="threshold_sweep",
                        method="heavy_ball",
                        alpha=alpha,
                        alpha_L=alpha_L_f,
                        beta=beta,
                        data_seed=data_seed,
                        init_seed=seed,
                        owner_key="TV2",
                        run_id=run_id,
                        boundary=False,
                    )
                    records.append(rec)
                    raw_rows.append(rec.row)
                    coarse_records.append(rec.row)

            coarse_summary = extract_threshold_interval(coarse_records)
            for rule_name in ("majority", "unanimous"):
                base_row = {
                    "experiment": "E4",
                    "problem": problem.name,
                    "problem_family": family,
                    "kappa": float(kappa),
                    "L": float(L),
                    "beta": float(beta),
                    "sweep_stage": "coarse",
                    "max_iterations": int(stopping_cfg.iteration_limit(boundary=False)),
                    "n_seeds": coarse_summary["n_seeds"],
                    **coarse_summary[rule_name],
                }
                threshold_rows.append(attach_theoretical_comparison(base_row, beta))

            # Tầng 2: tinh chỉnh chỉ dựa vào khoảng chuyển pha thô thực nghiệm
            maj = coarse_summary["majority"]
            c_minus = maj["alpha_L_minus"]
            c_plus = maj["alpha_L_plus"]
            if c_minus is not None and c_plus is not None and maj["is_monotone"] and refined_points >= 2:
                refined_vals = np.linspace(float(c_minus), float(c_plus), int(refined_points))
                refined_records: list[dict[str, Any]] = []
                for alpha_L in refined_vals:
                    alpha_L_f = float(alpha_L)
                    alpha = alpha_L_f / L
                    for seed in seeds:
                        run_id = _build_run_id("E4", "refined", "hb", tag, f"b{beta:g}", f"aL{alpha_L_f:.6g}", f"ds{data_seed}", f"is{seed}")
                        opt = HeavyBallMomentum(alpha=alpha, beta=beta)
                        rec = _execute_trial(
                            problem=problem,
                            problem_family=family,
                            optimizer=opt,
                            x0=x0_map[seed],
                            config=config,
                            experiment="E4",
                            sweep_stage="refined",
                            comparison_protocol="threshold_sweep",
                            method="heavy_ball",
                            alpha=alpha,
                            alpha_L=alpha_L_f,
                            beta=beta,
                            data_seed=data_seed,
                            init_seed=seed,
                            owner_key="TV2",
                            run_id=run_id,
                            boundary=True,
                        )
                        records.append(rec)
                        raw_rows.append(rec.row)
                        refined_records.append(rec.row)

                refined_summary = extract_threshold_interval(refined_records)
                for rule_name in ("majority", "unanimous"):
                    base_row = {
                        "experiment": "E4",
                        "problem": problem.name,
                        "problem_family": family,
                        "kappa": float(kappa),
                        "L": float(L),
                        "beta": float(beta),
                        "sweep_stage": "refined",
                        "max_iterations": int(stopping_cfg.iteration_limit(boundary=True)),
                        "n_seeds": refined_summary["n_seeds"],
                        **refined_summary[rule_name],
                    }
                    threshold_rows.append(attach_theoretical_comparison(base_row, beta))

    return raw_rows, threshold_rows, records


def run_e5_stability_heatmap(
    config: Mapping[str, Any],
    *,
    alpha_L_values: Sequence[float] | None = None,
    beta_values: Sequence[float] | None = None,
    kappas: Sequence[float] | None = None,
    init_seeds: Sequence[int] | None = None,
) -> tuple[list[dict[str, Any]], list[MeasuredRecord]]:
    """E5 — Quét lưới 2D `(alpha_L, beta)` trên `P1 Quadratic` sinh dữ liệu Hình kết quả chính."""
    hb_cfg = config["optimizers"]["momentum"]
    q_cfg = config["problems"]["quadratic"]
    data_seed = int(config["seeds"]["data_generation"])
    dtype_str = str(config["runtime"]["dtype"])
    dom_weight = float(q_cfg.get("dominant_mode_init_weight", 0.2))

    seeds = [int(s) for s in (config["seeds"]["initialization"] if init_seeds is None else init_seeds)]
    alpha_L_vals = (
        np.linspace(
            float(hb_cfg["heatmap_alpha_L_min"]),
            float(hb_cfg["heatmap_alpha_L_max"]),
            int(hb_cfg["heatmap_alpha_L_points"]),
        )
        if alpha_L_values is None
        else np.asarray(alpha_L_values, dtype=np.float64)
    )
    beta_vals = (
        [float(b) for b in hb_cfg["heatmap_betas"]]
        if beta_values is None
        else [float(b) for b in beta_values]
    )
    kappa_vals = (
        [float(k) for k in hb_cfg["heatmap_kappas"]]
        if kappas is None
        else [float(k) for k in kappas]
    )

    rows: list[dict[str, Any]] = []
    records: list[MeasuredRecord] = []

    for kappa in kappa_vals:
        problem = _build_quadratic_problem(config, kappa)
        L = float(problem.lipschitz_constant())
        x0_map = _get_cached_init_points(problem, seeds, dom_weight, dtype_str)

        for beta in beta_vals:
            for alpha_L in alpha_L_vals:
                alpha_L_f = float(alpha_L)
                alpha = alpha_L_f / L
                for seed in seeds:
                    run_id = _build_run_id("E5", "grid", "hb", f"p1_k{kappa:g}", f"b{beta:g}", f"aL{alpha_L_f:.6g}", f"ds{data_seed}", f"is{seed}")
                    opt = HeavyBallMomentum(alpha=alpha, beta=beta)
                    rec = _execute_trial(
                        problem=problem,
                        problem_family="P1_quadratic",
                        optimizer=opt,
                        x0=x0_map[seed],
                        config=config,
                        experiment="E5",
                        sweep_stage="grid",
                        comparison_protocol="stability_heatmap",
                        method="heavy_ball",
                        alpha=alpha,
                        alpha_L=alpha_L_f,
                        beta=beta,
                        data_seed=data_seed,
                        init_seed=seed,
                        owner_key="TV2",
                        run_id=run_id,
                        boundary=False,
                    )
                    records.append(rec)
                    rows.append(rec.row)

    return rows, records


def run_e6_kappa_convergence(
    config: Mapping[str, Any],
    *,
    quadratic_kappas: Sequence[float] | None = None,
    ridge_cases: Sequence[tuple[float, float]] | None = None,
    init_seeds: Sequence[int] | None = None,
) -> tuple[list[dict[str, Any]], list[MeasuredRecord]]:
    """E6 — Ảnh hưởng của `kappa` trên `P1 Quadratic` và `P2 Ridge` với 4 chế độ đối chiếu."""
    q_cfg = config["problems"]["quadratic"]
    r_cfg = config["problems"]["ridge"]
    hb_cfg = config["optimizers"]["momentum"]
    data_seed = int(config["seeds"]["data_generation"])
    dtype_str = str(config["runtime"]["dtype"])
    dom_weight = float(q_cfg.get("dominant_mode_init_weight", 0.2))
    default_beta = float(hb_cfg["default_beta"])

    seeds = [int(s) for s in (config["seeds"]["initialization"] if init_seeds is None else init_seeds)]
    q_kappas = (
        [float(k) for k in q_cfg["kappas"]]
        if quadratic_kappas is None
        else [float(k) for k in quadratic_kappas]
    )
    if ridge_cases is None:
        r_cases: list[tuple[float, float]] = []
        for s in r_cfg["feature_scales"]:
            r_cases.append((float(s), 0.0))
        for r in r_cfg["correlations"]:
            pair = (1.0, float(r))
            if pair not in r_cases:
                r_cases.append(pair)
        if (10.0, 0.9) not in r_cases:
            r_cases.append((10.0, 0.9))
    else:
        r_cases = [(float(s), float(r)) for s, r in ridge_cases]

    problems: list[tuple[str, str, Problem]] = []
    for kappa in q_kappas:
        problems.append(("P1_quadratic", f"p1_k{kappa:g}", _build_quadratic_problem(config, kappa)))
    for scale, rho in r_cases:
        problems.append(
            (
                "P2_ridge",
                f"p2_s{scale:g}_r{rho:g}",
                ridge_from_config(config, feature_scale=scale, correlation=rho),
            )
        )

    rows: list[dict[str, Any]] = []
    records: list[MeasuredRecord] = []

    for family, tag, problem in problems:
        L, mu, _, _, _ = _problem_spectral_info(problem)
        x0_map = _get_cached_init_points(problem, seeds, dom_weight, dtype_str)
        opt_polyak = polyak_optimal_params(mu, L)

        mode_specs: list[tuple[str, str, float, float, str]] = [
            ("gd_1_over_L", "TV1", 1.0 / L, 0.0, "baseline_1_over_L"),
            ("gd_optimal", "TV1", 2.0 / (L + mu), 0.0, "tuned_optimal_spd"),
            ("hb_fixed_beta", "TV2", 1.0 / L, default_beta, "fixed_beta_default"),
            ("hb_polyak", "TV2", opt_polyak["alpha_star"], opt_polyak["beta_star"], "tuned_optimal_spd"),
        ]

        for method, owner_key, alpha, beta, protocol in mode_specs:
            alpha_L = alpha * L
            for seed in seeds:
                run_id = _build_run_id("E6", method, tag, f"ds{data_seed}", f"is{seed}")
                optimizer: HeavyBallMomentum | GradientDescent = (
                    GradientDescent(alpha=alpha)
                    if owner_key == "TV1"
                    else HeavyBallMomentum(alpha=alpha, beta=beta, name=method)
                )
                rec = _execute_trial(
                    problem=problem,
                    problem_family=family,
                    optimizer=optimizer,
                    x0=x0_map[seed],
                    config=config,
                    experiment="E6",
                    sweep_stage="single",
                    comparison_protocol=protocol,
                    method=method,
                    alpha=alpha,
                    alpha_L=alpha_L,
                    beta=beta,
                    data_seed=data_seed,
                    init_seed=seed,
                    owner_key=owner_key,
                    run_id=run_id,
                    boundary=False,
                )
                records.append(rec)
                rows.append(rec.row)

    return rows, records


def run_e7_hb_vs_gd_and_logistic(
    config: Mapping[str, Any],
    *,
    same_step_alpha_L: Sequence[float] = (2.4, 2.8, 3.2),
    logistic_cases: Sequence[tuple[float, float]] | None = None,
    logistic_betas: Sequence[float] = (0.0, 0.5, 0.9),
    logistic_alpha_L_grid: Sequence[float] = (0.5, 1.5, 2.5, 3.5, 4.5, 6.0),
    init_seeds: Sequence[int] | None = None,
    include_e7a: bool = True,
    include_e7b: bool = True,
) -> tuple[list[dict[str, Any]], list[MeasuredRecord]]:
    """E7a (so sánh HB vs GD tách hai giao thức) và E7b (khảo sát phi tuyến `P3 Logistic`)."""
    q_cfg = config["problems"]["quadratic"]
    hb_cfg = config["optimizers"]["momentum"]
    data_seed = int(config["seeds"]["data_generation"])
    dtype_str = str(config["runtime"]["dtype"])
    dom_weight = float(q_cfg.get("dominant_mode_init_weight", 0.2))
    default_beta = float(hb_cfg["default_beta"])

    seeds = [int(s) for s in (config["seeds"]["initialization"] if init_seeds is None else init_seeds)]
    rows: list[dict[str, Any]] = []
    records: list[MeasuredRecord] = []

    if include_e7a:
        e7a_problems: list[tuple[str, str, Problem]] = [
            ("P1_quadratic", "p1_k10", _build_quadratic_problem(config, 10.0)),
            ("P2_ridge", "p2_s1_r0.9", ridge_from_config(config, feature_scale=1.0, correlation=0.9)),
        ]

        # Giao thức A: cùng bước học alpha trong vùng (2/L, 2(1+beta)/L)
        for family, tag, problem in e7a_problems:
            L = float(problem.lipschitz_constant())
            x0_map = _get_cached_init_points(problem, seeds, dom_weight, dtype_str)

            for alpha_L in same_step_alpha_L:
                alpha_L_f = float(alpha_L)
                alpha = alpha_L_f / L
                for method, owner_key, beta_val in (
                    ("gd", "TV1", 0.0),
                    ("heavy_ball", "TV2", default_beta),
                ):
                    for seed in seeds:
                        run_id = _build_run_id("E7a", "same", method, tag, f"b{beta_val:g}", f"aL{alpha_L_f:.6g}", f"ds{data_seed}", f"is{seed}")
                        opt: HeavyBallMomentum | GradientDescent = (
                            GradientDescent(alpha=alpha)
                            if owner_key == "TV1"
                            else HeavyBallMomentum(alpha=alpha, beta=beta_val)
                        )
                        rec = _execute_trial(
                            problem=problem,
                            problem_family=family,
                            optimizer=opt,
                            x0=x0_map[seed],
                            config=config,
                            experiment="E7a",
                            sweep_stage="single",
                            comparison_protocol="same_step",
                            method=method,
                            alpha=alpha,
                            alpha_L=alpha_L_f,
                            beta=beta_val,
                            data_seed=data_seed,
                            init_seed=seed,
                            owner_key=owner_key,
                            run_id=run_id,
                            boundary=False,
                        )
                        records.append(rec)
                        rows.append(rec.row)

        # Giao thức B: đối chiếu HB sát biên (trong (1+sqrt(beta))^2..2(1+beta)) và HB beta lớn
        # trên bài toán điều kiện tốt với mốc GD chuẩn alpha = 1/L.
        boundary_pairs: list[tuple[float, float]] = [
            (0.5, 2.96),
            (0.5, 2.99),
            (0.9, 3.7985),
            (0.9, 3.7995),
        ]
        p1_k10 = e7a_problems[0][2]
        L_k10 = float(p1_k10.lipschitz_constant())
        x0_k10 = _get_cached_init_points(p1_k10, seeds, dom_weight, dtype_str)

        for seed in seeds:
            run_id = _build_run_id("E7a", "base_gd", "p1_k10", "aL1", f"ds{data_seed}", f"is{seed}")
            rec = _execute_trial(
                problem=p1_k10,
                problem_family="P1_quadratic",
                optimizer=GradientDescent(alpha=1.0 / L_k10),
                x0=x0_k10[seed],
                config=config,
                experiment="E7a",
                sweep_stage="single",
                comparison_protocol="matched_baseline_gd_1_over_L",
                method="gd_1_over_L",
                alpha=1.0 / L_k10,
                alpha_L=1.0,
                beta=0.0,
                data_seed=data_seed,
                init_seed=seed,
                owner_key="TV1",
                run_id=run_id,
                boundary=False,
            )
            records.append(rec)
            rows.append(rec.row)

        for beta_val, alpha_L_f in boundary_pairs:
            alpha = alpha_L_f / L_k10
            for seed in seeds:
                run_id = _build_run_id("E7a", "strip_hb", "p1_k10", f"b{beta_val:g}", f"aL{alpha_L_f:.6g}", f"ds{data_seed}", f"is{seed}")
                rec = _execute_trial(
                    problem=p1_k10,
                    problem_family="P1_quadratic",
                    optimizer=HeavyBallMomentum(alpha=alpha, beta=beta_val, name="hb_boundary_strip"),
                    x0=x0_k10[seed],
                    config=config,
                    experiment="E7a",
                    sweep_stage="single",
                    comparison_protocol="matched_baseline_gd_1_over_L",
                    method="hb_boundary_strip",
                    alpha=alpha,
                    alpha_L=alpha_L_f,
                    beta=beta_val,
                    data_seed=data_seed,
                    init_seed=seed,
                    owner_key="TV2",
                    run_id=run_id,
                    boundary=False,
                )
                records.append(rec)
                rows.append(rec.row)

        # Vùng điều kiện tốt (kappa in {1, 10}) với beta lớn (0.95, 0.99) tại alpha_L = 1.0
        for kappa_wc in (1.0, 10.0):
            p_wc = _build_quadratic_problem(config, kappa_wc)
            L_wc = float(p_wc.lipschitz_constant())
            x0_wc = _get_cached_init_points(p_wc, seeds, dom_weight, dtype_str)
            if kappa_wc != 10.0:
                for seed in seeds:
                    run_id = _build_run_id("E7a", "base_gd", f"p1_k{kappa_wc:g}", "aL1", f"ds{data_seed}", f"is{seed}")
                    rec = _execute_trial(
                        problem=p_wc,
                        problem_family="P1_quadratic",
                        optimizer=GradientDescent(alpha=1.0 / L_wc),
                        x0=x0_wc[seed],
                        config=config,
                        experiment="E7a",
                        sweep_stage="single",
                        comparison_protocol="matched_baseline_gd_1_over_L",
                        method="gd_1_over_L",
                        alpha=1.0 / L_wc,
                        alpha_L=1.0,
                        beta=0.0,
                        data_seed=data_seed,
                        init_seed=seed,
                        owner_key="TV1",
                        run_id=run_id,
                        boundary=False,
                    )
                    records.append(rec)
                    rows.append(rec.row)

            for beta_hi in (0.95, 0.99):
                for seed in seeds:
                    run_id = _build_run_id("E7a", "hi_beta_hb", f"p1_k{kappa_wc:g}", f"b{beta_hi:g}", "aL1", f"ds{data_seed}", f"is{seed}")
                    rec = _execute_trial(
                        problem=p_wc,
                        problem_family="P1_quadratic",
                        optimizer=HeavyBallMomentum(alpha=1.0 / L_wc, beta=beta_hi, name="hb_high_beta"),
                        x0=x0_wc[seed],
                        config=config,
                        experiment="E7a",
                        sweep_stage="single",
                        comparison_protocol="matched_baseline_gd_1_over_L",
                        method="hb_high_beta",
                        alpha=1.0 / L_wc,
                        alpha_L=1.0,
                        beta=beta_hi,
                        data_seed=data_seed,
                        init_seed=seed,
                        owner_key="TV2",
                        run_id=run_id,
                        boundary=False,
                    )
                    records.append(rec)
                    rows.append(rec.row)

    if include_e7b:
        # LogisticProblem của TV3 hoạt động trên float64.
        log_config = dict(config)
        log_config["runtime"] = dict(config["runtime"], dtype="float64")
        cases = (
            [(1.0, 0.0), (10.0, 0.9)]
            if logistic_cases is None
            else [(float(s), float(r)) for s, r in logistic_cases]
        )
        for scale, rho in cases:
            problem = logistic_from_config(log_config, feature_scale=scale, correlation=rho)
            L_global = float(problem.lipschitz_constant())
            x0_map = _get_cached_init_points(problem, seeds, dom_weight, "float64")
            tag = f"p3_s{scale:g}_r{rho:g}"

            for beta in logistic_betas:
                beta_f = float(beta)
                for alpha_L in logistic_alpha_L_grid:
                    alpha_L_f = float(alpha_L)
                    alpha = alpha_L_f / L_global
                    for seed in seeds:
                        run_id = _build_run_id("E7b", "log", "hb", tag, f"b{beta_f:g}", f"aL{alpha_L_f:.6g}", f"ds{data_seed}", f"is{seed}")
                        rec = _execute_trial(
                            problem=problem,
                            problem_family="P3_logistic",
                            optimizer=HeavyBallMomentum(alpha=alpha, beta=beta_f),
                            x0=x0_map[seed],
                            config=log_config,
                            experiment="E7b",
                            sweep_stage="single",
                            comparison_protocol="logistic_global_scale",
                            method="heavy_ball",
                            alpha=alpha,
                            alpha_L=alpha_L_f,
                            beta=beta_f,
                            data_seed=data_seed,
                            init_seed=seed,
                            owner_key="TV2",
                            run_id=run_id,
                            boundary=False,
                        )
                        records.append(rec)
                        rows.append(rec.row)

    return rows, records


def write_dict_csv(
    rows: Iterable[Mapping[str, Any]],
    path: str | Path,
    fieldnames: Sequence[str],
) -> int:
    """Ghi bảng CSV phụ trợ với thứ tự cột cố định và mã hóa UTF-8."""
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


def collect_ket_qua_rows(records: Sequence[MeasuredRecord]) -> list[dict[str, Any]]:
    """Chuyển TOÀN BỘ lượt đo (không lọc chọn kết quả thuận lợi) sang chuẩn 7 cột TV4."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        r = rec.row
        size_label = f"d{r['dim']}_k{r['kappa']:.3g}"
        extra = {
            "experiment": r["experiment"],
            "stage": r["sweep_stage"],
            "alpha_L": f"{r['alpha_L']:.6g}",
            "beta": f"{r['beta']:g}",
        }
        rows.append(
            result_to_row(
                rec.result,
                optimizer_name=str(r["method"]),
                problem_name=str(r["problem"]),
                size=size_label,
                extra_notes=extra,
            )
        )
    return rows


def _group_heatmap_cells(
    stability_rows: Sequence[Mapping[str, Any]],
    kappa: float,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[float, float], dict[str, Any]]]:
    filtered = [r for r in stability_rows if math.isclose(float(r["kappa"]), float(kappa), rel_tol=1e-6, abs_tol=1e-9)]
    alpha_L_vals = np.array(sorted({float(r["alpha_L"]) for r in filtered}), dtype=np.float64)
    beta_vals = np.array(sorted({float(r["beta"]) for r in filtered}), dtype=np.float64)

    bucket: dict[tuple[float, float], list[str]] = defaultdict(list)
    for r in filtered:
        bucket[(float(r["beta"]), float(r["alpha_L"]))].append(str(r["status"]))

    summaries = {key: summarize_alpha_L_point(vals) for key, vals in bucket.items()}
    return alpha_L_vals, beta_vals, summaries


def _cell_edges(vals: np.ndarray) -> np.ndarray:
    if vals.size == 1:
        return np.array([vals[0] - 0.1, vals[0] + 0.1], dtype=np.float64)
    mid = 0.5 * (vals[:-1] + vals[1:])
    first = vals[0] - 0.5 * (vals[1] - vals[0])
    last = vals[-1] + 0.5 * (vals[-1] - vals[-2])
    return np.concatenate([[first], mid, [last]])


def plot_main_stability_result(
    stability_rows: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    *,
    kappas: Sequence[float] | None = None,
) -> Path:
    """Xuất HÌNH KẾT QUẢ CHÍNH DUY NHẤT: bản đồ miền ổn định thực nghiệm & lý thuyết Heavy-ball."""
    available_kappas = sorted({float(r["kappa"]) for r in stability_rows})
    chosen_kappas = available_kappas if kappas is None else [float(k) for k in kappas]
    if not chosen_kappas:
        raise ValueError("Không có dữ liệu stability_rows để vẽ hình chính.")

    # Mã màu thuần thực nghiệm: 0 converged_all, 1 stable_contracting, 2 transitional_all,
    # 3 mixed_phase (không đồng nhất giữa các seed), 4 unstable_all.
    colors = ["#1b7837", "#66bd63", "#fee08b", "#f46d43", "#a50026"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)

    fig = Figure(figsize=(6.4 * len(chosen_kappas), 5.0), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(chosen_kappas), squeeze=False)[0]

    for ax, kappa in zip(axes, chosen_kappas):
        alpha_L_vals, beta_vals, summaries = _group_heatmap_cells(stability_rows, kappa)
        phase_grid = np.full((beta_vals.size, alpha_L_vals.size), np.nan, dtype=np.float64)
        mixed_x: list[float] = []
        mixed_y: list[float] = []

        for i, beta in enumerate(beta_vals):
            for j, alpha_L in enumerate(alpha_L_vals):
                cell = summaries.get((float(beta), float(alpha_L)))
                if cell is None:
                    continue
                n_total = cell["n_total"]
                if cell["n_converged"] == n_total:
                    phase_grid[i, j] = 0.0
                elif cell["n_S"] == n_total:
                    phase_grid[i, j] = 1.0
                elif cell["n_U"] == n_total:
                    phase_grid[i, j] = 2.0
                elif cell["n_D"] == n_total:
                    phase_grid[i, j] = 4.0
                else:
                    phase_grid[i, j] = 3.0
                    mixed_x.append(float(alpha_L))
                    mixed_y.append(float(beta))

        ax.pcolormesh(
            _cell_edges(alpha_L_vals),
            _cell_edges(beta_vals),
            phase_grid,
            cmap=cmap,
            norm=norm,
            shading="flat",
            edgecolors="#ffffff",
            linewidth=0.25,
        )
        if mixed_x:
            ax.scatter(
                mixed_x,
                mixed_y,
                marker="x",
                s=26,
                color="#111111",
                linewidths=1.0,
                zorder=4,
                label="Seed không đồng nhất",
            )

        # Chồng đường biên lý thuyết chỉ để đối chiếu (không dùng tô màu ô)
        beta_curve = np.linspace(float(beta_vals[0]), min(0.99, float(beta_vals[-1])), 200)
        ax.axvline(
            gd_stability_boundary_alpha_L(),
            color="#ffffff",
            linestyle="--",
            linewidth=1.8,
            label="Biên GD (αL = 2)",
        )
        ax.plot(
            heavy_ball_stability_boundary_alpha_L(beta_curve),
            beta_curve,
            color="#000000",
            linewidth=2.2,
            label="Biên HB (αL = 2(1+β))",
        )
        ax.plot(
            nesterov_stability_boundary_alpha_L(beta_curve),
            beta_curve,
            color="#00bcd4",
            linestyle="-.",
            linewidth=1.9,
            label="Biên NAG cố định",
        )

        opt = polyak_optimal_params(1.0 / kappa, 1.0)
        ax.scatter(
            [opt["alpha_star_L"]],
            [opt["beta_star"]],
            marker="*",
            s=110,
            color="#ffeb3b",
            edgecolors="#000000",
            linewidths=0.7,
            zorder=5,
            label=f"Polyak tối ưu (ρ*={opt['rho_star']:.3f})",
        )

        ax.set_xlabel("αL")
        ax.set_ylabel("β")
        ax.set_title(f"κ = {kappa:g}")
        ax.legend(loc="lower right", fontsize=7.5, framealpha=0.88)

    legend_patches = [
        Patch(facecolor=colors[0], edgecolor="#555555", label="Hội tụ tất cả seed (converged)"),
        Patch(facecolor=colors[1], edgecolor="#555555", label="Ổn định, có contracting"),
        Patch(facecolor=colors[2], edgecolor="#555555", label="Chuyển tiếp / unresolved"),
        Patch(facecolor=colors[3], edgecolor="#555555", label="Hỗn hợp giữa các seed (dấu ×)"),
        Patch(facecolor=colors[4], edgecolor="#555555", label="Mất ổn định tất cả seed"),
    ]
    fig.legend(
        handles=legend_patches,
        loc="lower center",
        ncol=3,
        fontsize=8,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Kết quả chính: Miền ổn định thực nghiệm & lý thuyết của Heavy-ball Momentum",
        fontsize=11.5,
        y=0.97,
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.20, wspace=0.20)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


def plot_hb_stability_map(
    stability_rows: Sequence[Mapping[str, Any]],
    threshold_rows: Sequence[Mapping[str, Any]],
    output_path: str | Path,
) -> Path:
    """Vẽ tỷ lệ ổn định liên tục `stable_rate` kèm khoảng ngưỡng E4 (`[alpha_-, alpha_+]`)."""
    kappas = sorted({float(r["kappa"]) for r in stability_rows})
    if not kappas:
        raise ValueError("Không có dữ liệu stability_rows để vẽ hb_stability_map.")

    fig = Figure(figsize=(6.2 * len(kappas), 4.8), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(kappas), squeeze=False)[0]
    mappable = None

    for ax, kappa in zip(axes, kappas):
        alpha_L_vals, beta_vals, summaries = _group_heatmap_cells(stability_rows, kappa)
        rate_grid = np.full((beta_vals.size, alpha_L_vals.size), np.nan, dtype=np.float64)
        for i, beta in enumerate(beta_vals):
            for j, alpha_L in enumerate(alpha_L_vals):
                cell = summaries.get((float(beta), float(alpha_L)))
                if cell is not None:
                    rate_grid[i, j] = cell["stable_rate"]

        mappable = ax.pcolormesh(
            _cell_edges(alpha_L_vals),
            _cell_edges(beta_vals),
            rate_grid,
            cmap="RdYlGn",
            vmin=0.0,
            vmax=1.0,
            shading="flat",
        )

        # Chồng khoảng ngưỡng thực nghiệm E4 (ưu tiên tầng refined, quy ước majority)
        matching = [
            t
            for t in threshold_rows
            if t.get("problem_family") == "P1_quadratic"
            and t.get("rule") == "majority"
            and math.isclose(float(t["kappa"]), kappa, rel_tol=1e-6, abs_tol=1e-9)
            and t.get("alpha_L_minus") is not None
            and t.get("alpha_L_plus") is not None
        ]
        by_beta: dict[float, Mapping[str, Any]] = {}
        for t in matching:
            b = float(t["beta"])
            if b not in by_beta or t.get("sweep_stage") == "refined":
                by_beta[b] = t
        for b, t in sorted(by_beta.items()):
            a_m = float(t["alpha_L_minus"])
            a_p = float(t["alpha_L_plus"])
            ax.plot([a_m, a_p], [b, b], color="#111111", linewidth=2.2, zorder=4)
            ax.scatter([a_m, a_p], [b, b], color="#111111", s=16, zorder=4)

        beta_curve = np.linspace(float(beta_vals[0]), min(0.99, float(beta_vals[-1])), 200)
        ax.plot(
            heavy_ball_stability_boundary_alpha_L(beta_curve),
            beta_curve,
            color="#0d47a1",
            linestyle="--",
            linewidth=1.8,
            label="Biên lý thuyết 2(1+β)",
        )
        ax.set_xlabel("αL")
        ax.set_ylabel("β")
        ax.set_title(f"Tỷ lệ ổn định thực nghiệm (κ = {kappa:g})")
        ax.legend(loc="lower right", fontsize=8, framealpha=0.88)

    if mappable is not None:
        cbar = fig.colorbar(mappable, ax=list(axes), fraction=0.035, pad=0.03)
        cbar.set_label("Tỷ lệ seed ổn định (converged + contracting)")

    fig.suptitle("Tỷ lệ ổn định theo seed và khoảng ngưỡng quan sát từ E4", fontsize=11, y=0.98)
    fig.subplots_adjust(left=0.07, right=0.90, top=0.86, bottom=0.12, wspace=0.22)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


def plot_hb_vs_gd(
    convergence_rows: Sequence[Mapping[str, Any]],
    output_path: str | Path,
) -> Path:
    """Vẽ tổng hợp 3 ô phụ cho `E6` (theo `kappa`), `E7a` (HB vs GD) và `E7b` (`P3 Logistic`)."""
    fig = Figure(figsize=(16.5, 4.8), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)

    # Panel 1: E6 trên P1 Quadratic (số vòng lặp trung vị theo kappa; đánh dấu riêng lượt chạm ngân sách)
    ax0 = axes[0]
    e6_p1 = [r for r in convergence_rows if r.get("experiment") == "E6" and r.get("problem_family") == "P1_quadratic"]
    method_styles = [
        ("gd_1_over_L", "GD α=1/L", "o", "#1f77b4"),
        ("gd_optimal", "GD tối ưu", "s", "#17becf"),
        ("hb_fixed_beta", "HB β=0.9", "^", "#ff7f0e"),
        ("hb_polyak", "HB Polyak", "D", "#2ca02c"),
    ]
    for method, label, marker, color in method_styles:
        grouped: dict[float, list[Mapping[str, Any]]] = defaultdict(list)
        for r in e6_p1:
            if r.get("method") == method:
                grouped[float(r["kappa"])].append(r)
        if not grouped:
            continue
        xs = sorted(grouped)
        ys = [float(np.median([float(rr["iterations"]) for rr in grouped[k]])) for k in xs]
        hit_any = [any(bool(rr.get("hit_budget")) for rr in grouped[k]) for k in xs]
        ax0.plot(xs, ys, label=label, color=color, linewidth=1.6)
        for x, y, hit in zip(xs, ys, hit_any):
            ax0.scatter(
                [x],
                [y],
                marker=marker,
                s=42,
                facecolors="none" if hit else color,
                edgecolors=color,
                linewidths=1.4,
            )
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xlabel("κ")
    ax0.set_ylabel("Số vòng lặp trung vị (rỗng = chạm K_max)")
    ax0.set_title("E6: Hội tụ theo κ (P1 Quadratic)")
    ax0.grid(True, which="both", linestyle=":", alpha=0.5)
    ax0.legend(fontsize=7.5)

    # Panel 2: E7a — so sánh tỷ lệ ổn định / hội tụ giữa same_step và matched_baseline
    ax1 = axes[1]
    e7a = [r for r in convergence_rows if r.get("experiment") == "E7a"]
    labels: list[str] = []
    stable_vals: list[float] = []
    conv_vals: list[float] = []
    for protocol, short in (("same_step", "Cùng α"), ("matched_baseline_gd_1_over_L", "So GD 1/L")):
        by_method: dict[str, list[str]] = defaultdict(list)
        for r in e7a:
            if r.get("comparison_protocol") == protocol:
                by_method[str(r["method"])].append(str(r["status"]))
        for m in sorted(by_method):
            s = summarize_alpha_L_point(by_method[m])
            labels.append(f"{short}\n{m}")
            stable_vals.append(s["stable_rate"])
            conv_vals.append(s["converged_rate"])
    if labels:
        pos = np.arange(len(labels))
        width = 0.36
        ax1.bar(pos - width / 2, stable_vals, width, label="Tỷ lệ ổn định", color="#66bd63")
        ax1.bar(pos + width / 2, conv_vals, width, label="Tỷ lệ hội tụ", color="#1b7837")
        ax1.set_xticks(pos)
        ax1.set_xticklabels(labels, fontsize=7, rotation=15, ha="right")
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Tỷ lệ qua seed")
    ax1.set_title("E7a: Heavy-ball so với GD")
    ax1.legend(fontsize=7.5)

    # Panel 3: E7b — P3 Logistic đối chiếu L_global và L_local
    ax2 = axes[2]
    e7b = [r for r in convergence_rows if r.get("experiment") == "E7b"]
    if e7b:
        grouped_log: dict[tuple[float, float], list[str]] = defaultdict(list)
        l_ratios: list[float] = []
        for r in e7b:
            grouped_log[(float(r["beta"]), float(r["alpha_L"]))].append(str(r["status"]))
            if r.get("L_local_over_L_global") is not None:
                l_ratios.append(float(r["L_local_over_L_global"]))
        betas_log = sorted({b for b, _ in grouped_log})
        for beta in betas_log:
            xs = sorted(a for b, a in grouped_log if b == beta)
            ys = [summarize_alpha_L_point(grouped_log[(beta, a)])["stable_rate"] for a in xs]
            line = ax2.plot(xs, ys, marker="o", linewidth=1.6, label=f"β={beta:g}")
            color = line[0].get_color()
            ax2.axvline(2.0 * (1.0 + beta), color=color, linestyle="--", linewidth=1.0, alpha=0.6)
        if l_ratios:
            ax2.text(
                0.03,
                0.06,
                f"L_local / L_global ∈ [{min(l_ratios):.2f}, {max(l_ratios):.2f}]",
                transform=ax2.transAxes,
                fontsize=7.5,
                bbox={"boxstyle": "round", "facecolor": "#ffffff", "alpha": 0.8},
            )
    ax2.set_ylim(-0.05, 1.12)
    ax2.set_xlabel("α · L_global")
    ax2.set_ylabel("Tỷ lệ ổn định thực nghiệm")
    ax2.set_title("E7b: P3 Logistic (nét đứt = 2(1+β))")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=7.5)

    fig.suptitle("Tổng hợp E6 & E7: tốc độ hội tụ, đối chiếu GD và giới hạn phi tuyến Logistic", fontsize=11, y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.20, wspace=0.25)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


def run_all_hb_experiments(
    config: Mapping[str, Any],
    output_dir: str | Path,
    *,
    write_ket_qua: bool = False,
) -> dict[str, Any]:
    """Chạy trọn bộ E4–E7, lưu CSV và xuất đủ 4 hình (kể cả `hb_spectral_radius.png`).

    Chỉ gọi trên cấu hình đầy đủ SAU KHI nhóm đã khóa `report/du_doan.md`.
    """
    out_dir = Path(output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    e4_rows, e4_thresholds, e4_records = run_e4_beta_thresholds(config)
    e5_rows, e5_records = run_e5_stability_heatmap(config)
    e6_rows, e6_records = run_e6_kappa_convergence(config)
    e7_rows, e7_records = run_e7_hb_vs_gd_and_logistic(config)

    all_records = [*e4_records, *e5_records, *e6_records, *e7_records]
    conv_rows = [*e6_rows, *e7_rows]

    paths: dict[str, Path] = {}
    paths["hb_thresholds_csv"] = out_dir / "hb_thresholds.csv"
    write_dict_csv(e4_thresholds, paths["hb_thresholds_csv"], THRESHOLD_CSV_COLUMNS)

    paths["hb_thresholds_raw_csv"] = out_dir / "hb_thresholds_raw.csv"
    write_dict_csv(e4_rows, paths["hb_thresholds_raw_csv"], TRIAL_CSV_COLUMNS)

    paths["hb_stability_csv"] = out_dir / "hb_stability.csv"
    write_dict_csv(e5_rows, paths["hb_stability_csv"], TRIAL_CSV_COLUMNS)

    paths["hb_convergence_csv"] = out_dir / "hb_convergence.csv"
    write_dict_csv(conv_rows, paths["hb_convergence_csv"], TRIAL_CSV_COLUMNS)

    hb_cfg = config["optimizers"]["momentum"]
    kappas = tuple(float(k) for k in hb_cfg["heatmap_kappas"])
    paths["main_stability_result_png"] = plot_main_stability_result(
        e5_rows,
        fig_dir / "main_stability_result.png",
        kappas=kappas,
    )
    paths["hb_stability_map_png"] = plot_hb_stability_map(
        e5_rows,
        e4_thresholds,
        fig_dir / "hb_stability_map.png",
    )
    paths["hb_vs_gd_png"] = plot_hb_vs_gd(conv_rows, fig_dir / "hb_vs_gd.png")
    paths["hb_spectral_radius_png"] = plot_hb_spectral_radius(
        fig_dir / "hb_spectral_radius.png",
        alpha_L_min=float(hb_cfg["heatmap_alpha_L_min"]),
        alpha_L_max=float(hb_cfg["heatmap_alpha_L_max"]),
        kappas=kappas,
    )

    ket_qua_rows = collect_ket_qua_rows(all_records)
    if write_ket_qua:
        paths["ket_qua_csv"] = out_dir / "ket_qua.csv"
        write_results_csv(ket_qua_rows, paths["ket_qua_csv"])

    return {
        "paths": paths,
        "ket_qua_rows": ket_qua_rows,
        "counts": {
            "e4_raw": len(e4_rows),
            "e4_thresholds": len(e4_thresholds),
            "e5": len(e5_rows),
            "e6": len(e6_rows),
            "e7": len(e7_rows),
        },
    }
