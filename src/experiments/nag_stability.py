"""E8–E9 của TV3. Chạy từ gốc bằng python -m src.experiments.nag_stability."""

from collections import defaultdict
from pathlib import Path
from time import perf_counter

from ..runtime import configure_blas, load_config

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--benchmark", action="store_true", help="Đo thêm chi phí bằng mô-đun TV2")
    args = parser.parse_args()
    settings = load_config(args.config)
    configure_blas(settings)

import numpy as np
from matplotlib.figure import Figure

from ..stopping import log_error_slope
from ..experiment import result_to_row, run_experiment, write_results_csv
from ..optimizers.backtracking import ArmijoBacktracking
from ..optimizers.gd import GradientDescent
from ..optimizers.momentum import HeavyBallMomentum
from ..optimizers.nesterov import Nesterov
from ..problems.logistic import LogisticProblem, logistic_from_config
from ..problems.ridge import ridge_from_config
from .hb_stability import (
    _build_quadratic_problem,
    _compute_observed_contraction_factor,
    _prepare_measurement_mode,
    extract_threshold_interval,
    sample_problem_initial_point,
    write_dict_csv,
)
from .spectral_analysis import nesterov_stability_boundary_alpha_L

METHODS = ("gd", "heavy_ball", "nesterov")
LABELS = {"gd": "GD", "heavy_ball": "Heavy-ball", "nesterov": "NAG",
          "backtracking": "Armijo"}


def save_rows(rows, path):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    write_dict_csv(rows, path, fields)


def initial(problem, seed, config):
    return sample_problem_initial_point(
        problem, seed, dtype=config["runtime"]["dtype"],
        dominant_mode_weight=config["problems"]["quadratic"]["dominant_mode_init_weight"],
    )


class TimedSteps:
    """Ghi thời điểm có nghiệm mới trong từng lần chạy của runner."""

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.name = optimizer.name
        self.traces = []

    def reset(self, x0):
        self.optimizer.reset(x0)
        self.traces.append([0.0])
        self.started = perf_counter()

    def step(self, objective, x, grad, loss):
        step = self.optimizer.step(objective, x, grad, loss)
        if step.x_next is not None:
            self.traces[-1].append(perf_counter() - self.started)
        return step

    def record(self, config, result, row, history):
        traces = self.traces[config["runtime"]["warmup_runs"]:]
        if any(len(times) != len(result.history) for times in traces):
            raise RuntimeError("Số mốc thời gian lệch với quỹ đạo.")
        times = np.median(traces, axis=0)
        budget = config["experiments"]["tv3"]["time_budget_ms"]
        for point, seconds in zip(result.history, times):
            ms = float(seconds * 1000)
            history.append(dict(run_id=result.run_id, iteration=point.iteration,
                                elapsed_ms=ms, error=point.solution_error))
            if ms <= budget:
                row.update(time_budget_ms=budget, time_iteration=point.iteration,
                           time_used_ms=ms, time_error=point.solution_error)


def trial(config, problem, case, experiment, protocol, method, ratio, seed,
          main_rows, *, x0=None, beta=None, boundary=False, scan=False, history=None):
    """Đo qua runner chung. Mỗi phép đo có một run_id trong bảng 7 cột."""
    L = problem.lipschitz_constant()
    alpha = ratio / L
    if beta is None:
        beta = config["optimizers"]["nesterov"]["default_beta"]
    if method == "nesterov":
        optimizer = Nesterov(alpha, beta)
    elif method == "heavy_ball":
        optimizer = HeavyBallMomentum(alpha, beta)
    elif method == "gd":
        optimizer = GradientDescent(alpha)
        beta = 0.0
    elif method == "backtracking":
        bt = config["optimizers"]["backtracking"]
        optimizer = ArmijoBacktracking(alpha, bt["armijo_c"], bt["shrink_factor"],
                                       bt["max_backtracks"])
        beta = 0.0
    else:
        raise ValueError(method)

    if x0 is None:
        x0 = initial(problem, seed, config)
    mode = "phase_scan" if scan else "timing"
    effective, memory = _prepare_measurement_mode(config, mode)
    owner = config["optimizers"]["momentum" if method == "heavy_ball" else method]["owner_key"]
    run_id = f"{experiment}_{case}_{protocol}_{method}_a{ratio:.12g}_b{beta:g}_s{seed}"
    if history is not None:
        optimizer = TimedSteps(optimizer)
    result = run_experiment(
        problem, optimizer, x0, effective, seed=seed, owner_key=owner,
        run_id=run_id, boundary=boundary, measure_memory=memory,
    )
    main_rows.append(result_to_row(
        result, optimizer_name=method, problem_name=case, size=f"d{x0.size}",
        extra_notes=dict(experiment=experiment, protocol=protocol, alpha_L=ratio, beta=beta),
    ))
    local = isinstance(problem, LogisticProblem)
    row = dict(
        run_id=run_id, experiment=experiment, case=case, protocol=protocol,
        method=method, owner=result.owner, seed=seed, data_seed=config["seeds"]["data_generation"],
        L=L, L_local=problem.local_eigenvalues()[-1] if local else L,
        ref_bound=problem.reference_error_bound() if local else None,
        kappa=problem.condition_number(), alpha=alpha, alpha_L=ratio, beta=beta,
        mode=mode, boundary=boundary, status=result.status, iterations=result.iterations,
        solution_error=result.solution_error, gradient_norm=result.gradient_norm,
        function_calls=result.function_calls, gradient_calls=result.gradient_calls,
        elapsed_time=result.elapsed_time, failure_reason=result.failure_reason,
        observed_factor=_compute_observed_contraction_factor(
            result, config["stopping"]["regression_window"]),
    )
    if experiment == "E9":
        # Khi dừng tại x_k, chỉ tính các bước trước và gradient tại chính x_k.
        budget = config["experiments"]["tv3"]["gradient_budget"]
        for index, point in enumerate(result.history):
            calls = result.history[index - 1].gradient_calls + 1 if index else 1
            if calls > budget:
                break
            row.update(gradient_budget=budget, calls_used=calls,
                       budget_error=point.solution_error, budget_iteration=index)
    if history is not None:
        optimizer.record(config, result, row, history)
    return row, result


def annotate_trend(row, result, config):
    """Đo hướng biến thiên độc lập với nhãn dừng chung và biên giải tích."""
    stop = config["stopping"]
    width = stop["regression_window"]
    tail = result.history[-width:]
    row["slope"] = None
    row["trend"] = row["status"]
    row["error_start"] = result.history[0].solution_error if result.history else None
    if len(tail) < width or row["status"] == "numerical_failure":
        return
    errors = [point.solution_error for point in tail]
    slope = log_error_slope(errors)
    row["slope"] = slope
    if row["status"] != "unresolved" or slope is None:
        return
    first = log_error_slope(errors[:width // 2])
    last = log_error_slope(errors[width // 2:])
    if all(s is not None and s > stop["slope_tolerance"] for s in (slope, first, last)):
        row["trend"] = "growing"


def scan_group(config, problem, case, starts, method, beta, grid, main_rows, protocol):
    rows = []
    for ratio in grid:
        for seed, x0 in starts.items():
            for extended in (False, True):
                stage = protocol + "_extended" if extended else protocol
                row, result = trial(
                    config, problem, case, "E8", stage, method, float(ratio),
                    seed, main_rows, x0=x0, beta=beta, scan=True, boundary=extended,
                )
                annotate_trend(row, result, config)
                if extended:
                    rows[-1]["superseded_by"] = row["run_id"]
                rows.append(row)
                if row["status"] not in ("oscillating", "unresolved"):
                    break
    return rows


def run_e8(config, main_rows):
    """Đo khoảng trên quỹ đạo trước khi đối chiếu lý thuyết."""
    cfg = config["optimizers"]["nesterov"]
    plan = config["experiments"]["tv3"]
    grid = np.linspace(cfg["heatmap_alpha_L_min"], cfg["heatmap_alpha_L_max"],
                       cfg["heatmap_alpha_L_points"])
    problems = {f"P1_k{k:g}": _build_quadratic_problem(config, k)
                for k in cfg["heatmap_kappas"]}
    for family, factory, cases in [
        ("P2", ridge_from_config, plan["ridge_cases"]),
        ("P3", logistic_from_config, plan["logistic_cases"]),
    ]:
        for scale, rho in cases:
            problems[f"{family}_s{scale:g}_r{rho:g}"] = factory(
                config, feature_scale=scale, correlation=rho)
    rows, thresholds = [], []
    for case, problem in problems.items():
        starts = {s: initial(problem, s, config) for s in config["seeds"]["initialization"]}
        logistic = isinstance(problem, LogisticProblem)
        ratios = plan["logistic_alpha_L"] if logistic else grid
        betas = plan["logistic_betas"] if logistic else cfg["heatmap_betas"]
        for beta in betas:
            group = scan_group(config, problem, case, starts, "nesterov", beta,
                               ratios, main_rows, "grid")
            rows.extend(group)
            final = [r for r in group if not r.get("superseded_by")]
            # Giữ nguyên quy tắc TV2. Tăng chậm được ghi riêng, chưa xác nhận phân kỳ.
            interval = extract_threshold_interval(final)
            theory = nesterov_stability_boundary_alpha_L(beta)
            target = theory * final[0]["L"] / final[0]["L_local"]
            for rule in ("majority", "unanimous"):
                bracket = interval[rule]
                mid = bracket["midpoint"]
                thresholds.append(dict(
                    case=case, beta=beta, n_seeds=len(starts), **bracket,
                    global_marker=theory, local_marker=target,
                    relative_error=abs(mid / target - 1) if mid is not None else None,
                ))
        if case.startswith("P1_"):
            for method, points in plan["checks_alpha_L"].items():
                beta = config["optimizers"]["momentum"]["default_beta"] if method == "heavy_ball" else 0.0
                rows.extend(scan_group(config, problem, case, starts, method, beta,
                                       points, main_rows, "check"))
        print("E8", case, len(rows), flush=True)
    return rows, thresholds


def run_e9(config, main_rows, history):
    """Chọn bước trên seed riêng, cùng lưới và tiêu chí cho cả ba phương pháp."""
    seeds = config["seeds"]["initialization"]
    shared = config["experiments"]["tv3"]["shared_alpha_L"]
    tuning = config["seeds"]["step_tuning"]
    tuning_seeds = range(tuning, tuning + len(seeds))
    if set(tuning_seeds).intersection(seeds):
        raise ValueError("Seed chọn bước trùng seed đánh giá.")
    grid = config["optimizers"]["gd"]["alpha_L_grid"]
    rows = []
    for kappa in config["optimizers"]["nesterov"]["heatmap_kappas"]:
        case = f"P1_k{kappa:g}"
        problem = _build_quadratic_problem(config, kappa)
        for method in METHODS:
            scores = []
            for ratio in grid:
                candidates = []
                for seed in tuning_seeds:
                    row, _ = trial(config, problem, case, "E9", "tune", method,
                                   ratio, seed, main_rows, scan=True)
                    candidates.append(row)
                rows.extend(candidates)
                hits = [r["iterations"] for r in candidates if r["status"] == "converged"]
                if hits:
                    scores.append((-len(hits), float(np.median(hits)), ratio))
            if not scores:
                raise ValueError(f"{case} {method} chưa có bước đạt dung sai.")
            choice = min(scores)[2]
            for protocol, ratio in [("shared", shared), ("tuned", choice)]:
                for seed in seeds:
                    row, _ = trial(config, problem, case, "E9", protocol, method,
                                   ratio, seed, main_rows, history=history)
                    rows.append(row)
    return rows


def plot_stability(rows, thresholds, path, stopping):
    """Màu trái cho xu hướng sau kiểm tra, bên phải dùng đúng ngân sách ban đầu."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    labels = {
        "converged": ("Đạt", "#12645a"), "contracting": ("Đang co", "#80cfba"),
        "oscillating": ("Dao động", "#efc354"), "unresolved": ("Chưa rõ", "#c0c7d1"),
        "growing": ("Tăng chậm", "#ed9261"), "diverged": ("Phân kỳ", "#ab3049"),
        "numerical_failure": ("Lỗi số", "#342443"),
    }
    cmap = ListedColormap([color for _, color in labels.values()])
    norm = BoundaryNorm(np.arange(len(labels) + 1) - 0.5, len(labels))
    groups = defaultdict(list)
    for row in rows:
        if row["method"] == "nesterov":
            groups[row["case"]].append(row)
    fig = Figure(figsize=(15, 3.7 * len(groups) + 2))
    axes = fig.subplots(len(groups), 2, squeeze=False)
    fig.subplots_adjust(top=0.925, bottom=0.035, left=0.06, right=0.99, hspace=0.54, wspace=0.16)
    fig.legend(handles=[Patch(color=color, label=label) for label, color in labels.values()],
               loc="upper center", ncol=len(labels), frameon=False, fontsize=12)
    fig.text(0.5, 0.969, "Đen: khoảng biên đo được  ·  Xanh: biên SPD (P1, P2) hoặc mốc tuyến tính hóa cục bộ (P3)",
             ha="center", fontsize=12)
    fig.text(0.5, 0.953, "P3: nét đứt trắng là mốc theo L toàn cục, dấu + là điểm đo. Chưa xác định đủ hai đầu khoảng biên.",
             ha="center", fontsize=11)
    for pair, (case, data) in zip(axes, groups.items()):
        xs = sorted({r["alpha_L"] for r in data})
        ys = sorted({r["beta"] for r in data})
        final, original = defaultdict(list), defaultdict(list)
        for row in data:
            key = row["beta"], row["alpha_L"]
            if not row.get("superseded_by"):
                final[key].append(row["trend"])
            if not row["boundary"]:
                original[key].append(row["status"])
        trends, rates = [], []
        for beta in ys:
            modes, fractions = [], []
            for ratio in xs:
                values = final[beta, ratio]
                majority = next((s for s in labels if values.count(s) > len(values) / 2),
                                "unresolved")
                modes.append(list(labels).index(majority))
                statuses = original[beta, ratio]
                fractions.append(statuses.count("converged") / len(statuses))
            trends.append(modes)
            rates.append(fractions)
        left, right = pair
        left.pcolormesh(xs, ys, trends, shading="nearest", cmap=cmap, norm=norm)
        image = right.pcolormesh(xs, ys, rates, shading="nearest", vmin=0, vmax=1, cmap="viridis")
        fig.colorbar(image, ax=right, label="Tỷ lệ đạt")
        for item in thresholds:
            if item["case"] == case and item["rule"] == "majority" and item["resolved"]:
                left.plot([item["alpha_L_minus"], item["alpha_L_plus"]],
                          [item["beta"]] * 2, "k|-", lw=2, clip_on=False, zorder=3)
        b = np.linspace(min(ys), max(ys), 150)
        marker = nesterov_stability_boundary_alpha_L(b)
        if case.startswith("P3_"):
            left.plot(marker, b, "--", color="white", lw=1.5, label="Mốc toàn cục")
            marker *= data[0]["L"] / data[0]["L_local"]
        left.plot(marker, b, color="#2344dd", lw=2,
                  label="Cục bộ" if case.startswith("P3_") else "Biên SPD")
        logistic = case.startswith("P3_")
        left.set_title(f"{case} · Xu hướng đa số ở lượt cuối")
        right.set_title(f"{case} · Đạt dung sai trong {stopping['max_iterations']} vòng")
        for ax in pair:
            ax.set(xlabel=r"$α L_{global}$" if logistic else "αL", ylabel="β")
            # Giữ cả ô đầu và cuối trên trục bước học, giới hạn β trong miền đo.
            ax.set_ylim(0, min(np.nextafter(1., 0.), max(ys) + (ys[-1] - ys[-2]) / 2))
            ax.set_yticks(ys, [f"{v:g}" for v in ys], fontsize=8.5)
            if logistic:
                # So le nhãn ở các cụm bước học sát nhau, giữ nguyên tọa độ.
                ax.set_xticks(xs, [f"{v:g}" for v in xs], fontsize=9)
                lower = False
                for i, x in enumerate(xs):
                    lower = bool(i and x - xs[i-1] < 0.05 * np.ptp(xs) and not lower)
                    if lower:
                        ax.xaxis.get_major_ticks()[i].set_pad(16)
                        ticks = ax.get_xticklabels()
                        ticks[i-1].set_ha("right")
                        if i+1 < len(xs) and xs[i+1] - x < 0.05 * np.ptp(xs):
                            ticks[i+1].set_ha("left")
                ax.scatter(*np.meshgrid(xs, ys), marker="+", s=35, color="black",
                           linewidths=2.5, clip_on=False, zorder=4)
                ax.scatter(*np.meshgrid(xs, ys), marker="+", s=25, color="white",
                           linewidths=1, clip_on=False, zorder=5)
    fig.savefig(path, dpi=150)


def plot_checks(rows, path, stopping):
    """So sánh độ dốc đo được ở cùng β trên hai mức κ."""
    fig = Figure(figsize=(12, 5.4), layout="constrained")
    axes = fig.subplots(1, 2, squeeze=False)[0]
    for method, ax in zip(("gd", "heavy_ball"), axes):
        data = [r for r in rows if r["method"] == method and not r.get("superseded_by")]
        for i, case in enumerate(sorted({r["case"] for r in data})):
            points = defaultdict(list)
            for row in data:
                if row["case"] == case and row["slope"] is not None:
                    points[row["alpha_L"]].append(row["slope"])
            xs = sorted(points)
            ax.plot(xs, [np.median(points[x]) for x in xs],
                    "x--" if i else "o-", ms=8 if i else 14, mfc="none", mew=2,
                    label=f"κ = {case.split('_k')[-1]}")
        ax.axhline(0, color="gray", lw=1, zorder=0)
        ticks = sorted({r["alpha_L"] for r in data})
        ax.set_xticks(ticks, [f"{x:.3f}" for x in ticks])
        title = LABELS[method]
        if method == "heavy_ball":
            title += f" · β = {data[0]['beta']:g}"
        ax.set(xlabel="αL", ylabel="Độ dốc ln(Eₖ) mỗi vòng", title=title)
        ax.margins(x=0.12, y=0.11)
        ax.legend(loc="upper left")
        ax.grid(alpha=0.2)
    n = len({r["seed"] for r in data})
    fig.suptitle(f"Sát biên · Trung vị độ dốc trên {stopping['regression_window']} điểm cuối · {n} seed mỗi cấu hình")
    fig.supxlabel(f"Ngân sách {stopping['max_iterations']} vòng, mở rộng tới {stopping['boundary_max_iterations']} khi cần"
                  "  ·  Hai mức κ cho độ dốc gần trùng nhau", fontsize=10)
    fig.savefig(path, dpi=150)


def plot_comparison(rows, history, budget, path):
    by_run = defaultdict(list)
    for point in history:
        by_run[point["run_id"]].append(point)
    cases = sorted({r["case"] for r in rows})
    fig = Figure(figsize=(14, 7 * len(cases)), layout="constrained")
    axes = fig.subplots(2 * len(cases), 2, squeeze=False)
    for index, case in enumerate(cases):
        for offset, protocol in enumerate(("shared", "tuned")):
            left, right = axes[2 * index + offset]
            for method, color in zip(METHODS, ("#087d73", "#c45d12", "#523cb2")):
                group = [r for r in rows if r["case"] == case and
                         r["protocol"] == protocol and r["method"] == method]
                name = f"{LABELS[method]} · αL={group[0]['alpha_L']:g}"
                if method != "gd":
                    name += f" · β={group[0]['beta']:g}"
                for number, row in enumerate(group):
                    points = by_run[row["run_id"]]
                    for ax, key in [(left, "iteration"), (right, "elapsed_ms")]:
                        ax.step([p[key] for p in points], [p["error"] for p in points],
                                where="post", color=color, alpha=0.55, lw=1.1,
                                label=name if number == 0 else None)
            right.axvline(budget, ls="--", color="black", label=f"{budget:g} ms")
            title = "Cùng bước" if protocol == "shared" else "Chọn bước riêng"
            for ax, label in [(left, "Số vòng"), (right, "Thời gian (ms)")]:
                ax.set(xlabel=label, ylabel="Sai số chuẩn hóa", yscale="log",
                       title=f"κ = {group[0]['kappa']:g} · {title}")
                ax.grid(alpha=0.2)
                ax.legend(fontsize=9, loc="upper right")
    fig.suptitle(f"E9 · {len(group)} khởi tạo mỗi phương pháp · Mỗi đường dừng ở vòng cuối đã ghi")
    fig.savefig(path, dpi=150)


def run_all_nag_experiments(config, output_dir):
    """Điểm tích hợp cho TV4, trả các dòng 7 cột để ghép vào ket_qua.csv."""
    from .counterexample import run_counterexamples

    started = perf_counter()
    out = Path(output_dir)
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    main_rows = []
    rows, thresholds = run_e8(config, main_rows)
    save_rows(rows, out / "nag_stability.csv")
    save_rows(thresholds, out / "nag_thresholds.csv")
    plot_checks(rows, figures / "nag_boundary_checks.png", config["stopping"])
    plot_stability(rows, thresholds, figures / "nag_stability.png", config["stopping"])
    history = []
    comparison = run_e9(config, main_rows, history)
    save_rows(history, out / "nag_history.csv")
    save_rows(comparison, out / "nag_comparison.csv")
    plot_comparison(comparison, history, config["experiments"]["tv3"]["time_budget_ms"],
                    figures / "gd_hb_nag_comparison.png")
    run_counterexamples(config, out, comparison, main_rows)
    write_results_csv(main_rows, out / "nag_runs.csv")
    return {"ket_qua_rows": main_rows, "elapsed_time": perf_counter() - started}


if __name__ == "__main__":
    output = run_all_nag_experiments(settings, settings["paths"]["results_dir"])
    print(f"E8–E11: {output['elapsed_time']:.2f} s")
    if args.benchmark:
        from .complexity import run_all_complexity_experiments

        directory = Path(settings["paths"]["results_dir"])
        benchmark = run_all_complexity_experiments(settings, directory)
        write_results_csv(benchmark["ket_qua_rows"], directory / "complexity_runs.csv")
