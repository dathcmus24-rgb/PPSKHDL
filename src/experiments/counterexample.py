"""E10, E11 và bảng quyết định từ các phép đo TV3."""

from statistics import median

import numpy as np
from matplotlib.figure import Figure

from ..problems.quadratic import QuadraticProblem
from .hb_stability import _build_quadratic_problem
from .nag_stability import LABELS, METHODS, save_rows, trial


def decision(rows, condition):
    """Ưu tiên số lần đạt dung sai, sau đó thời gian trung vị trên các lượt đạt."""
    scores = []
    evidence = []
    for method in sorted({r["method"] for r in rows}):
        group = [r for r in rows if r["method"] == method]
        ok = [r for r in group if r["status"] == "converged"]
        name = LABELS[method]
        text = f"{name} {len(ok)}/{len(group)}"
        if ok:
            times = [r["elapsed_time"] for r in ok]
            steps = [r["iterations"] for r in ok]
            scores.append((-len(ok), median(times), name))
            text += (f", {median(steps):g} [{min(steps)}–{max(steps)}] vòng"
                     f", {1000*median(times):.4g} "
                     f"[{1000*min(times):.4g}–{1000*max(times):.4g}] ms")
        failed = [r["iterations"] for r in group if r["status"] == "diverged"]
        if failed:
            text += (f", phân kỳ {len(failed)}/{len(group)} ở vòng "
                     f"{median(failed):g} [{min(failed)}–{max(failed)}]")
        evidence.append(text)
    return dict(
        condition=condition, choice=min(scores)[2] if scores else "Chưa đạt",
        evidence="Trung vị [min–max] · " + " | ".join(evidence), run_id="|".join(r["run_id"] for r in rows),
    )


def plot_counterexample(rows, history, params, path):
    """Vẽ khởi tạo cố định, ghi cả điểm dừng ngoài khung minh họa."""
    fig = Figure(figsize=(10, 5.6), layout="constrained")
    ax = fig.subplots()
    limit = params["steps"]
    states = {"converged": "hội tụ", "diverged": "phân kỳ",
              "unresolved": "chưa phân giải", "contracting": "đang co",
              "oscillating": "dao động", "numerical_failure": "lỗi số"}
    for row in rows:
        if row["protocol"] != "fixed":
            continue
        points = [p for p in history if p["run_id"] == row["run_id"]
                  and p["iteration"] <= limit]
        end = row["iterations"]
        state = states.get(row["status"], row["status"])
        label = f"{LABELS[row['method']]} · {state} ở vòng {end}"
        if end > limit:
            label += " (ngoài khung)"
        ax.semilogy([p["iteration"] for p in points], [p["error"] for p in points],
                    label=label, marker="o", markevery=[-1] if end <= limit else [])
    start = ", ".join(f"{x:g}" for x in params["x0"])
    fig.suptitle(f"E10 · Khởi tạo cố định x₀ = ({start})")
    ax.set(title=f"α = {params['alpha']:g}  ·  L = {max(params['eigenvalues']):g}"
                 f"  ·  β = {params['beta']:g} cho Heavy-ball và NAG",
           xlabel="Vòng lặp", ylabel="Sai số nghiệm chuẩn hóa", xlim=(0, limit))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=160)


def run_counterexamples(config, out, comparison, main_rows):
    params = config["experiments"]["counterexample_e10"]
    seeds = config["seeds"]["initialization"]
    problem = QuadraticProblem(
        rotation="diagonal", eigenvalues_override=params["eigenvalues"],
        x_star_override=np.zeros(len(params["x0"])), dtype=config["runtime"]["dtype"],
    )
    ratio = params["alpha"] * problem.lipschitz_constant()
    rows, history = [], []
    # Điểm cố định là đối chứng riêng. Các seed còn lại dùng khởi tạo của TV2.
    for method in METHODS:
        row, result = trial(
            config, problem, "P1_diag", "E10", "fixed", method, ratio,
            config["seeds"]["data_generation"], main_rows,
            beta=params["beta"], x0=np.asarray(params["x0"]),
        )
        rows.append(row)
        for rec in result.history:
            history.append(dict(run_id=result.run_id, iteration=rec.iteration,
                                error=rec.solution_error, gradient_norm=rec.gradient_norm))
        for seed in seeds:
            row, _ = trial(config, problem, "P1_diag", "E10", "random", method,
                           ratio, seed, main_rows, beta=params["beta"])
            rows.append(row)
    plot_counterexample(rows, history, params, out / "figures" / "counterexample.png")
    save_rows(history, out / "counterexample_history.csv")

    plan = config["experiments"]["tv3"]
    kappa = plan["e11_kappa"]
    gd_start = plan["e11_gd_alpha_L"]
    armijo_start = plan["e11_armijo_alpha_L"]
    well = _build_quadratic_problem(config, kappa)
    for seed in seeds:
        for method, step in [("gd", gd_start), ("backtracking", armijo_start)]:
            row, _ = trial(config, well, f"P1_k{kappa:g}", "E11", "known_L", method,
                           step, seed, main_rows)
            rows.append(row)
    save_rows(rows, out / "counterexample.csv")

    table = []
    for case in sorted({r["case"] for r in comparison}):
        group = [r for r in comparison if r["case"] == case and r["protocol"] == "tuned"]
        table.append(decision(group, f"P1 xoay, κ={group[0]['kappa']:g}, chọn bước riêng"))
    table.append(decision([r for r in rows if r["protocol"] == "random"],
                          f"P1 chéo, κ={problem.condition_number():g}, αL={ratio:g}, β={params['beta']:g}"))
    table.append(decision([r for r in rows if r["experiment"] == "E11"],
                          f"P1, κ={kappa:g}, biết L, GD {gd_start:g}/L và Armijo {armijo_start:g}/L"))
    save_rows(table, out / "decision_table.csv")
