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
            seconds = median(r["elapsed_time"] for r in ok)
            scores.append((-len(ok), seconds, name))
            steps = median(r["iterations"] for r in ok)
            text += f", {steps:g} vòng, {1000*seconds:.4g} ms"
        evidence.append(text)
    return dict(
        condition=condition, choice=min(scores)[2] if scores else "Chưa đạt",
        evidence=" | ".join(evidence), run_id="|".join(r["run_id"] for r in rows),
    )


def run_counterexamples(config, out, comparison, main_rows):
    params = config["experiments"]["counterexample_e10"]
    seeds = config["seeds"]["initialization"]
    problem = QuadraticProblem(
        rotation="diagonal", eigenvalues_override=params["eigenvalues"],
        x_star_override=np.zeros(len(params["x0"])), dtype=config["runtime"]["dtype"],
    )
    ratio = params["alpha"] * problem.lipschitz_constant()
    rows, history = [], []
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    # Điểm cố định là đối chứng riêng. Các seed còn lại dùng khởi tạo của TV2.
    for method in METHODS:
        row, result = trial(
            config, problem, "P1_diag", "E10", "fixed", method, ratio,
            config["seeds"]["data_generation"], main_rows,
            beta=params["beta"], x0=np.asarray(params["x0"]),
        )
        rows.append(row)
        records = result.history[:params["steps"] + 1]
        ax.semilogy([r.iteration for r in records], [r.solution_error for r in records],
                    label=f"{LABELS[method]} ({result.status})")
        for rec in result.history:
            history.append(dict(run_id=result.run_id, iteration=rec.iteration,
                                error=rec.solution_error, gradient_norm=rec.gradient_norm))
        for seed in seeds:
            row, _ = trial(config, problem, "P1_diag", "E10", "random", method,
                           ratio, seed, main_rows, beta=params["beta"])
            rows.append(row)
    ax.set(title="E10  ·  Cùng bước học, khác điểm tính gradient",
           xlabel="Vòng lặp", ylabel="Chuẩn sai số nghiệm")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(out / "figures" / "counterexample.png", dpi=160)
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
