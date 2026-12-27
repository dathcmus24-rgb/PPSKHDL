"""Kiem chung nguong on dinh cua Gradient Descent buoc co dinh (E1, E2).

Phu trach: TV1 - Nguyen Quoc Dat (24110137).
Tai lieu: report/du_doan.md (H1.1 den H1.3) va report/ly_thuyet_gd.md (1.2 den 1.4).

E1 - Uoc luong nguong tu trang thai do duoc:
    - P1 Quadratic va P2 Ridge: quet alpha * L theo luoi trong config.
      Kiem tra hanh vi duoi, tai va tren moc 2/L. He so 1 - alpha * L
      cho biet thanh phan sai so theo huong rieng lon nhat co doi dau
      va tang hay giam bien do sau moi buoc.
    - P3 Logistic: khoi tao gan nghiem tham chieu, quet them cac buoc
      quanh 2/L_local va so sanh voi moc toan cuc 2/L_global.
    - Lay alpha_minus la buoc lon nhat co trang thai converged hoac
      contracting. Lay alpha_plus la buoc nho nhat co trang thai diverged.
      Rieng P3, chap nhan ca oscillating o dau tren vi nghiem lap co the
      dao dong huu han khi mat on dinh cuc bo.
    - Tinh trung diem, nua do rong va sai so tuong doi cua khoang nguong.
      Neu thieu dau mut hoac alpha_minus >= alpha_plus, de trong ket qua.
      Trang thai do run_experiment xac dinh tu lich su lap.

E2 - Tach anh huong cua L va kappa tren P1:
    - E2a: giu L, thay doi kappa. Tai alpha = 1/L, doi chieu ti le
      bien do sai so con lai theo huong rieng nho nhat sau K buoc
      voi (1 - 1/kappa)^K. K la so buoc thuc te truoc khi dung.
    - E2b: giu kappa, thay doi L. So sanh alpha_mid voi 2/L va
      alpha_mid * L voi 2. Cau hinh chung cua E1, E2a va E2b chi chay mot lan.

Ket qua dau ra
    - results/thresholds_gd.csv: chi tiet tung cau hinh, seed va buoc hoc.
    - results/figures/gd_convergence.png: sai so P1 theo vong lap o seed dau.
    - results/figures/gd_threshold.png: trung vi khoang nguong qua cac seed
      co du hai dau mut, kem so seed hop le tren tong so seed.
    - Tra ve cac dong 7 cot de scripts/run_all.py ghep vao results/ket_qua.csv.
      File nay khong ghi de bang ket qua chung cua nhom.
"""

import csv

import numpy as np
from matplotlib.figure import Figure

from src.experiment import result_to_row, run_experiment
from src.runtime import PROJECT_ROOT
from src.optimizers.gd import GradientDescent
from src.problems.quadratic import QuadraticProblem
from src.problems.ridge import ridge_from_config
from src.problems.logistic import logistic_from_config


def thu_muc(config):
    """Tao thu muc CSV va hinh theo config."""
    paths = config["paths"]
    out = PROJECT_ROOT / paths["results_dir"]
    figs = PROJECT_ROOT / paths["figures_dir"]
    for path in (out, figs):
        path.mkdir(parents=True, exist_ok=True)
    return out, figs


def ghi_csv(path, rows):
    """Ghi bang chuyen de, giu o trong neu chua xac dinh duoc ket qua."""
    if not rows:
        raise ValueError("Khong co du lieu de ghi.")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def lay_seeds(config):
    """Dung cung cac seed khoi tao cho moi phuong an."""
    seeds = config["seeds"]["initialization"]
    if len(set(seeds)) < 5 or len(set(seeds)) != len(seeds):
        raise ValueError("Can it nhat 5 seed khoi tao khac nhau, khong lap.")
    return seeds


def tao_p1(config, L, kappa):
    """Tao P1, giu nguyen seed sinh du lieu khi thay doi L hoac kappa."""
    cfg = config["problems"]["quadratic"]
    if cfg.get("eigenvalues_override") is not None:
        raise ValueError("Tat eigenvalues_override khi quet L va kappa.")
    return QuadraticProblem(
        dim=cfg["dim"], L=L, kappa=kappa,
        rotation=cfg.get("default_rotation", "orthogonal"),
        seed=config["seeds"]["data_generation"], dtype=config["runtime"]["dtype"],
        x_star_override=cfg.get("x_star_override"),
    )

def ba_bai_toan(config):
    """P2 va P3 dung cap feature_scale, correlation dau tien trong YAML."""
    cfg = config["problems"]["quadratic"]
    yield "P1", tao_p1(config, cfg["default_L"], cfg["fixed_kappa_for_L_sweep"])
    yield "P2", ridge_from_config(config)
    yield "P3", logistic_from_config(config)


def diem_dau(problem, seed, config):
    """Sinh x0 mot lan cho moi seed, sau do dung lai cho cac buoc hoc."""
    if isinstance(problem, QuadraticProblem):
        weight = config["problems"]["quadratic"]["dominant_mode_init_weight"]
        return problem.sample_initial_point(seed, weight)
    rng = np.random.default_rng(seed)
    return rng.normal(size=problem.dim).astype(config["runtime"]["dtype"])


def khoang_nguong(rows, logistic=False):
    """Tim hai dau mut tu trang thai do duoc, khong gan nhan bang 2/L."""
    stable = [r["alpha"] for r in rows if r["status"] in ("contracting", "converged")]
    # Tren Logistic, quy dao co the dao dong huu han sau khi mat on dinh cuc bo.
    unstable = {"diverged", "oscillating"} if logistic else {"diverged"}
    upper = [r["alpha"] for r in rows if r["status"] in unstable]
    if not stable or not upper or max(stable) >= min(upper):
        return None, None, None
    left, right = max(stable), min(upper)
    return left, right, (left + right) / 2


def doi_chieu_nguong(runs, L, local, logistic):
    """H1.1, H1.2 va E2b: so sanh khoang do duoc voi hai moc ly thuyet."""
    lo, hi, mid = khoang_nguong(runs, logistic)
    # alpha_global = 2 / L, alpha_local = 2 / L_local
    global_limit = 2 / L
    local_limit = 2 / local
    for row in runs:
        row.update(
            alpha_global=global_limit, alpha_local=local_limit,
            alpha_minus=lo, alpha_plus=hi, alpha_mid=mid,
            alpha_mid_L=None, half_width=None,
            relative_error=None, relative_error_global=None,
        )
        # Neu thieu dau mut, giu o trong thay vi dien gia tri du doan.
        if mid is not None:
            row["alpha_mid_L"] = mid * L
            row["half_width"] = (hi - lo) / 2
            # Sai so tuong doi = |alpha_mid - alpha_ref| / alpha_ref
            row["relative_error"] = abs(mid - local_limit) / local_limit
            row["relative_error_global"] = abs(mid - global_limit) / global_limit
    if mid is None:
        return None, None, None
    return lo * L, hi * L, mid * L


def doi_chieu_bac_hai(code, prob, x0, result, alpha, L, kappa):
    """Ly thuyet GD muc 1.3 va 1.4 chi ap dung cho Hessian khong doi."""
    if code == "P3":
        return dict(
            mu=None,
            factor_L=None,
            factor_mu=None,
            rho=None,
            alpha_opt=None,
            mu_ratio_expected=None,
            mu_ratio_measured=None,
        )
    # mu = L / kappa, z_(k+1,i) = (1 - alpha * lambda_i) * z_(k,i)
    mu = L / kappa
    factor_L = 1 - alpha * L
    factor_mu = 1 - alpha * mu
    values = dict(
        mu=mu, factor_L=factor_L, factor_mu=factor_mu,
        # rho = max(|1 - alpha * mu|, |1 - alpha * L|)
        rho=max(abs(factor_mu), abs(factor_L)),
        alpha_opt=2 / (L + mu),
        mu_ratio_expected=None, mu_ratio_measured=None,
    )
    # E2a tai alpha = 1/L: do thanh phan sai so theo huong rieng nho nhat.
    if code == "P1" and np.isclose(alpha * L, 1, rtol=1e-12, atol=0):
        x_ref = prob.reference_solution()
        q_min = prob.Q[:, 0]
        # z_k = q_min^T @ (x_k - x_ref)
        z0 = float(q_min @ (x0 - x_ref))
        z_final = float(q_min @ (result.x_final - x_ref))
        # |z_K / z_0| = (1 - 1/kappa)^K voi K la so buoc thuc te.
        values["mu_ratio_expected"] = (1 - 1 / kappa) ** result.iterations
        if abs(z0) > np.finfo(x0.dtype).eps and np.isfinite(z_final):
            values["mu_ratio_measured"] = abs(z_final / z0)
    return values


def cac_cau_hinh(config):
    """Dung lai diem giao cua hai luoi E2 thay vi chay trung."""
    q = config["problems"]["quadratic"]
    L, k = q["default_L"], q["fixed_kappa_for_L_sweep"]
    for code, prob in ba_bai_toan(config):
        yield code, "E1+E2a+E2b" if code == "P1" else "E1", prob
    for value in q["kappas"]:
        if value != k:
            yield "P1", "E2a", tao_p1(config, L, value)
    for value in q["L_sweep"]:
        if value != L:
            yield "P1", "E2b", tao_p1(config, value, k)


def ve_hinh(figs, curves, groups, speeds, seed):
    """Ve quy dao cua mot seed va khoang nguong tong hop tren cac seed."""
    fig = Figure(figsize=(13, 5), layout="constrained")
    ax, speed_ax = fig.subplots(1, 2)
    fig.suptitle(f"P1 · Sai số chuẩn hóa theo vòng lặp (seed {seed})", fontsize=15)
    for ratio, errors in curves.items():
        ax.semilogy(np.maximum(errors, 1e-16), label=f"αL = {ratio:g}")
    ax.set(title="E1 · Thay đổi bước học", xlabel="Vòng lặp k",
           ylabel="Sai số chuẩn hóa (sàn hiển thị 1e−16)")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    for kappa, errors in sorted(speeds.items()):
        speed_ax.semilogy(np.maximum(errors, 1e-16), marker=".", markevery=max(1, len(errors)//10),
                          label=f"κ = {kappa:g}")
    speed_ax.set(title="E2a · Giữ L cố định, α = 1/L", xlabel="Vòng lặp k")
    speed_ax.grid(alpha=0.2)
    speed_ax.legend()
    fig.savefig(figs / "gd_convergence.png", dpi=160)

    fig = Figure(figsize=(11, 5.6), layout="constrained")
    ax = fig.subplots()
    labels = []
    for j, (label, points, local) in enumerate(groups):
        valid = [p for p in points if p[2] is not None]
        labels.append(f"{label}   ({len(valid)}/{len(points)})")
        if valid:
            lo, hi, mid = np.median(valid, axis=0)
            ax.plot([lo, hi], [j, j], lw=4, color="#238779")
            ax.scatter(mid, j, color="#133a60", zorder=3)
        else:
            ax.text(0.02, j, "Chưa đủ dữ liệu", transform=ax.get_yaxis_transform())
        if label == "P3":
            ax.scatter(local, j, marker="x", color="#872b84", s=70, label="Biên cục bộ P3")
    ax.axvline(2, ls="--", color="#cf6329", label="αL = 2")
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set(title="Khoảng ngưỡng GD · Trung vị theo seed", xlabel="αL (P3 dùng L toàn cục)   ·   Trong ngoặc: số seed có khoảng / tổng số")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.savefig(figs / "gd_threshold.png", dpi=160)


def run_gd_threshold(config):
    """Chay E1, E2, luu bang chi tiet va tra ve cac dong CSV chung cho TV4."""
    out, figs = thu_muc(config)
    seeds = lay_seeds(config)
    cfg = config["optimizers"]["gd"]
    grid = cfg["alpha_L_grid"]
    # Tuong thich config cu. Co the dat hai khoa nay trong optimizers.gd.
    band = cfg.get("boundary_band", 0.1)
    radius = cfg.get("local_start_radius", 1e-3)
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(band) or band < 0:
        raise ValueError("Can local_start_radius > 0 va boundary_band >= 0, ca hai huu han.")

    def sat_bien(ratio):
        # |alpha * L - 2| <= band, ke ca sai so lam tron o hai dau mut.
        return abs(ratio - 2) <= band + 4 * np.finfo(float).eps

    # E1/E2 chi dung trang thai va lich su de tim nguong, khong do thoi gian/bo nho.
    scan_config = {
        **config,
        "runtime": {**config["runtime"], "warmup_runs": 0, "timing_repeats": 1},
    }

    rows, common, groups, curves, speeds = [], [], [], {}, {}
    for code, study, prob in cac_cau_hinh(config):
        L = prob.lipschitz_constant()
        kappa = prob.condition_number()
        local = float(prob.local_eigenvalues()[-1]) if code == "P3" else L
        # Tren P3, quet them quanh bien tuyen tinh hoa tai nghiem tham chieu.
        ratios = set(map(float, grid))
        if code == "P3":
            # Dung cung cac moc sat 2 trong YAML cho alpha * L_local.
            ratios.update(r * L / local for r in grid if sat_bien(r))
        if "E2a" in study:
            ratios.add(1.0)
        label = f"P1   L={L:g}, κ={kappa:g}" if code == "P1" else code
        print(study, prob.name, flush=True)
        points = []
        for seed in seeds:
            x0 = diem_dau(prob, seed, config)
            # E1 tren P3: chi khao sat lan can nghiem. E3 dung diem dau thong thuong.
            if code == "P3":
                direction = x0 / float(np.linalg.norm(x0))
                # x0 = w_ref + radius * u, voi ||u|| = 1
                x0 = (prob.reference_solution() + radius * direction).astype(
                    config["runtime"]["dtype"], copy=False
                )
            runs = []
            for ratio in sorted(ratios):
                # alpha = (alpha * L) / L
                alpha = ratio / L
                gd = GradientDescent(alpha)
                uid = f"{study}_{prob.name}_s{seed}_aL{ratio}"
                result = run_experiment(
                    prob, gd, x0.copy(), scan_config, seed=seed, owner_key=cfg["owner_key"],
                    run_id=uid, boundary=sat_bien(ratio) or sat_bien(alpha * local),
                    measure_memory=False,
                )
                common.append(result_to_row(
                    result, optimizer_name=gd.name, problem_name=prob.name,
                    size=str(prob.dim), extra_notes={
                        "experiment": study, "mode": "phase_scan",
                        "alpha_L": ratio, "alpha": alpha,
                        "L": L, "L_local": local, "kappa": kappa,
                        "gradient_norm": result.gradient_norm,
                        "function_calls": result.function_calls,
                        "gradient_calls": result.gradient_calls,
                    },
                ))
                if study.startswith("E1+") and seed == seeds[0]:
                    curves[ratio] = [r.solution_error for r in result.history if r.solution_error is not None]
                if "E2a" in study and seed == seeds[0] and np.isclose(ratio, 1.0, rtol=1e-12, atol=0):
                    speeds[kappa] = [r.solution_error for r in result.history if r.solution_error is not None]
                runs.append(dict(
                    run_id=uid, experiment=study, problem=code, name=prob.name, seed=seed,
                    local_start_radius=radius if code == "P3" else None,
                    L=L, L_local=local, kappa=kappa, alpha_L=ratio, alpha=alpha,
                    status=result.status, iterations=result.iterations,
                    solution_error=result.solution_error, gradient_norm=result.gradient_norm,
                    loss_final=result.loss_final, objective_gap=result.objective_gap,
                    failure_reason=result.failure_reason,
                    **doi_chieu_bac_hai(code, prob, x0, result, alpha, L, kappa),
                ))

            points.append(doi_chieu_nguong(runs, L, local, code == "P3"))
            rows.extend(runs)
        groups.append((label, points, 2 * L / local))

    ghi_csv(out / "thresholds_gd.csv", rows)
    ve_hinh(figs, curves, groups, speeds, seeds[0])
    return common
