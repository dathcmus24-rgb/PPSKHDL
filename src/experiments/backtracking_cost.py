"""E3 - Do chi phi chon buoc hoc cua GD co dinh va GD do lui Armijo.

Phu trach: TV1 - Nguyen Quoc Dat (24110137).
Tai lieu: report/du_doan.md (H1.4) va report/ly_thuyet_gd.md (muc 2.2, 2.3).

Cach thuc hien:
    - Chuong trinh chung doc config.yaml, cau hinh BLAS truoc khi nap NumPy
      va goi run_backtracking_cost(config).
    - Dung P1 Quadratic, P2 Ridge va P3 Logistic. Voi moi bai toan va seed,
      dung cung x0, du lieu, dung sai va so vong lap toi da cho moi phuong an.
      Tren P3, dung x0 ngau nhien va L toan cuc. E1 moi can x0 gan nghiem.
    - Lay GD co dinh alpha = 1/L lam doi chung. Voi Armijo, doc luoi alpha0*L,
      he so giam du c, he so co tau va gioi han so lan co tu config.yaml.
    - Moi vong Armijo thu lai tu alpha0. Sau m lan co, alpha = alpha0*tau^m.
      Doi chieu so lan co lon nhat quan sat duoc voi can tu bo de giam ham.

Cach dem chi phi voi K buoc thanh cong va B la tong so lan co:
    - Runner tinh f va gradient tai ca K+1 diem, ke ca diem cuoi.
    - GD khong thu buoc. Armijo goi them K+B lan tinh f neu moi diem thu
      deu huu han. Vi vay N_f do duoc la K+1 voi GD va 2*K+1+B voi Armijo.
    - Neu dung lai loss da chap nhan, Armijo chi can 1+K+B lan tinh f.
      Day la uoc tinh ly thuyet, khong thay the bo dem thuc te.
    - Chi so sanh thoi gian dat dung sai khi ca hai luot cung bai toan
      va cung seed deu hoi tu. Ti so thoi gian Armijo/GD duoi 1 la nhanh hon.

Ket qua dau ra
    - results/backtracking_cost.csv: chi tiet tung luot va so sanh voi GD.
    - results/figures/backtracking_comparison.png: trung vi qua cac seed.
    - Tra ve cac dong 7 cot de scripts/run_all.py ghep vao results/ket_qua.csv.
"""

from math import ceil, log
from statistics import median

from matplotlib.figure import Figure

from src.experiment import result_to_row, run_experiment
from src.experiments.gd_threshold import (
    ba_bai_toan, diem_dau, ghi_csv, lay_seeds, thu_muc,
)
from src.optimizers.backtracking import ArmijoBacktracking
from src.optimizers.gd import GradientDescent


def cac_phuong_an(config, L):
    """Dung GD voi alpha = 1/L lam moc va thu tung alpha0 cua Armijo."""
    yield "GD", 1.0, GradientDescent(alpha=1.0 / L)
    grid = config["optimizers"]["backtracking"]["alpha0_L_grid"]
    for index, value in enumerate(grid):
        opt = ArmijoBacktracking.from_config(config, L, index)
        yield f"{float(value):g}", float(value), opt


def can_so_lan_co(alpha0_L, c, tau):
    """Can ly thuyet khi tinh chinh xac, chua xet gioi han max_backtracks."""
    # alpha0 * L * tau^m <= 2 * (1 - c)
    if alpha0_L <= 2 * (1 - c):
        return 0
    # m = ceil(log(alpha0 * L / (2 * (1 - c))) / log(1 / tau))
    return ceil(log(alpha0_L / (2 * (1 - c))) / -log(tau))


def do_chi_phi(result, armijo):
    """Tinh chi phi tren moi buoc cap nhat thanh cong va kiem tra bo dem."""
    k = result.iterations
    steps = [r for r in result.history if r.accepted_step is not None]
    # Tinh ca cac lan co cua buoc that bai neu runner da ghi nhan.
    total = sum(r.backtracks for r in result.history)
    valid = result.status != "numerical_failure"

    # Armijo tinh them m + 1 gia tri f cho moi buoc thanh cong.
    if valid:
        expected = k + 1 + (k + total if armijo else 0)
        if (len(steps) != k or result.gradient_calls != k + 1
                or result.function_calls != expected or (not armijo and total != 0)):
            raise ValueError(f"Bo dem khong khop voi lich su: {result.run_id}")

    # N_f thu buoc = N_f thuc te - (K + 1).
    trials = result.function_calls - (k + 1) if valid else None
    # Neu dung lai f(x_trial) thi tiet kiem K lan goi f cua Armijo.
    cached = result.function_calls - k if valid and armijo else None
    # Khong chia cho 0 neu x0 da la nghiem, hoac tinh trung binh tren luot loi.
    per_step = valid and k > 0
    return dict(
        status=result.status, iterations=k,
        function_calls=result.function_calls, gradient_calls=result.gradient_calls,
        total_backtracks=total, mean_backtracks=total / k if per_step else None,
        max_observed_backtracks=max((r.backtracks for r in steps), default=None),
        trial_function_calls=trials, trial_calls_per_iteration=trials / k if per_step else None,
        estimated_calls_if_cached=cached,
        elapsed_s=result.elapsed_time, seconds_per_iteration=result.elapsed_time / k if per_step else None,
        time_to_tolerance_s=result.elapsed_time if result.status == "converged" else None,
        memory_bytes=result.memory_bytes, solution_error=result.solution_error,
        gradient_norm=result.gradient_norm, failure_reason=result.failure_reason,
    )


def ve_so_sanh(rows, path):
    """Tong hop theo seed, chi tinh thoi gian dat dung sai cho luot hoi tu."""
    labels = list(dict.fromkeys(row["method_label"] for row in rows))
    fig = Figure(figsize=(15, 8.5), layout="constrained")
    axes = fig.subplots(3, 4)
    metrics = [
        ("mean_backtracks", "Số lần co mỗi bước", 1),
        ("trial_calls_per_iteration", "Lượt gọi f thêm mỗi bước", 1),
        ("seconds_per_iteration", "Thời gian mỗi bước (µs)", 1e6),
        ("time_ratio_vs_gd", "Thời gian đạt dung sai / GD", 1),
    ]
    for i, code in enumerate(("P1", "P2", "P3")):
        for j, (key, title, scale) in enumerate(metrics):
            ax = axes[i, j]
            ax.set_title(f"{code} · {title}", fontsize=11)
            for n, label in enumerate(labels):
                runs = [r for r in rows if r["problem"] == code and r["method_label"] == label]
                values = [r[key] * scale for r in runs if r[key] is not None]
                if not values:
                    ax.text(n, 0, "—", ha="center", va="bottom")
                    continue
                value = median(values)
                ax.bar(n, value, color="#1c4269" if label == "GD" else "#15847b")
                if key == "time_ratio_vs_gd":
                    ax.annotate(f"{len(values)}/{len(runs)}", (n, value),
                                xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
            if key == "time_ratio_vs_gd":
                ax.axhline(1, ls="--", color="#cc7134", lw=1)
            ax.set_xticks(range(len(labels)), labels)
            ax.set_xlim(-0.6, len(labels) - 0.4)
            ax.set_ylim(bottom=0, top=max(1e-6, ax.get_ylim()[1] * 1.18))
            ax.grid(axis="y", alpha=0.2)
    fig.suptitle("GD và Armijo · Trung vị theo seed", fontsize=16)
    fig.supxlabel("GD dùng α = 1/L. Các nhãn số là α₀L của Armijo. Cột cuối ghi số cặp cùng hội tụ / tổng số. Dấu — chỉ dữ liệu thiếu.", fontsize=10)
    fig.savefig(path, dpi=160)


def run_backtracking_cost(config):
    """Chay E3 tren P1, P2, P3 voi cung x0 va cung tieu chuan dung."""
    out, figs = thu_muc(config)
    seeds = lay_seeds(config)
    rows, common = [], []
    for code, prob in ba_bai_toan(config):
        L = prob.lipschitz_constant()
        print("E3", prob.name, flush=True)
        for seed in seeds:
            x0 = diem_dau(prob, seed, config)
            # Phuong an dau tien luon la GD voi alpha = 1/L.
            gd_time = None
            for label, ratio, opt in cac_phuong_an(config, L):
                armijo = isinstance(opt, ArmijoBacktracking)
                uid = f"E3_{prob.name}_s{seed}_{opt.name}_{ratio}"
                result = run_experiment(
                    prob, opt, x0.copy(), config, seed=seed,
                    owner_key=config["optimizers"][opt.name]["owner_key"], run_id=uid,
                )
                costs = do_chi_phi(result, armijo)
                elapsed = costs["time_to_tolerance_s"]
                if not armijo:
                    gd_time = elapsed
                # Ti so T / T_GD tinh theo cap truoc khi lay trung vi qua cac seed.
                time_ratio = None
                if gd_time is not None and gd_time > 0 and elapsed is not None:
                    time_ratio = elapsed / gd_time
                bound = can_so_lan_co(ratio, opt.c, opt.tau) if armijo else None
                rows.append(dict(
                    run_id=uid, problem=code, name=prob.name, seed=seed,
                    method=opt.name, method_label=label, L=L,
                    initial_step_L=ratio, initial_step=ratio / L,
                    c=opt.c if armijo else None, tau=opt.tau if armijo else None,
                    max_backtracks=opt.max_backtracks if armijo else None,
                    theoretical_backtrack_bound=bound, time_ratio_vs_gd=time_ratio, **costs,
                ))
                common.append(result_to_row(
                    result, optimizer_name=opt.name, problem_name=prob.name, size=str(prob.dim),
                    extra_notes={"experiment": "E3", "initial_step_L": ratio,
                                 "backtracks": costs["total_backtracks"],
                                 "function_calls": result.function_calls,
                                 "gradient_calls": result.gradient_calls,
                                 "L": L, "initial_step": ratio / L},
                ))

    ghi_csv(out / "backtracking_cost.csv", rows)
    ve_so_sanh(rows, figs / "backtracking_comparison.png")
    return common
