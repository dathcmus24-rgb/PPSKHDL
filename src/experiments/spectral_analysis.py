"""Mô-đun phân tích phương trình đặc trưng và bán kính phổ lý thuyết (hệ truy hồi bậc hai).

Phụ trách chính: TV2 — Trần Tấn Đạt (24110141).

CẢNH BÁO CÁCH LY KIỂM CHỨNG:
- Mô-đun này CHỈ dùng để đối chứng lý thuyết, vẽ đường biên tham chiếu và sinh
  bản đồ bán kính phổ lý thuyết (`hb_spectral_radius.png`).
- TUYỆT ĐỐI KHÔNG gọi mô-đun này trong `src/optimizers/momentum.py` hoặc
  `src/stopping.py` để gán nhãn trạng thái thực nghiệm của quỹ đạo.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real
from pathlib import Path
from typing import Literal

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

HeavyBallMode = Literal[
    "zero_step",
    "overdamped_positive",
    "critical_positive",
    "underdamped_complex",
    "critical_negative",
    "overdamped_negative",
    "boundary",
    "unstable",
]


def _validate_positive_real(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} phải là số thực, nhận được {value!r}.")
    converted = float(value)
    if not math.isfinite(converted) or converted <= 0.0:
        raise ValueError(f"{field_name} phải hữu hạn và dương, nhận được {value!r}.")
    return converted


def _validate_nonnegative_real(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} phải là số thực, nhận được {value!r}.")
    converted = float(value)
    if not math.isfinite(converted) or converted < 0.0:
        raise ValueError(f"{field_name} phải hữu hạn và không âm, nhận được {value!r}.")
    return converted


def _validate_beta_scalar(beta: float) -> float:
    if isinstance(beta, bool) or not isinstance(beta, Real):
        raise ValueError(f"beta phải là số thực, nhận được {beta!r}.")
    converted = float(beta)
    if not math.isfinite(converted) or not (0.0 <= converted < 1.0):
        raise ValueError(f"beta phải hữu hạn và nằm trong [0, 1), nhận được {beta!r}.")
    return converted


def _validate_eigenvalues(eigenvalues: NDArray[np.floating] | Sequence[float]) -> NDArray[np.float64]:
    arr = np.asarray(eigenvalues, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("eigenvalues phải là mảng 1 chiều không rỗng.")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("Mọi trị riêng phải hữu hạn và dương (Hessian SPD).")
    return arr


def _validate_beta_input(
    beta: float | NDArray[np.floating] | Sequence[float],
) -> tuple[bool, NDArray[np.float64]]:
    if np.ndim(beta) == 0:
        val = _validate_beta_scalar(float(beta)) if not isinstance(beta, bool) else _validate_beta_scalar(beta)  # type: ignore[arg-type]
        return True, np.array(val, dtype=np.float64)
    arr = np.asarray(beta, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("beta phải không rỗng và hữu hạn.")
    if np.any((arr < 0.0) | (arr >= 1.0)):
        raise ValueError("Mọi giá trị beta phải nằm trong [0, 1).")
    return False, arr


def heavy_ball_roots(alpha: float, beta: float, eigval: float) -> tuple[complex, complex]:
    """Giải phương trình đặc trưng Heavy-ball: `r^2 - (1 + beta - alpha*lambda) r + beta = 0`.

    Xử lý riêng trường hợp suy biến `beta == 0` (đặc biệt khi `alpha * lambda == 1`,
    nghiệm kép `r = 0`) để tránh chia `0/0`. Khi `Delta < 0`, hai nghiệm phức liên
    hợp có mô-đun đúng bằng `sqrt(beta)`.
    """
    a = _validate_positive_real(alpha, "alpha")
    b_param = _validate_beta_scalar(beta)
    lam = _validate_positive_real(eigval, "eigval")

    if b_param == 0.0:
        return (complex(1.0 - a * lam, 0.0), 0.0j)

    b = 1.0 + b_param - a * lam
    disc = b * b - 4.0 * b_param

    if disc < 0.0:
        imag = 0.5 * math.sqrt(-disc)
        real = 0.5 * b
        return (complex(real, imag), complex(real, -imag))

    # Vì beta > 0 nên khi disc >= 0 luôn có b^2 >= 4*beta > 0, suy ra r1 != 0.
    sqrt_d = math.sqrt(disc)
    r1 = 0.5 * (b + math.copysign(sqrt_d, b))
    r2 = b_param / r1
    return (complex(r1, 0.0), complex(r2, 0.0))


def nesterov_roots(alpha: float, beta: float, eigval: float) -> tuple[complex, complex]:
    """Giải phương trình đặc trưng NAG cố định: `r^2 - (1+beta)(1-alpha*lambda) r + beta(1-alpha*lambda) = 0`.

    Xử lý riêng các trường hợp suy biến `alpha * lambda == 1` (hai nghiệm đều bằng 0)
    và `beta == 0` để tránh chia `0/0`.
    """
    a = _validate_positive_real(alpha, "alpha")
    b_param = _validate_beta_scalar(beta)
    lam = _validate_positive_real(eigval, "eigval")

    q = 1.0 - a * lam
    if q == 0.0:
        return (0.0j, 0.0j)
    if b_param == 0.0:
        return (complex(q, 0.0), 0.0j)

    b = (1.0 + b_param) * q
    c = b_param * q
    disc = b * b - 4.0 * c

    if disc < 0.0:
        imag = 0.5 * math.sqrt(-disc)
        real = 0.5 * b
        return (complex(real, imag), complex(real, -imag))

    sqrt_d = math.sqrt(disc)
    r1 = 0.5 * (b + math.copysign(sqrt_d, b))
    r2 = c / r1
    return (complex(r1, 0.0), complex(r2, 0.0))


def gd_spectral_radius(
    alpha: float,
    eigenvalues: NDArray[np.floating] | Sequence[float],
) -> float:
    """Tính bán kính phổ lý thuyết của GD: `max_i |1 - alpha * lambda_i|`."""
    a = _validate_positive_real(alpha, "alpha")
    eigs = _validate_eigenvalues(eigenvalues)
    return float(np.max(np.abs(1.0 - a * eigs)))


def _hb_mode_radius_array(
    s: NDArray[np.float64],
    beta: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Tính bán kính phổ Heavy-ball vectorized từ `t = |1 + beta - s|`.

    Công thức đóng:
        rho = sqrt(beta)                    nếu t <= 2 * sqrt(beta)
        rho = (t + sqrt(t^2 - 4*beta)) / 2  nếu t > 2 * sqrt(beta)
    """
    t = np.abs(1.0 + beta - s)
    sqrt_b = np.sqrt(beta)
    disc = t * t - 4.0 * beta
    return np.where(
        t <= 2.0 * sqrt_b,
        sqrt_b,
        0.5 * (t + np.sqrt(np.maximum(disc, 0.0))),
    )


def heavy_ball_spectral_radius(
    alpha: float,
    beta: float,
    eigenvalues: NDArray[np.floating] | Sequence[float],
) -> float:
    """Tính bán kính phổ lý thuyết của Heavy-ball trên tập trị riêng SPD."""
    a = _validate_positive_real(alpha, "alpha")
    b_param = _validate_beta_scalar(beta)
    eigs = _validate_eigenvalues(eigenvalues)
    radii = _hb_mode_radius_array(a * eigs, np.array(b_param, dtype=np.float64))
    return float(np.max(radii))


def nesterov_spectral_radius(
    alpha: float,
    beta: float,
    eigenvalues: NDArray[np.floating] | Sequence[float],
) -> float:
    """Tính bán kính phổ lý thuyết của NAG hệ số cố định trên tập trị riêng SPD."""
    a = _validate_positive_real(alpha, "alpha")
    b_param = _validate_beta_scalar(beta)
    eigs = _validate_eigenvalues(eigenvalues)
    max_rho = 0.0
    for lam in eigs:
        r1, r2 = nesterov_roots(a, b_param, float(lam))
        mode_rho = max(abs(r1), abs(r2))
        if mode_rho > max_rho:
            max_rho = mode_rho
    return float(max_rho)


def gd_stability_boundary_alpha_L() -> float:
    """Biên ổn định không thứ nguyên `alpha * L = 2` của GD trên hàm bậc hai SPD."""
    return 2.0


def gd_stability_boundary_alpha(L: float) -> float:
    """Biên ổn định bước học `alpha = 2 / L` của GD trên hàm bậc hai SPD."""
    return 2.0 / _validate_positive_real(L, "L")


def heavy_ball_stability_boundary_alpha_L(
    beta: float | NDArray[np.floating] | Sequence[float],
) -> float | NDArray[np.float64]:
    """Biên ổn định không thứ nguyên `alpha * L = 2 * (1 + beta)` của Heavy-ball."""
    is_scalar, arr = _validate_beta_input(beta)
    result = 2.0 * (1.0 + arr)
    return float(result) if is_scalar else result


def heavy_ball_stability_boundary_alpha(
    beta: float | NDArray[np.floating] | Sequence[float],
    L: float,
) -> float | NDArray[np.float64]:
    """Biên ổn định bước học `alpha = 2 * (1 + beta) / L` của Heavy-ball."""
    lip = _validate_positive_real(L, "L")
    boundary_alpha_L = heavy_ball_stability_boundary_alpha_L(beta)
    return boundary_alpha_L / lip


def nesterov_stability_boundary_alpha_L(
    beta: float | NDArray[np.floating] | Sequence[float],
) -> float | NDArray[np.float64]:
    """Biên ổn định không thứ nguyên `alpha * L = 2(1 + beta) / (1 + 2*beta)` của NAG cố định."""
    is_scalar, arr = _validate_beta_input(beta)
    result = 2.0 * (1.0 + arr) / (1.0 + 2.0 * arr)
    return float(result) if is_scalar else result


def nesterov_stability_boundary_alpha(
    beta: float | NDArray[np.floating] | Sequence[float],
    L: float,
) -> float | NDArray[np.float64]:
    """Biên ổn định bước học `alpha = 2(1 + beta) / ((1 + 2*beta) * L)` của NAG cố định."""
    lip = _validate_positive_real(L, "L")
    boundary_alpha_L = nesterov_stability_boundary_alpha_L(beta)
    return boundary_alpha_L / lip


def polyak_optimal_params(mu: float, L: float) -> dict[str, float]:
    """Tính bộ tham số tối ưu tiệm cận của Polyak trên hàm bậc hai SPD có phổ trong `[mu, L]`."""
    mu_val = _validate_positive_real(mu, "mu")
    L_val = _validate_positive_real(L, "L")
    if mu_val > L_val:
        raise ValueError(f"Phải thỏa 0 < mu <= L, nhận được mu={mu_val}, L={L_val}.")

    sqrt_L = math.sqrt(L_val)
    sqrt_mu = math.sqrt(mu_val)
    kappa = L_val / mu_val
    sqrt_k = math.sqrt(kappa)

    alpha_star = 4.0 / (sqrt_L + sqrt_mu) ** 2
    rho_star = (sqrt_k - 1.0) / (sqrt_k + 1.0)
    beta_star = rho_star * rho_star
    rho_gd_star = (kappa - 1.0) / (kappa + 1.0)

    return {
        "alpha_star": float(alpha_star),
        "beta_star": float(beta_star),
        "rho_star": float(rho_star),
        "rho_gd_star": float(rho_gd_star),
        "kappa": float(kappa),
        "alpha_star_L": float(alpha_star * L_val),
    }


def classify_heavy_ball_mode(
    alpha_lambda: float,
    beta: float,
    tol: float = 1e-12,
) -> HeavyBallMode:
    """Phân loại một trong 8 chế độ động lực học Heavy-ball theo `s = alpha * lambda`.

    Ba mốc chính với `0 < beta < 1`:
        a = (1 - sqrt(beta))^2 = ((1 - beta) / (1 + sqrt(beta)))^2   (tránh triệt tiêu)
        c = (1 + sqrt(beta))^2
        b = 2 * (1 + beta)

    Thứ tự ưu tiên tại biên (mỗi đầu vào hợp lệ luôn trả về ĐÚNG một nhãn):
        1. `zero_step`           : s <= eff_tol
        2. `boundary`            : |s - b| <= eff_tol
        3. `unstable`            : s > b + eff_tol
        4. `critical_positive`   : |s - a| <= eff_tol
        5. `critical_negative`   : |s - c| <= eff_tol
        6. `overdamped_positive` : s < a
        7. `underdamped_complex` : a < s < c  (bán kính phổ = sqrt(beta))
        8. `overdamped_negative` : c < s < b

    Quy ước suy biến khi `beta == 0`:
        Hai mốc `a` và `c` trùng nhau tại `s = 1` (nghiệm kép `r = 0`).
        Hàm quy ước gán nhãn duy nhất `"critical_positive"` tại `|s - 1| <= eff_tol`
        để không trùng với `"critical_negative"`.

    Chống chồng lấn dung sai:
        Với `0 < beta < 1`, dùng `eff_tol = min(tol, 0.25 * min(a, c - a, b - c))`
        để các cửa sổ quanh `0, a, c, b` không giao nhau kể cả khi `beta` rất gần `0`
        hoặc rất gần `1`.
    """
    s = _validate_nonnegative_real(alpha_lambda, "alpha_lambda")
    b_param = _validate_beta_scalar(beta)
    raw_tol = _validate_nonnegative_real(tol, "tol")

    if b_param == 0.0:
        eff_tol = min(raw_tol, 0.25)
        if s <= eff_tol:
            return "zero_step"
        if abs(s - 2.0) <= eff_tol:
            return "boundary"
        if s > 2.0 + eff_tol:
            return "unstable"
        if abs(s - 1.0) <= eff_tol:
            return "critical_positive"
        if s < 1.0:
            return "overdamped_positive"
        return "overdamped_negative"

    sqrt_b = math.sqrt(b_param)
    # Dạng tránh triệt tiêu số học khi beta tiến sát 1.
    a = ((1.0 - b_param) / (1.0 + sqrt_b)) ** 2
    c = (1.0 + sqrt_b) ** 2
    b = 2.0 * (1.0 + b_param)

    min_gap = min(a, c - a, b - c)
    eff_tol = min(raw_tol, 0.25 * min_gap) if min_gap > 0.0 else 0.0

    if s <= eff_tol:
        return "zero_step"
    if abs(s - b) <= eff_tol:
        return "boundary"
    if s > b + eff_tol:
        return "unstable"
    if abs(s - a) <= eff_tol:
        return "critical_positive"
    if abs(s - c) <= eff_tol:
        return "critical_negative"
    if s < a:
        return "overdamped_positive"
    if s < c:
        return "underdamped_complex"
    return "overdamped_negative"


def compute_hb_spectral_radius_grid(
    alpha_L_values: NDArray[np.floating] | Sequence[float],
    beta_values: NDArray[np.floating] | Sequence[float],
    kappa: float,
) -> NDArray[np.float64]:
    """Tính lưới 2D bán kính phổ lý thuyết `rho_HB` shape `(len(beta_values), len(alpha_L_values))`.

    Khai thác tính chất: vì `rho(T(lambda))` không giảm theo `t = |1 + beta - alpha*lambda|`
    và cực đại của `t` trên `[mu, L]` đạt tại hai đầu mút, chỉ cần đánh giá tại
    `mu = 1 / kappa` và `L = 1`:
        rho_HB = max(rho(T(mu)), rho(T(L))).
    """
    alpha_L_arr = np.asarray(alpha_L_values, dtype=np.float64)
    if alpha_L_arr.ndim != 1 or alpha_L_arr.size == 0:
        raise ValueError("alpha_L_values phải là mảng 1 chiều không rỗng.")
    if not np.all(np.isfinite(alpha_L_arr)) or np.any(alpha_L_arr <= 0.0):
        raise ValueError("Mọi giá trị alpha_L phải hữu hạn và dương.")

    _, beta_arr = _validate_beta_input(beta_values)
    if beta_arr.ndim != 1:
        raise ValueError("beta_values phải là mảng 1 chiều.")

    kappa_val = _validate_positive_real(kappa, "kappa")
    if kappa_val < 1.0:
        raise ValueError(f"kappa phải >= 1.0, nhận được {kappa_val}.")

    beta_col = beta_arr[:, None]
    s_L = alpha_L_arr[None, :]
    s_mu = s_L / kappa_val

    rho_L = _hb_mode_radius_array(s_L, beta_col)
    rho_mu = _hb_mode_radius_array(s_mu, beta_col)
    return np.maximum(rho_L, rho_mu)


def _build_hb_spectral_radius_figure(
    *,
    alpha_L_min: float = 0.1,
    alpha_L_max: float = 4.2,
    alpha_L_points: int = 120,
    beta_min: float = 0.0,
    beta_max: float = 0.98,
    beta_points: int = 100,
    kappas: Sequence[float] = (10.0, 100.0),
) -> Figure:
    """Dựng Figure bản đồ bán kính phổ lý thuyết với cột `colorbar` riêng qua `GridSpec`."""
    if len(kappas) == 0:
        raise ValueError("kappas phải có ít nhất một giá trị.")

    alpha_L_vals = np.linspace(alpha_L_min, alpha_L_max, alpha_L_points)
    beta_vals = np.linspace(beta_min, beta_max, beta_points)

    n_panels = len(kappas)
    fig = Figure(figsize=(6.2 * n_panels + 0.8, 5.0), dpi=150, constrained_layout=True)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(1, n_panels + 1, width_ratios=[1.0] * n_panels + [0.045])
    axes = [fig.add_subplot(gs[0, idx]) for idx in range(n_panels)]
    cax = fig.add_subplot(gs[0, n_panels])

    vmax = 1.5
    mappable = None

    for ax, kappa in zip(axes, kappas):
        grid = compute_hb_spectral_radius_grid(alpha_L_vals, beta_vals, float(kappa))
        grid_display = np.clip(grid, 0.0, vmax)

        mappable = ax.imshow(
            grid_display,
            origin="lower",
            aspect="auto",
            extent=[alpha_L_vals[0], alpha_L_vals[-1], beta_vals[0], beta_vals[-1]],
            vmin=0.0,
            vmax=vmax,
            cmap="viridis",
        )

        # Đường đồng mức lý thuyết tại rho = 1 của Heavy-ball cùng biên GD và Nesterov
        ax.axvline(
            gd_stability_boundary_alpha_L(),
            color="#ffffff",
            linestyle="--",
            linewidth=1.5,
            label="Biên GD (αL = 2)",
        )
        hb_edge = heavy_ball_stability_boundary_alpha_L(beta_vals)
        ax.plot(
            hb_edge,
            beta_vals,
            color="#ff4d4d",
            linewidth=2.0,
            label="Biên HB (αL = 2(1+β))",
        )
        nag_edge = nesterov_stability_boundary_alpha_L(beta_vals)
        ax.plot(
            nag_edge,
            beta_vals,
            color="#00e5ff",
            linestyle="-.",
            linewidth=1.7,
            label="Biên NAG cố định",
        )

        opt = polyak_optimal_params(1.0 / float(kappa), 1.0)
        ax.scatter(
            [opt["alpha_star_L"]],
            [opt["beta_star"]],
            color="#ffeb3b",
            edgecolors="#000000",
            s=70,
            zorder=5,
            label=f"Polyak tối ưu (ρ*={opt['rho_star']:.3f})",
        )

        ax.set_xlim(alpha_L_min, alpha_L_max)
        ax.set_ylim(beta_min, beta_max)
        ax.set_xlabel("αL")
        ax.set_ylabel("β")
        ax.set_title(f"Bán kính phổ lý thuyết ρ_HB (κ = {float(kappa):g})")
        ax.legend(loc="lower right", fontsize=8, framealpha=0.85)

    if mappable is not None:
        cbar = fig.colorbar(mappable, cax=cax)
        cbar.set_label("ρ_HB (cắt hiển thị tại 1.5)")

    fig.suptitle(
        "Bản đồ bán kính phổ lý thuyết Heavy-ball Momentum (đối chứng trên bậc hai SPD)",
        fontsize=11.5,
    )
    return fig


def plot_hb_spectral_radius(
    output_path: str | Path,
    *,
    alpha_L_min: float = 0.1,
    alpha_L_max: float = 4.2,
    alpha_L_points: int = 120,
    beta_min: float = 0.0,
    beta_max: float = 0.98,
    beta_points: int = 100,
    kappas: Sequence[float] = (10.0, 100.0),
) -> Path:
    """Vẽ bản đồ bán kính phổ lý thuyết Heavy-ball ra `output_path` (backend Agg, không cố định `results/`)."""
    fig = _build_hb_spectral_radius_figure(
        alpha_L_min=alpha_L_min,
        alpha_L_max=alpha_L_max,
        alpha_L_points=alpha_L_points,
        beta_min=beta_min,
        beta_max=beta_max,
        beta_points=beta_points,
        kappas=kappas,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out
