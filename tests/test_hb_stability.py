"""Kiểm thử mô-đun thực nghiệm Giai đoạn 4 (`hb_stability.py`) trên cấu hình thu nhỏ.

Phụ trách: TV2 — Trần Tấn Đạt (24110141).

Nguyên tắc kiểm thử:
- Toàn bộ CSV và hình PNG được xuất vào `tmp_path`, TUYỆT ĐỐI không ghi vào `results/`.
- Chỉ chạy cấu hình thu nhỏ (kiểm thử kỹ thuật pipeline, không chạy quét chính thức
  khi `report/du_doan.md` chưa được khóa đủ cả 4 thành viên).
"""

from __future__ import annotations

import copy
import csv
from pathlib import Path

import numpy as np
import pytest
import yaml

import src.experiments.hb_stability as hb_mod
from src.experiment import write_results_csv
from src.experiments.hb_stability import (
    THRESHOLD_CSV_COLUMNS,
    TRIAL_CSV_COLUMNS,
    _build_hb_stability_map_figure,
    _build_quadratic_problem,
    _execute_trial,
    attach_theoretical_comparison,
    collect_ket_qua_rows,
    extract_threshold_interval,
    plot_hb_stability_map,
    plot_hb_vs_gd,
    plot_main_stability_result,
    run_e4_beta_thresholds,
    run_e5_stability_heatmap,
    run_e6_kappa_convergence,
    run_e7_hb_vs_gd_and_logistic,
    sample_problem_initial_point,
    write_dict_csv,
)
from src.experiments.spectral_analysis import plot_hb_spectral_radius
from src.metrics import validate_results_csv
from src.optimizers.momentum import HeavyBallMomentum
from src.problems.ridge import ridge_from_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
DETERMINISTIC_EXCLUDE = {"elapsed_time", "time_per_iteration", "memory_bytes"}


def _make_small_config(max_iterations: int = 80, boundary_max_iterations: int = 120) -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    small = copy.deepcopy(cfg)
    small["seeds"]["initialization"] = [11, 22]
    small["runtime"]["warmup_runs"] = 0
    small["runtime"]["timing_repeats"] = 1
    small["stopping"]["max_iterations"] = max_iterations
    small["stopping"]["boundary_max_iterations"] = boundary_max_iterations
    small["stopping"]["regression_window"] = 10
    small["problems"]["quadratic"]["dim"] = 6
    small["problems"]["ridge"]["n_samples"] = 40
    small["problems"]["ridge"]["dim"] = 6
    small["problems"]["logistic"]["n_samples"] = 40
    small["problems"]["logistic"]["dim"] = 6
    return small


def _expand(table: list[tuple[float, int, int, int]]) -> list[dict]:
    """Tạo danh sách bản ghi giả lập từ `(alpha_L, n_S, n_U, n_D)`."""
    rows: list[dict] = []
    for alpha_L, n_s, n_u, n_d in table:
        rows.extend({"alpha_L": alpha_L, "status": "converged"} for _ in range(n_s))
        rows.extend({"alpha_L": alpha_L, "status": "unresolved"} for _ in range(n_u))
        rows.extend({"alpha_L": alpha_L, "status": "diverged"} for _ in range(n_d))
    return rows


# 1. Kiểm thử trích khoảng ngưỡng (kể cả mọi ca biên & độc lập lý thuyết)
def test_extract_threshold_interval_all_cases(monkeypatch: pytest.MonkeyPatch):
    # Chứng minh không bao giờ gọi công thức biên lý thuyết trong lúc trích khoảng ngưỡng
    def _forbid(*args, **kwargs):
        raise AssertionError("Không được gọi biên lý thuyết khi trích ngưỡng thực nghiệm!")

    monkeypatch.setattr(hb_mod, "heavy_ball_stability_boundary_alpha_L", _forbid)

    # Ví dụ giả lập beta = 0.9: đa số [3.70, 3.85], đồng thuận tuyệt đối [3.60, 3.90]
    sim = _expand([
        (3.60, 5, 0, 0),
        (3.70, 4, 1, 0),
        (3.75, 2, 3, 0),
        (3.80, 0, 5, 0),
        (3.85, 0, 2, 3),
        (3.90, 0, 0, 5),
    ])
    res = extract_threshold_interval(sim)
    assert res["n_seeds"] == 5
    maj = res["majority"]
    una = res["unanimous"]
    assert maj["resolved"] is True
    assert maj["is_monotone"] is True
    assert maj["alpha_L_minus"] == pytest.approx(3.70)
    assert maj["alpha_L_plus"] == pytest.approx(3.85)
    assert maj["midpoint"] == pytest.approx(3.775)
    assert maj["half_width"] == pytest.approx(0.075)
    assert maj["stable_rate_at_minus"] == pytest.approx(0.8)
    assert maj["converged_rate_at_minus"] == pytest.approx(0.8)
    assert maj["unstable_rate_at_plus"] == pytest.approx(0.6)
    assert maj["n_transitional_between"] == 2
    assert maj["status_note"] == "unresolved_band"

    assert una["resolved"] is True
    assert una["alpha_L_minus"] == pytest.approx(3.60)
    assert una["alpha_L_plus"] == pytest.approx(3.90)
    assert una["stable_rate_at_minus"] == pytest.approx(1.0)
    assert una["converged_rate_at_minus"] == pytest.approx(1.0)
    assert una["unstable_rate_at_plus"] == pytest.approx(1.0)
    assert una["n_transitional_between"] == 4

    # Biên rõ ràng
    clear = extract_threshold_interval(_expand([(1.0, 3, 0, 0), (2.0, 0, 0, 3)]))
    assert clear["majority"]["status_note"] == "clear_boundary"
    assert clear["majority"]["n_transitional_between"] == 0

    # Toàn bộ ổn định -> thiếu cận trên
    all_s = extract_threshold_interval(_expand([(1.0, 2, 0, 0), (2.0, 2, 0, 0)]))
    assert all_s["majority"]["resolved"] is False
    assert all_s["majority"]["alpha_L_plus"] is None
    assert all_s["majority"]["stable_rate_at_minus"] == pytest.approx(1.0)
    assert all_s["majority"]["unstable_rate_at_plus"] is None
    assert all_s["majority"]["status_note"] == "no_unstable_upper_bound"

    # Toàn bộ mất ổn định -> thiếu cận dưới
    all_d = extract_threshold_interval(_expand([(3.0, 0, 0, 2), (4.0, 0, 0, 2)]))
    assert all_d["majority"]["resolved"] is False
    assert all_d["majority"]["alpha_L_minus"] is None
    assert all_d["majority"]["stable_rate_at_minus"] is None
    assert all_d["majority"]["converged_rate_at_minus"] is None
    assert all_d["majority"]["unstable_rate_at_plus"] == pytest.approx(1.0)
    assert all_d["majority"]["status_note"] == "no_stable_lower_bound"

    # Toàn bộ unresolved -> không tự suy ra ngưỡng
    all_u = extract_threshold_interval(_expand([(1.0, 0, 5, 0), (2.0, 0, 5, 0)]))
    assert all_u["majority"]["resolved"] is False
    assert all_u["majority"]["alpha_L_minus"] is None
    assert all_u["majority"]["alpha_L_plus"] is None
    assert all_u["majority"]["stable_rate_at_minus"] is None
    assert all_u["majority"]["converged_rate_at_minus"] is None
    assert all_u["majority"]["unstable_rate_at_plus"] is None
    assert all_u["majority"]["status_note"] == "all_unresolved"

    # Trường hợp không đơn điệu: có điểm ổn định phía sau điểm mất ổn định
    non_mono = extract_threshold_interval(_expand([
        (1.0, 5, 0, 0),
        (2.0, 0, 0, 5),
        (3.0, 4, 1, 0),
    ]))
    assert non_mono["majority"]["is_monotone"] is False
    assert non_mono["majority"]["resolved"] is False
    assert non_mono["majority"]["status_note"] == "non_monotone_transition"

    # Ngưỡng đa số thích nghi theo số seed động (N=2 -> cần 2/2; N=3 -> cần 2/3)
    n2 = extract_threshold_interval(_expand([(1.0, 1, 1, 0)]))
    assert n2["majority"]["status_note"] == "all_unresolved"
    n3 = extract_threshold_interval(_expand([(1.0, 2, 1, 0), (2.0, 1, 0, 2)]))
    assert n3["majority"]["resolved"] is True
    assert n3["majority"]["alpha_L_minus"] == pytest.approx(1.0)
    assert n3["majority"]["alpha_L_plus"] == pytest.approx(2.0)

    # Đối chiếu hậu kiểm tách biệt
    monkeypatch.undo()
    checked = attach_theoretical_comparison(maj, beta=0.9)
    assert checked["theory_alpha_L"] == pytest.approx(3.8)
    assert checked["theory_in_interval"] is True
    assert checked["relative_error"] == pytest.approx(abs(3.775 - 3.8) / 3.8)


# 2. Lượt chạy chạm ngân sách không được ghi nhận nhầm là hội tụ
def test_budget_censored_run_is_flagged():
    cfg = _make_small_config(max_iterations=12, boundary_max_iterations=20)
    rows, _ = run_e6_kappa_convergence(
        cfg,
        quadratic_kappas=[1000.0],
        ridge_cases=[],
        init_seeds=[11],
    )
    gd_row = next(r for r in rows if r["method"] == "gd_1_over_L")
    assert gd_row["status"] != "converged"
    assert gd_row["hit_budget"] is True
    assert gd_row["converged_iterations"] is None
    assert gd_row["iterations"] == 12


# 3. Pipeline thu nhỏ E4–E7, ghép cặp HB/GD, run_id duy nhất, schema CSV & đồ thị
def test_reduced_e4_to_e7_pipeline_csv_and_plots(tmp_path: Path):
    cfg = _make_small_config(max_iterations=60, boundary_max_iterations=90)

    e4_raw, e4_thr, e4_rec = run_e4_beta_thresholds(
        cfg,
        coarse_alpha_L_values=[0.8, 2.2, 4.1],
        refined_points=4,
        beta_grid=[0.0, 0.9],
        quadratic_kappas=[10.0],
        ridge_configs=[],
        init_seeds=[11, 22],
    )
    # Tầng coarse và tầng refined được lưu tách riêng và không trộn max_iterations
    stages = {r["sweep_stage"] for r in e4_raw}
    assert "coarse" in stages
    assert "refined" in stages
    for t in e4_thr:
        expected_limit = 60 if t["sweep_stage"] == "coarse" else 90
        assert t["max_iterations"] == expected_limit

    e5_rows, e5_rec = run_e5_stability_heatmap(
        cfg,
        alpha_L_values=[0.8, 2.4, 4.1],
        beta_values=[0.0, 0.9],
        kappas=[10.0, 100.0],
        init_seeds=[11, 22],
    )
    assert len(e5_rows) == 3 * 2 * 2 * 2

    e6_rows, e6_rec = run_e6_kappa_convergence(
        cfg,
        quadratic_kappas=[1.0, 10.0],
        ridge_cases=[(1.0, 0.0)],
        init_seeds=[11, 22],
    )
    e7_rows, e7_rec = run_e7_hb_vs_gd_and_logistic(
        cfg,
        same_step_alpha_L=[2.8],
        logistic_cases=[(1.0, 0.0)],
        logistic_betas=[0.0, 0.9],
        logistic_alpha_L_grid=[1.0, 3.0],
        init_seeds=[11, 22],
    )

    # Kiểm tra ghép cặp dữ liệu & điểm đầu trong E7a same_step
    same_step = [r for r in e7_rows if r["experiment"] == "E7a" and r["comparison_protocol"] == "same_step"]
    for fam in ("P1_quadratic", "P2_ridge"):
        pair = [r for r in same_step if r["problem_family"] == fam and r["init_seed"] == 11]
        assert {r["method"] for r in pair} == {"gd", "heavy_ball"}
        assert pair[0]["data_seed"] == pair[1]["data_seed"]
        assert pair[0]["alpha"] == pytest.approx(pair[1]["alpha"])
        assert pair[0]["max_iterations"] == pair[1]["max_iterations"]

    # Kiểm tra E7b ghi đủ L_global, L_local và tỷ số L_local/L_global
    e7b = [r for r in e7_rows if r["experiment"] == "E7b"]
    assert len(e7b) == 1 * 2 * 2 * 2
    for r in e7b:
        assert r["L_global"] is not None and r["L_local"] is not None
        assert r["L_local_over_L_global"] == pytest.approx(r["L_local"] / r["L_global"])

    # run_id duy nhất trên toàn bộ các lượt đo
    all_rows = [*e4_raw, *e5_rows, *e6_rows, *e7_rows]
    run_ids = [r["run_id"] for r in all_rows]
    assert len(run_ids) == len(set(run_ids))

    # Schema CSV phụ trợ và bảng chính 7 cột (qua validate_results_csv của TV4)
    p_thr = tmp_path / "hb_thresholds.csv"
    p_stab = tmp_path / "hb_stability.csv"
    p_conv = tmp_path / "hb_convergence.csv"
    assert write_dict_csv(e4_thr, p_thr, THRESHOLD_CSV_COLUMNS) == len(e4_thr)
    assert write_dict_csv(e5_rows, p_stab, TRIAL_CSV_COLUMNS) == len(e5_rows)
    assert write_dict_csv([*e6_rows, *e7_rows], p_conv, TRIAL_CSV_COLUMNS) == len(e6_rows) + len(e7_rows)

    with p_thr.open("r", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == THRESHOLD_CSV_COLUMNS
    with p_stab.open("r", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == TRIAL_CSV_COLUMNS

    ket_qua_rows = collect_ket_qua_rows([*e4_rec, *e5_rec, *e6_rec, *e7_rec])
    assert len(ket_qua_rows) == len(all_rows)
    p_kq = tmp_path / "ket_qua.csv"
    assert write_results_csv(ket_qua_rows, p_kq) == len(ket_qua_rows)
    assert validate_results_csv(p_kq) == len(ket_qua_rows)

    # Xuất đủ 4 đồ thị PNG vào tmp_path
    out_main = plot_main_stability_result(e5_rows, tmp_path / "main_stability_result.png")
    out_map = plot_hb_stability_map(e5_rows, e4_thr, tmp_path / "hb_stability_map.png")
    out_vs = plot_hb_vs_gd([*e6_rows, *e7_rows], tmp_path / "hb_vs_gd.png")
    out_spec = plot_hb_spectral_radius(tmp_path / "hb_spectral_radius.png", alpha_L_points=20, beta_points=15)
    for png in (out_main, out_map, out_vs, out_spec):
        assert png.is_file()
        assert png.stat().st_size > 1000
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# 4. Kiểm thử tính tái lập (hai lần chạy cùng config cho mọi cột xác định giống nhau)
def test_e5_reproducibility_deterministic_columns():
    cfg = _make_small_config(max_iterations=40, boundary_max_iterations=60)
    rows_1, _ = run_e5_stability_heatmap(
        cfg,
        alpha_L_values=[0.8, 2.5, 4.1],
        beta_values=[0.0, 0.9],
        kappas=[10.0],
        init_seeds=[11, 22],
    )
    rows_2, _ = run_e5_stability_heatmap(
        cfg,
        alpha_L_values=[0.8, 2.5, 4.1],
        beta_values=[0.0, 0.9],
        kappas=[10.0],
        init_seeds=[11, 22],
    )
    assert len(rows_1) == len(rows_2)
    for r1, r2 in zip(rows_1, rows_2):
        for col in TRIAL_CSV_COLUMNS:
            if col in DETERMINISTIC_EXCLUDE:
                continue
            assert r1[col] == r2[col], f"Lệch cột xác định {col} tại {r1['run_id']}"


# 5. Đối chứng `phase_scan` vs `benchmark` đầy đủ trên 6 chế độ động lực học
@pytest.mark.parametrize(
    "case_name, kappa, alpha_L, beta, max_iters",
    [
        ("fast_converge", 1.0, 1.0, 0.0, 80),
        ("contracting_budget", 100.0, 0.05, 0.0, 50),
        ("oscillating_slow", 10.0, 3.799, 0.9, 80),
        ("diverged", 10.0, 4.5, 0.9, 80),
        ("numerical_failure", 10.0, 1e160, 0.0, 20),
        ("boundary_exact", 10.0, 2.0, 0.0, 80),
    ],
)
def test_phase_scan_matches_full_benchmark_across_regimes(
    case_name: str,
    kappa: float,
    alpha_L: float,
    beta: float,
    max_iters: int,
):
    fast_cfg = _make_small_config(max_iterations=max_iters, boundary_max_iterations=max_iters + 20)
    full_cfg = copy.deepcopy(fast_cfg)
    full_cfg["runtime"]["warmup_runs"] = 1
    full_cfg["runtime"]["timing_repeats"] = 3

    problem = _build_quadratic_problem(fast_cfg, kappa)
    L = float(problem.lipschitz_constant())
    alpha = alpha_L / L
    x0 = sample_problem_initial_point(problem, 11, dominant_mode_weight=0.2, dtype="float64")
    data_seed = int(fast_cfg["seeds"]["data_generation"])

    fast_rec = _execute_trial(
        problem=problem,
        problem_family="P1_quadratic",
        optimizer=HeavyBallMomentum(alpha=alpha, beta=beta),
        x0=x0,
        config=fast_cfg,
        experiment="TEST",
        sweep_stage="grid",
        comparison_protocol="equivalence_check",
        method="heavy_ball",
        alpha=alpha,
        alpha_L=alpha_L,
        beta=beta,
        data_seed=data_seed,
        init_seed=11,
        owner_key="TV2",
        run_id=f"eq_{case_name}",
        boundary=False,
        measurement_mode="phase_scan",
    )
    full_rec = _execute_trial(
        problem=problem,
        problem_family="P1_quadratic",
        optimizer=HeavyBallMomentum(alpha=alpha, beta=beta),
        x0=x0,
        config=full_cfg,
        experiment="TEST",
        sweep_stage="grid",
        comparison_protocol="equivalence_check",
        method="heavy_ball",
        alpha=alpha,
        alpha_L=alpha_L,
        beta=beta,
        data_seed=data_seed,
        init_seed=11,
        owner_key="TV2",
        run_id=f"eq_{case_name}",
        boundary=False,
        measurement_mode="benchmark",
    )

    assert fast_rec.result.status == full_rec.result.status
    assert fast_rec.result.iterations == full_rec.result.iterations
    assert fast_rec.result.solution_error == full_rec.result.solution_error
    assert fast_rec.result.objective_gap == full_rec.result.objective_gap
    assert fast_rec.result.function_calls == full_rec.result.function_calls
    assert fast_rec.result.gradient_calls == full_rec.result.gradient_calls
    np.testing.assert_array_equal(fast_rec.result.x_final, full_rec.result.x_final)
    assert fast_rec.row["memory_bytes"] is None
    assert fast_rec.result.memory_bytes is None
    assert full_rec.result.memory_bytes is not None and full_rec.result.memory_bytes >= 0
    if case_name == "fast_converge":
        assert fast_rec.result.status == "converged"
    elif case_name == "contracting_budget":
        assert fast_rec.result.status == "contracting"
    elif case_name == "diverged":
        assert fast_rec.result.status == "diverged"
    elif case_name == "numerical_failure":
        assert fast_rec.result.status == "numerical_failure"


# 6. Tái sử dụng hợp lệ E5 -> E4 và loại trùng trong ket_qua.csv
def test_e5_to_e4_reuse_exact_and_no_ket_qua_duplication(tmp_path: Path):
    cfg = _make_small_config(max_iterations=50, boundary_max_iterations=70)
    alpha_vals = [0.8, 2.5, 4.1]
    e5_betas = [0.0, 0.6, 0.9]
    e4_betas = [0.0, 0.3, 0.9]  # Giao nhau 2 mức: 0.0 và 0.9

    e5_rows, e5_rec = run_e5_stability_heatmap(
        cfg,
        alpha_L_values=alpha_vals,
        beta_values=e5_betas,
        kappas=[10.0],
        init_seeds=[11, 22],
    )
    e4_reused_raw, _, e4_reused_rec = run_e4_beta_thresholds(
        cfg,
        coarse_alpha_L_values=alpha_vals,
        refined_points=0,
        beta_grid=e4_betas,
        quadratic_kappas=[10.0],
        ridge_configs=[],
        init_seeds=[11, 22],
        reuse_records=e5_rec,
    )
    e4_fresh_raw, _, _ = run_e4_beta_thresholds(
        cfg,
        coarse_alpha_L_values=alpha_vals,
        refined_points=0,
        beta_grid=e4_betas,
        quadratic_kappas=[10.0],
        ridge_configs=[],
        init_seeds=[11, 22],
        reuse_records=None,
    )

    e5_ids = {r["run_id"] for r in e5_rows}
    expected_reused = 2 * len(alpha_vals) * 2
    reused_recs = [r for r in e4_reused_rec if r.reused]
    assert len(reused_recs) == expected_reused
    for rec in reused_recs:
        assert rec.row["source_run_id"] in e5_ids
    for rec in e4_reused_rec:
        if not rec.reused:
            assert rec.row["source_run_id"] == ""

    # Mọi cột số học/trạng thái phải giống hệt khi chạy lại không reuse
    for r_reused, r_fresh in zip(e4_reused_raw, e4_fresh_raw):
        for col in TRIAL_CSV_COLUMNS:
            if col in DETERMINISTIC_EXCLUDE or col == "source_run_id":
                continue
            assert r_reused[col] == r_fresh[col]

    # collect_ket_qua_rows không được ghi trùng các lượt đã tái sử dụng
    kq_rows = collect_ket_qua_rows([*e5_rec, *e4_reused_rec])
    expected_unique = len(e5_rec) + len(e4_reused_rec) - expected_reused
    assert len(kq_rows) == expected_unique
    p_kq = tmp_path / "ket_qua_reused.csv"
    assert write_results_csv(kq_rows, p_kq) == expected_unique
    assert validate_results_csv(p_kq) == expected_unique
    assert all("memory_measured=false" in row["ghi_chu"] for row in kq_rows)
    assert all(row["bo_nho_byte"] == "" for row in kq_rows)

    # Đổi max_iterations -> KHÔNG được phép tái sử dụng
    diff_cfg = _make_small_config(max_iterations=55, boundary_max_iterations=70)
    _, _, e4_diff_rec = run_e4_beta_thresholds(
        diff_cfg,
        coarse_alpha_L_values=alpha_vals,
        refined_points=0,
        beta_grid=e4_betas,
        quadratic_kappas=[10.0],
        ridge_configs=[],
        init_seeds=[11, 22],
        reuse_records=e5_rec,
    )
    assert sum(1 for r in e4_diff_rec if r.reused) == 0


# 7. Bảo vệ trường hợp dim == 1 và dominant_mode_weight == 0.0
def test_sample_initial_point_dim1_zero_weight():
    cfg = _make_small_config()
    cfg["problems"]["ridge"]["dim"] = 1
    problem = ridge_from_config(cfg, feature_scale=1.0, correlation=0.0)
    w_ref = np.asarray(problem.reference_solution(), dtype=np.float64)
    radius = 2.5
    x0 = sample_problem_initial_point(
        problem,
        11,
        dominant_mode_weight=0.0,
        initial_radius=radius,
        dtype="float64",
    )
    assert x0.shape == (1,)
    assert np.all(np.isfinite(x0))
    assert float(np.linalg.norm(x0 - w_ref)) == pytest.approx(radius)


# 8. Kiểm thử bố cục `hb_stability_map`: colorbar không chồng lên panel và legend
def test_hb_stability_map_layout_no_colorbar_overlap():
    cfg = _make_small_config(max_iterations=40, boundary_max_iterations=60)
    e5_rows, _ = run_e5_stability_heatmap(
        cfg,
        alpha_L_values=[0.8, 2.4, 4.1],
        beta_values=[0.0, 0.9],
        kappas=[10.0, 100.0],
        init_seeds=[11, 22],
    )
    _, e4_thr, _ = run_e4_beta_thresholds(
        cfg,
        coarse_alpha_L_values=[0.8, 2.4, 4.1],
        refined_points=0,
        beta_grid=[0.0, 0.9],
        quadratic_kappas=[10.0, 100.0],
        ridge_configs=[],
        init_seeds=[11, 22],
    )
    fig = _build_hb_stability_map_figure(e5_rows, e4_thr)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    assert len(fig.axes) == 3
    ax_left, ax_right, cax = fig.axes
    bb_left = ax_left.get_window_extent(renderer)
    bb_right = ax_right.get_window_extent(renderer)
    bb_cax = cax.get_window_extent(renderer)

    assert bb_left.x1 < bb_right.x0
    assert bb_right.x1 < bb_cax.x0
    for ax in (ax_left, ax_right):
        leg = ax.get_legend()
        assert leg is not None
        assert leg.get_window_extent(renderer).x1 < bb_cax.x0
