"""Kiểm thử mô-đun benchmark độ phức tạp Giai đoạn 5 (`complexity.py`, Tiêu chí T4).

Phụ trách: TV2 — Trần Tấn Đạt (24110141).

Toàn bộ tệp CSV và hình PNG được xuất vào `tmp_path`, TUYỆT ĐỐI không ghi vào `results/`.
"""

from __future__ import annotations

import copy
import csv
from pathlib import Path

import numpy as np
import pytest

from src.experiment import write_results_csv
from src.experiments.complexity import (
    BENCHMARK_METHODS,
    COMPLEXITY_CSV_COLUMNS,
    COMPLEXITY_SUMMARY_CSV_COLUMNS,
    _build_complexity_loglog_figure,
    collect_complexity_ket_qua_rows,
    fit_loglog_scaling,
    plot_complexity_loglog,
    run_complexity_benchmark,
    summarize_complexity_scaling,
    write_complexity_csv,
)
from src.metrics import validate_results_csv
from src.runtime import load_config

DETERMINISTIC_EXCLUDE = {
    "elapsed_time",
    "time_per_iteration",
    "time_ratio_vs_gd",
    "runner_peak_memory_bytes",
    "estimated_total_memory_bytes",
}


def _make_small_config() -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["runtime"]["warmup_runs"] = 0
    cfg["runtime"]["timing_repeats"] = 1
    cfg["runtime"]["dtype"] = "float64"
    return cfg


# 1. Hồi quy log-log trên dữ liệu giải tích & từ chối đầu vào không hợp lệ
def test_fit_loglog_scaling_exact_and_validation():
    xs = np.array([16.0, 64.0, 256.0, 1024.0])
    ys = 3.5 * (xs ** 1.25)
    fit = fit_loglog_scaling(xs, ys)
    np.testing.assert_allclose(fit["slope"], 1.25, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit["intercept"], np.log(3.5), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit["r_squared"], 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit["slope_std_err"], 0.0, atol=1e-12)
    assert fit["n_points"] == 4

    # Với đúng 2 điểm, slope_std_err phải là None
    fit2 = fit_loglog_scaling([1.0, 4.0], [2.0, 8.0])
    np.testing.assert_allclose(fit2["slope"], 1.0, rtol=1e-12)
    assert fit2["slope_std_err"] is None

    # Từ chối NaN/Inf, giá trị <= 0, < 2 điểm, x trùng nhau và khác độ dài
    for bad_x, bad_y in [
        ([1.0], [1.0]),
        ([1.0, 2.0], [1.0]),
        ([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]),
        ([1.0, np.nan, 4.0], [1.0, 2.0, 4.0]),
        ([1.0, 2.0, 4.0], [1.0, np.inf, 4.0]),
        ([0.0, 2.0, 4.0], [1.0, 2.0, 4.0]),
        ([1.0, 2.0, 4.0], [1.0, -2.0, 4.0]),
    ]:
        with pytest.raises(ValueError):
            fit_loglog_scaling(bad_x, bad_y)


# 2. Pipeline thu nhỏ đủ 5 thuật toán, ghép cặp seed, bộ nhớ không cộng trùng & CSV/PNG
def test_reduced_five_optimizer_benchmark_pipeline(tmp_path: Path):
    cfg = _make_small_config()
    sizes = [(32, 4), (64, 8), (128, 16)]
    seeds = [11, 22]

    rows, records = run_complexity_benchmark(
        cfg,
        sizes=sizes,
        fixed_iterations=20,
        feature_scale=1.0,
        correlation=0.9,
        init_seeds=seeds,
    )
    assert len(rows) == len(sizes) * len(seeds) * len(BENCHMARK_METHODS)
    assert len({r["run_id"] for r in rows}) == len(rows)

    for r in rows:
        assert r["iterations"] == 20
        assert r["completed_fixed_iterations"] is True
        assert r["runner_peak_memory_bytes"] is not None and r["runner_peak_memory_bytes"] > 0
        # Không cộng trùng trạng thái/workspace với runner peak
        assert r["estimated_total_memory_bytes"] == (
            r["data_bytes_analytic"] + r["runner_peak_memory_bytes"]
        )
        assert r["measurement_mode"] == "benchmark"
        assert r["feature_scale"] == pytest.approx(1.0)
        assert r["correlation"] == pytest.approx(0.9)

    # Kiểm tra ghép cặp dữ liệu/cấu hình & bất đẳng thức chi phí cho từng (size, seed)
    for m, d in sizes:
        for seed in seeds:
            group = {
                r["method"]: r
                for r in rows
                if r["m"] == m and r["d"] == d and r["init_seed"] == seed
            }
            assert set(group) == set(BENCHMARK_METHODS)
            assert len({g["problem"] for g in group.values()}) == 1
            assert len({g["data_seed"] for g in group.values()}) == 1

            # Tỷ số thời gian của GD bằng đúng 1.0
            assert group["gd"]["time_ratio_vs_gd"] == pytest.approx(1.0)
            for method, g in group.items():
                if method != "gd":
                    assert g["time_ratio_vs_gd"] == pytest.approx(
                        g["time_per_iteration"] / group["gd"]["time_per_iteration"]
                    )

            # Chi phí lời gọi thực tế & thứ tự bộ nhớ trạng thái
            assert group["nesterov"]["gradient_calls"] > group["gd"]["gradient_calls"]
            assert group["backtracking"]["function_calls"] >= group["gd"]["function_calls"]
            assert group["gd"]["state_bytes_analytic"] == 0
            assert group["backtracking"]["state_bytes_analytic"] == 0
            assert group["heavy_ball"]["state_bytes_analytic"] == d * 8
            assert group["nesterov"]["state_bytes_analytic"] == d * 8
            assert group["adam"]["state_bytes_analytic"] == 2 * d * 8

    # Kiểm tra độ dốc theo d = 2 * độ dốc theo md (cùng R^2) khi m = 8d
    summary = summarize_complexity_scaling(rows)
    assert len(summary) == len(BENCHMARK_METHODS) * 4
    for s in summary:
        assert s["all_completed_fixed_iterations"] is True
        assert s["n_sizes_complete"] == len(sizes)
        np.testing.assert_allclose(s["slope_vs_d"], 2.0 * s["slope_vs_md"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s["r_squared_vs_d"], s["r_squared_vs_md"], rtol=1e-12, atol=1e-12)

    # Xuất CSV chi tiết, tổng hợp và bảng chính 7 cột vào tmp_path
    p_comp = tmp_path / "complexity.csv"
    p_sum = tmp_path / "complexity_summary.csv"
    p_kq = tmp_path / "ket_qua.csv"
    assert write_complexity_csv(rows, p_comp, COMPLEXITY_CSV_COLUMNS) == len(rows)
    assert write_complexity_csv(summary, p_sum, COMPLEXITY_SUMMARY_CSV_COLUMNS) == len(summary)
    with p_comp.open("r", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == COMPLEXITY_CSV_COLUMNS
    with p_sum.open("r", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == COMPLEXITY_SUMMARY_CSV_COLUMNS

    kq_rows = collect_complexity_ket_qua_rows(records)
    assert write_results_csv(kq_rows, p_kq) == len(rows)
    assert validate_results_csv(p_kq) == len(rows)
    assert all(row["bo_nho_byte"] != "" and int(row["bo_nho_byte"]) > 0 for row in kq_rows)

    # Xuất hình PNG hợp lệ & kiểm tra bố cục 4 panel không chồng lấn
    out_png = plot_complexity_loglog(rows, tmp_path / "complexity_loglog.png", summary_rows=summary)
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    fig = _build_complexity_loglog_figure(rows, summary_rows=summary)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert len(fig.axes) == 4
    ax_a, ax_b, ax_c, ax_d = fig.axes
    bb_a = ax_a.get_window_extent(renderer)
    bb_b = ax_b.get_window_extent(renderer)
    bb_c = ax_c.get_window_extent(renderer)
    bb_d = ax_d.get_window_extent(renderer)
    assert bb_a.x1 < bb_b.x0
    assert bb_c.x1 < bb_d.x0
    assert bb_c.y1 < bb_a.y0
    assert bb_d.y1 < bb_b.y0


# 3. Lượt dừng sớm không được trộn vào hồi quy như lượt đủ vòng
def test_incomplete_runs_excluded_from_scaling_regression():
    cfg = _make_small_config()
    rows, _ = run_complexity_benchmark(
        cfg,
        sizes=[(32, 4), (64, 8), (128, 16)],
        fixed_iterations=15,
        init_seeds=[11],
    )
    # Giả lập kích cỡ lớn nhất của GD bị dừng sớm
    modified = [dict(r) for r in rows]
    for r in modified:
        if r["method"] == "gd" and r["m"] == 128:
            r["iterations"] = 5
            r["completed_fixed_iterations"] = False
            r["status"] = "numerical_failure"
            r["time_ratio_vs_gd"] = None

    summary = summarize_complexity_scaling(modified)
    gd_tpi = next(s for s in summary if s["method"] == "gd" and s["metric"] == "time_per_iteration")
    assert gd_tpi["all_completed_fixed_iterations"] is False
    assert gd_tpi["n_sizes_total"] == 3
    assert gd_tpi["n_sizes_complete"] == 2
    assert gd_tpi["slope_std_err_vs_md"] is None  # chỉ còn 2 điểm hợp lệ


# 4. Tính tái lập giữa 2 lần chạy cùng cấu hình trên các cột xác định
def test_complexity_reproducibility_deterministic_columns():
    cfg = _make_small_config()
    rows_1, _ = run_complexity_benchmark(
        cfg,
        sizes=[(32, 4), (64, 8)],
        fixed_iterations=12,
        init_seeds=[11, 22],
    )
    rows_2, _ = run_complexity_benchmark(
        cfg,
        sizes=[(32, 4), (64, 8)],
        fixed_iterations=12,
        init_seeds=[11, 22],
    )
    assert len(rows_1) == len(rows_2)
    for r1, r2 in zip(rows_1, rows_2):
        for col in COMPLEXITY_CSV_COLUMNS:
            if col in DETERMINISTIC_EXCLUDE:
                continue
            assert r1[col] == r2[col], f"Lệch cột xác định {col} tại {r1['run_id']}"
