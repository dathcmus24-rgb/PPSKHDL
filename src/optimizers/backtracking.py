"""Phương án bổ sung B3 — Hạ gradient kèm dò đường lùi Armijo (Backtracking Line Search).

Phụ trách chính: TV1 (Giai đoạn 3).

Quy tắc Armijo (Slide Bài 6, trang 22):
    Khởi đầu mỗi vòng từ bước thử `alpha = alpha_0`, co `alpha <- tau * alpha` (`0 < tau < 1`)
    cho tới khi thỏa điều kiện giảm đủ:
        f(x_k - alpha * g_k) <= f(x_k) - c * alpha * ||g_k||_2^2

Nhiệm vụ cần cài đặt:
1. Lưu lại ở mỗi vòng lặp: bước thử ban đầu `alpha_0`, bước được chấp nhận `alpha_k`,
   số lần co bước (backtracks), tổng số lần tính `f` và `grad f`.
2. Xử lý an toàn trường hợp vượt `max_backtracks` hoặc bước co xuống dưới ngưỡng epsilon máy
   (gán trạng thái `numerical_failure` thay vì lặp vô hạn).
"""
