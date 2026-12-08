"""Phương án 3 — Gia tốc Nesterov hệ số cố định (Nesterov Accelerated Gradient - NAG).

Phụ trách chính: TV3 (Giai đoạn 3).

Công thức cập nhật cố định toàn dự án (Slide Bài 6, trang 25):
    Khởi tạo: x_{-1} = x_0
    Với k >= 0:
        y_k     = x_k + beta * (x_k - x_{k-1})
        x_{k+1} = y_k - alpha * grad f(y_k),      beta in [0, 1)
Biên ổn định lý thuyết trên hàm bậc hai SPD: `0 < alpha < 2 * (1 + beta) / ((1 + 2 * beta) * L)`.

Nhiệm vụ cần cài đặt:
1. Tính gradient tại điểm đẩy trước `y_k`, đồng thời minh bạch số lần gọi gradient nếu cần
   đánh giá `grad f(x_k)` để kiểm tra tiêu chuẩn dừng chung tại `x_k` (tránh thiên vị bộ đếm).
2. Đảm bảo khi `beta = 0` trùng khít với GD bước cố định.
"""
