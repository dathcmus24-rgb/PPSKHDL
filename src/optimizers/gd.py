"""Phương án 1 — Hạ gradient bước học cố định (Fixed-step Gradient Descent).

Phụ trách chính: TV1 (Giai đoạn 3).

Công thức cập nhật (Slide Bài 6, trang 16 & 19):
    x_{k+1} = x_k - alpha * grad f(x_k)
Ngưỡng ổn định lý thuyết trên hàm bậc hai SPD: `0 < alpha < 2 / L`.

Nhiệm vụ cần cài đặt:
1. Tuân thủ giao diện optimizer thống nhất do TV4 định nghĩa trong `src/experiment.py`.
2. Đọc bước học `alpha` (hoặc tỷ số không thứ nguyên `alpha * L`) từ cấu hình thí nghiệm.
3. Ghi nhận chính xác lịch sử quỹ đạo và số lần gọi gradient ở mỗi vòng lặp.
"""
