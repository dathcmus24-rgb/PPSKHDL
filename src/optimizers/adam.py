"""Phương án 4 — Adam (Đại diện nhóm thuật toán có bước học thích nghi theo tọa độ).

Phụ trách chính: TV4 (Giai đoạn 3).

Công thức cập nhật full-batch với t = 1, 2, ... (Slide Bài 7, trang 23):
    Khởi tạo: m_0 = 0, v_0 = 0
    g_t     = grad f(x_{t-1})
    m_t     = beta1 * m_{t-1} + (1 - beta1) * g_t
    v_t     = beta2 * v_{t-1} + (1 - beta2) * (g_t ** 2)
    m_hat_t = m_t / (1 - beta1 ** t)
    v_hat_t = v_t / (1 - beta2 ** t)
    x_t     = x_{t-1} - alpha * m_hat_t / (sqrt(v_hat_t) + epsilon)

Nhiệm vụ cần cài đặt:
1. Cài đặt đúng thứ tự đánh số bước `t >= 1` cho hiệu chỉnh độ chệch (bias correction).
2. Đọc `alpha`, `beta1`, `beta2`, `epsilon` hoàn toàn từ cấu hình thí nghiệm.
"""
