"""Tiêu chuẩn dừng dùng chung và bộ phân loại trạng thái quỹ đạo thực nghiệm.

Phụ trách chính: TV4 (Giai đoạn 2), phối hợp quy tắc biên với TV1.

Nhiệm vụ cần cài đặt:
1. Tiêu chuẩn dừng dùng chung cho mọi thuật toán (Mục 2.2.3 & Bài 6 tr. 14):
       ||grad f(x_k)||_2 <= eps_abs + eps_rel * ||grad f(x_0)||_2
2. Phân loại độc lập 5 trạng thái kết thúc dựa thuần túy trên dữ liệu quỹ đạo đo được
   (TUYỆT ĐỐI không dùng công thức bán kính phổ lý thuyết để gán nhãn thực nghiệm):
   - `converged`: đạt ngưỡng dừng gradient trước hoặc tại `max_iterations`.
   - `numerical_failure`: xuất hiện `NaN`, `Inf`, tràn số hoặc dò đường thất bại.
   - `diverged`: sai số vượt `divergence_factor * max(1.0, E_0)` và có xu hướng tăng kéo dài.
   - `oscillating`: dao động / đình trệ quanh biên trong cửa sổ `regression_window` cuối.
   - `contracting` / `unresolved`: chưa đạt dung sai nhưng độ dốc hồi quy log sai số âm rõ rệt,
     hoặc chưa đủ bằng chứng phân giải sát biên.
"""
