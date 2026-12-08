"""Thí nghiệm nghịch E10 (bắt buộc), E11 (mở rộng) và tổng hợp Bảng quyết định (Tiêu chí T2).

Phụ trách chính: TV3 (Giai đoạn 5).

Đầu ra bàn giao:
- `results/counterexample.csv`
- `results/figures/counterexample.png`
- `results/decision_table.csv` (tối thiểu 4 dòng theo yêu cầu riêng của Hướng B, trang 7 Mô tả)

Nhiệm vụ cần cài đặt:
1. E10 (Bắt buộc — Mục 1.3): Trên `f(x) = 0.5 * (x_1^2 + 10 * x_2^2)` (`L = 10`), chạy GD, Heavy-ball
   và Nesterov với cùng `beta = 0.9, alpha = 0.16, x0 = [1.0, 1.0]`. Chứng minh bằng quỹ đạo số liệu
   rằng phương án gia tốc Nesterov phân kỳ (do vượt biên `3.8 / 28 ≈ 0.135714`) trong khi GD (biên `0.2`)
   và Heavy-ball (biên `0.38`) hội tụ.
2. E11 (Mở rộng): Trường hợp bài toán điều kiện tốt (`kappa` nhỏ) mà GD bước `1/L` thắng Backtracking
   về tổng thời gian nhờ không tốn chi phí gọi `f` dò đường.
3. Xuất `results/decision_table.csv` rút trực tiếp từ số liệu chạy thật của nhóm (>= 4 dòng định lượng
   có `run_id` truy vết và chỉ ra ít nhất 1 trường hợp lựa chọn mặc định phổ biến là sai).
"""
