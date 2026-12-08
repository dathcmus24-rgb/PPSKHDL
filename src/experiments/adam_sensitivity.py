"""Thí nghiệm E12–E15 — Độ nhạy bước học và cơ chế thích nghi theo tọa độ của Adam.

Phụ trách chính: TV4 (Giai đoạn 4).

Đầu ra bàn giao:
- `results/adam_sensitivity.csv`
- `results/figures/adam_convergence.png`, `results/figures/adam_sensitivity.png`
- (Nếu chạy mở rộng P2): `results/adam_epsilon.csv`, `results/adam_rotation.csv`

Nhiệm vụ cần cài đặt:
1. E12: Quét `alpha in {1e-5, ..., 1.0}` trên P1, P2, P3 (>= 5 seed); ghi phân phối sai số, số vòng,
   thời gian và hiện tượng dao động không đơn điệu (không ép Adam vào ngưỡng `2/L`).
2. E13 (Mở rộng): Ảnh hưởng của `epsilon` ở mẫu số khi gradient nhỏ dần gần cực tiểu.
3. E14 (Mở rộng): So sánh Adam trên Quadratic đường chéo vs Quadratic xoay trực giao `Q Lambda Q^T`
   cùng phổ trị riêng để kiểm chứng tính phụ thuộc hệ trục tọa độ (Slide Bài 7, trang 26).
4. E15: Đối chiếu Adam với GD, Backtracking, Heavy-ball, Nesterov ở ngân sách tương đương trên 3 họ.
"""
