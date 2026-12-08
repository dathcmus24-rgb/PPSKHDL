"""Thí nghiệm E3 — Chi phí mỗi vòng lặp và hiệu quả của Armijo Backtracking.

Phụ trách chính: TV1 (Giai đoạn 4 & 5).

Đầu ra bàn giao:
- `results/backtracking_cost.csv`
- `results/figures/backtracking_comparison.png`

Nhiệm vụ cần cài đặt:
1. Khảo sát `alpha_0 * L in {0.1, 1, 2, 10, 100}` với `c = 1e-4, tau = 0.5` trên P1, P2, P3 (>= 5 seed).
2. Đo số lần giảm bước trung bình mỗi vòng, tổng số lần tính `f` và `grad f`, thời gian mỗi vòng
   và tổng thời gian đạt dung sai so với GD bước cố định.
"""
