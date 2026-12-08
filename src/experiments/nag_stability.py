"""Thí nghiệm E8 & E9 — Miền ổn định Nesterov (NAG) và đối chiếu cơ chế GD / HB / NAG.

Phụ trách chính: TV3 (Giai đoạn 4).

Đầu ra bàn giao:
- `results/nag_stability.csv`, `results/nag_thresholds.csv`, `results/nag_comparison.csv`
- `results/figures/nag_stability.png`, `results/figures/gd_hb_nag_comparison.png`

Nhiệm vụ cần cài đặt:
1. E8: Quét lưới `(alpha * L, beta)` tương thích với TV2 trên P1, P2 và khảo sát P3; đối chiếu với
   đường biên thu hẹp `alpha * L = 2(1 + beta) / (1 + 2 * beta)`.
2. E9: So sánh GD, Heavy-ball và Nesterov ở hai chế độ tách biệt:
   - Cùng bước học `(alpha, beta)` để bóc tách khác biệt cơ chế đánh giá gradient tại `y_k` vs `x_k`.
   - Cùng ngân sách chọn bước công bằng để đánh giá tốc độ hội tụ thực tế khi `kappa` lớn.
"""
