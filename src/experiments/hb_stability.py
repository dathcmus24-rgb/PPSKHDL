"""Thí nghiệm E4, E5, E6, E7 — Bản đồ miền ổn định Heavy-ball Momentum & Hình kết quả chính.

Phụ trách chính: TV2 (Giai đoạn 4 & 5 — Trọng tâm Xuất sắc).

Đầu ra bàn giao:
- `results/hb_stability.csv`, `results/hb_thresholds.csv`, `results/hb_convergence.csv`
- `results/figures/hb_stability_map.png`, `results/figures/hb_vs_gd.png`
- HÌNH KẾT QUẢ CHÍNH DUY NHẤT: `results/figures/main_stability_result.png`

Nhiệm vụ cần cài đặt:
1. E4 & E5: Quét lưới 2D `(alpha * L, beta)` trên >= 2 mức `kappa` và >= 5 seed; phân loại trạng thái
   hoàn toàn từ quỹ đạo thực nghiệm (không tô màu từ công thức lý thuyết).
2. E6 & E7: Phân tích tốc độ co bên trong miền ổn định theo `kappa`; chỉ ra vùng Heavy-ball ổn định
   khi GD đã phân kỳ (`2 < alpha * L < 2(1 + beta)`) và vùng sát biên tuy ổn định nhưng hội tụ rất chậm.
3. Xuất hình kết quả chính chồng đường biên lý thuyết của GD, Heavy-ball và Nesterov kèm độ tin cậy.
"""
