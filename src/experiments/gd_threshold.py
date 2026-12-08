"""Thí nghiệm E1 & E2 — Kiểm chứng ngưỡng phân kỳ 2/L của GD và tách ảnh hưởng L với kappa.

Phụ trách chính: TV1 (Giai đoạn 4 & 5).

Đầu ra bàn giao:
- `results/thresholds_gd.csv`
- `results/figures/gd_convergence.png`
- `results/figures/gd_threshold.png`
- Đóng góp các dòng đo vào `results/ket_qua.csv`

Nhiệm vụ cần cài đặt:
1. E1: Quét `alpha * L` quanh biên `2.0` trên P1 và P2 (>= 5 seed), ước lượng khoảng ngưỡng
   thực nghiệm `[alpha_minus, alpha_plus]`, trung điểm và sai số tương đối so với `2/L`.
   Trên P3 Logistic, đối chiếu cận an toàn toàn cục `2/L_global` với biên ổn định cục bộ quanh `w_ref`.
2. E2: Hai chuỗi khảo sát độc lập — (a) giữ `L` cố định, thay đổi `kappa`; (b) giữ `kappa` cố định,
   thay đổi `L` — để chứng minh `L` quyết định ngưỡng ổn định còn `kappa` quyết định tốc độ hội tụ.
"""
