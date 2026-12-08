"""Tách và đo độc lập các nguồn sai số số học (Tiêu chí T3 & Mục 3.2 báo cáo).

Phụ trách chính: TV4 (Giai đoạn 5).

Đầu ra bàn giao:
- `results/precision_comparison.csv`
- `results/confidence_intervals.csv`
- `results/coverage_simulation.csv`

Nhiệm vụ cần cài đặt:
1. Đo riêng biệt 4 nguồn sai số, không gộp chung:
   - Sai số cắt cụt tối ưu (optimization truncation error) do dừng hữu hạn theo dung sai gradient.
   - Sai số biểu diễn & làm tròn dấu chấm động: chạy đối chiếu cùng cấu hình giữa `float32` và `float64`.
   - Sai số độ phân giải lưới khi ước lượng ngưỡng phân kỳ `[alpha_minus, alpha_plus]` (phân biệt rõ
     nửa độ rộng lưới tất định với khoảng tin cậy thống kê).
   - Sai số của nghiệm tham chiếu trên P3 Logistic: định lượng bằng cận `||grad f(w_ref)||_2 / lambda`.
"""
