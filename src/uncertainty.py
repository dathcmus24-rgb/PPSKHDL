"""Định lượng bất định, khoảng tin cậy và mô phỏng kiểm tra độ bao phủ (Tiêu chí T3).

Phụ trách chính: TV4 (Giai đoạn 5).

Nhiệm vụ cần cài đặt:
1. Thống kê tổng hợp trên >= 5 hạt giống độc lập: trung bình, độ lệch chuẩn, trung vị, IQR;
   ghi nhận minh bạch số ca không hội tụ (không loại bỏ âm thầm).
2. Khoảng tin cậy (Confidence Intervals):
   - Khoảng tin cậy cho trung bình / hiệu ghép cặp trên cùng seed giữa hai thuật toán
     (t-interval hoặc paired bootstrap, nêu rõ giả định phân phối và cỡ mẫu n=5).
   - Khoảng tin cậy Wilson cho tỷ lệ hội tụ thành công.
3. Mô phỏng lặp lại (coverage simulation) trên phân phối có tham số thật đã biết (kể cả
   trường hợp lệch/ngoại lai) để kiểm chứng xác suất bao phủ thực tế của quy trình dựng CI
   và chỉ ra hoàn cảnh mà khoảng tin cậy không còn đáng tin (yêu cầu mức Xuất sắc của T3).
"""
