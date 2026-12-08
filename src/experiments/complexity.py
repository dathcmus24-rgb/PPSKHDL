"""Đo chi phí tính toán và ước lượng bậc độ phức tạp thực nghiệm (Tiêu chí T4).

Phụ trách chính: TV2 (TV3 hỗ trợ chạy benchmark, TV4 cung cấp bộ đo).

Đầu ra bàn giao:
- `results/complexity.csv`
- `results/figures/complexity_loglog.png`

Nhiệm vụ cần cài đặt:
1. Đo thời gian chạy (có warm-up, lặp `timing_repeats`) và bộ nhớ đỉnh (`bo_nho_byte`) của cả
   5 phương án trên >= 4 kích cỡ `(m, d)` đọc từ `config.yaml` (ví dụ `(256,16)` tới `(2048,128)`).
2. Ước lượng độ dốc hồi quy tuyến tính trên thang `log-log` cho thời gian và bộ nhớ; đối chiếu
   với bậc độ phức tạp lý thuyết mỗi vòng `O(m d)` (thời gian) và `O(m d)` / `O(d)` (bộ nhớ) để
   giải thích độ lệch thực tế (overhead thông dịch Python, băng thông bộ nhớ đệm BLAS ở kích cỡ nhỏ).
"""
