"""Mô-đun phân tích phương trình đặc trưng và bán kính phổ lý thuyết của hệ truy hồi bậc hai.

Phụ trách chính: TV2 (Giai đoạn 3 & 5).

Đầu ra bàn giao:
- `results/figures/hb_spectral_radius.png`

Nhiệm vụ cần cài đặt:
1. Với từng trị riêng `lambda_i` của Hessian SPD, giải phương trình đặc trưng bậc hai của:
   - Heavy-ball: `r^2 - (1 + beta - alpha * lambda_i) r + beta = 0`
   - Nesterov cố định: `r^2 - (1 + beta)(1 - alpha * lambda_i) r + beta (1 - alpha * lambda_i) = 0`
2. Tính bán kính phổ `rho = max_i |r_{i,1..2}|` và đường biên lý thuyết `rho = 1`.
3. LƯU Ý KIỂM CHỨNG: Mô-đun này chỉ dùng làm sự thật đối chứng ở bước kiểm chứng và vẽ đường biên
   tham chiếu, tuyệt đối không gọi bên trong `src/stopping.py` để gán nhãn thực nghiệm.
"""
