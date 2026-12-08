"""Kiểm thử thuật toán Heavy-ball Momentum và mô-đun phân tích bán kính phổ.

Phụ trách: TV2.

Các ca kiểm thử cần viết:
1. Khi `beta = 0.0`, quỹ đạo của Heavy-ball trùng khít với GD bước cố định trên mọi bước lặp.
2. Đối chiếu 3 bước tính tay trên `f = 0.5*x_1^2 + 2.5*x_2^2, x0 = (5,1), alpha = 0.2, beta = 0.5`
   (`x1 = (4, 0), x2 = (2.7, -0.5), x3 = (1.51, -0.25)` — Slide Bài 6, trang 26).
3. Kiểm chứng biên ổn định `alpha < 2 * (1 + beta) / L` khớp với nghiệm `rho < 1` của phương trình đặc trưng.
"""
