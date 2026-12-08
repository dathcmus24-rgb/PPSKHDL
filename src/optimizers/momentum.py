"""Phương án 2 — Hạ gradient có mômen quả cầu nặng (Heavy-ball Momentum / Polyak).

Phụ trách chính: TV2 (Giai đoạn 3 — Trọng tâm nâng cao của đề tài).

Công thức cập nhật cố định toàn dự án (Slide Bài 6, trang 25):
    Khởi tạo: x_{-1} = x_0
    Với k >= 0: x_{k+1} = x_k - alpha * grad f(x_k) + beta * (x_k - x_{k-1}),  beta in [0, 1)
Biên ổn định lý thuyết trên hàm bậc hai SPD: `0 < alpha < 2 * (1 + beta) / L`.

Nhiệm vụ cần cài đặt:
1. Cài đặt đúng công thức hai điểm liền kề với `x_{-1} = x_0` (khi `beta = 0` phải trùng khít
   từng bit với GD bước cố định).
2. Tích hợp với runner và hệ thống ghi nhật ký của TV4.
"""
