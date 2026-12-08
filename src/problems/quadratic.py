"""Họ bài toán P1 — Hàm bậc hai xác định dương (Quadratic SPD).

Phụ trách chính: TV1 (Giai đoạn 2 — Bàn giao cho cả nhóm).

Công thức chuẩn:
    f(x) = 0.5 * (x - x*)^T A (x - x*),   A = Q Lambda Q^T > 0
    grad f(x) = A (x - x*),               Hessian f(x) = A

Nhiệm vụ cần cài đặt:
1. Sinh phổ trị riêng `Lambda` trải theo thang log để điều khiển độc lập hằng số Lipschitz
   `L = lambda_max(A)` và số điều kiện `kappa = L / mu` (`mu = lambda_min(A)`).
2. Hỗ trợ cả hai chế độ hệ tọa độ: ma trận đường chéo (`diagonal`) và xoay trực giao ngẫu nhiên
   tất định theo seed (`orthogonal`, phục vụ thêm thí nghiệm E14 của Adam).
3. Sinh điểm khởi tạo `x0` theo seed khởi tạo, đảm bảo có thành phần khác không dọc theo
   vectơ riêng ứng với `lambda_max` để kích hoạt mode dễ mất ổn định nhất.
4. Cung cấp đầy đủ giao diện chuẩn:
   `loss(x)`, `grad(x)`, `hessian(x)`, `reference_solution()`,
   `lipschitz_constant()`, `condition_number()`.
"""
