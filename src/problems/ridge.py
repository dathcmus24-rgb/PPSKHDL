"""Họ bài toán P2 — Hồi quy tuyến tính có chính quy hóa L2 (Ridge Regression).

Phụ trách chính: TV2 (Giai đoạn 2 — Bàn giao cho cả nhóm).

Công thức chuẩn hóa 1/m (theo Slide Bài 6, trang 7 & 18):
    f(w) = (1 / (2m)) * ||X w - y||_2^2 + (lambda / 2) * ||w||_2^2
    grad f(w) = (1 / m) * X^T (X w - y) + lambda * w
    Hessian   = (1 / m) * X^T X + lambda * I
    L         = lambda_max(X^T X) / m + lambda
    mu        = lambda_min(X^T X) / m + lambda

Nhiệm vụ cần cài đặt:
1. Sinh dữ liệu `(X, y)` tất định theo seed với mức tương quan Toeplitz `rho` và tỷ lệ chênh lệch
   thang đo đặc trưng điều khiển được từ `config.yaml`.
2. Tính nghiệm đối chứng `w*` bằng phân rã QR/SVD (`scipy.linalg.lstsq`) trên hệ bình phương
   tối tiểu mở rộng `[X / sqrt(m); sqrt(lambda) * I] w ≈ [y / sqrt(m); 0]`
   (lưu ý: không dùng vectơ trọng số sinh dữ liệu làm nghiệm đối chứng của bài toán có nhiễu).
3. Cung cấp đầy đủ giao diện chuẩn:
   `loss(w)`, `grad(w)`, `hessian(w)`, `reference_solution()`,
   `lipschitz_constant()`, `condition_number()`.
"""
