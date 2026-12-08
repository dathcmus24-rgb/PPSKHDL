"""Họ bài toán P3 — Hồi quy Logistic nhị phân có chính quy hóa L2.

Phụ trách chính: TV3 (Giai đoạn 2 — Bàn giao cho cả nhóm).

Công thức chuẩn hóa 1/m với nhãn y_i in {0, 1} (theo Slide Bài 6, trang 7 & 18):
    f(w) = (1 / m) * sum_{i=1}^m [log(1 + exp(z_i)) - y_i * z_i] + (lambda / 2) * ||w||_2^2,  z = X w
    grad f(w) = (1 / m) * X^T (sigma(X w) - y) + lambda * w
    Hessian(w) = (1 / m) * X^T D(w) X + lambda * I,  D_ii = sigma(z_i) * (1 - sigma(z_i))
    L_global = lambda_max(X^T X) / (4 * m) + lambda

Nhiệm vụ cần cài đặt:
1. Cài đặt hàm `loss(w)` và `sigmoid(z)` ổn định số học (dùng `np.logaddexp(0.0, z)`, không tràn
   số khi `|z|` lớn).
2. Giải nghiệm tham chiếu `w_ref` bằng `scipy.optimize.minimize(method="L-BFGS-B")` hoặc Newton
   với dung sai gradient chặt (`ref_gtol` từ `config.yaml`), kèm hàm trả về chứng chỉ cận trên
   sai số nghiệm tham chiếu nhờ tính lambda-lồi mạnh:
       ||w_ref - w*||_2 <= ||grad f(w_ref)||_2 / lambda
3. Cung cấp cả `lipschitz_constant()` (cận toàn cục `L_global`) và phương thức đo độ cong / số
   điều kiện của Hessian cục bộ tại `w_ref` để phân tích sự khác biệt biên toàn cục vs cục bộ.
"""
