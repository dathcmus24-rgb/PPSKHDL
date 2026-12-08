# Ghi chép lý thuyết GĐ1 — Gradient Descent & Armijo Backtracking

- **Phụ trách:** TV1
- **Tài liệu đối chiếu:** Slide Bài 1, 4, 5, 6 (`Bai06_Toi_uu_so_1.pdf` trang 16–22); Boyd & Vandenberghe (Chương 9).

## 1. Bất đẳng thức hạ (Descent Lemma) và hằng số Lipschitz $L$
- `[TV1 trình bày định nghĩa L-trơn, chặn trên parabol và lý do alpha <= 1/L bảo đảm hàm mục tiêu giảm đơn điệu mỗi bước]`

## 2. Nguồn gốc ngưỡng ổn định $\alpha < 2/L$ và vai trò của số điều kiện $\kappa$
- `[TV1 phân tích khai triển theo cơ sở vectơ riêng của Hessian SPD: hệ số nhân (1 - alpha * lambda_i), phân biệt 3 miền (0, 1/L], (1/L, 2/L), (2/L, +inf), và bước tối ưu 2/(L + mu)]`

## 3. Cơ chế dò đường lùi Armijo (Backtracking Line Search)
- `[TV1 trình bày điều kiện giảm đủ f(x_k - alpha g_k) <= f(x_k) - c alpha ||g_k||^2, cận dưới của bước chấp nhận được theo L, và sự đánh đổi giữa độ ổn định với số lần gọi hàm f mỗi vòng]`
