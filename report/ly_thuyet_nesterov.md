# Ghi chép lý thuyết GĐ1 — Nesterov Accelerated Gradient (NAG)

- **Phụ trách:** TV3
- **Tài liệu đối chiếu:** Slide Bài 1, 4, 5, 6 (`Bai06_Toi_uu_so_1.pdf` trang 25, 27); Nesterov (2018); Goh (2017).

## 1. Cơ chế đánh giá gradient tại điểm đẩy trước $y_k$
- Công thức hệ số cố định: $y_k = x_k + \beta(x_k - x_{k-1})$, $x_{k+1} = y_k - \alpha \nabla f(y_k)$, $x_{-1} = x_0$.
- `[TV3 so sánh cơ chế "nhìn trước để hãm phanh" của NAG với Heavy-ball và phân biệt NAG hệ số cố định với NAG hệ số biến thiên beta_k = k/(k+3)]`

## 2. Phương trình đặc trưng và biên ổn định thu hẹp $\alpha L < \frac{2(1+\beta)}{1+2\beta}$
- Phương trình đặc trưng ứng với trị riêng $\lambda_i$: $r^2 - (1+\beta)(1 - \alpha\lambda_i)r + \beta(1 - \alpha\lambda_i) = 0$.
- `[TV3 chứng minh điều kiện tại r = -1 dẫn tới alpha * L < 2(1+beta)/(1+2*beta) <= 2, giải thích vì sao beta càng gần 1 thì biên ổn định tối đa của NAG càng thu hẹp về 4/(3L)]`

## 3. Thiết kế toán học cho Thí nghiệm nghịch E10 và bài toán Logistic P3
- `[TV3 trình bày cách chọn alpha nằm trong khe (2(1+beta)/((1+2beta)L), 2/L) cho phản ví dụ E10, đồng thời thảo luận sự khác biệt giữa L_global và Hessian cục bộ trên Logistic L2]`
