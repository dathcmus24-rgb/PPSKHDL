# Ghi chép lý thuyết GĐ1 — Heavy-ball Momentum (Polyak)

- **Phụ trách:** TV2
- **Tài liệu đối chiếu:** Slide Bài 1, 4, 6 (`Bai06_Toi_uu_so_1.pdf` trang 24–27); Goh (2017); *A Hitchhiker's Guide to Momentum*.

## 1. Công thức truy hồi hai bước và biểu diễn ma trận khối
- Công thức chốt: $x_{k+1} = x_k - \alpha \nabla f(x_k) + \beta (x_k - x_{k-1})$, $x_{-1} = x_0$, $\beta \in [0, 1)$.
- `[TV2 viết hệ truy hồi tuyến tính 2x2 trên từng tọa độ riêng của hàm bậc hai SPD]`

## 2. Phương trình đặc trưng, bán kính phổ và biên ổn định $\alpha L < 2(1+\beta)$
- Phương trình đặc trưng ứng với trị riêng $\lambda_i$: $r^2 - (1 + \beta - \alpha \lambda_i) r + \beta = 0$.
- `[TV2 áp dụng điều kiện Jury / Schur-Cohn |r| < 1 để suy ra 0 < alpha * lambda_i < 2(1 + beta), giải thích biên mở rộng gấp (1+beta) lần so với GD]`

## 3. Phân biệt miền ổn định rộng với tốc độ hội tụ thực tế (miền quá tắt dần vs dao động tắt dần)
- `[TV2 phân tích biệt thức Delta = (1 + beta - alpha*lambda_i)^2 - 4*beta, vùng nghiệm phức liên hợp có mô-đun sqrt(beta), và lý do chọn tham số sát biên làm bán kính phổ tiệm cận 1 gây hội tụ rất chậm]`
