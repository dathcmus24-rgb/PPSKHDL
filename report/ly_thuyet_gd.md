# Cơ sở lý thuyết — Gradient Descent, dò lùi Armijo và xây dựng đối chứng

- **Phụ trách:** TV1 — Nguyễn Quốc Đạt (24110137).
- **Đề tài:** B3 — Ngưỡng phân kỳ của bước học.
- **Tài liệu chính:** Bài 6 — Tối ưu số (1), Bài 7 — Tối ưu số (2), Bài thực hành 7 — Hạ gradient cho hồi quy logistic.

## 1. Hạ Gradient bước cố định (Gradient Descent)

### 1.1. Ý tưởng và công thức cập nhật

Xét bài toán tối ưu không ràng buộc với hàm mục tiêu khả vi liên tục:

$$
\min_{x \in \mathbb{R}^d} f(x).
$$

Giả sử gradient $\nabla f$ liên tục $L$-Lipschitz (hàm $L$-trơn) với hằng số $L > 0$:

$$
\|\nabla f(x) - \nabla f(y)\|_2 \le L \|x - y\|_2,
\qquad
\forall x, y \in \mathbb{R}^d.
$$

Xuất phát từ điểm khởi tạo $x_0 \in \mathbb{R}^d$, thuật toán Hạ Gradient với bước học cố định $\alpha > 0$ cập nhật nghiệm ở mỗi vòng lặp $k \ge 0$ theo hướng ngược gradient:

$$
g_k = \nabla f(x_k),
$$

$$
x_{k+1} = x_k - \alpha g_k.
$$

### 1.2. Bất đẳng thức giảm và ngưỡng toàn cục 2/L

Từ tính $L$-trơn của $f$, dùng cận trên bậc hai tại điểm $x_k$ ta đánh giá được giá trị hàm sau bước cập nhật $x_{k+1} = x_k - \alpha g_k$:

$$
f(x_{k+1}) \le f(x_k) - \alpha \left(1 - \frac{\alpha L}{2}\right) \|g_k\|_2^2.
$$

Để hàm mục tiêu giảm thực sự khi $g_k \ne 0$ trên mọi hàm $L$-trơn tổng quát, hệ số đứng trước $\|g_k\|_2^2$ cần phải dương:

$$
1 - \frac{\alpha L}{2} > 0
\iff
0 < \alpha < \frac{2}{L}.
$$

Tại bước học chuẩn $\alpha = 1/L$, mức giảm bảo đảm từ cận trên bậc hai đạt giá trị lớn nhất:

$$
f(x_{k+1}) \le f(x_k) - \frac{1}{2L} \|g_k\|_2^2.
$$

### 1.3. Phân tích phổ trên hàm bậc hai xác định dương

Xét hàm bậc hai đối xứng xác định dương có nghiệm cực tiểu duy nhất $x_{\mathrm{ref}}$:

$$
f(x) = \frac{1}{2} (x - x_{\mathrm{ref}})^T A (x - x_{\mathrm{ref}}),
\qquad
\nabla f(x) = A (x - x_{\mathrm{ref}}).
$$

Ma trận Hessian $A$ đối xứng xác định dương nên có phân rã phổ trực giao $A = Q \Lambda Q^T$ với $Q^T Q = I_d$ và các trị riêng sắp theo thứ tự tăng dần:

$$
0 < \mu = \lambda_1 \le \lambda_2 \le \dots \le \lambda_d = L.
$$

Đặt vectơ sai số $e_k = x_k - x_{\mathrm{ref}}$. Thay vào công thức cập nhật của Gradient Descent:

$$
e_{k+1} = (I_d - \alpha A) e_k = (I_d - \alpha A)^{k+1} e_0.
$$

Đổi sang hệ tọa độ theo các vectơ riêng bằng phép đặt $z_k = Q^T e_k$, hệ cập nhật $d$ chiều tách thành $d$ dãy vô hướng độc lập:

$$
z_{k,i} = (1 - \alpha \lambda_i)^k z_{0,i},
\qquad
i = 1, \dots, d.
$$

Sai số hội tụ về $0$ với mọi điểm khởi tạo $x_0$ khi và chỉ khi bán kính phổ của ma trận lặp nhỏ hơn $1$:

$$
\rho(I_d - \alpha A) = \max_{1 \le i \le d} |1 - \alpha \lambda_i| < 1
\iff
0 < \alpha < \frac{2}{L}.
$$

Từ đây ta thấy rõ ba trạng thái quanh mốc $2/L$:

- Khi $0 < \alpha < 2/L$: mọi hệ số $|1 - \alpha \lambda_i| < 1$, sai số giảm dần về $0$ theo tốc độ tuyến tính.
- Khi $\alpha = 2/L$: thành phần ứng với $\lambda_d = L$ có $1 - \alpha L = -1$, nghiệm đổi dấu qua lại quanh đáy và không tắt.
- Khi $\alpha > 2/L$: $|1 - \alpha L| > 1$, thành phần sai số dọc theo vectơ riêng lớn nhất bị nhân lên sau mỗi bước và phân kỳ.

### 1.4. Bước học tối ưu và vai trò của số điều kiện

Số điều kiện của ma trận Hessian xác định dương được xác định bởi:

$$
\kappa = \frac{\lambda_{\max}(A)}{\lambda_{\min}(A)} = \frac{L}{\mu} \ge 1.
$$

Bán kính phổ $\rho(I_d - \alpha A) = \max(|1 - \alpha \mu|, |1 - \alpha L|)$ nhỏ nhất khi hai đầu của phổ cân bằng nhau:

$$
1 - \alpha \mu = \alpha L - 1
\implies
\alpha_{\mathrm{opt}} = \frac{2}{\mu + L}.
$$

Hệ số co sai số tương ứng tại bước học tối ưu này là:

$$
\rho_{\mathrm{opt}} = \frac{L - \mu}{L + \mu} = \frac{\kappa - 1}{\kappa + 1}.
$$

Nếu chọn bước học $\alpha = 1/L$, hệ số co mỗi bước là $1 - 1/\kappa$. Để kéo sai số giảm xuống còn $\varepsilon \in (0, 1)$ lần ban đầu, số vòng lặp $K$ cần thiết thỏa:

$$
\left(1 - \frac{1}{\kappa}\right)^K \le \varepsilon
\implies
K = O\left(\kappa \ln \frac{1}{\varepsilon}\right).
$$

Như vậy, ngưỡng phân kỳ $2/L$ chỉ phụ thuộc vào độ cong lớn nhất $L$, còn tốc độ hội tụ nhanh hay chậm bên trong miền ổn định lại phụ thuộc vào số điều kiện $\kappa$.

### 1.5. Ví dụ kiểm chứng Gradient Descent bước cố định

Xét ví dụ trong Bài 6, trang 20, với hàm mục tiêu:

$$
f(x) = 0.5x_1^2 + 2.5x_2^2.
$$

Ma trận Hessian và gradient tương ứng:

$$
A = \begin{bmatrix}
1 & 0 \\
0 & 5
\end{bmatrix},
\qquad
\nabla f(x) = \begin{bmatrix}
x_1 \\
5x_2
\end{bmatrix}.
$$

Ta có các tham số:

- Trị riêng nhỏ nhất $\mu = 1$.
- Trị riêng lớn nhất $L = 5$.
- Số điều kiện $\kappa = L/\mu = 5$.
- Ngưỡng ổn định lý thuyết $2/L = 0.4$.
- Nghiệm tối ưu $x_{\mathrm{ref}} = (0,0)$.
- Điểm khởi tạo $x_0 = (5,1)$.

Gradient ban đầu là:

$$
g_0 = \nabla f(x_0) = (5,5).
$$

Công thức cập nhật theo từng tọa độ:

$$
x_{k+1,1} = (1-\alpha)x_{k,1}
$$

$$
x_{k+1,2} = (1-5\alpha)x_{k,2}.
$$

Sau k vòng lặp:

$$
x_k = (5(1-\alpha)^k,(1-5\alpha)^k).
$$

Xét ba giá trị bước học:

**Trường hợp 1. Bước học $\alpha = 0.2 = 1/L$**

$$
x_1 = (5,1)-0.2(5,5)=(4,0).
$$

$$
x_4 = (5(0.8)^4,0)=(2.048,0).
$$

Thuật toán hội tụ và thành phần ứng với trị riêng
lớn nhất bị triệt tiêu ngay sau bước đầu tiên.

**Trường hợp 2. Bước học $\alpha = 0.38 < 2/L$**

$$
x_1 = (5,1)-0.38(5,5)=(3.1,-0.9).
$$

$$
x_4 = (5(0.62)^4,(-0.9)^4)
= (0.7388168,0.6561).
$$

Thuật toán hội tụ với tọa độ thứ hai dao động
tắt dần.

**Trường hợp 3. Bước học $\alpha = 0.42 > 2/L$**

$$
x_1 = (5,1)-0.42(5,5)=(2.9,-1.1).
$$

$$
x_4 = (5(0.58)^4,(-1.1)^4)
= (0.5658248,1.4641).
$$

Tọa độ thứ hai dao động với biên độ tăng dần,
dẫn đến phân kỳ.

Bảng tổng hợp kết quả tính tay:

| Bước học | x sau 1 bước | f sau 1 bước | x sau 4 bước | f sau 4 bước |
|---|---|---|---|---|
| 0.20 | (4, 0) | 8.00 | (2.048, 0) | 2.10 |
| 0.38 | (3.1, -0.9) | 6.83 | (0.7388, 0.6561) | 1.35 |
| 0.42 | (2.9, -1.1) | 7.23 | (0.5658, 1.4641) | 5.52 |

Các kết quả tính tay trên được sử dụng để kiểm chứng
tính đúng đắn của thuật toán Gradient Descent trong
`tests/test_gd.py` thông qua hai hàm `test_one_step()`
và `test_four_steps()`.

### 1.6. Xây dựng nghiệm đối chứng cho hàm bậc hai

Xuất phát từ hàm bậc hai trong Bài 6 (trang 9 và 17),
nhóm thực hiện phép dịch tâm để chủ động xác định
nghiệm tối ưu của bài toán:

$$
f(x) = \frac{1}{2}(x - x_{\mathrm{ref}})^T
A(x - x_{\mathrm{ref}}).
$$

Trong đó, $A$ là ma trận đối xứng xác định dương
và $x_{\mathrm{ref}}$ là nghiệm được đặt trước.

Tại nghiệm đối chứng, ta có:

$$
f(x_{\mathrm{ref}}) = 0,
\qquad
\nabla f(x_{\mathrm{ref}}) = 0.
$$

Để kiểm tra tính nhất quán của nghiệm đối chứng,
đặt $b = Ax_{\mathrm{ref}}$ và giải hệ phương trình
$Ax = b$ bằng `np.linalg.solve`.

Sai số nghiệm của thuật toán tại vòng lặp $k$
được xác định bởi:

$$
E_k = \|x_k - x_{\mathrm{ref}}\|_2.
$$

Nghiệm đối chứng này được sử dụng để đánh giá
độ chính xác và khả năng hội tụ của Gradient
Descent bước cố định và Gradient Descent kết hợp
dò lùi Armijo.

## 2. Gradient Descent kết hợp dò lùi Armijo (Backtracking Line Search)

### 2.1. Ý tưởng và điều kiện giảm đủ Armijo

Trong nhiều bài toán thực tế, ta không biết trước hằng số $L$, hoặc việc tính trị riêng lớn nhất của Hessian quá tốn chi phí, hoặc độ cong của hàm thay đổi theo từng vùng trên quỹ đạo lặp (như ở bài Hồi quy Logistic).

Tại vòng lặp $k$, đi theo hướng ngược gradient $-g_k = -\nabla f(x_k)$, thuật toán dò lùi Armijo bắt đầu từ bước thử $\alpha = \alpha_0 > 0$ và giảm dần bước học:

$$
\alpha \leftarrow \tau \alpha,
$$

với hệ số co $\tau \in (0, 1)$, cho tới khi thỏa điều kiện giảm đủ Armijo với tham số $c \in (0, 1)$:

$$
f(x_k - \alpha g_k) \le f(x_k) - c \alpha \|g_k\|_2^2.
$$

Gọi $m_k \ge 0$ là số lần phải co bước tại vòng $k$. Bước học được chọn là $\alpha_k = \alpha_0 \tau^{m_k}$, và nghiệm mới được cập nhật theo:

$$
x_{k+1} = x_k - \alpha_k g_k.
$$

Cấu hình chuẩn trong `config.yaml` đặt $c = 10^{-4}$, $\tau = 0.5$ và giới hạn tối đa $60$ lần co bước mỗi vòng.

### 2.2. Tính dừng hữu hạn và cận dưới của bước học

Đặt bất đẳng thức giảm của hàm $L$-trơn cạnh điều kiện Armijo:

$$
f(x_k - \alpha g_k) \le f(x_k) - \alpha \left(1 - \frac{\alpha L}{2}\right) \|g_k\|_2^2.
$$

Ta thấy điều kiện Armijo chắc chắn thỏa ngay khi:

$$
1 - \frac{\alpha L}{2} \ge c
\iff
\alpha \le \frac{2(1 - c)}{L}.
$$

Vì $\tau \in (0, 1)$ nên sau hữu hạn lần nhân lùi, $\alpha$ sẽ lọt vào khoảng trên và vòng dò lùi luôn dừng. Bước học được chấp nhận luôn bị chặn dưới bởi một hằng số dương:

$$
\alpha_k \ge \min\left(\alpha_0, \frac{2 \tau (1 - c)}{L}\right) > 0.
$$

Số lần co bước $m_k$ ở mỗi vòng không vượt quá:

$$
m_k \le \max\left(0, \left\lceil \log_{1/\tau} \frac{\alpha_0 L}{2(1 - c)} \right\rceil\right).
$$

### 2.3. Chi phí tính toán và sự đánh đổi

Gọi $C_f$ là chi phí tính giá trị hàm $f(x)$ và $C_{\mathrm{grad}}$ là chi phí tính gradient $\nabla f(x)$:

- Gradient Descent bước cố định: mỗi vòng gọi $1$ lần $\nabla f$ và $0$ lần $f$.
- Gradient Descent dò lùi Armijo: nếu tận dụng lại giá trị $f(x_{k+1})$ vừa tính ở bước chấp nhận cho vòng lặp kế tiếp, mỗi vòng $k$ sẽ gọi $1$ lần $\nabla f$ và $(1 + m_k)$ lần $f$.

Sau $K$ bước cập nhật thành công, tổng số lần gọi hàm $N_f$ và số lần gọi gradient $N_{\mathrm{grad}}$ của Armijo thỏa:

$$
N_f = 1 + K + \sum_{k=0}^{K-1} m_k,
\qquad
N_{\mathrm{grad}} = K + 1.
$$

Từ đây xuất hiện hai tình huống trái ngược sẽ được kiểm tra trong thí nghiệm E3:

1. Khi hằng số $L$ đã biết sẵn và độ cong không đổi (như P1 Quadratic): Armijo giúp tránh phân kỳ dù chọn $\alpha_0$ rất lớn, nhưng tốn thêm các lượt gọi hàm $f$ để thử bước so với GD cố định đặt $\alpha = 1/L$.
2. Khi chặn trên toàn cục $L_{\mathrm{global}}$ lớn hơn nhiều so với độ cong thực tế quanh nghiệm (như P3 Logistic, làm bước $1/L_{\mathrm{global}}$ bị quá nhỏ): Armijo tự nới được bước học lớn hơn đáng kể, nhờ vậy giảm mạnh số vòng lặp cần chạy.

### 2.4. Ví dụ kiểm chứng dò lùi Armijo

Xét hàm bậc hai hai biến chéo có nghiệm đúng $(1, 1)$ và ma trận Hessian $A = \mathrm{diag}(2, 8)$:

$$
f(x) = (x_1 - 1)^2 + 4 (x_2 - 1)^2.
$$

Xuất phát tại $x_0 = (0, 0)$, ta có $f(x_0) = 5$, gradient $g_0 = (-2, -8)$ và $\|g_0\|_2^2 = 68$. Dùng cấu hình chuẩn $\alpha_0 = 1.0$, $\tau = 0.5$, $c = 10^{-4}$:

- Thử $\alpha = 1.0$: điểm thử là $(2, 8)$ có $f = 197 > 5$, không giảm nên co bước lần $1$.
- Thử $\alpha = 0.5$: điểm thử là $(1, 4)$ có $f = 36 > 5$, vẫn chưa giảm nên co bước lần $2$.
- Thử $\alpha = 0.25$: điểm thử là $(0.5, 2)$ có $f = 4.25 \le 5 - 10^{-4} \times 0.25 \times 68$, thỏa điều kiện giảm đủ.

Thuật toán dừng dò lùi sau đúng $m_0 = 2$ lần co bước, nhận $\alpha_0 = 0.25$ và cập nhật $x_1 = (0.5, 2)$. Ví dụ tính tay này được kiểm tra tự động trong `tests/test_backtracking.py`.

## 3. Tài liệu tham khảo

1. Hà Minh Tuấn. Bài 6 — *Tối ưu số (1): Hạ gradient và phương pháp bậc hai*
   HCMUS, 2026, trang 9-11, 16-18, 19-21 và trang 22
2. Hà Minh Tuấn. Bài 7 — *Tối ưu số (2): Bài toán cỡ lớn và bài toán không trơn*.
   HCMUS, 2026, trang 9
3. Hà Minh Tuấn. Bài thực hành 7 — Hạ gradient cho Hồi quy Logistic.
   HCMUS, 2026, trang 5–6.
4. Các tài liệu liên quan trong references.bib.

Nội dung trên là cơ sở lý thuyết và thiết kế
thực nghiệm, chưa phải kết luận từ số liệu
thực nghiệm của nhóm.
