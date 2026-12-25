# Cơ sở lý thuyết — Gradient Descent, Dò lùi Armijo & Sự thật đối chứng

- **Phụ trách:** TV1 — Nguyễn Quốc Đạt (24110137).
- **Đề tài:** B3 — Ngưỡng phân kỳ của bước học.
- **Tài liệu chính:** Bài 4 — Bình phương tối tiểu; Bài 6 — Tối ưu số 1; Bài thực hành 7 — Hạ gradient Logistic.
- **Tài liệu bổ sung:** Nesterov (2018); Nocedal & Wright (2006).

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

### 1.5. Ví dụ kiểm chứng một bước cập nhật

Xét hàm hai biến chéo với $\mu = 2$, $L = 10$ và nghiệm đúng tại gốc tọa độ $(0, 0)$:

$$
f(x) = x_1^2 + 5 x_2^2,
\qquad
A = \mathrm{diag}(2, 10).
$$

Ngưỡng phân kỳ lý thuyết là $2/L = 0.2$. Xuất phát từ $x_0 = (1, 1)$, gradient ban đầu là $g_0 = (2, 10)$:

- Với $\alpha = 0.1 < 0.2$: $x_1 = (0.8, 0.0)$, chuẩn sai số giảm từ $\sqrt{2}$ xuống $0.8$.
- Với $\alpha = 0.2 = 2/L$: $x_1 = (0.6, -1.0)$, $x_2 = (0.36, 1.0)$, tọa độ thứ hai dao động với biên độ không đổi $\pm 1$.
- Với $\alpha = 0.25 > 2/L$: $x_1 = (0.5, -1.5)$, $x_2 = (0.25, 2.25)$, tọa độ thứ hai tăng dần độ lớn theo $(-1.5)^k$.

Ví dụ này được dùng làm ca kiểm thử đơn vị trong `tests/test_gd.py`.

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

## 3. Xây dựng sự thật đối chứng cho ba họ bài toán

### 3.1. Bài toán P1 — Hàm bậc hai SPD

Hàm mục tiêu được đặt ở dạng dịch tâm quanh nghiệm biết trước $x_{\mathrm{ref}}$:

$$
f(x) = \frac{1}{2} (x - x_{\mathrm{ref}})^T A (x - x_{\mathrm{ref}}),
\qquad
A = Q \Lambda Q^T.
$$

Viết theo dạng này giúp giá trị cực tiểu đúng bằng $f(x_{\mathrm{ref}}) = 0$, đồng thời tránh mất chữ số có nghĩa khi trừ hai số lớn gần bằng nhau $\frac{1}{2} x^T A x$ và $b^T x$ lúc $x$ tiến sát về nghiệm.

Các trị riêng trong $\Lambda = \mathrm{diag}(\lambda_1, \dots, \lambda_d)$ được rải đều trên thang log từ $\mu = L/\kappa$ đến $L$. Ma trận trực giao $Q$ được tạo cố định từ phân rã Householder QR có chuẩn hóa dấu trên đường chéo của $R$.

Để kiểm tra chéo, nghiệm đặt trước $x_{\mathrm{ref}}$ được so sánh lại với nghiệm giải hệ tuyến tính $A x = b$ (với $b = A x_{\mathrm{ref}}$) bằng phép khử Gauss trong `np.linalg.solve`, không tính ma trận nghịch đảo $A^{-1}$ trực tiếp.

### 3.2. Bài toán P2 — Hồi quy Ridge (Chính quy hóa Tikhonov)

Xét hàm mục tiêu hồi quy Ridge với $m$ mẫu, $d$ đặc trưng và hệ số phạt $\lambda > 0$:

$$
f(w) = \frac{1}{2m} \|X w - y\|_2^2 + \frac{\lambda}{2} \|w\|_2^2.
$$

Gradient và ma trận Hessian hằng số của bài toán là:

$$
\nabla f(w) = \frac{1}{m} X^T (X w - y) + \lambda w,
\qquad
H = \frac{1}{m} X^T X + \lambda I_d.
$$

Nếu lập trực tiếp hệ phương trình chuẩn qua tích $X^T X$, số điều kiện bị bình phương lên thành $\kappa(X^T X) = \kappa(X)^2$, dễ làm kém chính xác nghiệm tham chiếu khi các cột dữ liệu tương quan mạnh.

Vì vậy, ta chuyển bài toán về hệ bình phương tối tiểu tuyến tính mở rộng:

$$
\min_{w \in \mathbb{R}^d} \frac{1}{2} \|A_{\mathrm{aug}} w - b_{\mathrm{aug}}\|_2^2,
$$

trong đó:

$$
A_{\mathrm{aug}} =
\begin{bmatrix}
X / \sqrt{m} \\
\sqrt{\lambda} I_d
\end{bmatrix},
\qquad
b_{\mathrm{aug}} =
\begin{bmatrix}
y / \sqrt{m} \\
0_d
\end{bmatrix}.
$$

Hệ mở rộng này được giải bằng phân rã SVD (`np.linalg.lstsq`), sau đó đối chiếu thêm với nghiệm từ phân rã Householder QR (`np.linalg.qr`) và hệ Gram chính quy hóa.

Hai hằng số $L$ và $\mu$ cũng được tính thẳng từ giá trị kỳ dị lớn nhất $\sigma_{\max}(X)$ và nhỏ nhất $\sigma_{\min}(X)$ của ma trận $X$:

$$
L = \frac{\sigma_{\max}^2(X)}{m} + \lambda,
\qquad
\mu = \frac{\sigma_{\min}^2(X)}{m} + \lambda.
$$

### 3.3. Bài toán P3 — Hồi quy Logistic chính quy hóa L2

Với nhãn nhị phân $y_i \in \{0, 1\}$, đặt $z = X w$ và hàm sigmoid $\sigma(z_i) = 1 / (1 + e^{-z_i})$. Hàm mất mát trung bình có phạt $L_2$ là:

$$
f(w) = \frac{1}{m} \sum_{i=1}^m \left[\ln(1 + e^{z_i}) - y_i z_i\right] + \frac{\lambda}{2} \|w\|_2^2.
$$

Để không bị tràn số `float64` khi $|z_i|$ lớn, biểu thức $\ln(1 + e^{z_i})$ được tính qua `np.logaddexp(0.0, z)`, còn hàm $\sigma(z_i)$ được tách làm hai nhánh theo dấu của $z_i$:

- Khi $z_i \ge 0$: tính $1 / (1 + e^{-z_i})$ vì $e^{-z_i} \le 1$.
- Khi $z_i < 0$: tính $e^{z_i} / (1 + e^{z_i})$ vì $e^{z_i} < 1$.

Gradient và ma trận Hessian tại điểm $w$ có dạng:

$$
\nabla f(w) = \frac{1}{m} X^T (\sigma(X w) - y) + \lambda w,
$$

$$
H(w) = \frac{1}{m} X^T D(w) X + \lambda I_d,
$$

trong đó $D(w) = \mathrm{diag}(p_1(1 - p_1), \dots, p_m(1 - p_m))$ với $p_i = \sigma(z_i)$.

Do $0 < p_i(1 - p_i) \le 1/4$ với mọi $z_i \in \mathbb{R}$ và chỉ đạt $1/4$ tại $z_i = 0$ (ứng với $w = 0$), bài toán có hai mốc độ cong cần phân biệt:

1. Chặn trên Lipschitz toàn cục trên toàn không gian:

$$
L_{\mathrm{global}} = \frac{1}{4m} \lambda_{\max}(X^T X) + \lambda.
$$

2. Độ cong cục bộ ngay tại nghiệm cực tiểu:

$$
L_{\mathrm{local}} = \lambda_{\max}(H(w_{\mathrm{ref}})) \le L_{\mathrm{global}}.
$$

Khi nghiệm khác $0$, các xác suất dự đoán không còn nằm tại $0.5$ nên $p_i(1 - p_i) < 1/4$, kéo theo $L_{\mathrm{local}} < L_{\mathrm{global}}$. Nhờ đó, ngưỡng bước học thực tế vẫn giữ được ổn định quanh nghiệm sẽ rộng hơn mốc bảo toàn $2 / L_{\mathrm{global}}$ (được kiểm tra ở thí nghiệm E2 và E11c).

Vì bài toán Logistic không có công thức nghiệm đóng, nghiệm đối chứng $w_{\mathrm{ref}}$ được giải bằng `L-BFGS-B` với dung sai chặt, rồi tinh chỉnh thêm bằng vài bước Newton giải hệ Hessian chính xác:

$$
H(w_t) \Delta w_t = \nabla f(w_t),
\qquad
w_{t+1} = w_t - \Delta w_t.
$$

Do $H(w) \succeq \lambda I_d$ với mọi $w \in \mathbb{R}^d$, hàm mục tiêu là $\lambda$-lồi mạnh nên khoảng cách từ $w_{\mathrm{ref}}$ tới nghiệm thật được chặn trên trực tiếp qua chuẩn gradient còn lại:

$$
\|w_{\mathrm{ref}} - w_{\mathrm{opt}}\|_2 \le \frac{\|\nabla f(w_{\mathrm{ref}})\|_2}{\lambda}.
$$

## 4. Tài liệu tham khảo

1. Hà Minh Tuấn. Bài 4 — Bình phương tối tiểu.
   HCMUS, 2026, trang 14, 35, 41, 45 và 51.
2. Hà Minh Tuấn. Bài 6 — Tối ưu số 1.
   HCMUS, 2026, Thuật toán Hạ Gradient và Dò đường lùi Armijo.
3. Hà Minh Tuấn. Bài thực hành 7 — Hạ gradient cho Hồi quy Logistic.
   HCMUS, 2026, trang 5–12.
4. Các tài liệu liên quan trong references.bib.

Nội dung trên là cơ sở lý thuyết và thiết kế
thực nghiệm, chưa phải kết luận từ số liệu
thực nghiệm của nhóm.
