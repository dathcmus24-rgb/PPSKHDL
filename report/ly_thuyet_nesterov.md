# Ghi chép lý thuyết GĐ1 — Nesterov Accelerated Gradient (NAG)

- **Phụ trách:** TV3
- **Tài liệu đối chiếu:** Slide Bài 1, 4, 5, 6 (`Bai06_Toi_uu_so_1.pdf` trang 25, 27); Nesterov (2018); Goh (2017).

## 1. Cơ chế đánh giá gradient tại điểm đẩy trước $y_k$

Theo Bài 6, trang 35, Nesterov tính gradient tại điểm mà quán tính dự kiến đưa nghiệm tới. Với bước học $\alpha>0$, hệ số quán tính cố định $0\leq\beta<1$ và $x_{-1}=x_0$, đặt

$$
y_k=x_k+\beta(x_k-x_{k-1}).
$$

Để so sánh một bước từ cùng cặp điểm $x_{k-1},x_k$, ta viết cả hai công thức theo $y_k$.

$$
\begin{aligned}
\text{Heavy-ball}\quad x_{k+1}^{\mathrm{HB}} &= y_k-\alpha\nabla f(x_k),\\
\text{Nesterov}\quad x_{k+1}^{\mathrm{NAG}} &= y_k-\alpha\nabla f(y_k).
\end{aligned}
$$

Ở bước đầu, $y_0=x_0$ nên cả hai cùng thực hiện một bước GD. Nếu $\beta=0$, hai phương pháp trùng GD ở mọi bước.

**Vì sao Nesterov có thể hãm sớm?** Xét $f(x)=x^2/2$ có cực tiểu tại $0$ và $f'(x)=x$. Chọn $x_0=1$, $\alpha=0.8$, $\beta=0.5$. Cả hai phương pháp cho $x_1=0.2$. Quán tính đưa điểm dự kiến sang bên kia đáy vì $y_1=0.2+0.5(0.2-1)=-0.2$.

| Phương pháp | Gradient dùng để cập nhật | Điểm sau bước thứ hai |
|---|---|---|
| Heavy-ball | $f'(0.2)=0.2$ | $-0.2-0.8(0.2)=-0.36$ |
| Nesterov | $f'(-0.2)=-0.2$ | $-0.2-0.8(-0.2)=-0.04$ |

Ở bước này, Heavy-ball tiếp tục dịch sang trái. Nesterov nhận thấy gradient đổi dấu tại điểm nhìn trước nên điều chỉnh sang phải, đưa nghiệm gần đáy hơn. Hiệu quả này phụ thuộc bước học và độ cong. Mục 2 xét điều kiện để sai số giảm về dài hạn.

**Hệ số cố định và hệ số biến thiên.** Trong mỗi lượt chạy của đồ án, $\beta$ giữ nguyên. Với biến thể $\beta_k=k/(k+3)$, hệ số tăng từ $0$ và tiến tới $1$. Khi đó hệ số của phương trình truy hồi thay đổi theo $k$, nên không thể áp dụng trực tiếp biên ổn định của một cặp $(\alpha,\beta)$ cố định cho toàn bộ quỹ đạo.

**Chi phí tính gradient.** Chương trình chung tính $\nabla f(x_k)$ để kiểm tra điều kiện dừng. Heavy-ball dùng lại gradient này. Nesterov dùng lại khi $y_k=x_k$ và gọi thêm `objective.grad(y)` khi hai điểm khác nhau. Vì vậy, khi so sánh chi phí cần ghi nhận số lần tính gradient và thời gian thực tế bên cạnh số vòng lặp.

## 2. Phương trình đặc trưng và biên ổn định thu hẹp $\alpha L < \frac{2(1+\beta)}{1+2\beta}$
- Phương trình đặc trưng ứng với trị riêng $\lambda_i$: $r^2 - (1+\beta)(1 - \alpha\lambda_i)r + \beta(1 - \alpha\lambda_i) = 0$.
- `[TV3 chứng minh điều kiện tại r = -1 dẫn tới alpha * L < 2(1+beta)/(1+2*beta) <= 2, giải thích vì sao beta càng gần 1 thì biên ổn định tối đa của NAG càng thu hẹp về 4/(3L)]`

## 3. Thiết kế toán học cho Thí nghiệm nghịch E10 và bài toán Logistic P3
- `[TV3 trình bày cách chọn alpha nằm trong khe (2(1+beta)/((1+2beta)L), 2/L) cho phản ví dụ E10]`

### 3.1. Hàm mục tiêu Logistic L2 và đạo hàm

Theo Bài 6, trang 7 và 18, mỗi dòng $x_i^\top$ của $X\in\mathbb R^{m\times d}$ ứng với một mẫu có nhãn $y_i\in\{0,1\}$. Đặt $z_i=x_i^\top w$, $s_i=2y_i-1$ và $\sigma(z)=1/(1+e^{-z})$. Với $\lambda>0$, hàm mục tiêu là

$$
f(w)=\frac1m\sum_{i=1}^m \ell_i(z_i)+\frac{\lambda}{2}\|w\|_2^2,
\qquad
\ell_i(z_i)=\log(1+e^{z_i})-y_i z_i=\log(1+e^{-s_i z_i}).
$$

Khi $y_i=0$, ta có $s_i=-1$ và hai biểu thức đều bằng $\log(1+e^{z_i})$. Khi $y_i=1$, trừ $z_i$ khỏi log tương đương với chia đối số của log cho $e^{z_i}$. Trong src/problems/logistic.py, loss dùng np.logaddexp(0.0, -signs * z) để tránh tính trực tiếp hàm mũ với số dương lớn.

Lấy đạo hàm theo $z_i$ rồi áp dụng quy tắc dây chuyền với $\partial z_i/\partial w_j=x_{ij}$:

$$
\ell_i'(z_i)=-s_i\frac{e^{-s_i z_i}}{1+e^{-s_i z_i}}
=-s_i\sigma(-s_i z_i)=\sigma(z_i)-y_i.
$$

Với $y_i=1$, đẳng thức cuối dùng $-\sigma(-z_i)=\sigma(z_i)-1$. Code tính residual theo vế có $s_i$ để giữ được sai lệch nhỏ khi $\sigma(z_i)$ làm tròn thành 1. Vì $\partial(\lambda\|w\|_2^2/2)/\partial w_j=\lambda w_j$, ta có

$$
\frac{\partial f}{\partial w_j}
=\frac1m\sum_{i=1}^m x_{ij}[-s_i\sigma(-s_i z_i)]+\lambda w_j,
\qquad
\nabla f(w)=\frac1m X^\top(\sigma(Xw)-y)+\lambda w.
$$

Mỗi phần tử của residual ứng với một mẫu. Nhân với $X^\top$ gom các đóng góp theo từng đặc trưng, cho gradient có $d$ phần tử. Lấy đạo hàm lần nữa cho $\ell_i''(z_i)=\sigma(z_i)(1-\sigma(z_i))$. Do đó

$$
H(w)=\frac1m X^\top D(w)X+\lambda I,\qquad
D(w)=\operatorname{diag}\big(\ell_i''(z_i)\big).
$$

### 3.2. Nghiệm tham chiếu và cận sai số

Vì $0\le p(1-p)\le 1/4$ với $p=\sigma(z_i)$, ta có

$$
\lambda I\preceq H(w)\preceq \frac{X^\top X}{4m}+\lambda I.
$$

Cận dưới cho thấy $f$ lồi mạnh với hệ số $\lambda$ và có nghiệm tối ưu duy nhất $w^\star$. Đặt $e=w_{\rm ref}-w^\star$. Tích phân Hessian dọc đoạn nối hai điểm và dùng $\nabla f(w^\star)=0$ cho

$$
e^\top\nabla f(w_{\rm ref})
=\int_0^1 e^\top H(w^\star+t e)e\,dt
\ge\lambda\|e\|_2^2.
$$

Theo bất đẳng thức Cauchy–Schwarz, vế trái không vượt quá $\|e\|_2\|\nabla f(w_{\rm ref})\|_2$. Với $e\ne0$, chia hai vế cho $\lambda\|e\|_2$ cho cận dưới đây, cũng đúng khi $e=0$:

$$
\|w_{\rm ref}-w^\star\|_2\le
\frac{\|\nabla f(w_{\rm ref})\|_2}{\lambda}.
$$

Code dùng L-BFGS-B theo cấu hình P3 và tinh chỉnh bằng Newton nếu cần. Với dung sai gradient $10^{-13}$ và $\lambda=0.01$, cận tương ứng là $10^{-11}$ trong số học chính xác. Khi báo cáo, dùng chuẩn gradient thực tế tại nghiệm tham chiếu để ước lượng cận này.

### 3.3. Độ cong toàn cục và ổn định Nesterov gần nghiệm

Tại $w=0$, mọi $z_i=0$ nên $D(0)=I/4$. Vì vậy cận trên của Hessian đạt được tại đây và hằng số Lipschitz toàn cục của gradient là

$$
L_{\rm global}=\frac{\lambda_{\max}(X^\top X)}{4m}+\lambda.
$$

Tại nghiệm tham chiếu, ta đo $L_{\rm local}=\lambda_{\max}(H(w_{\rm ref}))$ và $\kappa_{\rm local}=L_{\rm local}/\lambda_{\min}(H(w_{\rm ref}))$. Tỷ số $L_{\rm global}/\lambda$ là cận trên của $\kappa_{\rm local}$.

Gần $w^\star$, xấp xỉ $\nabla f(y_k)$ bằng $H(w^\star)(y_k-w^\star)$ trong bước Nesterov. Khi đó mỗi hướng riêng tuân theo hệ truy hồi bậc hai ở Mục 2. Với $0\le\beta<1$, thay $H(w^\star)$ bằng $H(w_{\rm ref})$ cho mốc ước lượng ổn định cục bộ

$$
\alpha_{\rm local}=\frac{2(1+\beta)}{(1+2\beta)L_{\rm local}}.
$$

Khi quét bước học trên P3, dùng $\alpha L_{\rm global}$ làm trục ngang và đối chiếu quỹ đạo với mốc $\alpha_{\rm local}L_{\rm global}$. Mốc này mô tả xấp xỉ gần nghiệm. Quỹ đạo từ điểm đầu xa nghiệm có thể đi qua các vùng có độ cong khác, nên cần đo riêng ngưỡng quan sát và tỷ lệ đạt dung sai.
