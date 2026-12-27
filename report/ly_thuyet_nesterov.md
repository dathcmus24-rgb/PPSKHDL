# Ghi chép lý thuyết GĐ1 — Nesterov Accelerated Gradient (NAG)

- **Phụ trách:** TV3
- **Tài liệu đối chiếu:** Slide Bài 1, 4, 5, 6 (`Bai06_Toi_uu_so_1.pdf` trang 7, 18, 35); Nesterov (2018); Goh (2017).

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

Xét $f(x)=\tfrac12(x-x^\star)^\top A(x-x^\star)+c$, với $A$ đối xứng xác định dương, $Av_i=\lambda_i v_i$ và $L=\max_i\lambda_i$. Đặt $u_k=v_i^\top(x_k-x^\star)$ và $q=1-\alpha\lambda_i$. Vì $\nabla f(y_k)=A(y_k-x^\star)$, chiếu bước NAG lên $v_i$ cho

$$
u_{k+1}=q[(1+\beta)u_k-\beta u_{k-1}],\qquad
p(r)=r^2-(1+\beta)qr+\beta q.
$$

Để sai số mất đi trên mọi hướng, cả hai nghiệm phải có môđun nhỏ hơn 1. Với đa thức thực bậc hai hệ số đầu bằng 1, điều này tương đương $p(1)>0$, $p(-1)>0$ và tích hai nghiệm nhỏ hơn 1. Thật vậy, với cặp phức liên hợp, tích bằng bình phương môđun. Với hai nghiệm thực, hai điều kiện dấu buộc chúng cùng thuộc một trong ba khoảng chia bởi $-1,1$ và điều kiện tích loại hai khoảng ngoài.

Ở đây $p(1)=\alpha\lambda_i>0$ khi $\alpha>0$, còn $\beta q<1$ vì $q<1$ và $0\le\beta<1$. Điều kiện còn lại là

$$
p(-1)=1+(1+2\beta)q>0
\iff \alpha\lambda_i<\frac{2(1+\beta)}{1+2\beta}.
$$

Hướng có $\lambda_i=L$ giới hạn bước học. Do đó điều kiện chính xác cho NAG hệ số cố định trên bài toán này là

$$
0<\alpha L<B(\beta)=\frac{2(1+\beta)}{1+2\beta}.
$$

Tại biên, nghiệm $-1$ tạo thành phần đổi dấu không tắt nếu được kích thích. Vượt biên, $p(-1)<0$ và $p(r)\to+\infty$ khi $r\to-\infty$, nên có nghiệm nhỏ hơn $-1$. Vì $B'(\beta)=-2/(1+2\beta)^2$, biên giảm từ $2/L$ về $4/(3L)$ khi $\beta\to1^-$. Với Heavy-ball, hệ số của $u_{k-1}$ là $-\beta$ và biên tăng theo $2(1+\beta)/L$. Sự ổn định tiệm cận không đảm bảo đạt dung sai trong ngân sách hữu hạn.

## 3. Thiết kế toán học cho Thí nghiệm nghịch E10 và bài toán Logistic P3

Chọn $0<\beta<1$ để $B(\beta)<2<2(1+\beta)$. Khi $B(\beta)/L<\alpha<2/L$, chỉ NAG vượt biên trong ba phương pháp. Với $A=\operatorname{diag}(1,10)$, $\beta=0.9$, ba ngưỡng NAG, GD, Heavy-ball lần lượt là $3.8/28$, $0.2$, $0.38$. Chọn $\alpha=0.16$ và $x_{-1}=x_0=(1,1)^\top$ để kích thích cả hai hướng.

GD nhân từng tọa độ với $0.84$ và $-0.6$. Với Heavy-ball, $r^2-(1+\beta-\alpha\lambda_i)r+\beta=0$ có hai nghiệm phức liên hợp trên mỗi hướng nên bao sai số co theo $(\sqrt{0.9})^k$. Với NAG trên hướng thứ hai, $p(r)=r^2+1.14r-0.54=(r+1.5)(r-0.36)$. Từ $u_0=1$, $u_1=-0.6$, suy ra $u_k=(16/31)(-1.5)^k+(15/31)(0.36)^k$. Hệ số của nghiệm gây phân kỳ khác 0. E10 kiểm tra rủi ro dùng chung bước học, còn E9 cho phép từng thuật toán tự chọn bước với cùng ngân sách.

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

## 4. Ghi chú bảo vệ TV3 (phút 10–15)

| Thời lượng | Nội dung và số liệu cần chỉ trên hình |
|---|---|
| 45 giây | Đặt cùng điểm nhìn trước cho HB và NAG. Chỉ ra hai nơi tính gradient. Mỗi bước NAG thường cần thêm một gradient vì nhóm đo điều kiện dừng tại nghiệm hiện tại. |
| 60 giây | Trên bản đồ E8, đi theo hàng $\beta=0.9$. Chỉ ra $[1.3,1.4]$ chứa 1.357. Giải thích tại sao tăng quán tính làm biên NAG hẹp lại qua hệ số $1+2\beta$ trong $p(-1)$. |
| 50 giây | Trên P3, Hessian thay đổi theo nghiệm. Phân biệt $L_g$ với độ cong tại nghiệm và giải thích vì sao chưa đạt dung sai có thể là dao động hữu hạn. |
| 75 giây | Trình bày E10 từ $(1,1)$. Với $\alpha L=1.6$, thành phần $(-1.5)^k$ đảo dấu và tăng. Dấu hiệu thực nghiệm là độ dốc dương của log sai số. HB đạt dung sai ở vòng 212, sau giới hạn hiển thị 200 vòng. |
| 70 giây | Dùng E9 và bảng quyết định để giải thích khi nào đổi lựa chọn. Từ $\kappa=10$ sang 100, phương pháp nhanh nhất đổi từ GD sang NAG sau chọn bước. Dữ liệu chưa xác định điểm chuyển chính xác. Kết thúc bằng chi phí biết $L$ trong E11. |

**Câu hỏi về phương án của TV2.** Vì sao Heavy-ball vẫn ổn định trong E10? Tại $r=-1$, đa thức HB nhận giá trị $2(1+\beta)-\alpha\lambda_i$, vẫn dương trên cả hai hướng. Với $\beta=0.9$, biên HB là 3.8 theo trục $\alpha L$, lớn hơn 1.6. Dù ổn định, HB vẫn cần nhiều vòng hơn GD trong ví dụ này.

**Tái lập phần TV3.** Chạy toàn nhóm bằng `python scripts/run_all.py --config config.yaml`. Khi chạy riêng E8–E11 trên Windows, thực hiện mục 0 và mục 5 của `cach_chay_t1_4_ppso.txt` để ghi vào `C:\Temp\tv3`. Hàm `run_all_nag_experiments(config, output_dir)` trả `ket_qua_rows` cho chương trình chung. Khi ghép, mỗi run_id chỉ xuất hiện một lần. Các tệp `nag_runs.csv` và `complexity_runs.csv` có cùng bảy cột. Mã phương án theo người phụ trách trong cấu hình, mã E8–E11 theo thí nghiệm do TV3 thực hiện.

**Giao thức đo.** E8 và khâu chọn bước E9 chạy một lượt mỗi seed. E9 đánh giá, E10 và E11 dùng thời gian trung vị của ba lượt sau một lượt khởi động. Thử bước từ lưới GD trên năm seed liên tiếp bắt đầu từ `step_tuning`, giữ $\beta=0.9$ cho hai phương pháp quán tính. Nếu bằng tỷ lệ đạt và số vòng trung vị, chọn bước nhỏ hơn. Giao thức cùng bước dùng $\alpha L=1$. Với trần 11 lần gọi gradient, lấy điểm cuối có thể đánh giá trong ngân sách, kể cả gradient kiểm tra dừng. NAG dùng 10 vì điểm kế tiếp cần thêm hai lần gọi. E9 ghi quỹ đạo theo số vòng và thời gian, lấy điểm đã tính được ở hạn 2 ms. E11 dùng $\kappa=1$, GD bắt đầu với $1/L$ và Armijo với $2/L$.
