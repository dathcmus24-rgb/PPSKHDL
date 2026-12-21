# Ghi chép lý thuyết GĐ1 — Adam, Sai số số học & Định lượng bất định

- **Phụ trách:** TV4 — Nguyễn Duy Khánh (24110183).
- **Đề tài:** B3 — Ngưỡng phân kỳ của bước học.
- **Tài liệu chính:** Bài 7 — Tối ưu số 2, trang 23–26.
- **Tài liệu bổ sung:** Kingma & Ba (2015).

## 1. Cơ chế bước học thích nghi theo tọa độ

### 1.1. Ý tưởng

Adam (Adaptive Moment Estimation) kết hợp trung bình
trượt của gradient và trung bình trượt của bình
phương gradient để điều chỉnh hướng và độ lớn
của bước cập nhật theo từng tọa độ.

Adam có thể giảm bất lợi khi độ lớn gradient
chênh lệch đáng kể giữa các tọa độ.

### 1.2. Công thức cập nhật

Xét bài toán tối ưu:

$$
\min_{x\in\mathbb R^d}f(x).
$$

Khởi tạo $m_0 = v_0 = 0$. Tại vòng lặp $t \ge 1$:

$$
g_t=\nabla f(x_{t-1}).
$$

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t.
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
$$

Hiệu chỉnh độ chệch:

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},
\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t}.
$$

Cập nhật nghiệm:

$$
x_t=x_{t-1}
-\alpha\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon}.
$$

Các phép bình phương, căn bậc hai và phép chia
được thực hiện theo từng phần tử.

Đồ án sử dụng Adam full-batch với $\beta_1 = 0.9$,
$\beta_2 = 0.999$, $\varepsilon = 1e-8$.
Bước học $\alpha$ được lấy từ config.yaml.

### 1.3. Hiệu chỉnh độ chệch

Khai triển công thức moment bậc nhất:

$$
m_t=(1-\beta_1)\sum_{i=1}^t\beta_1^{t-i}g_i.
$$

Nếu gradient có kỳ vọng không đổi $\mu$, ta có:

$$
\mathbb E[m_t]=(1-\beta_1^t)\mu.
$$

Do đó, chia moment cho $1 - \beta_1^t$ giúp
loại bỏ ảnh hưởng của việc khởi tạo bằng 0
dưới giả thiết trên.

Moment bậc hai được hiệu chỉnh tương tự.

### 1.4. Ví dụ kiểm chứng

Xét hàm:

$$
f(x)=\frac12x_1^2+\frac52x_2^2.
$$

Với $x_0 = (5, 1)$, $\alpha = 0.1$:

- $g_1 = (5, 5)$.
- $m_1 = (0.5, 0.5)$.
- $v_1 = (0.025, 0.025)$.
- $\hat{m}_1 = (5, 5)$.
- $\hat{v}_1 = (25, 25)$.
- $x_1 \approx (4.9, 0.9)$.

Ví dụ được sử dụng làm đối chứng cho
kiểm thử một bước cập nhật Adam.

## 2. Ngưỡng phân kỳ và hạn chế của Adam

### 2.1. Đối chiếu với Gradient Descent

Với hàm bậc hai xác định dương:

$$
f(x)=\frac12x^TAx,
$$

Gradient Descent có hệ truy hồi:

$$
x_{k+1}=(I-\alpha A)x_k.
$$

Điều kiện hội tụ với mọi điểm khởi tạo:

$$
0<\alpha<\frac{2}{L},
$$

trong đó L là trị riêng lớn nhất của A.

Adam có hướng và bước cập nhật phụ thuộc
lịch sử gradient. Bước học hiệu dụng thay đổi
theo tọa độ và thời gian.

Vì vậy, không thể áp dụng trực tiếp ngưỡng
2/L của GD cho Adam.

### 2.2. Ảnh hưởng của thang đo

Xét $F(x) = c \times f(x)$, với $c > 0$.

Khi quỹ đạo trùng nhau đến bước đang xét,
gradient và moment bậc nhất tăng theo $c$,
moment bậc hai tăng theo $c^2$.

Do đó:

$$
\frac{c\hat m_t}
{\sqrt{c^2\hat v_t}+\varepsilon}
=
\frac{\hat m_t}
{\sqrt{\hat v_t}+\varepsilon/c}.
$$

Khi ảnh hưởng của $\varepsilon$ không đáng kể,
bước cập nhật gần như không đổi.

Đây là tính bất biến xấp xỉ theo phép nhân
dương của hàm mục tiêu, không phải tính
bất biến đối với mọi phép đổi tọa độ.

### 2.3. Vai trò của epsilon

$\varepsilon$ bảo đảm mẫu số dương và giúp
tránh phép chia cho 0.

Khi moment bậc hai nhỏ, epsilon ảnh hưởng
đáng kể đến độ lớn bước cập nhật.

$\varepsilon$ lớn có thể làm bước cập nhật nhỏ hơn,
nhưng không bảo đảm cải thiện hội tụ.

### 2.4. Ảnh hưởng của Hessian xoay

Adam thực hiện chuẩn hóa theo từng tọa độ,
không sử dụng đầy đủ ma trận Hessian.

Với Hessian đường chéo, Adam có thể giảm
ảnh hưởng của chênh lệch thang đo dọc trục.

Với Hessian xoay trực giao có cùng phổ,
Adam không trực tiếp loại bỏ tương quan chéo.

Nhận định này là cơ sở của thí nghiệm E14.

### 2.5. Độ phức tạp thuật toán

Gọi $d$ là số chiều và $C_{\mathrm{grad}}$ là chi phí
tính gradient.

Phần cập nhật moment và nghiệm tốn $O(d)$,
ngoài chi phí tính gradient.

Chi phí một vòng lặp:

$$
O(C_{\mathrm{grad}}+d).
$$

Hai vectơ moment cần thêm bộ nhớ $O(d)$.

Cần đo cả số vòng lặp, số lần gọi hàm,
thời gian và bộ nhớ thực tế khi so sánh.

## 3. Sai số số học và định lượng bất định

### 3.1. Các đại lượng đo

Sai số tuyệt đối:

$$
E_{\mathrm{abs}}=\|x_k-x_{\mathrm{ref}}\|_2.
$$

Sai số tương đối, khi nghiệm tham chiếu khác 0:

$$
E_{\mathrm{rel}}=
\frac{\|x_k-x_{\mathrm{ref}}\|_2}
{\|x_{\mathrm{ref}}\|_2}.
$$

Thước đo chuẩn hóa đề xuất:

$$
E_k=
\frac{\|x_k-x_{\mathrm{ref}}\|_2}
{\max(1,\|x_{\mathrm{ref}}\|_2)}.
$$

Độ lệch hàm mục tiêu:

$$
\Delta f=f(x_k)-f(x_{\mathrm{ref}}).
$$

Ngoài ra, cần đo chuẩn gradient, số vòng lặp,
số lần gọi hàm, thời gian, bộ nhớ
và trạng thái kết thúc.

### 3.2. Tách nguồn sai số

Bốn nguồn sai số cần nghiên cứu:

1. Sai số tối ưu hữu hạn.
2. Sai số biểu diễn và làm tròn.
3. Sai số độ phân giải lưới bước học.
4. Sai số nghiệm tham chiếu.

So sánh float32 và float64 trên cùng cấu hình,
đồng thời sử dụng đối chứng chính xác hơn
trên các bài toán nhỏ phù hợp.

Chênh lệch giữa hai kiểu dữ liệu không phải
phép đo chính xác tuyệt đối của sai số làm tròn.

Với hàm $\mu$-lồi mạnh:

$$
\|x_{\mathrm{ref}}-x^*\|_2
\leq
\frac{\|\nabla f(x_{\mathrm{ref}})\|_2}{\mu}.
$$

Đối với Logistic chính quy hóa L2, sử dụng
lambda làm cận dưới độ lồi mạnh.

### 3.3. Khoảng tin cậy

Mỗi cấu hình sử dụng tối thiểu 5 seed độc lập.
Các thuật toán được so sánh trên cùng dữ liệu
và điểm khởi tạo tương ứng với từng seed.

Thống kê trung bình, trung vị, độ lệch chuẩn,
IQR và tỷ lệ hội tụ.

Khoảng tin cậy Student 95%:

$$
\bar E\pm t_{0.975,n-1}\frac{s}{\sqrt n}.
$$

Phương pháp dựa trên giả thiết về tính độc lập
và phân phối gần chuẩn của đại lượng đo.

Sử dụng khoảng tin cậy Wilson đối với tỷ lệ
hội tụ thành công.

Khi so sánh hai phương án trên cùng seed,
ưu tiên hiệu ghép cặp nếu điều kiện phù hợp.

Báo cáo đầy đủ số lượt thành công và thất bại.
Không âm thầm loại bỏ những lượt không hội tụ.

### 3.4. Kiểm chứng độ bao phủ

Sử dụng mô phỏng trên phân phối có tham số thật
đã biết để đánh giá tỷ lệ khoảng tin cậy chứa
giá trị thật.

Khảo sát trường hợp gần chuẩn,
phân phối lệch và có ngoại lai.

Phân tích hạn chế của cỡ mẫu n = 5.

## 4. Tài liệu tham khảo

1. Hà Minh Tuấn. Bài 7 — Tối ưu số 2.
   HCMUS, 2026, trang 23–26 và 44–45.
2. Kingma, D. P. & Ba, J. (2015).
   Adam: A Method for Stochastic Optimization.
3. Các tài liệu liên quan trong references.bib.

Nội dung trên là cơ sở lý thuyết và thiết kế
thực nghiệm, chưa phải kết luận từ số liệu
thực nghiệm của nhóm.