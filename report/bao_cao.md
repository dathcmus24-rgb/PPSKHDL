<div align="center">

**TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN, ĐHQG-HCM**

**KHOA TOÁN – TIN HỌC**

<img src="figures/logo.png" alt="Logo trường" width="160" />

# Báo cáo đồ án cuối kỳ

**Phương pháp số cho Khoa học Dữ liệu**

**Đề tài B3: Ngưỡng phân kỳ của bước học**

**Sinh viên thực hiện – Nhóm 10, lớp 24TTH**

| Họ và tên | MSSV |
| :--- | :---: |
| Nguyễn Quốc Đạt | 24110137 |
| Trần Tấn Đạt | 24110141 |
| Huỳnh Thế Khải | 24110179 |
| Nguyễn Duy Khánh | 24110183 |

*Thành phố Hồ Chí Minh, tháng 12 năm 2026*

</div>

---

## Mục lục

- [Tóm tắt](#tóm-tắt)
- [Cách đọc các kết quả](#cách-đọc-các-kết-quả)
- [1. Bài toán, dữ liệu và sự thật đối chứng](#1-bài-toán-dữ-liệu-và-sự-thật-đối-chứng)
- [2. Các phương án số học được so sánh](#2-các-phương-án-số-học-được-so-sánh)
- [3. Độ chính xác: sai số đo được và nguồn gốc](#3-độ-chính-xác-sai-số-đo-được-và-nguồn-gốc)
- [4. Độ phức tạp và chi phí](#4-độ-phức-tạp-và-chi-phí)
- [5. Ưu điểm và nhược điểm](#5-ưu-điểm-và-nhược-điểm)
- [6. Bảng quyết định và thí nghiệm nghịch](#6-bảng-quyết-định-và-thí-nghiệm-nghịch)
- [7. Định lượng bất định](#7-định-lượng-bất-định)
- [8. Hạn chế, dự đoán sai và điều sẽ làm khác](#8-hạn-chế-dự-đoán-sai-và-điều-sẽ-làm-khác)
- [Tài liệu tham khảo và nguồn số liệu](#tài-liệu-tham-khảo-và-nguồn-số-liệu)

## Tóm tắt

Có thể dùng cùng một bước học cho các thuật toán cùng dựa vào gradient hay không? Với hàm bậc hai có độ cong lớn nhất $L$, thí nghiệm cho thấy câu trả lời phụ thuộc vào vị trí tính gradient. Ở hệ số quán tính $0.9$, ngưỡng $\alpha L$ của Heavy-ball gần $3.8$, của GD gần $2$, còn của Nesterov chỉ khoảng $1.36$. Do đó, bước nằm giữa hai ngưỡng sau có thể khiến Nesterov phân kỳ trong khi GD vẫn hội tụ.

Trên hồi quy Logistic, độ cong thay đổi dọc theo quỹ đạo. Khi khởi tạo gần nghiệm, mốc dựa trên Hessian tại nghiệm dự báo sát điểm bắt đầu dao động hơn mốc toàn cục. Với Adam, tỷ lệ đạt dung sai còn phụ thuộc mạnh vào thang đo và ngân sách chọn bước.

## Cách đọc các kết quả

**Độ ổn định.** Hình ở mục 3.3 đối chiếu miền ổn định đo được với đường biên lý thuyết. Một điểm bên trong miền có thể vẫn chưa đạt dung sai khi hết ngân sách.

**Chi phí.** Các bảng ở mục 4 phân biệt thời gian một vòng, thời gian đạt dung sai và sai số tại cùng số lượt gọi hàm. Mỗi đại lượng phù hợp với một giới hạn tài nguyên khác nhau.

**Lựa chọn thực hành.** Mục 6 đưa ra năm trường hợp cụ thể và một phản ví dụ có thể kiểm tra bằng tay. Mục 7 đánh giá độ phân tán khi đổi điểm ban đầu.

## 1. Bài toán, dữ liệu và sự thật đối chứng

Cùng một bước học $\alpha=0.16$ trên hàm bậc hai có độ cong lớn nhất $L=10$, hạ gradient đạt dung sai sau 67 vòng, còn Nesterov với $\beta=0.9$ phân kỳ ở vòng 49. Vì sao thêm quán tính có thể đảo ngược kết quả? Để trả lời, ta đo riêng biên ổn định, số vòng đạt dung sai và chi phí mỗi vòng khi thay đổi cách chọn bước.

### P1. Hàm bậc hai với phổ đặt trước

Chọn nghiệm $x^{\ast}$ trước khi tạo ma trận đối xứng xác định dương $A$. Với $d=20$, đặt $\mu=L/\kappa$ và chia đều các trị riêng trên thang logarit từ $\mu$ đến $L$:

$$
A = Q\mathrm{diag}(\lambda_1,\ldots,\lambda_d)Q^{\top},\qquad
f(x) = \tfrac{1}{2}(x-x^{\ast})^{\top} A(x-x^{\ast}),\quad \nabla f(x) = A(x-x^{\ast}).
$$

Khi $Q=I$, các trục tọa độ trùng với các hướng riêng. Khi $Q$ lấy từ phân rã QR, phép xoay bảo toàn phổ. Vì $f(x^{\ast})=0$ và $f(x)>0$ với mọi $x\ne x^{\ast}$, nghiệm đặt trước là đối chứng duy nhất. Thuật toán chỉ nhận giá trị hàm và gradient. Trong phép quét GD, thành phần sai số đầu theo hướng $L$ có độ lớn $0.2$ để quan sát được mất ổn định.

### P2. Hồi quy Ridge

Với $X\in\mathbb{R}^{m\times d}$, $m=300$, $d=20$ và $\lambda=0.01$, xét

$$
f(w) = \frac{\lVert Xw-y\rVert_2^2}{2m} + \frac{\lambda}{2}\lVert w\rVert_2^2,\qquad
H = \frac{X^{\top} X}{m} + \lambda I.
$$

Giải bình phương tối thiểu với ma trận mở rộng $[X/\sqrt{m};\sqrt{\lambda}\,I]$ và vế phải $[y/\sqrt{m};0]$ bằng `scipy.linalg.lstsq` trong float64 cho nghiệm tham chiếu. Cách này tránh nghịch đảo trực tiếp ma trận chuẩn. Phổ của $H$ cho phép kiểm tra lại dự báo từ P1 trên dữ liệu có tương quan.

### P3. Hồi quy Logistic có điều chuẩn

Giữ $m,d,\lambda$ như P2. Với $s_i=2y_i-1$, $z_i=x_i^{\top} w$, $p_i=(1+e^{-z_i})^{-1}$,

$$
f(w) = \frac{1}{m}\sum_i\log(1+e^{-s_i z_i}) + \frac{\lambda}{2}\lVert w\rVert_2^2,\quad
H(w) = \frac{X^{\top} \mathrm{diag}(p_i(1-p_i))X}{m} + \lambda I.
$$

Hàm `logaddexp` tránh tràn khi tính mất mát. L-BFGS-B và bước tinh chỉnh Newton cho $w_{\mathrm{ref}}$. Do $H\succeq\lambda I$, ta có $\lVert w_{\mathrm{ref}}-w^{\ast}\rVert_2\le\lVert \nabla f(w_{\mathrm{ref}})\rVert_2/\lambda$. Ở thang đo $1:100$, chuẩn gradient $8.81\times10^{-16}$ cho cận sai số $8.81\times10^{-14}$.

### Đặc tính số học của dữ liệu

Trên Ridge cơ sở, $\mu=0.53543$ và $L=1.52553$ cho $\kappa=2.85$. Khi tỷ lệ thang đo giữa các cột tăng lên $1:100$ trong E15, $\kappa$ đạt khoảng 10 009. Trên Logistic, nhãn được sinh trước khi thay thang đo. So sánh giữa các phương pháp luôn dùng cùng ma trận và cùng nhãn trong từng cấu hình.

*Nguồn: `thresholds_gd.csv` (L, mu, kappa), `adam_trials.csv` (E15, P2), `logistic_reference.csv` (gradient_norm_reference, reference_error_bound).*

### Thiết kế đối chứng và phạm vi từng phép đo

Một phép so sánh có ý nghĩa khi thay đổi đúng yếu tố cần khảo sát. Chẳng hạn, tăng $L$ trong lúc giữ $\alpha$ cố định đồng thời làm tăng $\alpha L$. Để tách ảnh hưởng của thang độ cong, E2b đổi $\alpha$ theo $L$ và giữ nguyên phổ đã chuẩn hóa. Ngược lại, E2a giữ $L$ và thay đổi đầu dưới $\mu$ của phổ.

**Bảng 1.** Các phép đo và đại lượng dùng để đối chiếu.

| Thí nghiệm | Yếu tố thay đổi | Đại lượng đối chiếu |
| --- | --- | --- |
| E1–E2 | Bước GD, $L$ và $\kappa$ | Khoảng ngưỡng, hệ số co và số vòng trên P1–P3. |
| E3 | Bước thử đầu của Armijo | Số lần co, số lần gọi hàm và thời gian so với GD. |
| E4–E7 | Bước và quán tính của HB | Biên phổ, ảnh hưởng của tham số Polyak và độ cong biến thiên. |
| E8–E11 | Bước NAG, tương quan, cách chọn tham số | Bản đồ trạng thái, thời gian và trường hợp gia tốc thất bại. |
| E12, E15 | Bước Adam, phương pháp tối ưu | Tỷ lệ đạt, sai số ở cùng ngân sách và chi phí đo trên từng cặp. |
| T4 | Kích thước ma trận Ridge | Thời gian mỗi vòng khi giữ số vòng cố định. |

### Vì sao dùng cả sai số nghiệm và độ lệch giá trị hàm?

Trên P1 và P2, đặt $e=x-x^{\ast}$. Do gradient tại nghiệm bằng không, khai triển bậc hai cho đẳng thức chính xác

$$
f(x)-f(x^{\ast}) = \tfrac{1}{2}e^{\top} H e,\qquad
\tfrac{\mu}{2}\lVert e\rVert_2^2 \le f(x)-f(x^{\ast}) \le \tfrac{L}{2}\lVert e\rVert_2^2.
$$

Hai điểm cách nghiệm cùng một khoảng có thể cho độ lệch giá trị hàm khác nhau đến $\kappa$ lần. Với $\kappa=1000$, sai số $0.1$ trên hướng có độ cong $0.01$ chỉ tạo độ lệch $5\times10^{-5}$, trong khi cùng sai số trên hướng có độ cong $10$ tạo độ lệch $0.05$. Vì thế, chỉ theo dõi giá trị hàm dễ bỏ qua sai số còn lại trên hướng phẳng.

### Đơn vị quan sát

Mỗi dòng thí nghiệm gắn với cấu hình, phương pháp và hạt giống. Khi một lượt được chạy lại để phân giải sát biên, lượt dài hơn cung cấp thông tin về trạng thái cuối. Hai lượt này có cùng điểm đầu nên không thể xem như hai quan sát độc lập.

## 2. Các phương án số học được so sánh

Ký hiệu $g_k=\nabla f(x_k)$. Các công thức do nhóm cài đặt trực tiếp trong `src/optimizers` theo Bài 6, Bài 7 và các tài liệu gốc ở cuối báo cáo [1–4]. Nghiệm đối chứng chỉ dùng để đo sai số, không chọn hướng cập nhật. Hàm thư viện và phiên bản khai báo được nêu ở mục 1 và phần nguồn.

### Hạ gradient và dò lùi Armijo

GD cập nhật $x_{k+1}=x_k-\alpha g_k$ với $\alpha$ cố định. Armijo giữ hướng $-g_k$ và thử lại từ $\alpha_0$ ở mỗi vòng, chọn số nguyên $j\ge 0$ nhỏ nhất sao cho

$$
f(x_k-\alpha g_k) \le f(x_k) - c\alpha\lVert g_k\rVert_2^2,\qquad
\alpha = \alpha_0\,2^{-j},\quad c = 10^{-4}.
$$

Vế phải quy định mức giảm theo độ dốc hiện tại. Nếu mức giảm quan sát được quá nhỏ, thuật toán giảm nửa bước và thử lại, tối đa 60 lần co.

### Heavy-ball và Nesterov

Đặt $x_{-1}=x_0$ và $y_k=x_k+\beta(x_k-x_{k-1})$. Hai phương pháp cùng tận dụng chuyển động trước đó nhưng lấy gradient tại hai vị trí khác nhau:

$$
\mathrm{HB}:\ x_{k+1} = y_k - \alpha g_k,\qquad
\mathrm{NAG}:\ x_{k+1} = y_k - \alpha\nabla f(y_k).
$$

Với $\beta=0$, cả hai trở về GD. Khi $\beta>0$, NAG đánh giá độ dốc ở điểm nhìn trước. Trên hướng có độ cong lớn, phép sửa này có thể đưa điểm mới vượt xa nghiệm.

### Adam

Khởi tạo $m_0=v_0=0$. Với $t=k+1$, lấy $(b_1,b_2)=(0.9,0.999)$ và tính theo từng tọa độ:

$$
m_t = b_1 m_{t-1} + (1-b_1)g_k,\qquad
v_t = b_2 v_{t-1} + (1-b_2)g_k^2,\qquad
x_t = x_k - \alpha\frac{m_t/(1-b_1^t)}{\sqrt{v_t/(1-b_2^t)}+10^{-8}}.
$$

Hiệu chỉnh độ chệch bù cho khởi tạo bằng không. Mẫu số phụ thuộc lịch sử nên $\alpha$ của Adam không có cùng ý nghĩa với bước vô hướng của GD.

### Phân công và giao thức

| Thành viên | Phụ trách |
| --- | --- |
| Nguyễn Quốc Đạt | P1, GD, Armijo và đo ngưỡng, chi phí (E1–E3). |
| Trần Tấn Đạt | P2, Heavy-ball, bản đồ ổn định (E4–E7) và đo độ phức tạp. |
| Huỳnh Thế Khải | P3, Nesterov, phản ví dụ và bảng quyết định (E8–E11). |
| Nguyễn Duy Khánh | Adam (E12, E15), bộ chạy, tách sai số và khoảng tin cậy. |

Các so sánh ghép cặp giữ cùng dữ liệu và điểm đầu theo từng hạt giống $11,22,33,44,55$. Dữ liệu chính dùng hạt giống 2026. Các phép đo kích thước dùng bộ dữ liệu riêng, cố định trong mỗi kích thước.

## 3. Độ chính xác: sai số đo được và nguồn gốc

### 3.1. Phân biệt hội tụ chậm với phân kỳ

Ở vòng $k$, sai số chuẩn hóa và tiêu chuẩn dừng chung lần lượt là

$$
E_k = \frac{\lVert x_k-x_{\mathrm{ref}}\rVert_2}{\max(1,\lVert x_{\mathrm{ref}}\rVert_2)},\qquad
\lVert g_k\rVert_2 \le 10^{-10} + 10^{-6}\lVert g_0\rVert_2.
$$

Thành phần tương đối xét mức giảm so với điểm đầu, còn phần tuyệt đối giữ ngưỡng dương khi $g_0$ nhỏ. Trên hàm lồi mạnh, $\lVert x_k-x^{\ast}\rVert_2\le\lVert g_k\rVert_2/\mu$, nên cùng dung sai gradient có thể cho sai số nghiệm khác nhau khi $\mu$ thay đổi.

Ngân sách thường là 2 000 vòng, tăng lên 4 000 cho các lượt kiểm tra sát biên. Độ dốc của $\log E_k$ trên 50 điểm cuối giúp nhận ra quỹ đạo còn co. Chỉ riêng việc hết ngân sách chưa đủ để kết luận phân kỳ. Bộ chạy kiểm tra cả sự tăng sai số vượt $10^6\max(1,E_0)$ và xu hướng tăng.

### 3.2. GD bước cố định trên ba họ bài toán (E1–E2)

Trên hướng riêng có trị riêng $h$, sai số của GD thỏa $e_{k+1}=(1-\alpha h)e_k$. Mọi hướng co khi $0<\alpha L<2$. Tại $\alpha L=2$, thành phần theo $L$ đổi dấu mà giữ độ lớn. Vượt mốc này, thành phần khác không tăng theo cấp số nhân.

![Hình 1: gd_convergence](figures/gd_convergence.png)

**Hình 1.** P1, hạt giống 11. Bên trái thay đổi bước học. Bên phải giữ $\alpha=1/L$ và tăng số điều kiện. Trục tung dùng thang logarit.

Với $L=10$, $\kappa=10$, năm khởi tạo P1 đều cho khoảng ngưỡng $[0.199,0.201]$. P2 có $L=1.52553$ và khoảng $[1.30446,1.31757]$. Cả hai tương ứng $\alpha L\in[1.99,2.01]$. Trung điểm trùng dự báo, nhưng nửa độ rộng còn $0.01$ trên trục chuẩn hóa.

Ở bước $1/L$, trung vị số vòng lần lượt là 1, 101 và 859 với $\kappa=1,10,100$. Khi $\kappa=1000$, hướng chậm còn $(1-1/1000)^{2000}\approx$ 13.52% biên độ ban đầu. Điều này giải thích vì sao sai số vẫn giảm mà chưa đạt dung sai.

E2b giữ $\kappa=10$ và thay $L$ bằng $1,10,100,1000$. Trung điểm ngưỡng lần lượt là $2,0.2,0.02,0.002$. Với $\alpha L=1$, hạt giống 11 luôn cần 96 vòng vì các tỷ số $h/L$ không đổi.

### Xác định khoảng ngưỡng từ các điểm rời rạc

Với từng hạt giống trên P1 và P2, gọi $\alpha_{-}$ là bước lớn nhất đã hội tụ hoặc còn co và $\alpha_{+}$ là bước nhỏ nhất phân kỳ. Khi hai đầu tồn tại và $\alpha_{-}<\alpha_{+}$, ước lượng ngưỡng và độ phân giải lần lượt là

$$
\widehat{\alpha} = \frac{\alpha_{-} + \alpha_{+}}{2},\qquad
\Delta_{\alpha} = \frac{\alpha_{+} - \alpha_{-}}{2}.
$$

Nửa độ rộng cho biết giới hạn phân giải của phép quét khi chuyển trạng thái đơn điệu. Năm hạt giống cùng cho một khoảng vẫn chịu chung giới hạn này.

![Hình 2: gd_threshold](figures/gd_threshold.png)

**Hình 2.** Trung vị khoảng ngưỡng trên trục $\alpha L$. Với P3, dấu chéo thể hiện mốc cục bộ quy về cùng trục.

### Đọc một quỹ đạo P1 ở sát biên

**Bảng 2.** P1, $L=10$, $\kappa=10$, hạt giống 11. Cột cuối ghi trạng thái khi dừng.

| $\alpha L$ | $1-\alpha L$ | Bán kính phổ | Số vòng | Trạng thái |
| --- | --- | --- | --- | --- |
| 1.00 | $0.00$ | 0.90 | 96 | Hội tụ |
| 1.50 | $-0.50$ | 0.85 | 62 | Hội tụ |
| 1.99 | $-0.99$ | 0.99 | 1 198 | Hội tụ |
| 2.00 | $-1.00$ | 1.00 | 4 000 | Dao động |
| 2.01 | $-1.01$ | 1.01 | 1 678 | Phân kỳ |
| 3.00 | $-2.00$ | 2.00 | 49 | Phân kỳ |

Ở $\alpha L=1.99$, thành phần theo $L$ đổi dấu nhưng mất 1% biên độ sau mỗi vòng. Tại $2.01$, thành phần này tăng 1% mỗi vòng. Sau 1 678 vòng, $0.2(1.01)^{1678}\approx 3.57\times 10^6$, khớp sai số đo được. Nếu dừng phép thử quá sớm, hai bên biên đều có thể trông như đang dao động với biên độ gần như cố định.

*Nguồn: `thresholds_gd.csv` lọc P1, $L=10$, $\kappa=10$, seed=11; `gd_threshold_precision.csv` cho khoảng ngưỡng.*

### 3.3. Hai tác động trái chiều của quán tính (E4–E8)

Đặt $u=\alpha h$. Thay $e_k=r^k$ vào truy hồi sai số theo hướng riêng thu được

$$
P_{\mathrm{HB}}(r) = r^2 - (1+\beta-u)r + \beta,\qquad
P_{\mathrm{NAG}}(r) = r^2 - (1+\beta)(1-u)r + \beta(1-u).
$$

Với $r^2-ar+b$, tiêu chuẩn Jury yêu cầu $1-a+b>0$, $1+a+b>0$ và $1-b>0$. Khi $0\le\beta<1$ và $u>0$, điều kiện thứ hai quyết định biên trên. Thay $h=L$ cho

$$
\mathrm{HB}:\quad 0 < \alpha L < 2(1+\beta),\qquad
\mathrm{NAG}:\quad 0 < \alpha L < \frac{2(1+\beta)}{1+2\beta}.
$$

Tại biên, $r=-1$. Tăng $\beta$ mở rộng miền HB nhưng thu hẹp miền NAG vì hệ số $1-u$ nhân cả phần quán tính ở điểm nhìn trước.

![Hình 3: main_stability_result](figures/main_stability_result.png)

**Hình 3.** **Kết quả chính.** Miền ổn định của Heavy-ball trên P1. Đường đen chỉ biên giải tích. Hai bản đồ dùng cùng lưới với 5 khởi tạo mỗi ô.

Lấy bước lớn nhất còn co hoặc đã hội tụ làm đầu dưới, bước nhỏ nhất phân kỳ làm đầu trên. Ở $\beta=0.9$, khoảng HB theo đa số trên P1 và P2 thu hẹp từ $[3.6875,3.8583]$ xuống $[3.7943,3.8156]$ sau tinh chỉnh. Trung điểm $3.80495$ lệch 0.13% so với $3.8$. Với NAG, khoảng $[1.3,1.4]$ chứa dự báo $1.35714$ ở cả hai mức $\kappa$ và hai mức tương quan Ridge. Biên gần như giữ nguyên khi đổi $\kappa$ vì mất ổn định bắt đầu ở $L$, còn tốc độ có thể bị giới hạn bởi $\mu$.

### 3.4. Khi độ cong thay đổi theo vị trí

Trên P3, $p_i(1-p_i)\le 1/4$ và đạt dấu bằng tại $w=0$. Do đó $L=\lambda_{\max}(X^{\top} X)/(4m)+\lambda$. Ở cấu hình cơ sở, $L=0.38888$ và $L_{\mathrm{loc}}=\lambda_{\max}(H(w_{\mathrm{ref}}))=0.31540$. Riêng GD trên P3, đầu trên còn nhận trạng thái dao động. Từ khoảng cách $10^{-3}$ tới nghiệm, GD chuyển từ hội tụ sang dao động trong $[6.30942,6.34113]$. Trung điểm cao hơn $2/L$ khoảng 23% nhưng chỉ thấp hơn $2/L_{\mathrm{loc}}$ khoảng 0.25%.

Trong E7b, HB với $\beta=0.9$, $\alpha L=4.5$ vẫn đạt dung sai ở 4/5 lượt cơ sở. Ở E8, lưới NAG trên P3 không cho đầu trên phân kỳ tại $\beta=0.9$. Tuyến tính hóa chỉ mô tả lân cận nghiệm, nên không thể suy ra ngưỡng phân kỳ toàn cục từ các dao động này.

### Kiểm chứng biên Heavy-ball trên toàn lưới

Trên một hướng riêng, đặt $a=1+\beta-u$. Hai nghiệm đặc trưng của HB là $r_{\pm}=(a\pm\sqrt{a^2-4\beta})/2$. Nếu $a^2<4\beta$, hai nghiệm phức liên hợp có tích bằng $\beta$, do đó cả hai cùng có môđun $\sqrt{\beta}$. Ở $\beta=0.9$, biên độ bao giảm xấp xỉ theo $0.9487^k$ trong miền này. Một quỹ đạo đi qua nghiệm nhiều lần vẫn có thể hội tụ.

![Hình 4: hb_spectral_radius](figures/hb_spectral_radius.png)

**Hình 4.** Bán kính phổ tính từ hai nghiệm trên từng hướng riêng rồi lấy giá trị lớn nhất. Màu sắc cho biết tốc độ tiệm cận bên trong miền ổn định.

**Bảng 3.** E4 trên P1 xoay, $\kappa=10$. Kết quả theo đa số sau khi tinh chỉnh lưới.

| $\beta$ | $2(1+\beta)$ | $\alpha_{-}L$ | $\alpha_{+}L$ | Sai lệch trung điểm |
| --- | --- | --- | --- | --- |
| 0.00 | 2.00 | 1.9792 | 2.0219 | 0.026% |
| 0.30 | 2.60 | 2.5984 | 2.6198 | 0.351% |
| 0.60 | 3.20 | 3.1964 | 3.2177 | 0.220% |
| 0.80 | 3.60 | 3.5807 | 3.6021 | 0.239% |
| 0.90 | 3.80 | 3.7943 | 3.8156 | 0.130% |
| 0.95 | 3.90 | 3.8797 | 3.9010 | 0.247% |
| 0.99 | 3.98 | 3.9651 | 3.9865 | 0.106% |

Cả bảy khoảng đều chứa đường biên lý thuyết. Tuy nhiên, khi $\beta$ tăng từ $0.9$ lên $0.99$, môđun trong miền nghiệm phức tăng từ $0.9487$ lên $0.9950$. Cần khoảng 44 vòng để bao biên độ giảm 10 lần trong trường hợp đầu và 459 vòng trong trường hợp sau. Miền cho phép bước lớn hơn không đồng nghĩa với sai số giảm nhanh hơn.

Ở $\beta=0$, HB trở về GD. Khoảng đo rộng hơn các dòng còn lại vì một điểm gần biên chưa đủ để phân loại chắc chắn trong ngân sách hữu hạn. Đây là lý do cần công bố cả hai đầu thay vì chỉ ghi số làm tròn $2.00$.

*Nguồn: `hb_thresholds.csv`, P1, $\kappa=10$, refined, majority; `hb_stability.csv` cho bản đồ.*

### Nesterov trên dữ liệu có tương quan (E8)

**Bảng 4.** Phân loại các lượt quét ban đầu trên hàm bậc hai. Mỗi hàng gồm 880 lượt, loại các phép kiểm tra riêng và các lượt chạy lại.

| Cấu hình | Đạt dung sai | Còn co | Dao động | Phân kỳ |
| --- | --- | --- | --- | --- |
| P1, $\kappa=10$ | 585 | 0 | 10 | 285 |
| P1, $\kappa=100$ | 530 | 55 | 10 | 285 |
| P2, tương quan 0 | 585 | 0 | 10 | 285 |
| P2, tương quan 0.9 | 437 | 148 | 10 | 285 |

**Đọc theo hàng.** Với P1, tăng số điều kiện lên mười lần chuyển 55 lượt từ đạt dung sai sang còn co. Với P2, tăng tương quan làm giảm 148 lượt đạt. Số lượt phân kỳ đều bằng 285. Nếu gộp mọi lượt chưa đạt vào phân kỳ, tỷ lệ phân kỳ của Ridge tương quan cao sẽ bị nâng từ 32.4% lên 50.3%.

**Đọc theo cột.** Trong một ô có năm khởi tạo, tỷ lệ đạt chỉ thay đổi theo nấc 20%. Tại điểm còn co, kéo dài ngân sách có thể thay đổi cột bên phải mà không làm thay đổi biên phổ.

**Kiểm tra độc lập.** Trên P1, khi $\beta=0$, hạt giống 11 cho trạng thái còn co tại $\alpha L=1.999$, dao động tại $2$ và chưa phân giải tại $2.001$. Ở điểm cuối, hệ số khuếch đại $1.001^{2000}\approx 7.38$ vẫn thấp xa ngưỡng phát hiện phân kỳ. Tín hiệu tăng nhẹ này phù hợp với dự báo phổ dù bộ chạy chưa kết luận phân kỳ.

Trên P3, gradient gần nghiệm có khai triển $\nabla f(w^{\ast}+e)=H(w^{\ast})e+O(\lVert e\rVert_2^2)$. Với $\beta=0.9$, mốc NAG theo $\alpha L$ lần lượt xấp xỉ 1.673 và 1.877 trên hai cấu hình. Các mốc này chỉ dự báo hành vi của nhiễu nhỏ quanh nghiệm.

*Nguồn: `nag_stability.csv` lọc protocol=grid; `nag_thresholds.csv` cho các mốc cục bộ; các lượt check riêng trong `nag_stability.csv`.*

![Hình 5: nag_stability](figures/nag_stability.png)

**Hình 5.** E8. Bên trái là trạng thái trên lưới, bên phải là tỷ lệ đạt dung sai. Hai hàng cuối ứng với Logistic.

### 3.5. Miền bước hữu ích của Adam (E12)

E12 quét sáu bước $\alpha=10^{-5},10^{-4},\ldots,1$ trên P1 chéo với $\kappa=100$ và trên P2, P3 có thang đo đặc trưng $1:100$, tương quan bằng 0. Mỗi điểm trên hình tổng hợp năm khởi tạo ở ngân sách 2 000 vòng.

![Hình 6: adam_sensitivity](figures/adam_sensitivity.png)

**Hình 6.** Adam khi thay đổi bước học. Bên trái là trung vị sai số cuối, bên phải là tỷ lệ đạt dung sai.

Ở $\alpha=0.001$, cả ba bài toán đều có 0/5 lượt đạt. Tăng lên $0.01$ cho tỷ lệ tương ứng 5/5, 2/5 và 5/5. Tại $0.1$, P1 và P2 cùng đạt 5/5, trong khi P3 giảm về 0/5. Trên P3, bước $0.01$ đạt dung sai sau trung vị 363 vòng. Một bước lớn hơn có thể di chuyển nhanh lúc đầu nhưng không thu nhỏ được sai số cuối. Tỷ lệ đạt bằng 0 chưa chứng minh quỹ đạo tăng vô hạn.

### 3.6. Tách sai số dừng sớm và sai số số học

Xét Adam với $\alpha=0.1$ trên P1 hai chiều, $A=\mathrm{diag}(1,10)$, $x^{\ast}=(0.1,-0.2)^{\top}$ và $x_0=(1,1)^{\top}$. Gọi $z_k$ là quỹ đạo Decimal 80 chữ số. Khi đó

$$
\lVert \widehat{x}_k - x^{\ast}\rVert_2 \le
\underbrace{\lVert z_k - x^{\ast}\rVert_2}_{\text{sai số sau }k\text{ bước}} +
\underbrace{\lVert \widehat{x}_k - z_k\rVert_2}_{\text{chênh lệch do số học}}.
$$

**Bảng 5.** Sai số tuyệt đối trên cùng quỹ đạo. Hai cột cuối đo khoảng cách đến $z_k$.

| $k$ | $\lVert z_k-x^{\ast}\rVert_2$ | float32 | float64 |
| --- | --- | --- | --- |
| 20 | $3.58\times 10^{-1}$ | $9.98\times 10^{-8}$ | $5.57\times 10^{-16}$ |
| 100 | $7.00\times 10^{-3}$ | $2.66\times 10^{-8}$ | $6.85\times 10^{-17}$ |
| 500 | $6.33\times 10^{-12}$ | $3.33\times 10^{-9}$ | $1.07\times 10^{-17}$ |

Ở vòng 500, hai đối chứng 60 và 80 chữ số cách nhau $4.36\times 10^{-61}$. Sai số số học float32 đã lớn hơn sai số dừng khoảng 527 lần. Trên P2, ép dữ liệu sang float32 còn dịch nghiệm tham chiếu $5.98\times 10^{-7}$. Với dung sai tương đối $10^{-9}$, cả 5 lượt float32 vẫn đang co khi hết ngân sách, còn float64 đạt 5/5.

*Nguồn: `adam_trials.csv` (E12, nhóm theo family, alpha và seed); `precision_decimal.csv` (truncation_error, precision_error, high_precision_discrepancy); `precision.csv` (data_cast_error_absolute).*

### Độ nhạy theo dung sai và kiểu dữ liệu

Phép thử Decimal cô lập chênh lệch giữa hai quỹ đạo ở cùng số bước. Trong phép đo sau, mỗi lượt dừng theo gradient nên số bước cũng có thể thay đổi. Để đánh giá ảnh hưởng thực tế của kiểu số, cả hai định dạng đều được so với nghiệm của dữ liệu gốc. Thí nghiệm riêng này dùng phần tuyệt đối $10^{-12}$ và thay phần tương đối $\eta$.

**Bảng 6.** Adam với $\alpha=0.1$. Mỗi ô sai số và số vòng là trung vị của cả năm lượt, kể cả khi chưa đạt.

| Bài | Kiểu | $\eta$ | Số vòng | Sai số tuyệt đối | Đạt |
| --- | --- | --- | --- | --- | --- |
| P1 | float32 | $10^{-3}$ | 122 | $4.46\times 10^{-3}$ | 5/5 |
|  | float64 | $10^{-3}$ | 122 | $4.46\times 10^{-3}$ | 5/5 |
|  | float32 | $10^{-6}$ | 253 | $4.63\times 10^{-6}$ | 5/5 |
|  | float64 | $10^{-6}$ | 253 | $4.63\times 10^{-6}$ | 5/5 |
|  | float32 | $10^{-9}$ | 466 | $1.61\times 10^{-8}$ | 4/5 |
|  | float64 | $10^{-9}$ | 382 | $4.29\times 10^{-9}$ | 5/5 |
| P2 | float32 | $10^{-3}$ | 113 | $6.00\times 10^{-1}$ | 5/5 |
|  | float64 | $10^{-3}$ | 113 | $6.00\times 10^{-1}$ | 5/5 |
|  | float32 | $10^{-6}$ | 245 | $8.13\times 10^{-4}$ | 5/5 |
|  | float64 | $10^{-6}$ | 245 | $8.13\times 10^{-4}$ | 5/5 |
|  | float32 | $10^{-9}$ | 2000 | $1.47\times 10^{-4}$ | 0/5 |
|  | float64 | $10^{-9}$ | 377 | $4.25\times 10^{-6}$ | 5/5 |

### Nghiệm của bài toán nào đang được đo?

Gọi $x^{\ast}_{32}$ là nghiệm sau khi ép dữ liệu về float32 và $x^{\ast}_{64}$ là đối chứng ban đầu. Bất đẳng thức tam giác cho

$$
\lVert \widehat{x} - x^{\ast}_{64}\rVert_2 \le
\lVert \widehat{x} - x^{\ast}_{32}\rVert_2 + \lVert x^{\ast}_{32} - x^{\ast}_{64}\rVert_2.
$$

Số hạng thứ nhất gồm sai số lặp và số học trên dữ liệu đã ép kiểu. Số hạng thứ hai là độ dịch nghiệm do thay dữ liệu. Chạy thêm vòng có thể cải thiện số hạng thứ nhất nhưng không làm mất độ dịch nghiệm.

Với P2 ở $\eta=10^{-9}$, sai số trung vị float32 lớn gấp khoảng 35 lần float64 và lớn hơn nhiều độ dịch $5.98\times 10^{-7}$. Vì các lượt float32 còn co, dữ liệu hiện có chưa đủ để kết luận thuật toán đã chạm giới hạn làm tròn. Để phân biệt hai nguyên nhân, có thể giữ dữ liệu đã ép kiểu, tính gradient bằng float64 rồi so lại ở đúng 2 000 bước.

*Nguồn: `precision.csv` lọc theo family, dtype, relative_tolerance; trung vị iterations và total_error_absolute, đếm status=converged.*

## 4. Độ phức tạp và chi phí

### 4.1. Chi phí của một lần dò bước (E3)

Với gradient $L$-Lipschitz, bổ đề giảm cho

$$
f(x-\alpha g) \le f(x) - \alpha(1-\alpha L/2)\lVert g\rVert_2^2.
$$

So với điều kiện Armijo, chỉ cần $\alpha L\le 2(1-c)$ để chấp nhận bước trong số học chính xác. Do đó số lần co không vượt quá

```math
J=\max\{0,\lceil\log_2(\alpha_0 L/[2(1-c)])\rceil\}.
```
Khi $\alpha_0 L=100$, ta có $J=6$. Cả ba bài toán đều ghi nhận tối đa 6 lần co.

Với $K$ bước thành công và $B$ lần co, GD dùng $K+1$ lần gọi hàm và gradient cho mỗi loại. Armijo dùng $K+1$ gradient và $2K+1+B$ lần gọi hàm vì bộ chạy đánh giá lại điểm đã chấp nhận. Công thức này áp dụng cho các lượt có điểm thử hữu hạn trong E3.

**Bảng 7.** Trung vị 5 khởi tạo. GD dùng $\alpha L=1$, Armijo thử từ $\alpha_0 L=2$.

| Bài | Cách chọn bước | $K$ | Gọi $f$ | Gọi $\nabla f$ | μs/vòng | Tổng (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| P1 | GD | 101 | 102 | 102 | 30.1 | 3.044 |
|  | Armijo | 49 | 100 | 50 | 41.7 | 2.043 |
| P2 | GD | 26 | 27 | 27 | 36.7 | 0.945 |
|  | Armijo | 69 | 140 | 70 | 49.7 | 3.431 |
| P3 | GD | 38 | 39 | 39 | 50.3 | 2.053 |
|  | Armijo | 21 | 43 | 22 | 70.1 | 1.470 |


![Hình 7: backtracking_comparison](../results/figures/backtracking_comparison.png)

**Hình 7.** Các cột lần lượt biểu diễn số lần co, số lượt gọi hàm thêm, thời gian mỗi vòng và tổng thời gian tương đối so với GD.

Trên P1, chi phí mỗi vòng tăng khoảng 38.3% nhưng số vòng giảm hơn một nửa, nên tổng thời gian giảm 32.9%. Trên P2, cả hai đại lượng cùng tăng. Dò lùi chỉ kiểm tra mức giảm ở vòng hiện tại, không tối thiểu hóa tổng số vòng.

*Nguồn: `backtracking_cost.csv`, GD và Armijo initial_step_L=2, 5 seed; trung vị từng cột, đổi giây sang ms và μs.*

### 4.2. Chi phí theo kích thước dữ liệu (T4)

Ở P1, nhân ma trận đặc với vector tốn $\Theta(d^2)$. Trên P2 và P3, tính $Xw$ rồi nhân phần dư với $X^{\top}$ tốn $\Theta(md)$. HB và Adam thêm $\Theta(d)$ phép toán. NAG cần gradient ở điểm nhìn trước. Armijo thử $j+1$ giá trị hàm nên chi phí một vòng trên Ridge là $\Theta((j+2)md)$.

Để tách chi phí một vòng khỏi tốc độ hội tụ, T4 chạy đúng 300 vòng trên Ridge với tương quan $0.9$, một luồng BLAS, một lần làm nóng và ba lần đo. Mỗi kích thước có 5 khởi tạo. Đặt $N=md$ và khớp $\log t=a+p\log N$ với $t$ là trung vị thời gian mỗi vòng.

**Bảng 8.** Thời gian mỗi vòng (μs), độ dốc $p$ và hệ số xác định. Bậc dự kiến theo $N$ là 1.

|  | $256{\times}16$ | $512{\times}32$ | $1024{\times}64$ | $2048{\times}128$ | $p$ | $R^2$ |
| --- | --- | --- | --- | --- | --- | --- |
| GD | 35.1 | 39.4 | 56.0 | 114.1 | 0.281 | 0.894 |
| Armijo | 48.4 | 53.2 | 75.3 | 150.6 | 0.271 | 0.886 |
| HB | 42.8 | 47.4 | 64.6 | 121.7 | 0.248 | 0.893 |
| NAG | 56.0 | 61.5 | 88.4 | 182.3 | 0.282 | 0.884 |
| Adam | 51.1 | 53.3 | 70.8 | 133.6 | 0.228 | 0.850 |

![Hình 8: complexity_loglog](../results/figures/complexity_loglog.png)

**Hình 8.** Thời gian, tỷ số chi phí so với GD và bộ nhớ trên bốn kích thước Ridge.

Với GD, $N$ tăng 64 lần nhưng thời gian chỉ tăng 3.25 lần. Nếu $t=a_0+bN$ với $a_0>0$ là thời gian gọi hàm, kiểm tra dừng và ghi lịch sử thì độ dốc cục bộ $bN/(a_0+bN)$ nhỏ hơn 1. Điều này có thể giải thích một phần chênh lệch. Bốn kích thước chưa đủ xác lập bậc tiệm cận hay tách riêng ảnh hưởng của bộ nhớ đệm.

Ở kích thước lớn nhất, GD dùng 301 gradient, còn NAG dùng 600 do phải tính thêm gradient tại điểm nhìn trước. Armijo dùng 602 lần gọi hàm so với 301 của GD. Các phép đếm này giải thích một phần chi phí tăng thêm dù bậc lý thuyết giống nhau.

*Nguồn: `complexity.csv`, time_per_iteration; `complexity_summary.csv`, metric=time_per_iteration, slope_vs_md và r_squared_vs_md.*

Với cùng kích thước và cùng điểm khởi tạo ứng với seed $s$, đặt $R_s=t_{\mathrm{HB},s}/t_{\mathrm{GD},s}$, trong đó $t$ là thời gian mỗi vòng. Nhóm tính trung vị và các tứ phân vị trên năm tỷ số. Cột cuối đếm số cặp có $\lvert R_s-1\rvert<0.10$. Nhóm tính $\mathrm{IQR}=Q_3-Q_1$ trước khi làm tròn.

**Bảng 8a.** Tỷ số thời gian mỗi vòng HB/GD theo năm seed ghép cặp.

| Kích thước $m \times d$ | Trung vị | [Q1, Q3] | IQR | Chênh dưới 10% |
|---|---:|---:|---:|---:|
| 256 × 16 | 1.237 | [1.222, 1.243] | 0.021 | 1/5 |
| 512 × 32 | 1.210 | [1.206, 1.218] | 0.012 | 0/5 |
| 1024 × 64 | 1.159 | [1.151, 1.161] | 0.010 | 0/5 |
| 2048 × 128 | 1.078 | [1.061, 1.079] | 0.018 | 4/5 |

Ở kích thước lớn nhất, HB chậm hơn GD khoảng 7.77% theo trung vị ghép cặp. Bốn trong năm cặp có chênh lệch dưới 10%. Riêng seed 44 có tỷ số 1.492. Chia hai trung vị riêng trong Bảng 8 sẽ làm mất thông tin ghép cặp theo điểm đầu.

*Nguồn: `complexity.csv`, cột `time_per_iteration`, ghép theo `m`, `d` và `init_seed`.*

### 4.3. Độ phức tạp bộ nhớ (T4)

Mỗi phương pháp lưu vector tham số và gradient có kích thước $d$. GD không cần trạng thái quán tính; HB và NAG lưu thêm một vector, Adam lưu hai mômen. Khi dùng ma trận đặc, dữ liệu P1 có bậc bộ nhớ $\Theta(d^2)$; P2 và P3 có $\Theta(md+m)$ cho ma trận đặc trưng và vector đáp ứng, còn trạng thái và vùng làm việc theo vector có bậc $\Theta(m+d)$.

Trong bốn cấu hình T4, $m=16d$ nên $N=md=16d^2$. Vì thế phần bộ nhớ theo vector có bậc $\Theta(N^{1/2})$; tổng bộ nhớ có cả ma trận dữ liệu có bậc $\Theta(N)$. Thí nghiệm phân biệt bộ nhớ đỉnh do bộ chạy ghi nhận với tổng bộ nhớ ước tính từ dữ liệu, trạng thái, vùng làm việc và bộ nhớ đỉnh.

**Bảng 9.** Hồi quy log-log theo $N=md$. Bậc lý thuyết tương ứng của hai đại lượng là 0.5 và 1.

| Phương pháp | Bộ nhớ đỉnh bộ chạy – $p$ | Bộ nhớ đỉnh bộ chạy – $R^2$ | Tổng bộ nhớ ước tính – $p$ | Tổng bộ nhớ ước tính – $R^2$ |
| --- | --- | --- | --- | --- |
| GD | 0.081 | 0.942 | 0.722 | 0.981 |
| Armijo | 0.079 | 0.942 | 0.713 | 0.980 |
| HB | 0.083 | 0.943 | 0.722 | 0.981 |
| NAG | 0.081 | 0.942 | 0.713 | 0.980 |
| Adam | 0.084 | 0.943 | 0.721 | 0.981 |

Độ dốc bộ nhớ đỉnh đo được đều thấp hơn 0.5, trong khi tổng ước tính gần 0.72 và thấp hơn 1. Không nên xem tổng ước tính là phép đo trực tiếp toàn bộ bộ nhớ tiến trình. Chi phí cố định của bộ chạy, đối tượng Python và cách công cụ ghi nhận cấp phát có thể làm độ dốc ở kích thước nhỏ thấp hơn bậc tiệm cận. Hơn nữa, tổng ước tính cộng cả các thành phần có bậc khác nhau; khi $N$ chưa đủ lớn, thành phần tuyến tính theo $N$ chưa nhất thiết áp đảo.

Ở kích thước lớn nhất, mỗi vector float64 gồm 128 phần tử, tức 1 024 byte; Adam lưu thêm 2 048 byte cho hai mômen, so với 2 113 536 byte dữ liệu Ridge. Kết quả này cho thấy lợi thế hay bất lợi về thời gian không thể suy ra chỉ từ bộ nhớ trạng thái. Khảo sát thêm kích thước lớn hơn và đo bộ nhớ toàn tiến trình sẽ giúp kiểm tra vùng tiệm cận.

*Nguồn: `complexity_summary.csv` với metric=runner_peak_memory_bytes và estimated_total_memory_bytes; `complexity.csv` cho các thành phần bộ nhớ và bốn kích thước.*

### 4.4. Khi nào quán tính bù được chi phí mỗi vòng?

Trên P1, E6 cho phép khai thác hai đầu phổ để tính tham số của GD và Heavy-ball. E7a cố định bước học ở một số điểm gần biên. E7b thay Hessian cố định bằng độ cong biến thiên của Logistic. Ba cách đo tách riêng tác động của điều kiện bài toán, độ gần biên và vị trí của điểm lặp.

![Hình 9: hb_vs_gd](../results/figures/hb_vs_gd.png)

**Hình 9.** E6 và E7. Hai đồ thị trên so sánh số vòng và thời gian. Hai đồ thị dưới cho biết tỷ lệ đạt trong các phép kiểm tra bổ sung.

**Bảng 10.** E6. Mỗi ô ghi trung vị số vòng và thời gian (ms). Dấu $\ast$ đánh dấu các lượt hết ngân sách, chưa đạt dung sai.

| Cách chọn | $\kappa=10$ | $\kappa=100$ | $\kappa=1000$ |
| --- | --- | --- | --- |
| GD $1/L$ | 101 / 3.04 | 859 / 25.40 | $2000^{\ast}$ / 59.59 |
| GD $2/(L+\mu)$ | 60 / 1.79 | 612 / 18.19 | $2000^{\ast}$ / 59.40 |
| HB $\beta=0.9$, $\alpha L=1$ | 254 / 9.55 | 248 / 9.40 | 596 / 22.51 |
| HB Polyak | 24 / 0.91 | 87 / 3.29 | 298 / 11.27 |

Ở $\kappa=100$, chuyển từ GD tối ưu theo phổ sang HB Polyak giảm số vòng khoảng 7 lần, còn thời gian giảm khoảng 5.5 lần.

Trong E7a, với $\kappa=10$, $\beta=0.5$ và hạt giống 11, tăng $\alpha L$ từ 2.96 lên 2.99 khiến số vòng tăng từ 145 lên 640. Cả hai bước đều dưới biên 3. Khi dịch sát biên, một nghiệm đặc trưng tiến đến $-1$ nên dao động tắt chậm hơn.

*Nguồn: `hb_convergence.csv` (E6, theo method và kappa; E7a/E7b cho kiểm tra bổ sung).*

### 4.5. So sánh GD, Heavy-ball và Nesterov sau chọn bước (E9)

Giao thức thứ nhất dùng chung $\alpha L=1$. Giao thức thứ hai thử cùng lưới bước trên các hạt giống 101–105, ưu tiên số lượt đạt, rồi xét trung vị số vòng của các lượt đạt. Sau đó, năm điểm đầu đánh giá được dùng để đo lại. Cả HB và NAG giữ $\beta=0.9$.

**Bảng 11.** P1 xoay. Các cột $K$ và $T$ ghi trung vị số vòng và thời gian theo ms.

| $\kappa$ | Cách lặp | Cùng bước – $K$ | Cùng bước – $T$ | Chọn bước riêng – $\alpha L$ | Chọn bước riêng – $K$ | Chọn bước riêng – $T$ |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | GD | 101 | 3.05 | 1.5 | 66 | 1.99 |
|  | HB | 254 | 9.63 | 2.1 | 252 | 9.56 |
|  | NAG | 101 | 4.73 | 1.0 | 101 | 4.83 |
| 100 | GD | 859 | 25.79 | 1.9 | 450 | 13.28 |
|  | HB | 248 | 9.40 | 1.0 | 248 | 9.38 |
|  | NAG | 170 | 7.82 | 1.0 | 170 | 7.93 |

**Khi $\kappa=10$.** Ở cùng bước, GD và NAG đều cần trung vị 101 vòng. GD nhanh hơn do không tính gradient ở điểm nhìn trước. Khi chọn bước riêng cho GD, số vòng giảm thêm 35.

**Khi $\kappa=100$.** NAG giảm số vòng từ 450 xuống 170 so với GD đã chọn bước. Thời gian giảm khoảng 40.3%. Tuy vậy, ở ngân sách ngắn 11 lần tính gradient, sai số trung vị của HB là 1.676, thấp hơn NAG ở mức 2.143.

**Cách diễn giải.** Nếu chỉ cần nghiệm thô, tốc độ ban đầu quan trọng. Khi cần đạt dung sai quy định, thời gian đến đích mới quyết định. Các số đo trên chưa tính thời gian tìm tham số.

*Nguồn: `nag_comparison.csv`, protocol=shared hoặc tuned; 5 seed đánh giá; gradient_budget=11, budget_error cho ngân sách ngắn.*

![Hình 10: gd_hb_nag_comparison](../results/figures/gd_hb_nag_comparison.png)

**Hình 10.** Sai số theo số vòng và thời gian. Mỗi đồ thị hiển thị nhiều điểm đầu trên cùng cấu hình.

### 4.6. So sánh năm phương pháp ở cùng ngân sách (E15)

GD và các phương pháp quán tính chọn bước theo $\alpha L$. Adam dùng thang bước riêng do mỗi tọa độ đã được chia cho căn mômen bậc hai. Mỗi phương pháp được thử sáu ứng viên. Để tránh thiên vị cho phương pháp có nhiều phép tính trong một vòng, E15 còn ghi sai số sau tối đa 1 000 lượt gọi hàm và gradient cộng lại.

**Bảng 12.** E15. Trung vị sai số chuẩn hóa ở cùng ngân sách gọi hàm và gradient. Dấu sao chỉ giá trị nhỏ nhất trong mỗi cột.

| Phương pháp | P1 chéo | P2 Ridge | P3 Logistic |
| --- | --- | --- | --- |
| GD | $1.42\times 10^{-3}$ | 0.49084 | 2.96435 |
| Armijo | $1.60\times 10^{-2}$ | 0.54981 | 3.12392 |
| HB | $4.42\times 10^{-6{\ast}}$ | 0.17800 | 1.34017 |
| NAG | $3.44\times 10^{-5}$ | 0.24525 | 1.70384 |
| Adam | $4.63\times 10^{-6}$ | $8.99\times 10^{-6{\ast}}$ | $0.01769^{\ast}$ |

### Tốc độ ban đầu và độ chính xác cuối

Trên P1, HB và Adam có sai số rất gần nhau ở cùng ngân sách gọi hàm. Tuy nhiên, NAG đạt tiêu chuẩn gradient sau trung vị 187 vòng và 8.72 ms, nhanh hơn Adam với 253 vòng và 11.14 ms. Thứ tự thay đổi vì NAG dùng thêm gradient cho điểm nhìn trước, trong khi thời gian thực còn phụ thuộc phép toán trên vector.

Trên P2, độ cong chênh lệch lớn theo các trục tọa độ khiến bước chung bị giới hạn bởi hướng dốc nhất. Adam điều chỉnh độ dài bước theo từng thành phần gradient nên cải thiện rõ sai số trong cấu hình này. Để biết lợi thế có còn sau phép xoay, cần so sánh thêm hai bài toán cùng phổ và cùng điểm đầu đã biến đổi tương ứng.

### Một trường hợp chọn bước chưa phù hợp

Trên P3, hạt giống chọn bước 101 cho sai số $3.09\times 10^{-4}$ khi thử Adam ở $0.1$, thấp hơn $1.087$ ở bước $0.01$. Quy trình chọn bước ngắn vì thế ưu tiên $0.1$. Trên năm điểm đầu đánh giá, E12 lại ghi nhận $0.01$ đạt 5/5 với trung vị 363 vòng, còn $0.1$ không đạt lượt nào.

Trong E15, cả năm phương pháp đều hết 2 000 vòng trên P3. Vì vậy kết quả ở cột cuối chỉ cho biết chất lượng nghiệm khi dừng sớm. Nó chưa xác định phương pháp nào sẽ đạt dung sai trước nếu tiếp tục chạy.

*Nguồn: `adam_trials.csv`, E15, trung vị budget_error theo family và method; `adam_tuning.csv`, `experiment=E15_tuning`, `family=P3`, `method=adam` cho phép chọn bước.*

### Độ phân tán chi phí E15 trên ba họ bài toán

Bảng trước đánh giá chất lượng nghiệm tại cùng ngân sách. Bảng dưới đánh giá chi phí toàn lượt chạy theo tiêu chuẩn dừng chung hoặc đến hết ngân sách. Mỗi ô ghi trung vị thời gian (ms), khoảng nhỏ nhất–lớn nhất theo năm seed, trung vị số vòng và số lượt đạt dung sai. Khoảng min–max biểu diễn độ phân tán quan sát được, không phải khoảng tin cậy.

**Bảng 13.** E15: thời gian trung vị [min, max], số vòng và số lượt đạt dung sai.

| Phương án | P1 chéo | P2 Ridge | P3 Logistic |
| --- | --- | --- | --- |
| GD | 20.10 [18.55, 22.83]; 675 vòng; 5/5 | 70.35 [69.44, 71.46]; 2000 vòng; 0/5 | 96.94 [96.70, 97.40]; 2000 vòng; 0/5 |
| Armijo | 28.01 [25.64, 31.94]; 675 vòng; 5/5 | 96.50 [95.86, 97.40]; 2000 vòng; 0/5 | 134.96 [134.84, 136.23]; 2000 vòng; 0/5 |
| HB | 9.62 [9.28, 9.76]; 256 vòng; 5/5 | 86.22 [85.52, 87.19]; 2000 vòng; 0/5 | 113.99 [113.90, 114.32]; 2000 vòng; 0/5 |
| NAG | 8.72 [8.31, 8.83]; 187 vòng; 5/5 | 113.33 [111.38, 114.35]; 2000 vòng; 0/5 | 153.74 [153.14, 154.56]; 2000 vòng; 0/5 |
| Adam | 11.14 [10.76, 11.30]; 253 vòng; 5/5 | 12.18 [11.56, 12.37]; 246 vòng; 5/5 | 126.41 [126.05, 127.24]; 2000 vòng; 0/5 |

P1: cả năm phương pháp đều đạt dung sai; thời gian và số vòng có thể so sánh trực tiếp trong cấu hình này. P2: chỉ Adam đạt dung sai, do đó không xem thời gian kết thúc của các phương pháp còn co là thời gian đạt đích. P3: tất cả các phương pháp đều hết ngân sách, cần đọc đồng thời bảng sai số cùng ngân sách trước khi chọn thuật toán.

Phép đo giữ cùng bài toán và seed đánh giá; do phương pháp có chi phí mỗi vòng khác nhau, số vòng không đủ quyết định thứ tự thời gian. Thời gian chọn bước không nằm trong chi phí chạy đánh giá; nếu cần tính chi phí triển khai từ đầu, phải cộng thêm chi phí dò tham số.

*Nguồn: `adam_trials.csv`, experiment=E15, nhóm family và method, các cột elapsed_time_s, iterations, status.*

## 5. Ưu điểm và nhược điểm

**Bảng 14.** Lợi thế và giới hạn quan sát được trong từng phép so sánh ghép cặp.

| Phương án | Lợi thế | Giới hạn |
| --- | --- | --- |
| GD | Trên P1 với $\kappa=1$, bước $1/L$ giải xong sau 1 vòng ở cả 5 lượt. | Khi $\kappa=1000$, bước này chưa đạt sau 2 000 vòng ở cả 5 lượt E6. |
| Armijo | Trên P3 cơ sở, $\alpha_0 L=2$ giảm từ 38 xuống 21 vòng và từ 2.05 xuống 1.47 ms. | Trên P2 cơ sở, cùng cách chọn bước cần 140 lần gọi hàm so với 27 của GD, tổng thời gian 3.43 so với 0.95 ms. |
| HB | Với $\kappa=100$, tham số Polyak cho 87 vòng và 3.29 ms, GD tối ưu theo phổ cần 612 vòng và 18.19 ms. | Với $\kappa=10$, cố định $\beta=0.9$, $\alpha L=1$ cần 254 vòng và 9.55 ms, GD chỉ cần 101 vòng và 3.04 ms. |
| NAG | Trên P1 xoay, $\kappa=100$, sau chọn bước E9, NAG cần 170 vòng so với 450 của GD. | Ở $\beta=0.9$, biên chỉ còn 1.357. Trên Ridge lớn nhất, một vòng mất 182.3 so với 114.1 μs của GD. |
| Adam | Trên Ridge thang $1:100$ ở E15, cả 5 lượt đạt, trung vị 246 vòng và 12.18 ms. | Trên Logistic cùng thang, bước $0.1$ đạt 0/5 ở E12 dù bước $0.01$ đạt 5/5. |

### Vì sao cách chọn tham số có thể đổi thứ tự?

Trên P1, nếu biết hai đầu phổ thì GD cân bằng $|1-\alpha\mu|$ và $|1-\alpha L|$ tại $\alpha=2/(L+\mu)$. Với HB, tham số Polyak cho

$$
\alpha_{\ast} = \frac{4}{(\sqrt{L}+\sqrt{\mu})^2},\qquad
\beta_{\ast} = \left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^2.
$$

Ở $\kappa=100$, hệ số co tiệm cận của GD tối ưu là $99/101\approx 0.9802$, còn bán kính phổ HB là $9/11\approx 0.8182$. Nghiệm kép ở đầu phổ có thể tạo thừa số $k$ trong $k r^k$, nên tốc độ đo trong hữu hạn vòng còn chịu ảnh hưởng của giai đoạn đầu.

Trong E6, HB dùng hai đầu phổ. Trong E9, HB giữ $\beta=0.9$ và thử bước trên lưới. Vì vậy, con số 87 vòng của E6 và 248 vòng của E9 trả lời hai câu hỏi khác nhau. Kết luận về tốc độ cần đi kèm thông tin sẵn có khi chọn tham số.

### Khi nào đáng lưu thêm trạng thái?

Ở $d=128$ với float64, mỗi vector chiếm $128\times 8 = 1024$ byte. HB và NAG lưu thêm một vector, Adam lưu hai vector. Riêng dữ liệu Ridge gồm $X$ và $y$ đã chiếm 2 113 536 byte. Trên cấu hình này, phần lưu hai mômen của Adam chiếm chưa đến 0.1% kích thước dữ liệu. Chi phí cần cân nhắc trước hết là số lần tính gradient và thời gian đạt dung sai.

*Nguồn: `backtracking_cost.csv` (E3), `hb_convergence.csv` (E6), `nag_comparison.csv` (E9), `complexity.csv` (T4), `adam_trials.csv` (E12, E15).*

## 6. Bảng quyết định và thí nghiệm nghịch

**Bảng 15.** Lựa chọn theo đặc tính đo được. Thời gian là trung vị theo 5 khởi tạo.

| Điều kiện | Chọn | Bằng chứng |
| --- | --- | --- |
| P1, $\kappa=1$, biết $L$ | GD $1/L$ | GD bước $1/L$ và Armijo thử từ $2/L$ cùng cần 1 vòng. GD mất 0.0572 ms, Armijo mất 0.0804 ms (E11). |
| P1 xoay, $\kappa=10$, chọn bước riêng | GD | GD đạt sau 66 vòng, 1.99 ms. NAG cần 101 vòng, 4.83 ms (E9). |
| P1 xoay, $\kappa=100$, chọn bước riêng | NAG | NAG cần 170 vòng, 7.93 ms. HB cần 248 vòng, 9.38 ms. GD cần 450 vòng, 13.28 ms (E9). |
| P1 chéo, $\kappa=10$, $\alpha L=1.6$, $\beta=0.9$ | GD | GD đạt 5/5 sau trung vị 74 vòng, 2.11 ms. HB cần 241 vòng, 8.70 ms. NAG phân kỳ 5/5 (E10). |
| Ridge, thang $1:100$, tương quan 0 | Adam | Chỉ Adam đạt 5/5 trong E15. Bốn đối thủ đều còn co ở vòng 2 000. |
### E10. Khi bước an toàn của GD làm Nesterov phân kỳ

Xét $f(x)=(x_1^2+10x_2^2)/2$, $\alpha=0.16$ và $\beta=0.9$. Trên hướng thứ hai, hệ số GD là $-0.6$. HB có hai nghiệm phức môđun $\sqrt{0.9}<1$. Với NAG,

$$
P(r) = r^2 + 1.14r - 0.54 = (r+1.5)(r-0.36).
$$

Nghiệm $-1.5$ khiến sai số đổi dấu và tăng biên độ. Dùng nguyên bước GD cho NAG vì kỳ vọng quán tính luôn tăng tốc là lựa chọn sai ở đây.

![Hình 11: counterexample](figures/counterexample.png)

**Hình 11.** Từ $x_0=(1,1)^{\top}$, GD đạt ở vòng 67, HB ở vòng 212 và NAG phân kỳ ở vòng 49. Khung hình chỉ hiển thị đến vòng 200.

Năm khởi tạo ngẫu nhiên cho cùng kết luận về trạng thái. Chênh lệch giữa 67 và 74 vòng của GD xuất phát từ việc hình dùng điểm đầu cố định, còn bảng dùng trung vị.

*Nguồn: `decision_table.csv` (bốn dòng E9–E11), `nag_comparison.csv`, `counterexample.csv` và `adam_trials.csv` (dòng E15); `counterexample_history.csv` cho quỹ đạo.*

## 7. Định lượng bất định

### 7.1. Chênh lệch thời gian trên cùng điểm đầu

Trong E15, mỗi phương pháp thử sáu bước học trên hạt giống 101 trong tối đa 200 vòng mỗi ứng viên. Bước được chọn sau đó cố định cho năm hạt giống đánh giá. Với mỗi cặp, đặt $D_i=T_{\mathrm{Adam},i}-T_{\mathrm{GD},i}$. Cách ghép này loại bớt biến động do độ khó của điểm đầu. Khoảng Student 95% cho hiệu trung bình là

$$
\bar{D} \pm t_{0.975,4}\frac{s_D}{\sqrt{5}},\qquad
s_D^2 = \frac{1}{4}\sum_{i=1}^5(D_i-\bar{D})^2,\qquad t_{0.975,4}\approx 2.776.
$$

**Bảng 16.** Thời gian chạy Adam trừ GD (ms). Cột đạt ghi số lượt đạt của Adam và GD.

| Cấu hình | Đạt | $\bar{D}$ | Student 95% | Bootstrap 95% |
| --- | --- | --- | --- | --- |
| P1 chéo, $\kappa=100$ | 5 và 5 | $-9.21$ | $[-11.26,-7.17]$ | $[-10.55,-7.97]$ |
| P2, thang $1:100$ | 5 và 0 | $-58.50$ | $[-59.98,-57.01]$ | $[-59.41,-57.58]$ |
| P3, thang $1:100$ | 0 và 0 | $29.55$ | $[28.81,30.29]$ | $[29.11,30.05]$ |

Chỉ dòng P1 so sánh thời gian đạt dung sai của cả hai phương pháp. Ở P2, GD dừng do hết ngân sách. Ở P3, cả hai chạy 2 000 vòng. Adam mất thêm trung bình 29.55 ms trên P3 nhưng ở cùng ngân sách 1 000 lượt gọi hàm và gradient cộng lại, trung vị sai số là 0.0177 so với 2.9644 của GD. Hai tiêu chí dẫn đến hai cách chọn khác nhau.

### 7.2. Độ tin cậy của khoảng ước lượng

Khoảng Student giả định các hiệu độc lập giữa các hạt giống và gần phân phối chuẩn. Bootstrap lấy mẫu lại 2 000 lần từ các hiệu ghép cặp. Với năm giá trị, việc lấy mẫu lại khó tái hiện phần đuôi chưa quan sát. Để kiểm tra, mỗi kịch bản dưới đây mô phỏng 500 mẫu có kỳ vọng đã biết.

**Bảng 17.** Tỷ lệ khoảng chứa kỳ vọng thật (%), mức danh nghĩa 95%.

| Phân phối | Student – $n=5$ | Student – $n=30$ | Bootstrap – $n=5$ | Bootstrap – $n=30$ |
| --- | --- | --- | --- | --- |
| Chuẩn | 96.0 | 95.0 | 84.4 | 92.4 |
| Mũ | 88.8 | 93.0 | 80.8 | 91.2 |
| Chuẩn có ngoại lai | 88.2 | 86.2 | 73.2 | 84.6 |

Với $n=5$, Student đạt 96% trên mẫu chuẩn nhưng chỉ 88.2% khi có ngoại lai. Tương tự, 5/5 lượt đạt chỉ cho khoảng Wilson 95% xấp xỉ $[0.566,1]$. Với mô phỏng Bernoulli, Wilson có độ bao phủ 94.4% ở $n=5$ và 95.0% ở $n=30$. Khoảng Wilson dùng để mô tả bất định của tỷ lệ đạt dung sai; không coi 5/5 là xác suất hội tụ bằng 1. Các kết luận ở đây có điều kiện theo bộ dữ liệu và máy đo.

*Nguồn: `paired_comparison.csv`, metric=elapsed_time_s, Adam trừ GD; `coverage_simulation.csv`, empirical_coverage; `uncertainty.csv`, Wilson.*

### 7.3. Tính khoảng ghép cặp từ năm lần chạy

Trên P1 chéo ở E15, tất cả phương pháp đều đạt dung sai. Có thể xem trực tiếp từng hiệu thời gian trước khi tóm tắt bằng một khoảng. Lấy Adam làm phương pháp thứ nhất, hiệu âm ứng với Adam chạy nhanh hơn.

**Bảng 18.** Thời gian đạt dung sai ở từng điểm đầu trên P1, đơn vị ms.

| Hạt giống | Adam | GD | Adam trừ GD |
| --- | --- | --- | --- |
| 11 | 11.299 | 18.555 | $-7.256$ |
| 22 | 10.764 | 20.656 | $-9.891$ |
| 33 | 11.138 | 19.335 | $-8.197$ |
| 44 | 11.268 | 22.830 | $-11.562$ |
| 55 | 10.952 | 20.101 | $-9.150$ |

Dùng số liệu chưa làm tròn, ta được $\bar{D}=-9.211$ ms và $s_D=1.646$ ms. Sai số chuẩn là $1.646/\sqrt{5}\approx 0.736$ ms. Nửa độ rộng của khoảng Student là khoảng $2.044$ ms. Cộng và trừ lượng này cho khoảng $[-11.256,-7.167]$ ms.

Tính từ số liệu chưa làm tròn, hiệu hai trung vị riêng của Adam và GD là $-8.964$ ms. Con số này mô tả hai phân phối riêng lẻ. Muốn ước lượng hiệu trung bình trên cùng điểm đầu, cần trừ theo từng cặp trước khi tính trung bình.



### Đổi phương pháp đối chiếu

**Bảng 19.** P1 chéo, $\kappa=100$. Hiệu thời gian Adam trừ từng phương pháp ở E15.

| Đối chiếu | Trung bình (ms) | Khoảng Student 95% (ms) |
| --- | --- | --- |
| Armijo | $-17.12$ | $[-20.20,-14.04]$ |
| GD | $-9.21$ | $[-11.26,-7.17]$ |
| HB | $1.50$ | $[1.37,1.64]$ |
| NAG | $2.41$ | $[2.29,2.53]$ |

Adam nhanh hơn GD và Armijo, nhưng chậm hơn hai phương pháp quán tính trong phép thử này. Các khoảng trên là khoảng riêng cho từng cặp, chưa hiệu chỉnh cho việc so sánh nhiều lần. Trên P3, hiệu Adam trừ NAG là $-27.21$ ms, khoảng Student 95% $[-28.00,-26.43]$ ms; cả hai đều hết ngân sách. Đây là chênh lệch chi phí chạy, không phải thời gian đạt dung sai. Với năm điểm đầu, nên lặp lại trên các bộ dữ liệu và phiên đo độc lập trước khi khái quát kết quả.

*Nguồn: `adam_trials.csv`, E15 P1, ghép seed và method; `paired_comparison.csv` (metric=elapsed_time_s).*

### 7.4. Bất định của phép đo bộ nhớ

Trên P1 của E3, $L=10$ và $\kappa=10$. Mỗi khoảng tin cậy ước lượng trung bình bộ nhớ đỉnh của bộ chạy qua năm điểm đầu. Các lượt không đo được để trống và loại khỏi phép tính.

**Bảng 20.** Bộ nhớ đỉnh của bộ chạy và khoảng tin cậy 95% (byte).

| Phương pháp | Trung bình | Student 95% | Bootstrap 95% |
|---|---:|---:|---:|
| GD ($\alpha L=1$) | 23 990.2 | [22 296.4, 25 684.0] | [23 062.2, 25 174.2] |
| Armijo ($\alpha_0 L=2$) | 12 262.4 | [11 469.0, 13 055.8] | [11 795.2, 12 793.6] |

Armijo dùng ít vòng hơn GD (trung vị 49 so với 101). Lịch sử ngắn hơn có thể góp phần làm giảm đỉnh bộ nhớ. Kết quả này chưa đủ để kết luận trạng thái nội tại của Armijo có bậc bộ nhớ thấp hơn GD.

*Nguồn: `confidence_intervals.csv`, E3, P1, `memory_bytes`, $n=5$.*

## 8. Hạn chế, dự đoán sai và điều sẽ làm khác

### 8.1. Đối chiếu với dự đoán trước thực nghiệm

**Biên ổn định.** H1.1, H2.1 và H3.1 trong `du_doan.md` phù hợp với kết quả trên P1 và P2. Với $\beta=0.9$, ba biên lý thuyết chuẩn hóa theo $L$ lần lượt là 1.357 (NAG), 2 (GD), 3.8 (HB). E9 ở $\kappa=100$ cho NAG ít vòng hơn GD; khoảng thời gian quan sát là 7.10–7.97 ms và 12.77–15.20 ms tương ứng.

**H2.2 và D1.** Trong E7a, HB với $\beta=0.9$ hội tụ còn GD phân kỳ ở cả 30 cặp thử với $\alpha L\in\{2.4,2.8,3.2\}$. Tuy nhiên, sát biên ổn định, HB có thể chậm hơn GD. Với $\kappa=1$, $\alpha=1/L$ và $x_{-1}=x_0$, cả hai đạt nghiệm sau một bước. Trong E6 tại $\kappa=10$, HB Polyak dùng 24 vòng (0.91 ms), GD tối ưu dùng 60 vòng (1.79 ms). D1 cần tính đến cả chi phí xác định hai đầu phổ.

**H2.3 được ủng hộ có điều kiện.** Trên Logistic ở E7b, với $\beta=0.9$ và $\alpha L_{\mathrm{global}}=4.5>3.8$, HB đạt dung sai ở 4/5 điểm đầu khi $(s,\rho)=(1,0)$ và 5/5 khi $(s,\rho)=(10,0.9)$. Mốc ổn định của bài toán bậc hai không xác định biên hội tụ toàn cục trên Logistic. Nhãn *còn co* có thể chỉ phản ánh một pha dao động trong 50 bước cuối.

**H2.4.** Trên Ridge, khi giữ $s=1$ và tăng $\rho$ từ 0 lên 0.9 rồi 0.99, $\kappa$ tăng từ 2.85 lên 249.18 rồi 1 553.70. Khi giữ $\rho=0$ và chọn $s=1,10,100$, các giá trị $\kappa$ tương ứng là 2.85, 106.36 và 10 009.08. Ở mức cuối, HB Polyak hội tụ ở 5/5 điểm đầu với trung vị 1 067 vòng. Cả hai cấu hình GD và HB với $\beta$ cố định đều dùng hết 2 000 vòng mà chưa đạt dung sai. E6 ủng hộ lợi ích của việc điều chỉnh theo phổ nhưng chưa xác lập bậc tiệm cận.

**H2.5 được ủng hộ một phần.** Trong T4, độ dốc thời gian mỗi vòng từ 0.228 đến 0.282 thấp hơn dự đoán 0.6–0.9. HB có $p=0.248$ và $R^2=0.893$. Theo Bảng 8a, chỉ kích thước lớn nhất có trung vị HB/GD chênh dưới 10% so với 1 (trung vị 1.078, IQR 0.018, 4/5 cặp đạt tiêu chí). Nhóm giữ nguyên dự đoán ban đầu. Chi phí cố định có thể che khuất xu hướng $O(md)$.

**Dự đoán D4 chưa đủ để chọn Adam.** Trên Ridge thang $1:100$, E15 cho Adam đạt 5/5. Trên Logistic cùng thang, quy trình chọn bước chọn $0.1$ và đạt 0/5, trong khi $0.01$ đạt 5/5 ở E12. Nên kiểm tra lại các ứng viên tốt nhất với ngân sách dài hơn trên seed chọn bước riêng.

### 8.2. Hạn chế và điều sẽ làm khác

Các kết quả theo seed chỉ phản ánh độ phân tán điểm đầu trên cùng bộ dữ liệu, chưa phản ánh thay đổi dữ liệu. Trong E8 Logistic, thay đồng thời thang đo và tương quan từ $(1,0)$ sang $(10,0.9)$ làm số lượt đạt giảm từ $60/135$ xuống $15/135$. Cần thêm hai cấu hình $(10,0)$ và $(1,0.9)$ để tách tác động. Lưới hữu hạn chỉ định vị khoảng ngưỡng; nên tinh chỉnh và kéo dài ngân sách sát biên. E13 (epsilon) và E14 (phép xoay) không có kết quả trong bộ thí nghiệm chính; chưa kiểm chứng các dự đoán liên quan.

Bộ kết quả có 10 455 dòng bảng chính, đủ bảy cột và không trùng run_id. Chỉ 190 dòng có số đo bộ nhớ; các dòng không đo để trống. Theo README, máy đo là AMD Ryzen 7 8845HS, 32 GB RAM, Windows 11, Python 3.13.7, một luồng BLAS; `run_all.py` chạy trong 398.52 giây và `pytest` đạt 318/318 kiểm thử.
### 8.3. Kết luận

Trên hàm bậc hai, bước học phải theo phổ Hessian và quy tắc cập nhật. HB Polyak có lợi thế nếu biết hai đầu phổ và bài toán điều kiện xấu; NAG nhanh nhất trong E9 ở $\kappa=100$ sau chọn bước trên lưới. Armijo kiểm tra mức giảm trực tiếp nhưng tốn thêm lời gọi hàm. Adam có lợi thế trên Ridge lệch thang nhưng không bảo đảm đạt dung sai trên Logistic. Lựa chọn cần đồng thời xét sai số, tỷ lệ đạt và chi phí tính toán.

*Nguồn: `nag_comparison.csv`, `nag_stability.csv`, `hb_convergence.csv`, `adam_trials.csv`, `ket_qua.csv`; đối chiếu `report/du_doan.md`.*

## Tài liệu tham khảo và nguồn số liệu

### Tài liệu học phần và thuật toán

[1] Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM. *Phương pháp số cho Khoa học Dữ liệu*. Mô tả đồ án cuối kỳ lớp 24TTH, mục 1.3, 2.2, 3.2 và 6. Bài 4 về bình phương tối thiểu, Bài 6 về tối ưu số và Bài 7 về các phương pháp dựa trên gradient.

[2] Armijo, L. (1966). Minimization of functions having Lipschitz continuous first partial derivatives. *Pacific Journal of Mathematics*, 16(1), 1–3.

[3] Polyak, B. T. (1964). Some methods of speeding up the convergence of iteration methods. *USSR Computational Mathematics and Mathematical Physics*, 4(5), 1–17.

[4] Kingma, D. P. và Ba, J. (2015). Adam: A Method for Stochastic Optimization. *International Conference on Learning Representations*.

### Mã nguồn và môi trường

Kho `github.com/dathcmus24-rgb/PPSKHDL`, cấu hình tại `config.yaml`, dự đoán ban đầu tại `report/du_doan.md`. Các thuật toán do nhóm cài đặt trong `src/optimizers/`; bài toán và thực nghiệm nằm trong `src/problems/`, `src/experiments/`. Năm phương pháp trong `src/optimizers/` tự cài bằng NumPy; NumPy dùng QR, solve, eigvalsh và logaddexp. SciPy dùng `linalg.lstsq` cho Ridge và `optimize.minimize` (L-BFGS-B) cho Logistic; bước Newton dùng `numpy.linalg.solve`.

Phiên bản khai báo trong `requirements.txt`: NumPy 2.5.1, SciPy 1.18.1, Matplotlib 3.11.2, PyYAML 6.0.2 và pytest 8.3.4. Môi trường đo được ghi trong `README.md`.
### Nguồn duy nhất của số liệu thực nghiệm

Báo cáo này sử dụng các tệp trong `results/`, sinh bằng `scripts/run_all.py`. Không trộn các lần chạy khác, không chỉnh tay CSV hoặc PNG. Khi tính các trung vị, nhóm chọn đúng giao thức và seed, đổi giây sang ms bằng $10^3$, sang μs bằng $10^6$. Các giá trị lý thuyết và tỷ số được suy ra từ công thức hoặc phép tính trên số liệu có nguồn; không phải lượt đo mới.

Tệp `ket_qua.csv` gồm 10 455 dòng, đúng bảy cột; các CSV phụ dùng để tra cứu tham số, lịch sử, phân loại trạng thái, thước đo sai số, độ dốc và khoảng tin cậy.
### Bảng tra cứu kết quả và phép tính

| Phạm vi | Tệp trong `results/` | Điều kiện hoặc phép tổng hợp |
| --- | --- | --- |
| E1–E2 | `thresholds_gd.csv`, `gd_threshold_precision.csv`, Hình 1–2 | Lọc L, kappa, seed, alpha_L; khoảng từ hai đầu và trung điểm. |
| E3 | `backtracking_cost.csv`, Hình 7 | GD và Armijo initial_step_L=2; trung vị iterations, calls, elapsed_s, seconds_per_iteration. |
| E4–E7 | `hb_thresholds.csv`, `hb_stability.csv`, `hb_convergence.csv`, Hình 3–4, 9 | Refined/majority, P1; E6 theo method, kappa; E7a/b theo tham số, seed. |
| T4 | `complexity.csv`, `complexity_summary.csv`, Hình 8 | Trung vị time_per_iteration theo method, m, d; slope_vs_md, r_squared_vs_md cho thời gian và bộ nhớ. |
| E8–E11 | `nag_stability.csv`, `nag_thresholds.csv`, `nag_comparison.csv`, `counterexample.csv`, `decision_table.csv`, Hình 5, 10–11 | E8 protocol=grid; E9 shared/tuned; E10 fixed/random; E11 known_L. |
| E12, E15 | `adam_trials.csv`, `adam_tuning.csv`, Hình 6 | E12 theo family, alpha; E15 theo family, method, seed; budget_error, iterations, elapsed_time_s, status. |
| Độ chính xác | `precision_decimal.csv`, `precision.csv`, `logistic_reference.csv` | Khớp dtype, số vòng, dung sai; phân tách sai số, chuẩn gradient và cận đối chứng. |
| Bất định | `paired_comparison.csv`, `coverage_simulation.csv`, `uncertainty.csv`, `confidence_intervals.csv` | Ghép seed; metric=elapsed_time_s; Student, Bootstrap, Wilson; mô phỏng độ bao phủ. |

Các hình, bảng và con số diễn giải trong báo cáo sử dụng đúng bộ kết quả này. Mọi thay đổi cấu hình hoặc chạy lại cần sinh lại số liệu trong báo cáo, không chỉ thay tệp ảnh.
