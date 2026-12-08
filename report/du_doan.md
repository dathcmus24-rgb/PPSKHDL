# Dự đoán trước thực nghiệm — Đề tài B3 (Nhóm 4)

> **QUY ĐỊNH BẮT BUỘC (Mục 1.3 Bước 2, Mục 6.7.4 & Mục 7):**
> - Tệp này phải được hoàn thành và chốt ở **Tuần 8**, **TRƯỚC KHI** chạy thu thập số liệu thực nghiệm chính.
> - Sau mốc nộp Tuần 8, **TUYỆT ĐỐI KHÔNG SỬA LẠI** nội dung tệp này. Mọi dự đoán sai sẽ được đối chiếu trung thực tại **Mục 8 của Báo cáo cuối kỳ** (*Hạn chế, dự đoán sai và điều sẽ làm khác* — tiêu chí **T2 Xuất sắc**).

- **Mã đề tài:** `B3` — Ngưỡng phân kỳ của bước học
- **Mã nhóm:** `Nhom4`
- **Ngày khóa dự đoán:** `[Điền ngày/tháng/2026 trước khi chạy thực nghiệm]`

---

## 1. Bảng dự đoán tổng hợp: Phương án nào thắng ở dạng dữ liệu nào và vì sao?

| Dạng bài toán / Đặc tính số học đo được | Phương án dự đoán tốt nhất | Phương án dự đoán thất bại / kém hiệu quả | Cơ sở cơ chế số học của dự đoán |
| :--- | :--- | :--- | :--- |
| **D1:** Bài toán trơn, điều kiện tốt ($\kappa \le 10$), biết trước hoặc ước lượng rẻ hằng số $L$ | **GD bước cố định** ($\alpha \approx 1/L$ hoặc $2/(L+\mu)$) | **Armijo Backtracking** (chậm về thời gian mỗi vòng do tốn thêm lời gọi $f$) | Khi $\kappa$ nhỏ, thung lũng gần tròn nên GD hội tụ rất ít bước mà mỗi bước chỉ tốn đúng 1 lần tính $\nabla f$. |
| **D2:** Thung lũng hẹp ($\kappa \in [10^2, 10^3]$), thang đo đồng đều hoặc tương quan chéo, chọn $(\alpha, \beta)$ bên trong miền ổn định | **Heavy-ball Momentum** / **Nesterov (NAG)** | **GD bước cố định** (dao động ngang qua lại hai vách, số vòng tỉ lệ với $\kappa$) | Số hạng quán tính triệt tiêu thành phần gradient đổi dấu vuông góc đáy thung lũng và cộng dồn thành phần cùng dấu dọc đáy ($\propto \sqrt{\kappa}$). |
| **D3:** Bước học lớn gần biên ổn định ($\frac{2(1+\beta)}{1+2\beta} < \alpha L < 2$) với $\beta$ cao (ví dụ $\beta = 0.9, \alpha L = 1.6$) | **GD** và **Heavy-ball** vẫn ổn định | **Nesterov (NAG)** mất ổn định / phân kỳ (*Thí nghiệm nghịch E10*) | NAG đánh giá gradient tại điểm đẩy trước $y_k$ nên khuếch đại dao động ở hướng riêng lớn nhất $\lambda_{\max}$, làm biên ổn định thu hẹp dưới $2/L$. |
| **D4:** Chênh lệch thang đo đặc trưng lớn dọc theo các trục tọa độ ($1 : 100$), không biết trước $L$ | **Adam** (hoặc **Backtracking** khi cần độ chính xác cực cao gần nghiệm) | **GD / HB / NAG** với bước học mặc định chưa hiệu chỉnh theo $L$ | Adam chuẩn hóa từng tọa độ bằng $\sqrt{\hat{v}_t} + \varepsilon$, làm tròn lại thung lũng dọc trục mà không cần biết $L$ toàn cục. |
| **D5:** Thung lũng hẹp bị xoay chéo ($A = Q \Lambda Q^\top$ không chéo) hoặc yêu cầu sai số sát ngưỡng máy $10^{-10}$ | **Heavy-ball / NAG** (hoặc **GD + Backtracking**) | **Adam** (mất lợi thế tiền điều kiện chéo và dễ dao động quanh đáy) | Tiền điều kiện đường chéo của Adam không khử được tương quan chéo giữa các tọa độ; gần cực tiểu gradient nhỏ làm tương tác giữa mômen và $\varepsilon$ gây dao động. |

---

## 2. Dự đoán chi tiết theo từng thành viên phụ trách

### 2.1. Phần dự đoán của TV1 — GD bước cố định & Armijo Backtracking
- **Về ngưỡng phân kỳ $2/L$ trên P1 (Quadratic) và P2 (Ridge):** `[TV1 ghi dự đoán cụ thể về độ khớp của khoảng ngưỡng thực nghiệm so với 2/L, hành vi tại đúng alpha = 2/L và vai trò độc lập của L so với kappa]`
- **Về ngưỡng trên P3 (Logistic):** `[TV1 ghi dự đoán: ngưỡng thực nghiệm sẽ lớn hơn cận toàn cục 2/L_global bao nhiêu và vì sao độ cong giảm khi rời xa z = 0]`
- **Về chi phí Armijo Backtracking (E3):** `[TV1 ghi dự đoán về số lần gọi hàm f tăng thêm mỗi vòng khi alpha_0 * L rất lớn]`

### 2.2. Phần dự đoán của TV2 — Heavy-ball Momentum
- **Về biên ổn định $\alpha L < 2(1+\beta)$:** `[TV2 ghi dự đoán hình dạng bản đồ miền ổn định trên mặt phẳng (alpha*L, beta) ở các mức kappa khác nhau]`
- **Về nghịch lý giữa độ rộng miền ổn định và tốc độ hội tụ:** `[TV2 ghi dự đoán: khi beta -> 1 và alpha sát 2(1+beta)/L, bán kính phổ tiệm cận 1 khiến thuật toán tuy không bùng nổ nhưng hội tụ cực chậm như thế nào]`
- **Về độ phức tạp thực nghiệm (T4):** `[TV2 ghi dự đoán bậc lý thuyết O(md) và lý do độ dốc log-log đo được có thể nhỏ hơn 1 ở kích thước nhỏ]`

### 2.3. Phần dự đoán của TV3 — Nesterov Accelerated Gradient (NAG)
- **Về biên ổn định thu hẹp $\alpha L < \frac{2(1+\beta)}{1+2\beta}$:** `[TV3 ghi dự đoán sự đối lập giữa miền ổn định của NAG và Heavy-ball khi beta tăng từ 0 lên 0.99]`
- **Về thí nghiệm nghịch E10:** `[TV3 ghi dự đoán cụ thể cho f(x)=0.5(x_1^2+10x_2^2), alpha=0.16, beta=0.9: trạng thái và tốc độ bùng nổ/co của từng thuật toán]`

### 2.4. Phần dự đoán của TV4 — Adam, Sai số số học & Bất định thống kê
- **Về độ nhạy bước học và $\varepsilon$ của Adam (E12–E14):** `[TV4 ghi dự đoán hành vi không đơn điệu của Adam khi quét alpha rộng, ảnh hưởng của epsilon và ma trận xoay Q]`
- **Về tách nguồn sai số & khoảng tin cậy với $n = 5$ seed (T3):** `[TV4 ghi dự đoán nguồn sai số nào chiếm ưu thế ở float32 vs float64, và giới hạn độ rộng / độ bao phủ của khoảng tin cậy khi chỉ có 5 seed hoặc khi phân phối sai số bị lệch phải]`
