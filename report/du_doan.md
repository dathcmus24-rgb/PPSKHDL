# Dự đoán trước thực nghiệm — Đề tài B3 (Nhóm 10)

> **QUY ĐỊNH BẮT BUỘC (Mục 1.3 Bước 2, Mục 6.7.4 & Mục 7):**
> - Tệp này phải được hoàn thành và chốt ở **Tuần 8**, **TRƯỚC KHI** chạy thu thập số liệu thực nghiệm chính.
> - Sau mốc nộp Tuần 8, **TUYỆT ĐỐI KHÔNG SỬA LẠI** nội dung tệp này. Mọi dự đoán sai sẽ được đối chiếu trung thực tại **Mục 8 của Báo cáo cuối kỳ** (*Hạn chế, dự đoán sai và điều sẽ làm khác* — tiêu chí **T2 Xuất sắc**).

- **Mã đề tài:** `B3` — Ngưỡng phân kỳ của bước học
- **Mã nhóm:** `Nhom10`
- **Ngày khóa dự đoán:** `[Điền ngày/tháng/2026 trước khi chạy thực nghiệm]`

---

## 1. Bảng dự đoán tổng hợp: Phương án nào thắng ở dạng dữ liệu nào và vì sao?

| Dạng bài toán / Đặc tính số học đo được | Phương án dự đoán tốt nhất | Phương án dự đoán thất bại / kém hiệu quả | Cơ sở cơ chế số học của dự đoán |
| :--- | :--- | :--- | :--- |
| **D1:** Bài toán trơn, điều kiện tốt ($\kappa \le 10$), biết trước hoặc ước lượng rẻ hằng số $L$ | **GD bước cố định** ($\alpha \approx \frac{1}{L}$ hoặc $\alpha = \frac{2}{L+\mu}$) | **Armijo Backtracking** (chậm về thời gian mỗi vòng do tốn thêm lời gọi $f$) | Khi $\kappa$ nhỏ, thung lũng gần tròn nên GD hội tụ rất ít bước mà mỗi bước chỉ tốn đúng 1 lần tính $\nabla f$. |
| **D2:** Thung lũng hẹp ($\kappa \in [10^2, 10^3]$), thang đo đồng đều hoặc tương quan chéo, chọn $(\alpha, \beta)$ bên trong miền ổn định | **Heavy-ball Momentum** / **Nesterov (NAG)** | **GD bước cố định** (dao động ngang qua lại hai vách, số vòng tỉ lệ với $\kappa$) | Số hạng quán tính triệt tiêu thành phần gradient đổi dấu vuông góc đáy thung lũng và cộng dồn thành phần cùng dấu dọc đáy ($\propto \sqrt{\kappa}$). |
| **D3:** Bước học lớn gần biên ổn định ($\frac{2(1+\beta)}{1+2\beta} < \alpha L < 2$) với $\beta$ cao (ví dụ $\beta = 0.9, \alpha L = 1.6$) | **GD** và **Heavy-ball** vẫn ổn định | **Nesterov (NAG)** mất ổn định / phân kỳ (*Thí nghiệm nghịch E10*) | NAG đánh giá gradient tại điểm đẩy trước $y_k$ nên khuếch đại dao động ở hướng riêng lớn nhất $\lambda_{\max}$, làm biên ổn định thu hẹp dưới $2/L$. |
| **D4:** Chênh lệch thang đo đặc trưng lớn dọc theo các trục tọa độ ($1 : 100$), không biết trước $L$ | **Adam** (hoặc **Backtracking** khi cần độ chính xác cực cao gần nghiệm) | **GD / HB / NAG** với bước học mặc định chưa hiệu chỉnh theo $L$ | Adam chuẩn hóa từng tọa độ bằng $\sqrt{\hat{v}_t} + \varepsilon$, làm tròn lại thung lũng dọc trục mà không cần biết $L$ toàn cục. |
| **D5:** Thung lũng hẹp bị xoay chéo ($A = Q \Lambda Q^\top$ không chéo) hoặc yêu cầu sai số sát ngưỡng máy $10^{-10}$ | **Heavy-ball / NAG** (hoặc **GD + Backtracking**) | **Adam** (mất lợi thế tiền điều kiện chéo và dễ dao động quanh đáy) | Tiền điều kiện đường chéo của Adam không khử được tương quan chéo giữa các tọa độ; gần cực tiểu gradient nhỏ làm tương tác giữa mômen và $\varepsilon$ gây dao động. |

---

## 2. Dự đoán chi tiết theo từng thành viên phụ trách

### 2.1. Phần dự đoán của TV1 — GD bước cố định & Armijo Backtracking

#### H1.1. Ngưỡng phân kỳ của GD trên P1 và P2 (E1)

Trên P1 Quadratic và P2 Ridge, dự đoán khoảng ngưỡng thực nghiệm là $[1.99/L, 2.01/L]$, có trung điểm trùng với ngưỡng lý thuyết $2/L$. Cả hai bài toán đều có Hessian không đổi. Sau mỗi bước GD, thành phần sai số theo hướng ứng với trị riêng lớn nhất $L$ được nhân với $1-\alpha L$.

Nếu thành phần này ban đầu khác 0, dự đoán ba trường hợp sau.

- Với $\alpha L=1.99$, sai số theo hướng này đổi dấu và giảm 1% về biên độ sau mỗi bước.
- Với $\alpha L=2$, biên độ giữ nguyên nên nghiệm lặp tiếp tục dao động dù giá trị hàm mục tiêu có thể gần như đứng yên.
- Với $\alpha L=2.01$, biên độ tăng 1% sau mỗi bước và GD dần phân kỳ.

#### H1.2. Ngưỡng ổn định trên P3 Logistic (E1)

Khi khởi tạo gần nghiệm tham chiếu, dự đoán ngưỡng ổn định của GD gần $2/L_{\mathrm{local}}$ và có thể cao hơn mốc toàn cục $2/L_{\mathrm{global}}$. Nguyên nhân là độ cong của hàm Logistic thay đổi theo vị trí. Trọng số $p_i(1-p_i)$ đạt cực đại $1/4$ khi $z_i=0$ và giảm khi $|z_i|$ tăng.

Chẳng hạn, nếu độ cong lớn nhất tại nghiệm bằng 80% độ cong lớn nhất toàn cục, ngưỡng dự kiến cao hơn mốc toàn cục khoảng 25%. Để kiểm chứng, nhóm sẽ so sánh trung điểm khoảng ngưỡng đo được với cả hai mốc trên từng seed. Dự đoán này chỉ áp dụng cho các điểm khởi tạo gần nghiệm đã chọn.

#### H1.3. Ảnh hưởng của $L$ và $\kappa$ trên P1 (E2)

**E2a — Giữ $L=10$, thay đổi $\kappa$.** Khi tăng $\kappa$ từ 1 lên 1000, dự đoán ngưỡng phân kỳ vẫn là $0.2$ nhưng GD cần nhiều vòng hơn để đạt cùng dung sai. Với $\alpha=1/L$, hệ số co theo hướng có độ cong nhỏ nhất là $1-1/\kappa$. Khi $\kappa=1000$, sau 2.000 bước, thành phần sai số theo hướng này vẫn còn khoảng $0.999^{2000}\approx 13.5\%$ biên độ ban đầu. Vì vậy, GD có thể vẫn đang tiến về nghiệm nhưng chưa đạt dung sai khi hết số vòng cho phép.

**E2b — Giữ $\kappa=10$, thay đổi $L$.** Với $L$ lần lượt bằng $1, 10, 100, 1000$, dự đoán ngưỡng bước học tương ứng là $2, 0.2, 0.02, 0.002$. Khi so sánh trên trục $\alpha L$, cả bốn ngưỡng dự kiến đều gần 2.

#### H1.4. Chi phí dò lùi Armijo (E3)

Với $\alpha_0L=1$, dự đoán Armijo chấp nhận ngay bước thử đầu tiên và cần cùng số vòng lặp như GD bước cố định $\alpha=1/L$. Tuy nhiên, theo cách đếm của chương trình, Armijo phải gọi thêm một lần $f$ mỗi vòng để kiểm tra mức giảm tại điểm thử.

Với $\alpha_0L=100$, $c=10^{-4}$ và $\tau=0.5$, mỗi lần dò lùi làm bước học giảm một nửa. Sau 6 lần co, $\alpha L=100/2^6=1.5625$, thỏa điều kiện đủ $\alpha L\leq 2(1-c)$ trong số học chính xác. Do đó, mỗi vòng có thể cần thêm tới 7 lần gọi $f$, kể cả lần thử được chấp nhận. Nếu độ cong theo hướng gradient nhỏ, Armijo có thể chấp nhận sớm hơn.

**Cách kiểm chứng.** Với E1 và E2, đối chiếu khoảng ngưỡng, trạng thái, số vòng lặp và sai số cuối trong `thresholds_gd.csv` trên 5 seed. Với E3, dùng `backtracking_cost.csv` để so sánh số lần co bước, số lần gọi hàm và thời gian mỗi vòng. Trên các cặp cùng hội tụ, so sánh thêm tổng thời gian đạt dung sai để đánh giá liệu việc giảm số vòng lặp có bù được chi phí dò lùi hay không.

### 2.2. Phần dự đoán của TV2 — Heavy-ball Momentum

#### H2.1. Biên ổn định lý thuyết trên mặt phẳng $(\alpha L, \beta)$ (E4, E5)
- Dự đoán trên `P1 Quadratic` và `P2 Ridge`, ranh giới giữa vùng ổn định (`converged`/`contracting`) và vùng phân kỳ bám theo đường thẳng lý thuyết $\alpha L = 2(1 + \beta)$. Với lưới quét `heatmap_alpha_L_points = 25` trên $[0.1, 4.2]$, nửa bước lưới là $\frac{\Delta(\alpha L)}{2} = \frac{4.2 - 0.1}{2(25 - 1)} \approx 0.08542$: nếu biên thực nằm giữa hai điểm lưới kề nhau đã phân loại rõ, sai lệch tuyệt đối không vượt quá giá trị này. Tuy nhiên, nếu ngân sách hữu hạn ($K_{\max} = 2000$ hoặc `boundary_max_iterations = 4000`) tạo ra dải `unresolved`/`oscillating` quanh biên, khoảng bất định thực nghiệm có thể rộng hơn một bước lưới và sẽ được ghi nhận tường minh.
- Dự đoán vị trí **đường biên phân kỳ** trên mặt phẳng $(\alpha L, \beta)$ gần như bất biến giữa $\kappa = 10$ và $\kappa = 100$ (do biên lý thuyết chỉ phụ thuộc $\lambda_{\max} = L$). Ngược lại, khi $\kappa$ tăng từ $10$ lên $100$ với cùng ngân sách $K_{\max} = 2000$, vùng **đạt hẳn dung sai `converged`** bên trong miền ổn định sẽ thu hẹp rõ rệt (đặc biệt ở góc $\alpha L$ và $\beta$ nhỏ, nơi mode phẳng $\mu = L/\kappa$ co chậm).
- **Cách kiểm chứng:** đối chiếu `results/hb_thresholds.csv` (khoảng $[\alpha_-, \alpha_+]$, trung điểm, sai số tương đối, nửa độ rộng lưới) và tỷ lệ trạng thái qua 5 seed trong `results/hb_stability.csv` / `main_stability_result.png`.

#### H2.2. Nghịch lý độ rộng miền ổn định vs tốc độ hội tụ (E6, E7)
- Dự đoán trong vùng $2 < \alpha L < 2(1 + \beta)$ (chẳng hạn $\beta = 0.9$, $\alpha L \in [2.4, 3.4]$), GD bước cố định phân kỳ rõ rệt trong khi Heavy-ball vẫn ổn định (không bùng nổ).
- Ngược lại, dự đoán tồn tại hai vùng mà Heavy-ball **ổn định nhưng hội tụ chậm hơn GD tại $\alpha = 1/L$** (đo bằng số vòng lặp để đạt cùng tiêu chuẩn dừng lớn hơn, hoặc tại cùng ngân sách $K_{\max}$ thì sai số nghiệm $\|x_K - x^\star\|_2$ và chuẩn gradient $\|\nabla f(x_K)\|_2$ lớn hơn): (i) dải sát biên trên $(1 + \sqrt{\beta})^2 < \alpha L < 2(1 + \beta)$, tại đó $\Delta(L) > 0$ và khi $\alpha L$ tiến đến biên ổn định từ phía dưới, một nghiệm thực âm tiến đến $-1$, làm bán kính phổ tiến đến $1$ và (ii) bài toán điều kiện tốt ($\kappa \le 10$) khi chọn $\beta \ge 0.95$ (do sàn nghiệm phức $\rho_{\text{HB}} \ge \sqrt{\beta} \approx 0.975$).
- **Cách kiểm chứng:** so sánh số vòng lặp, sai số cuối, chuẩn gradient và trạng thái theo cùng cấu hình/seed giữa Heavy-ball và GD trong `results/hb_convergence.csv` và `results/figures/hb_vs_gd.png`.

#### H2.3. Giới hạn phi tuyến trên `P3 Logistic` (E7)
- Trên `P3 Logistic`, $L_{\text{global}} = \lambda_{\max}(X^\top X)/(4m) + \lambda$ thực sự đạt được tại $w = 0$, nhưng có thể lớn hơn đáng kể độ cong cục bộ tại nghiệm $L_{\text{local}} = \lambda_{\max}(H(w^\star))$. Vì điều kiện $0 < \alpha < 2(1+\beta)/L_{\text{global}}$ không phải điều kiện cần và đủ cho hội tụ toàn cục của hàm phi tuyến, dự đoán dưới dạng **giả thuyết thực nghiệm** (không phải định lý bậc hai) là: khi quỹ đạo rời vùng $z_i \approx 0$ và $L_{\text{local}} < L_{\text{global}}$, ngưỡng ổn định quan sát được có thể dịch rộng hơn $2(1 + \beta)/L_{\text{global}}$; tuy vậy không loại trừ dao động hoặc mất ổn định phi tuyến phụ thuộc điểm khởi tạo $x_0$.
- **Cách kiểm chứng:** đối chiếu trạng thái thực nghiệm trên P3 theo $(\alpha L_{\text{global}}, \beta)$ với mốc $2(1+\beta)/L_{\text{global}}$ và đo song song $L_{\text{global}}$, $L_{\text{local}} = \lambda_{\max}(H(w_{\text{ref}}))$.

#### H2.4. Ảnh hưởng của tương quan $\rho$ và chênh lệch thang đo trên `P2 Ridge` (E4, E6)
- Dự đoán khi tăng mức tương quan Toeplitz $\rho$ ($0 \to 0.9 \to 0.99$) hoặc tỷ lệ chênh lệch thang đo ($1 \to 10 \to 100$) trên `P2 Ridge`, số điều kiện thực tế $\kappa = L/\mu$ sẽ tăng mạnh.
- Do quy luật $O(\sqrt{\kappa})$ của Heavy-ball chỉ áp dụng khi chọn $(\alpha, \beta)$ phù hợp theo $(\mu, L)$ (cố định $\beta = 0.9$ cho mọi $\kappa$ không tự động bảo đảm tốc độ $O(\sqrt{\kappa})$), dự đoán khi đối chiếu cả chế độ tham số cố định ($\beta = 0.9$) lẫn chế độ tham số điều chỉnh theo $\kappa$ (Polyak), mức tăng số vòng lặp của Heavy-ball với tham số điều chỉnh sẽ chậm hơn rõ rệt so với GD tối ưu $O(\kappa)$.
- **Cách kiểm chứng:** đo $(L, \mu, \kappa)$ thực tế của từng cấu hình Ridge và so số vòng lặp / thời gian thực giữa Heavy-ball và GD trên 5 seed ghép cặp.

#### H2.5. Độ phức tạp thời gian và bộ nhớ thực nghiệm (`T4`)
- Với giao thức đo `fixed_iterations = 300`, `blas_threads = 1`, `warmup_runs = 1`, `timing_repeats = 3` trên `P2 Ridge` qua 4 kích cỡ `(256, 16)`, `(512, 32)`, `(1024, 64)`, `(2048, 128)`, thời gian chạy lý thuyết là $T(m, d) = O(K \cdot md)$. **Quy ước trục hoành `log-log` là $\log(N)$ với $N = md$**, nên độ dốc lý thuyết là **$1.0$** *(lưu ý: nếu vẽ theo $\log(d)$ với tỷ lệ $m = 16d$ thì độ dốc lý thuyết tương đương là $2.0$)*.
- Dự đoán độ dốc thực nghiệm đo được theo $\log(md)$ nằm trong khoảng **$0.6\text{–}0.9$** (nhỏ hơn $1.0$) do chi phí cố định của vòng lặp Python, kiểm tra dừng và ghi log chiếm tỷ trọng lớn ở kích cỡ nhỏ. Dự đoán thời gian mỗi vòng lặp của Heavy-ball xấp xỉ GD (chênh lệch $< 10\%$).
- Khi phân tích bộ nhớ đỉnh (`tracemalloc`), tách rõ bốn thành phần: dữ liệu $O(md)$, trạng thái thuật toán $O(d)$ (Heavy-ball chỉ thêm 1 vectơ $x_{k-1}$ so với GD), bộ nhớ tạm phục vụ tính gradient $O(m)$ (chẳng hạn vectơ phần dư $r = Xw - y \in \mathbb{R}^m$) và lịch sử quỹ đạo.
- **Cách kiểm chứng:** ước lượng độ dốc hồi quy `log-log` theo $\log(md)$ kèm $R^2$ trên `results/complexity.csv` và `results/figures/complexity_loglog.png`.

### 2.3. Phần dự đoán của TV3 — Nesterov Accelerated Gradient (NAG)

**H3.1 — E8 và E9.** Khi $\beta$ tăng từ 0 đến 0.99, biên $\alpha L$ của NAG giảm từ 2 xuống $3.98/2.98\approx1.336$, còn Heavy-ball tăng từ 2 lên 3.98. Trên P1 và P2, dự kiến khoảng chuyển từ co sang phân kỳ chứa biên NAG nếu lưới phân giải được hai phía. Trên P3, dự kiến mốc theo Hessian cục bộ cao hơn mốc dùng cận toàn cục. Với P1, $\kappa=100$, dự kiến NAG cần ít vòng và ít thời gian hơn GD sau khi mỗi phương pháp thử cùng số bước học trên hạt giống riêng. Lợi thế thời gian có thể mất nếu chi phí gradient bổ sung lớn.

**H3.2 — E10 và E11.** Với $f=(x_1^2+10x_2^2)/2$, $\alpha=0.16$, $\beta=0.9$, $x_0=(1,1)$, GD co tiệm cận theo $0.84^k$, Heavy-ball có bao dao động theo $(\sqrt{0.9})^k$, NAG đổi dấu và tăng theo $1.5^k$ trên hướng thứ hai. Đây là suy luận từ phương trình đặc trưng. Trạng thái E10 đã được kiểm tra trong test đơn vị trước khi ghi phần này. Với $\kappa=1$ và biết $L$, dự kiến GD bước $1/L$ đạt dung sai sau một vòng và nhanh hơn Armijo khởi đầu ở $2/L$.

### 2.4. Phần dự đoán của TV4 — Adam, Sai số số học & Bất định thống kê

#### H1. Độ nhạy bước học của Adam (E12)

Dự đoán các mức bước học rất nhỏ, đặc biệt 1e-5,
có thể khiến Adam chưa hội tụ trong ngân sách
2000 vòng lặp.

Các bước học trung bình có thể đạt sai số nhỏ hơn,
nhưng việc tăng bước học không bảo đảm cải thiện
tốc độ hội tụ một cách đơn điệu.

Kiểm chứng bằng sai số cuối, số vòng lặp,
thời gian và tỷ lệ hội tụ.

#### H2. Ảnh hưởng của epsilon (E13)

Khi moment bậc hai nhỏ, epsilon lớn làm giảm
độ lớn bước cập nhật tại cùng trạng thái moment.

Dự đoán ảnh hưởng của epsilon rõ hơn khi
thuật toán tiến gần nghiệm.

Epsilon lớn có thể giảm dao động trong một số
trường hợp nhưng cũng có thể làm chậm hội tụ.

#### H3. Ảnh hưởng của hệ tọa độ (E14)

Dự đoán Adam có thể hiệu quả hơn trên Hessian
đường chéo có chênh lệch độ cong lớn so với
Hessian xoay trực giao có cùng phổ trị riêng.

Thực hiện phép xoay tương ứng đối với nghiệm
và điểm khởi tạo để bảo đảm so sánh công bằng.

Đánh giá sai số, số vòng lặp và tỷ lệ thành công.

#### H4. Đối chứng bước học thích nghi (E15)

Dự đoán Adam có thể ít nhạy với bước học hơn
các phương pháp bước cố định trên bài toán
có chênh lệch thang đo lớn dọc tọa độ.

Tuy nhiên, GD, Heavy-ball, Nesterov hoặc
Backtracking có thể hiệu quả hơn khi được
chọn tham số phù hợp, đặc biệt trên bài toán
cần độ chính xác cao hoặc có tương quan chéo.

Sử dụng cùng dữ liệu, điểm khởi tạo,
tiêu chuẩn dừng và ngân sách chọn tham số.

#### H5. Nguồn sai số

Khi dung sai đủ chặt, float32 có thể xuất hiện
giới hạn độ chính xác sớm hơn float64.

Khi dung sai còn lớn, sai số tối ưu có thể
chiếm ưu thế so với sai số làm tròn.

Kiểm chứng bằng thay đổi dung sai và kiểu
dữ liệu trên cùng cấu hình thực nghiệm.

#### H6. Định lượng bất định

Với 5 seed, khoảng tin cậy có thể còn rộng
do cỡ mẫu nhỏ.

Dự đoán khoảng tin cậy Student hoạt động tốt
hơn trên mẫu gần chuẩn so với mẫu lệch mạnh
hoặc có ngoại lai ở cỡ mẫu nhỏ.

Kiểm chứng bằng mô phỏng độ bao phủ trên
phân phối có tham số thật đã biết.

Báo cáo số lượt hội tụ, số lượt thất bại,
khoảng tin cậy và các hạn chế thống kê.
