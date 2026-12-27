# Ngưỡng phân kỳ của bước học: Tính ổn định, tốc độ hội tụ và chi phí tính toán trong các thuật toán tối ưu

- **Mã đề tài:** `B3` — **Mã nhóm:** `Nhom4`
- **Thành viên:** `TV1`, `TV2`, `TV3`, `TV4` *(điền Họ tên & MSSV khớp `report/phan_cong.md`)*
- **Học phần:** Phương pháp số cho Khoa học Dữ liệu — Khoa Toán – Tin học, Trường ĐH KHTN, ĐHQG-HCM

> **Quy định bắt buộc tại Mục 3.2 của Mô tả đồ án:**
> - Tối đa **12 trang** (không kể tài liệu tham khảo/phần nguồn); nộp cả bản nguồn (`.md` hoặc `.tex`) và bản `.pdf`.
> - **Giữ nguyên thứ tự và tên của 8 mục dưới đây.**
> - Ba mục **3, 4 và 5** cộng lại phải chiếm **ít nhất một nửa số trang** (dự kiến 6.5 / 12 trang).
> - Đánh dấu rõ **đúng một hình (hoặc một bảng) duy nhất** là **Kết quả chính** của đồ án.
> - Mọi con số trong báo cáo phải truy vết trực tiếp về thư mục `results/`.

---

## 1. Bài toán, dữ liệu và sự thật đối chứng
*(Dự kiến: ~1.0 trang — Điều phối: TV1; đóng góp: TV2, TV3)*

**P3 — Logistic L2.** Với 300 mẫu, 20 đặc trưng, nhãn $y_i\in\{0,1\}$ và $s_i=2y_i-1$, tối thiểu hóa $m^{-1}\sum_i\log(1+\exp(-s_i x_i^\top w))+\lambda\|w\|^2/2$. E8 dùng $\lambda=0.01$, seed dữ liệu 2026 và hai cặp (thang đo, tương quan) là $(1,0)$ và $(10,0.9)$. L-BFGS-B kết hợp tinh chỉnh Newton cho cận $\|\nabla f(w_{\rm ref})\|/\lambda=3.34\times10^{-15}$ và $6.81\times10^{-14}$ tương ứng theo tính lồi mạnh. Sai số báo cáo là $\|w_k-w_{\rm ref}\|/\max(1,\|w_{\rm ref}\|)$ (cột `solution_error` trong `nag_stability.csv`).

- Phát biểu bài toán tối ưu không ràng buộc, biến cố định (3 họ bài toán `P1 Quadratic`, `P2 Ridge` chuẩn hóa $1/m$, `P3 Logistic` chuẩn hóa $1/m$) và biến độc lập số học ($\alpha, \beta$, quy tắc chọn bước).
- Nêu rõ nguồn sự thật đối chứng cho từng họ bài toán: nghiệm đặt trước và phổ trị riêng chính xác (P1), nghiệm `scipy.linalg.lstsq` trên hệ mở rộng (P2), nghiệm `L-BFGS-B` dung sai chặt kèm chứng chỉ cận sai số lồi mạnh $\|w_{\text{ref}} - w^\star\|_2 \le \|\nabla f(w_{\text{ref}})\|_2 / \lambda$ (P3).
- Phát biểu và biện minh tiêu chuẩn dừng dùng chung $\|\nabla f(x_k)\|_2 \le \varepsilon_{\text{abs}} + \varepsilon_{\text{rel}}\|\nabla f(x_0)\|_2$.

## 2. Các phương án số học được so sánh
*(Dự kiến: ~1.0 trang — Điều phối: Cả nhóm)*

**Nesterov hệ số cố định (Huỳnh Thế Khải).** Đặt $x_{-1}=x_0$, $y_k=x_k+\beta(x_k-x_{k-1})$ rồi tính $x_{k+1}=y_k-\alpha\nabla f(y_k)$. Heavy-ball dùng gradient tại $x_k$. Khi $\beta=0$, cả hai trùng GD. NAG dùng lại gradient kiểm tra dừng khi $y_k=x_k$. Phần cài đặt nằm trong `src/optimizers/nesterov.py`, theo Bài 6 trang 35.

- Mô tả bằng **cơ chế cập nhật toán học** (không chỉ liệt kê tên gọi) cho 5 phương án: GD bước cố định (`TV1`), GD + Armijo Backtracking (`TV1`), Heavy-ball Momentum (`TV2`), Nesterov hệ số cố định (`TV3`), và Adam (`TV4` — đại diện nhóm bước học thích nghi theo tọa độ).
- Ghi rõ nguồn cài đặt, thư viện và phiên bản (`numpy`, `scipy`, ...) cùng tên thành viên phụ trách từng phương án.

## 3. Độ chính xác: sai số đo được và nguồn gốc
*(Dự kiến: ~3.0 trang — Điều phối: TV1, TV2, TV4; đóng góp: TV3)*

**E8 — Ngưỡng NAG.** Với năm khởi tạo ghép cặp, đo khoảng chuyển theo đa số từ quỹ đạo trước khi ghép đường lý thuyết. Các lượt dao động hoặc chưa phân giải sau 2.000 vòng được chạy lại đến tối đa 4.000 vòng. Trong 32 khoảng trên P1 và P2, cả 32 đều chứa biên $B=2(1+\beta)/(1+2\beta)$. Tại $\beta=0.9$, khoảng $[1.3,1.4]$ có trung điểm 1.35, lệch 0.526% so với 1.35714. Nửa độ rộng 0.05 là độ phân giải lưới. Với Ridge, tăng tương quan từ 0 lên 0.9 làm $\kappa$ tăng từ 2.85 lên 249.18. Số lượt đạt trong 2.000 vòng giảm từ 585 xuống 437 trên 880, dù khoảng biên giữ nguyên. Xem `nag_thresholds.csv` và `nag_stability.csv`.

**Kiểm tra sát biên.** Trên P1, khi $\kappa$ đổi từ 10 sang 100, mỗi mức có 5/5 lượt HB đạt dung sai tại $\alpha L=3.799$, dao động tại 3.8 và phân kỳ tại 3.801 với $\beta=0.9$. GD tại 2.001 tăng theo $1.001^k$ ở hướng $L$. Độ dốc log sai số cuối khoảng 0.0009995 trên cả hai phổ. Sau 2.000 vòng, hệ số tăng trên hướng này chỉ khoảng 7.38. Giữ nhãn chung chưa phân giải và ghi thêm xu hướng tăng chậm. Trên hình `nag_stability.png` màu trái biểu diễn xu hướng cuối, màu phải biểu diễn tỷ lệ đạt ở ngân sách ban đầu.

**Logistic.** Cùng lưới bổ sung 27 cặp tham số và năm điểm đầu cho mỗi cấu hình, P3 cơ sở đạt 60/135 lượt. Khi tăng đồng thời thang đo lên 10 và tương quan lên 0.9, chỉ 15/135 lượt đạt. Tại $\beta=0.9$, hai mốc $B L_g/L_{\rm local}$ lần lượt là 1.6733 và 1.8773. Ở $\alpha L_g=1.7$, cả năm lượt cơ sở dao động còn cả năm lượt cấu hình thứ hai đạt dung sai. Hai cấu hình đều chưa có cận trên phân kỳ theo tiêu chí chung trên lưới đến 6. Độ dốc âm ở cửa sổ cuối chỉ phản ánh xu hướng trong cửa sổ đó.

- Đối chiếu ngưỡng phân kỳ thực nghiệm của GD với $2/L$, của Heavy-ball với $2(1+\beta)/L$ và của Nesterov với $\frac{2(1+\beta)}{(1+2\beta)L}$; phân tích độ nhạy bước học của Adam và sự khác biệt giữa $L_{\text{global}}$ với độ cong cục bộ trên Logistic P3.
- **[KẾT QUẢ CHÍNH DUY NHẤT CỦA ĐỒ ÁN]:** Chèn và phân tích `results/figures/main_stability_result.png` (*Bản đồ miền ổn định thực nghiệm và lý thuyết của Heavy-ball Momentum trên mặt phẳng $(\alpha L, \beta)$ đối chiếu biên GD và Nesterov ở nhiều mức $\kappa$*).
- **Tách riêng 4 nguồn sai số** (không gộp): sai số cắt cụt vòng lặp tối ưu, sai số dấu chấm động (`float32` vs `float64`), độ phân giải lưới quét ngưỡng, và sai số nghiệm tham chiếu.

## 4. Độ phức tạp và chi phí
*(Dự kiến: ~2.0 trang — Điều phối: TV2; hỗ trợ: TV3)*

**Chi phí NAG trên Ridge.** Một gradient cần hai tích ma trận–vector, bậc $O(md)$. NAG giữ thêm một vector $O(d)$. Với $m=2048,d=128$, 300 bước NAG gọi gradient 600 lần, GD gọi 301 lần tính cả kiểm tra dừng. Trung vị thời gian mỗi bước là 0.381 ms và 0.230 ms. Bộ nhớ đỉnh do chương trình đo ghi nhận cho NAG là 115.200 byte ngoài dữ liệu tạo sẵn. Hồi quy thời gian mỗi bước theo $md$ trên thang log–log cho hệ số góc 0.340 ($R^2=0.845$, bốn cỡ, năm seed). Chi phí cố định của vòng lặp và kiểm tra dừng có thể làm độ dốc thấp ở cỡ nhỏ. Xem `complexity.csv` và `complexity_summary.csv`.

- Phát biểu bậc độ phức tạp lý thuyết theo thời gian và bộ nhớ từ cấu trúc từng thuật toán (bao gồm chi phí gọi thêm $f$ mỗi bước dò đường của Armijo Backtracking).
- Kiểm chứng thực nghiệm trên $\ge 4$ kích cỡ $(m, d)$ từ `results/complexity.csv` và đồ thị hồi quy `log-log` (`results/figures/complexity_loglog.png`); giải thích nguyên nhân chênh lệch giữa độ dốc đo được và bậc lý thuyết.
- Đối chiếu song song theo cả hai thước: **số vòng lặp** và **thời gian chạy thực tế**.

## 5. Ưu điểm và nhược điểm
*(Dự kiến: ~1.5 trang — Điều phối: Cả nhóm)*

**E9 — Chi phí của gia tốc.** Trên P1 xoay, $\kappa=100$, cùng $\alpha L=1$, số vòng trung vị GD/HB/NAG là 859/248/170. Khi mỗi phương pháp thử 10 bước trên năm seed 101–105, ưu tiên tỷ lệ đạt rồi số vòng trung vị, ba bước được chọn có $\alpha L=1.9/1/1$. Trên năm seed đánh giá 11, 22, 33, 44, 55, NAG đạt dung sai sau 170 vòng (152–172), mất 10.71 ms (9.41–11.04). GD cần 450 vòng (428–508) và 18.59 ms (17.60–21.91). Thời gian là trung vị ba lần đo sau một lượt khởi động, chưa gồm chọn bước. Nếu chỉ cho tối đa 11 lần tính gradient, sai số trung vị HB là 1.68, GD 1.90, NAG 2.14. Với trần số lần gọi này, HB cho sai số nhỏ nhất. Với hạn 2 ms, sai số trung vị GD/HB/NAG lần lượt là 0.488/0.322/0.296 trên máy đo. Sai số tại một thời hạn và tại một số phép tính có thể cho thứ tự khác nhau. Xem `nag_history.csv` và `nag_comparison.csv`, các giao thức `shared` và `tuned`.

- Lập bảng đối chiếu 5 phương án theo các tiêu chí: độ rộng miền ổn định, tốc độ hội tụ khi $\kappa$ lớn, chi phí mỗi vòng lặp, khả năng kháng chênh lệch thang đo, và yêu cầu biết trước $L$.
- **Mỗi ô trong bảng bắt buộc kèm con số đo thực tế** từ `results/` làm bằng chứng.

## 6. Bảng quyết định và thí nghiệm nghịch
*(Dự kiến: ~1.5 trang — Điều phối: TV3)*

Ưu tiên tỷ lệ đạt dung sai, sau đó chọn thời gian trung vị thấp nhất trên các lượt đạt. Mỗi dòng dùng cùng năm điểm khởi tạo cho các phương pháp (seed 11, 22, 33, 44, 55). Các số trong bảng có dạng **trung vị [nhỏ nhất–lớn nhất]** giữa các seed. Số vòng và thời gian đến khi đạt dung sai chỉ tính trên các lượt đạt. Các mốc $\kappa$ là những trường hợp đã đo. `decision_table.csv` lưu mã từng lượt để đối chiếu với `nag_runs.csv`.

| Điều kiện | Lựa chọn | Bằng chứng trên máy đo |
|---|---|---|
| P1, $\kappa=1$, biết $L$ | GD bước $1/L$ | GD 5/5, 1 [1–1] vòng, 0.0894 [0.0829–0.101] ms. Armijo 5/5, 1 [1–1] vòng, 0.1215 [0.1129–0.2344] ms. |
| P1 xoay, $\kappa=10$, chọn bước riêng | GD | GD 5/5, 66 [62–72] vòng, 2.639 [2.455–2.893] ms. NAG 5/5, 101 [94–105] vòng, 6.611 [5.707–8.03] ms. |
| P1 xoay, $\kappa=100$, chọn bước riêng | NAG | NAG 5/5, 170 [152–172] vòng, 10.71 [9.408–11.04] ms. HB 5/5, 248 [248–252] vòng, 13.06 [12.34–13.19] ms. |
| P1 chéo, $\kappa=10$, $\beta=0.9$, $\alpha L=1.6$ | GD | GD 5/5, 74 [56–77] vòng, 4.198 [3.89–5.156] ms. HB 5/5, 241 [212–241] vòng, 11.75 [10.37–14.2] ms. NAG 0/5, phân kỳ 5/5 ở vòng 49 [49–49]. |

**E10 — Khi chuyển bước GD sang NAG gây phân kỳ.** Với $f(x)=(x_1^2+10x_2^2)/2$, $\alpha=0.16$, $\beta=0.9$, ta có $1.35714<\alpha L=1.6<2<3.8$. Trên hướng cong nhất, NAG nhân cả điểm đẩy trước với $1-\alpha L=-0.6$. Phương trình đặc trưng có nghiệm $-1.5$ và $0.36$. Thành phần thứ nhất đảo dấu và tăng biên độ 50% mỗi bước. Từ điểm cố định $(1,1)$, sai số NAG đạt $2.19\times10^8$ ở vòng 49. GD đạt dung sai ở vòng 67, HB ở vòng 212. Hình giới hạn ở 200 vòng, `counterexample_history.csv` lưu đến lúc dừng. Với năm điểm đầu ngẫu nhiên trong bảng, GD đạt sau 56–77 vòng và HB sau 212–241 vòng. Cả năm lượt NAG đều chạm ngưỡng phân kỳ ở vòng 49. E9 cho thấy việc chọn lại bước có thể đổi thứ tự hiệu quả.

![E10. Sai số nghiệm tại cùng bước học, các đường kết thúc khi dừng hoặc đến giới hạn hiển thị.](../results/figures/counterexample.png)

**E11.** Armijo thử $2/L$ rồi giảm còn $1/L$. Khi đã biết $L$, GD đi thẳng tới nghiệm. Ở cả năm seed, hai phương pháp đều đạt sau một vòng. GD gọi hàm 2 lần, Armijo 4 lần. Thời gian GD dao động từ 0.0829 đến 0.1010 ms, Armijo từ 0.1129 đến 0.2344 ms. Chi phí ước lượng $L$ nằm ngoài phép đo và có thể làm mất lợi thế này. Nguồn cho cả hai thí nghiệm là `counterexample.csv`.

## 7. Định lượng bất định
*(Dự kiến: ~1.0 trang — Điều phối: TV4)*

- Trình bày khoảng tin cậy từ $\ge 5$ hạt giống độc lập (`results/confidence_intervals.csv`), nêu rõ phương pháp dựng và các giả định thống kê.
- Báo cáo kết quả mô phỏng lặp lại kiểm chứng xác suất bao phủ (`results/coverage_simulation.csv`) và nêu rõ hoàn cảnh thực tế khiến khoảng tin cậy không còn đáng tin (tiêu chí **T3 Xuất sắc**).

## 8. Hạn chế, dự đoán sai và điều sẽ làm khác
*(Dự kiến: ~1.0 trang — Điều phối: Cả nhóm)*

**Đối chiếu H3.1–H3.2.** E8 xác nhận xu hướng thu hẹp trên tám mức $\beta$ đến 0.95. Mốc 0.99 chỉ được suy ra bằng công thức. E9 ủng hộ dự đoán tăng tốc ở $\kappa=100$. E10 cho hệ số quan sát GD/HB/NAG khoảng 0.840/0.949/1.495, gần 0.840/0.949/1.500. Ở E11, GD nhanh hơn Armijo trên cả năm cặp đo của lần chạy bổ sung. Thời gian một bước rất ngắn nên thứ tự từng cặp nhạy với nhiễu. Năm khởi tạo trên cùng dữ liệu chỉ đo độ nhạy khởi tạo. Nếu còn một phần mười ngân sách, giữ năm seed, quét thưa và ưu tiên tinh chỉnh quanh các khoảng chuyển trạng thái quan sát được.

- Đối chiếu trực tiếp từng mục với tệp `report/du_doan.md` đã khóa từ Tuần 8: chỉ rõ dự đoán nào đúng, **dự đoán nào sai và nguyên nhân số học vì sao sai**.
- Nêu các hạn chế của thiết kế hiện tại và những thay đổi cụ thể nếu thực hiện lại hoặc nếu ngân sách tính toán chỉ còn $1/10$.

---

## Nguồn tham khảo
*(Dẫn chiếu từ `report/references.bib` và các bài giảng học phần — không tính vào giới hạn 12 trang nội dung)*
