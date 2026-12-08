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

- Phát biểu bài toán tối ưu không ràng buộc, biến cố định (3 họ bài toán `P1 Quadratic`, `P2 Ridge` chuẩn hóa $1/m$, `P3 Logistic` chuẩn hóa $1/m$) và biến độc lập số học ($\alpha, \beta$, quy tắc chọn bước).
- Nêu rõ nguồn sự thật đối chứng cho từng họ bài toán: nghiệm đặt trước và phổ trị riêng chính xác (P1), nghiệm `scipy.linalg.lstsq` trên hệ mở rộng (P2), nghiệm `L-BFGS-B` dung sai chặt kèm chứng chỉ cận sai số lồi mạnh $\|w_{\text{ref}} - w^\star\|_2 \le \|\nabla f(w_{\text{ref}})\|_2 / \lambda$ (P3).
- Phát biểu và biện minh tiêu chuẩn dừng dùng chung $\|\nabla f(x_k)\|_2 \le \varepsilon_{\text{abs}} + \varepsilon_{\text{rel}}\|\nabla f(x_0)\|_2$.

## 2. Các phương án số học được so sánh
*(Dự kiến: ~1.0 trang — Điều phối: Cả nhóm)*

- Mô tả bằng **cơ chế cập nhật toán học** (không chỉ liệt kê tên gọi) cho 5 phương án: GD bước cố định (`TV1`), GD + Armijo Backtracking (`TV1`), Heavy-ball Momentum (`TV2`), Nesterov hệ số cố định (`TV3`), và Adam (`TV4` — đại diện nhóm bước học thích nghi theo tọa độ).
- Ghi rõ nguồn cài đặt, thư viện và phiên bản (`numpy`, `scipy`, ...) cùng tên thành viên phụ trách từng phương án.

## 3. Độ chính xác: sai số đo được và nguồn gốc
*(Dự kiến: ~3.0 trang — Điều phối: TV1, TV2, TV4; đóng góp: TV3)*

- Đối chiếu ngưỡng phân kỳ thực nghiệm của GD với $2/L$, của Heavy-ball với $2(1+\beta)/L$ và của Nesterov với $\frac{2(1+\beta)}{(1+2\beta)L}$; phân tích độ nhạy bước học của Adam và sự khác biệt giữa $L_{\text{global}}$ với độ cong cục bộ trên Logistic P3.
- **[KẾT QUẢ CHÍNH DUY NHẤT CỦA ĐỒ ÁN]:** Chèn và phân tích `results/figures/main_stability_result.png` (*Bản đồ miền ổn định thực nghiệm và lý thuyết của Heavy-ball Momentum trên mặt phẳng $(\alpha L, \beta)$ đối chiếu biên GD và Nesterov ở nhiều mức $\kappa$*).
- **Tách riêng 4 nguồn sai số** (không gộp): sai số cắt cụt vòng lặp tối ưu, sai số dấu chấm động (`float32` vs `float64`), độ phân giải lưới quét ngưỡng, và sai số nghiệm tham chiếu.

## 4. Độ phức tạp và chi phí
*(Dự kiến: ~2.0 trang — Điều phối: TV2; hỗ trợ: TV3)*

- Phát biểu bậc độ phức tạp lý thuyết theo thời gian và bộ nhớ từ cấu trúc từng thuật toán (bao gồm chi phí gọi thêm $f$ mỗi bước dò đường của Armijo Backtracking).
- Kiểm chứng thực nghiệm trên $\ge 4$ kích cỡ $(m, d)$ từ `results/complexity.csv` và đồ thị hồi quy `log-log` (`results/figures/complexity_loglog.png`); giải thích nguyên nhân chênh lệch giữa độ dốc đo được và bậc lý thuyết.
- Đối chiếu song song theo cả hai thước: **số vòng lặp** và **thời gian chạy thực tế**.

## 5. Ưu điểm và nhược điểm
*(Dự kiến: ~1.5 trang — Điều phối: Cả nhóm)*

- Lập bảng đối chiếu 5 phương án theo các tiêu chí: độ rộng miền ổn định, tốc độ hội tụ khi $\kappa$ lớn, chi phí mỗi vòng lặp, khả năng kháng chênh lệch thang đo, và yêu cầu biết trước $L$.
- **Mỗi ô trong bảng bắt buộc kèm con số đo thực tế** từ `results/` làm bằng chứng.

## 6. Bảng quyết định và thí nghiệm nghịch
*(Dự kiến: ~1.5 trang — Điều phối: TV3)*

- **Bảng quyết định** (`results/decision_table.csv`): tối thiểu **4 dòng** theo yêu cầu riêng của Hướng B; mỗi dòng có dạng *"Dữ liệu/bài toán có đặc tính đo được $X$ $\rightarrow$ chọn phương án $Y$, bằng chứng là số liệu $Z$"*, chỉ ra ít nhất một trường hợp lựa chọn mặc định phổ biến là sai.
- **Thí nghiệm nghịch** (`E10`, `results/figures/counterexample.png`): chứng minh bằng số liệu trường hợp Nesterov (phương án gia tốc) phân kỳ trong khi GD và Heavy-ball hội tụ ở cùng $(\alpha, \beta)$, giải thích bằng cơ chế dịch điểm tính gradient $y_k$.

## 7. Định lượng bất định
*(Dự kiến: ~1.0 trang — Điều phối: TV4)*

- Trình bày khoảng tin cậy từ $\ge 5$ hạt giống độc lập (`results/confidence_intervals.csv`), nêu rõ phương pháp dựng và các giả định thống kê.
- Báo cáo kết quả mô phỏng lặp lại kiểm chứng xác suất bao phủ (`results/coverage_simulation.csv`) và nêu rõ hoàn cảnh thực tế khiến khoảng tin cậy không còn đáng tin (tiêu chí **T3 Xuất sắc**).

## 8. Hạn chế, dự đoán sai và điều sẽ làm khác
*(Dự kiến: ~1.0 trang — Điều phối: Cả nhóm)*

- Đối chiếu trực tiếp từng mục với tệp `report/du_doan.md` đã khóa từ Tuần 8: chỉ rõ dự đoán nào đúng, **dự đoán nào sai và nguyên nhân số học vì sao sai**.
- Nêu các hạn chế của thiết kế hiện tại và những thay đổi cụ thể nếu thực hiện lại hoặc nếu ngân sách tính toán chỉ còn $1/10$.

---

## Nguồn tham khảo
*(Dẫn chiếu từ `report/references.bib` và các bài giảng học phần — không tính vào giới hạn 12 trang nội dung)*
