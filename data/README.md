# Ghi chú nguồn gốc và giấy phép dữ liệu (`data/`)

> Tài liệu này đáp ứng yêu cầu tại **Mục 4** (thư mục `data/` chỉ đọc) và **Mục 8 — Danh sách tự kiểm trước khi nộp** (*"`data/` có ghi chú về nguồn gốc, giấy phép của dữ liệu và của mô hình đầu vào"*).

## 1. Nguồn gốc dữ liệu

Đề tài **B3 — Ngưỡng phân kỳ của bước học** sử dụng **100% dữ liệu sinh tổng hợp tất định (deterministic synthetic data)** để kiểm soát chính xác và đo trực tiếp các đặc tính số học của bài toán (hằng số trơn Lipschitz $L$, số điều kiện $\kappa$, cấu trúc phổ Hessian, mức tương quan $\rho$, và tỷ lệ chênh lệch thang đo đặc trưng), đúng theo yêu cầu thiết kế thí nghiệm tại **Mục 5.1** của văn bản Mô tả đồ án.

Ba họ bài toán được sinh hoàn toàn nội bộ bằng `numpy.random.Generator` với hạt giống đọc từ `config.yaml` (`seeds.data_generation`), **không truy cập mạng khi chạy**:

1. **P1 — Hàm bậc hai xác định dương (`src/problems/quadratic.py`)**:
   - Sinh ma trận $A = Q \Lambda Q^\top \succ 0$ với phổ trị riêng $\Lambda$ đặt trước theo thang log từ $\mu = L/\kappa$ đến $L$, nghiệm thật $x^\star$ đặt trước.
2. **P2 — Hồi quy Ridge chuẩn hóa $1/m$ (`src/problems/ridge.py`)**:
   - Sinh ma trận thiết kế $X \in \mathbb{R}^{m \times d}$ từ phân phối chuẩn đa biến có ma trận hiệp phương sai Toeplitz ($\Sigma_{ij} = \rho^{|i-j|}$) nhân với ma trận chéo điều khiển thang đo đặc trưng, cộng nhiễu Gauss tất định vào $y$.
   - Nghiệm đối chứng $w^\star$ tính bằng phân rã QR/SVD (`scipy.linalg.lstsq` / `numpy.linalg.lstsq`) trên hệ bình phương tối tiểu mở rộng.
3. **P3 — Hồi quy Logistic có chính quy hóa $L_2$ chuẩn hóa $1/m$ (`src/problems/logistic.py`)**:
   - Sinh ma trận đặc trưng $X \in \mathbb{R}^{m \times d}$ với thang đo và tương quan điều khiển được tương tự P2; nhãn nhị phân $y_i \in \{0, 1\}$ sinh từ mô hình xác suất logistic tất định theo hạt giống.
   - Nghiệm tham chiếu $w_{\text{ref}}$ giải bằng `scipy.optimize.minimize(method="L-BFGS-B")` hoặc phương pháp Newton với dung sai gradient chặt, kèm chứng chỉ cận sai số lồi mạnh $\|w_{\text{ref}} - w^\star\|_2 \le \|\nabla f(w_{\text{ref}})\|_2 / \lambda$.

## 2. Quy tắc sử dụng thư mục `data/`

- Thư mục `data/` là **chỉ đọc (read-only)** trong suốt quá trình chạy `scripts/run_all.py`.
- Nếu nhóm quyết định xuất sẵn các bộ dữ liệu tĩnh (`.npz` / `.csv`) để phục vụ kiểm thử nhanh hoặc đối chiếu chéo, tập lệnh khởi tạo phải đặt riêng và ghi rõ mã kiểm tra toàn vẹn (SHA-256) tại tệp này. Mọi kết quả sinh ra phải ghi vào `results/`, tuyệt đối không ghi vào `data/`.

## 3. Giấy phép (License)

- Toàn bộ dữ liệu tổng hợp do mã nguồn của Nhóm 10 sinh ra không chứa dữ liệu cá nhân, không phụ thuộc bộ dữ liệu bên thứ ba có bản quyền hạn chế, và được phát hành nội bộ phục vụ học phần *Phương pháp số cho Khoa học Dữ liệu* (Khoa Toán – Tin học, Trường ĐH KHTN, ĐHQG-HCM) theo giấy phép **MIT / CC0-1.0**.
