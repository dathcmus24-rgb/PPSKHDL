# Tuyên bố phân công nhiệm vụ — Đề tài B3 (Nhóm 10)

> **Quy định Mục 1.5 & Mục 3.4:** Tối đa **01 trang**, đặt tại `report/phan_cong.md`. Mỗi thành viên chịu trách nhiệm chính ít nhất một phương án số học (chạy, đo, kiểm thử và trả lời bảo vệ), khớp chính xác với tên người phụ trách trong `results/ket_qua.csv` và `README.md`.

## 1. Phân công phương án số học và hạng mục mã nguồn

| Thành viên (Họ tên — MSSV) | Phương án số học chịu trách nhiệm chính | Bài toán & Mô-đun mã nguồn phụ trách | Thí nghiệm chủ trì |
| :--- | :--- | :--- | :--- |
| **TV1:** Nguyễn Quốc Đạt — 24110137 | **1. Hạ gradient bước cố định (GD)**<br>**2. GD + Armijo Backtracking** | `src/problems/quadratic.py`<br>`src/optimizers/gd.py`<br>`src/optimizers/backtracking.py`<br>`tests/test_quadratic.py`, `test_gd.py`, `test_backtracking.py` | `E1` (ngưỡng $2/L$), `E2` (tách $L$ và $\kappa$), `E3` (chi phí Armijo), test bắt lỗi đo cố ý |
| **TV2:** Trần Tấn Đạt — 24110141 | **3. Heavy-ball Momentum (Polyak)** | `src/problems/ridge.py`<br>`src/optimizers/momentum.py`<br>`src/experiments/spectral_analysis.py`, `hb_stability.py`, `complexity.py`<br>`tests/test_ridge.py`, `test_momentum.py` | `E4`–`E7` (miền ổn định Heavy-ball & **Hình kết quả chính**), benchmark độ phức tạp $\ge 4$ kích cỡ |
| **TV3:** Huỳnh Thế Khải — 24110179 | **4. Gia tốc Nesterov hệ số cố định (NAG)** | `src/problems/logistic.py`<br>`src/optimizers/nesterov.py`<br>`src/experiments/nag_stability.py`, `counterexample.py`<br>`tests/test_logistic.py`, `test_nesterov.py` | `E8`–`E9` (miền ổn định NAG), `E10`–`E11` (**Thí nghiệm nghịch**), tổng hợp **Bảng quyết định** ($\ge 4$ dòng) |
| **TV4:** Nguyễn Duy Khánh — 24110183 | **5. Adam** (bước học thích nghi theo tọa độ) | `config.yaml`, `scripts/run_all.py`<br>`src/experiment.py`, `metrics.py`, `stopping.py`, `uncertainty.py`<br>`src/optimizers/adam.py`, `src/experiments/adam_sensitivity.py`, `precision.py`<br>`tests/test_adam.py`, `test_metrics.py`, `test_reproducibility.py` | `E12`–`E15` (độ nhạy Adam), tách 4 nguồn sai số, khoảng tin cậy & mô phỏng độ bao phủ, tái lập toàn hệ thống |

## 2. Phân công viết báo cáo cuối kỳ (8 mục bắt buộc) và trình bày bảo vệ

| Mục trong báo cáo (theo Mục 3.2 Mô tả) | Thành viên viết chính | Thành viên đóng góp & rà soát | Phân bổ bảo vệ (20 phút) |
| :--- | :--- | :--- | :--- |
| **Mục 1.** Bài toán, dữ liệu và sự thật đối chứng | TV1 (điều phối, P1) | TV2 (P2 Ridge), TV3 (P3 Logistic) | **TV1** (phút 00–05): Đối chứng, GD $2/L$, Armijo Backtracking |
| **Mục 2.** Các phương án số học được so sánh | Cả nhóm (mỗi người viết phương án mình) | TV4 chuẩn hóa ký hiệu | **TV2** (phút 05–10): Heavy-ball, Hình kết quả chính, Chi phí log-log |
| **Mục 3.** Độ chính xác: sai số đo được và nguồn gốc | TV1, TV2, TV4 | TV3 đóng góp số liệu NAG & P3 | **TV3** (phút 10–15): Nesterov, Phản ví dụ E10, Bảng quyết định |
| **Mục 4.** Độ phức tạp và chi phí | TV2 | TV3 hỗ trợ chạy, cả nhóm phân tích | **TV4** (phút 15–20): Adam, Tách sai số, Khoảng tin cậy & Kết luận |
| **Mục 5.** Ưu điểm và nhược điểm | Cả nhóm | TV3 & TV4 kiểm tra dẫn chiếu số liệu | *Hỏi đáp (15 phút):* Mỗi thành viên trả lời câu hỏi về phương án mình phụ trách và ít nhất 1 câu về phần của thành viên khác (Mục 6.8). |
| **Mục 6.** Bảng quyết định và thí nghiệm nghịch | TV3 | TV1, TV2, TV4 cung cấp `run_id` | |
| **Mục 7.** Định lượng bất định | TV4 | Cả nhóm kiểm tra giả định thống kê | |
| **Mục 8.** Hạn chế, dự đoán sai và điều sẽ làm khác | Cả nhóm | Đối chiếu trực tiếp với `report/du_doan.md` | |

## 3. Cam kết của nhóm

Chúng tôi xác nhận mọi thành viên đều trực tiếp cài đặt/chạy thí nghiệm, viết kiểm thử và phân tích số liệu cho phần việc được giao; mọi con số trong báo cáo đều được truy xuất tự động từ `results/` qua lệnh `python scripts/run_all.py --config config.yaml`.
