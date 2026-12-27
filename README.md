# Đồ án cuối kỳ: Ngưỡng phân kỳ của bước học (Mã đề tài: B3 — Nhóm 10)

Học phần: **Phương pháp số cho Khoa học Dữ liệu**  
Khoa Toán — Tin học, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM
---

## 1. Mã đề tài & Mục tiêu

- **Mã đề tài:** `B3` (*Hướng B — Thuật toán tối ưu hàm mất mát*)
- **Tên đề tài:** Ngưỡng phân kỳ của bước học: tính ổn định, tốc độ hội tụ và chi phí tính toán trong các thuật toán tối ưu (*Trọng tâm nâng cao: miền ổn định thực nghiệm và lý thuyết của Heavy-ball Momentum*).
- **Nguyên tắc nền (Mục 1.2):** Cố định 3 họ bài toán/dữ liệu (`P1 Quadratic`, `P2 Ridge`, `P3 Logistic`); biến độc lập là lựa chọn số học (bước học $\alpha$, hệ số quán tính $\beta$, quy tắc dò đường Armijo, và cơ chế bước học thích nghi theo tọa độ).
---
## 2. Thành viên và phương án phụ trách

| Ký hiệu | Họ và tên (MSSV) | Phương án số học chịu trách nhiệm chính | Hạng mục hệ thống / bài toán phụ trách |
| :--- | :--- | :--- | :--- |
| **TV1** | Nguyễn Quốc Đạt - 24110137 | **GD bước cố định** & **GD + Armijo Backtracking** | Bài toán `P1 Quadratic`, đối chứng ngưỡng $2/L$, test bắt lỗi đo cố ý |
| **TV2** | Trần Tấn Đạt - 24110141 | **Heavy-ball Momentum** | Bài toán `P2 Ridge`, phân tích bán kính phổ, bản đồ miền ổn định (kết quả chính), benchmark độ phức tạp |
| **TV3** | Huỳnh Thế Khải - 24110179 | **Nesterov Accelerated Gradient (NAG)** | Bài toán `P3 Logistic`, thí nghiệm nghịch `E10`, tổng hợp bảng quyết định ($\ge 4$ dòng) |
| **TV4** | Nguyễn Duy Khánh - 24110183 | **Adam** (đại diện bước học thích nghi) | Hệ thống `config.yaml` / `runner` / `metrics` / `stopping`, tách nguồn sai số, khoảng tin cậy & tái lập |

---

## 3. Cách cài đặt

Yêu cầu Python $\ge 3.12$ (khuyến nghị dùng Python 3.13 vì đã kiểm chứng đầy đủ trên Python 3.13.7; `numpy==2.5.1` và `scipy==1.18.1` yêu cầu Python $\ge 3.12$). Từ thư mục gốc `doan-B3-Nhom10/`, tạo môi trường ảo `venv`, kích hoạt và cài đặt đúng các gói trong `requirements.txt`:

```bash
# Tạo môi trường ảo
python -m venv .venv

# Kích hoạt trên Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Hoặc kích hoạt trên Linux / macOS
# source .venv/bin/activate

# Cài đặt thư viện
python -m pip install -r requirements.txt
```

---

## 4. Cách chạy lại toàn bộ và kiểm thử

Từ thư mục gốc `doan-B3-Nhom10/`:

```bash
# 1. Sinh lại toàn bộ thư mục results/ từ đầu (dưới 15 phút trên CPU, không dùng mạng)
python scripts/run_all.py --config config.yaml

# 2. Chạy bộ kiểm thử tự động (dưới 3 phút, không có lỗi)
pytest -q
```

**Chạy lại bằng Sổ tay Jupyter (`Nhom10_DoAn.ipynb`):**
- Mở `Nhom10_DoAn.ipynb` tại thư mục gốc `doan-B3-Nhom10/`, chọn kernel môi trường đã cài `requirements.txt`, rồi chọn **Restart Kernel and Run All**.
- **Phân biệt với `scripts/run_all.py`:** `scripts/run_all.py` tái lập bộ số liệu báo cáo đầy đủ trong `results/` (`10.455` dòng, `42` tệp). `Nhom10_DoAn.ipynb` chạy lại độc lập từ đầu đến cuối trong thư mục tạm (không làm thay đổi `results/`), dùng cùng mã nguồn và hạt giống cố định từ `config.yaml` với lưới tham số rút gọn được liệt kê tường minh ở Ô 3 (`3.880` dòng, dưới 15 phút).

---

## 5. Thời gian chạy đã đo

- **Cấu hình máy đo (mốc chung toàn nhóm):** `AMD Ryzen 7 8845HS, 32 GB RAM (31.3 GB khả dụng), Microsoft Windows 11 Home, Python 3.13.7, blas_threads=1`
- **Thời gian chạy `python scripts/run_all.py --config config.yaml`:** `6 phút 38.5 giây (398.52 s)` — sinh đồng bộ `42` tệp kết quả (`28` tệp `.csv` với `10.455` dòng trong `results/ket_qua.csv`, `4.964` dòng trong `results/confidence_intervals.csv`, và `14` đồ thị `.png` trong `results/figures/`), đạt yêu cầu `< 15 phút` CPU.
- **Thời gian chạy `pytest -q`:** `29.77 giây` (`318 passed`, `0` lỗi; đạt yêu cầu `< 3 phút`).
- **Thời gian chạy `Nhom10_DoAn.ipynb` (Restart Kernel and Run All, lưới rút gọn):** `2 phút 58.6 giây (178.61 s)` *(kiểm thử trên Windows AMD64, Python 3.12.10, `blas_threads=1`; đạt yêu cầu `< 15 phút`)*.
- **Kiểm chứng tái lập:** 2 lần chạy độc lập `run_all.py` khớp tuyệt đối `10.455/10.455` dòng trên mọi cột xác định (`assert_reproducible` đạt).

---

## 6. Thư viện và phiên bản dùng cho phần thuật toán (Mục 5.1 & 5.6)

- `numpy==2.5.1`: đại số tuyến tính, sinh dữ liệu tất định (`np.random.default_rng`), phân rã trị riêng (`np.linalg.eigvalsh`).
- `scipy==1.18.1`: nghiệm đối chứng bình phương tối tiểu mở rộng (`scipy.linalg.lstsq`) cho `P2 Ridge` và nghiệm tham chiếu `L-BFGS-B` (`scipy.optimize.minimize`) cho `P3 Logistic`.
- `matplotlib==3.11.2`: xuất đồ thị `.png` vào `results/figures/`.
- `pandas==3.1.1`: hiển thị và tổng hợp bảng số liệu trong sổ tay `Nhom10_DoAn.ipynb`.
- `PyYAML==6.0.2`: đọc tham số từ `config.yaml`.
- `threadpoolctl==3.8.0`: cố định 1 luồng BLAS (`limits=1`) trong kernel Jupyter khi chạy `Nhom10_DoAn.ipynb`.
- `ipykernel==7.4.0`: nhân thực thi Jupyter cho sổ tay `Nhom10_DoAn.ipynb`.
- `pytest==8.3.4`: kiểm thử tính xác định, sai số, tính chất toán học và phát hiện lỗi đo.
- *Nguồn cài đặt 5 phương án tối ưu:* cài đặt tường minh trong `src/optimizers/` bám sát công thức Bài 6 & Bài 7 để kiểm soát chính xác bộ đếm lần gọi $f$, $\nabla f$ và trạng thái hội tụ/phân kỳ.

---

## 7. Kết quả chính và cấu trúc bảng kết quả

- **Bảng số liệu trung tâm:** `results/ket_qua.csv` gồm **đúng 7 cột bắt buộc** (`phuong_an, bai_toan, kich_co, sai_so, thoi_gian_s, bo_nho_byte, ghi_chu`). Hai lần chạy cùng `config.yaml` cho kết quả giống hệt nhau ở mọi cột xác định (trừ `thoi_gian_s` và `bo_nho_byte` do biến động hệ điều hành/bộ lập lịch CPU).
- **Kết quả chính duy nhất được chỉ định trong báo cáo:** Hình `results/figures/main_stability_result.png` — *Bản đồ miền ổn định thực nghiệm và lý thuyết của Heavy-ball Momentum trên mặt phẳng $(\alpha L, \beta)$ đối chiếu biên GD và Nesterov ở nhiều mức $\kappa$*.

---

## 8. Hạn chế đã biết

- **Cỡ mẫu hạt giống khởi tạo nhỏ (`n = 5` seed trên cùng dữ liệu tổng hợp):** khoảng tin cậy Student và bootstrap có thể rộng hoặc giảm độ bao phủ khi phân phối lệch mạnh/có ngoại lai (được kiểm chứng định lượng trong `results/coverage_simulation.csv`).
- **Độ phân giải lưới quét và giới hạn vòng lặp (`K_max = 2000`, mở rộng `4000`):** các cấu hình sát biên ổn định hoặc có số điều kiện rất lớn ($\kappa \ge 10^3$) có thể dừng ở trạng thái `contracting`/`unresolved` thay vì hội tụ hoàn toàn; nửa độ rộng khoảng ngưỡng (`half_width`) phản ánh độ phân giải lưới chứ không phải khoảng tin cậy thống kê.
- **Giới hạn của hằng số Lipschitz toàn cục trên bài toán phi tuyến (`P3 Logistic`):** độ cong thực tế biến thiên theo $w$ ($L_{\text{local}} < L_{\text{global}}$), nên biên bậc hai theo $L_{\text{global}}$ chỉ là mốc bảo thủ; ngoài ra `LogisticProblem` hiện cài đặt cố định ở `float64`.
- **Chi phí cố định ở kích cỡ dữ liệu nhỏ (benchmark T4):** độ dốc `log-log` thời gian thực nghiệm theo $N = md$ ($p_{md} \approx 0.23\text{–}0.28$) thấp hơn bậc tiệm cận lý thuyết $1.0$ do chi phí cố định mỗi vòng lặp Python/NumPy chi phối ở các kích cỡ nhỏ `(256, 16)`–`(2048, 128)`.
- **Phạm vi tinh gọn của thí nghiệm Adam (`TV4`):** quy trình chính tập trung vào độ nhạy bước học (`E12`), đối chứng 5 thuật toán (`E15`), tách nguồn sai số (`float32`/`float64` & `Decimal`) và định lượng bất định; phần khảo sát mở rộng theo $\varepsilon$ và xoay hệ trục (`E13–E14` ghi trong `report/du_doan.md`) được tinh gọn khỏi `run_all.py` để đảm bảo ngân sách chạy toàn hệ thống và được giải trình trung thực trong báo cáo cuối kỳ.

---

## 9. Quy ước làm việc nhóm trên GitHub

1. **Không sửa tay bất kỳ tệp nào trong `results/`**; mọi bảng `.csv` và hình `.png` phải do mã nguồn sinh ra từ `config.yaml`.
2. **Không khóa cứng tham số/seed trong `src/`** và **không dùng đường dẫn tuyệt đối**.
3. **Khóa tệp `report/du_doan.md`** ngay sau mốc nộp Tuần 8 (không chỉnh sửa lại để khớp số liệu sau khi chạy).
4. Mỗi thành viên làm việc trên nhánh riêng (`feat/tv1-gd-armijo`, `feat/tv2-momentum`, `tv3-khai`, `feat/tv4-runner-adam`) và chạy `pytest -q` trước khi mở Pull Request.
