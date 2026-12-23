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
| **TV1** | `[Nguyễn Quốc Đạt - 24110137]` | **GD bước cố định** & **GD + Armijo Backtracking** | Bài toán `P1 Quadratic`, đối chứng ngưỡng $2/L$, test bắt lỗi đo cố ý |
| **TV2** | `[Trần Tấn Đạt - 24110141]` | **Heavy-ball Momentum** | Bài toán `P2 Ridge`, phân tích bán kính phổ, bản đồ miền ổn định (kết quả chính), benchmark độ phức tạp |
| **TV3** | `[Huỳnh Thế Khải - 24110179]` | **Nesterov Accelerated Gradient (NAG)** | Bài toán `P3 Logistic`, thí nghiệm nghịch `E10`, tổng hợp bảng quyết định ($\ge 4$ dòng) |
| **TV4** | `[Nguyễn Duy Khánh - 24110183]` | **Adam** (đại diện bước học thích nghi) | Hệ thống `config.yaml` / `runner` / `metrics` / `stopping`, tách nguồn sai số, khoảng tin cậy & tái lập |

---

## 3. Cách cài đặt

Yêu cầu Python $\ge 3.11$. Từ thư mục gốc `doan-B3-Nhom4/`, tạo môi trường ảo (khuyến nghị đặt ngoài thư mục nén khi nộp) và cài đặt đúng các gói trong `requirements.txt`:

```bash
pip install -r requirements.txt
```

---

## 4. Cách chạy lại toàn bộ và kiểm thử

Từ thư mục gốc `doan-B3-Nhom4/`:

```bash
# 1. Sinh lại toàn bộ thư mục results/ từ đầu (dưới 15 phút trên CPU, không dùng mạng)
python scripts/run_all.py --config config.yaml

# 2. Chạy bộ kiểm thử tự động (dưới 3 phút, không có lỗi)
pytest -q
```

Nếu có các thí nghiệm quét lưới siêu mịn hoặc mở rộng (`P2`) vượt ngân sách 15 phút CPU, nhóm tách riêng vào:

```bash
python scripts/run_extended.py --config config.yaml
```

---

## 5. Thời gian chạy đã đo

> *Điền số đo thực tế trên CPU trước khi nộp (Mục 5.2 & 5.6):*

- Cấu hình máy đo: `[Điền CPU, RAM, OS, blas_threads=1]`
- Thời gian chạy `python scripts/run_all.py --config config.yaml`: `[... phút ... giây]` *(yêu cầu: < 15 phút)*
- Thời gian chạy `pytest -q`: `[... giây]` *(yêu cầu: < 3 phút)*
- Thời gian chạy `scripts/run_extended.py` (nếu có): `[... phút ... giây]`

---

## 6. Thư viện và phiên bản dùng cho phần thuật toán (Mục 5.1 & 5.6)

- `numpy==2.5.1`: đại số tuyến tính, sinh dữ liệu tất định (`np.random.default_rng`), phân rã trị riêng (`np.linalg.eigvalsh`).
- `scipy==1.18.1`: nghiệm đối chứng bình phương tối tiểu mở rộng (`scipy.linalg.lstsq`) cho `P2 Ridge` và nghiệm tham chiếu `L-BFGS-B` (`scipy.optimize.minimize`) cho `P3 Logistic`.
- `matplotlib==3.11.2`: xuất đồ thị `.png` vào `results/figures/`.
- `PyYAML==6.0.2`: đọc tham số từ `config.yaml`.
- `pytest==8.3.4`: kiểm thử tính xác định, sai số, tính chất toán học và phát hiện lỗi đo.
- *Nguồn cài đặt 5 phương án tối ưu:* cài đặt tường minh trong `src/optimizers/` bám sát công thức Bài 6 & Bài 7 để kiểm soát chính xác bộ đếm lần gọi $f$, $\nabla f$ và trạng thái hội tụ/phân kỳ.

---

## 7. Kết quả chính và cấu trúc bảng kết quả

- **Bảng số liệu trung tâm:** `results/ket_qua.csv` gồm **đúng 7 cột bắt buộc** (`phuong_an, bai_toan, kich_co, sai_so, thoi_gian_s, bo_nho_byte, ghi_chu`). Hai lần chạy cùng `config.yaml` cho kết quả giống hệt nhau ở mọi cột xác định (trừ `thoi_gian_s` và `bo_nho_byte` do biến động hệ điều hành/bộ lập lịch CPU).
- **Kết quả chính duy nhất được chỉ định trong báo cáo:** Hình `results/figures/main_stability_result.png` — *Bản đồ miền ổn định thực nghiệm và lý thuyết của Heavy-ball Momentum trên mặt phẳng $(\alpha L, \beta)$ đối chiếu biên GD và Nesterov ở nhiều mức $\kappa$*.

---

## 8. Hạn chế đã biết

> *Cập nhật sau khi hoàn thành thực nghiệm (Mục 5.6 & Mục 8 báo cáo):*

- `[Ghi rõ giới hạn kích thước mẫu n=5 seed khi ước lượng khoảng tin cậy, độ phân giải hữu hạn của lưới quét ngưỡng bước học, và sự khác biệt giữa hằng số L toàn cục với độ cong Hessian cục bộ trên bài toán phi tuyến Logistic P3.]`

---

## 9. Quy ước làm việc nhóm trên GitHub

> Mở tệp `report/B3_Lo_trinh_va_phan_cong_nhom_4.html` trực tiếp bằng trình duyệt để xem chi tiết nhiệm vụ 6 giai đoạn của từng thành viên (`TV1`–`TV4`), giao thức thực nghiệm E1–E15 và checklist nghiệm thu 19 mục.

1. **Không sửa tay bất kỳ tệp nào trong `results/`**; mọi bảng `.csv` và hình `.png` phải do mã nguồn sinh ra từ `config.yaml`.
2. **Không khóa cứng tham số/seed trong `src/`** và **không dùng đường dẫn tuyệt đối**.
3. **Khóa tệp `report/du_doan.md`** ngay sau mốc nộp Tuần 8 (không chỉnh sửa lại để khớp số liệu sau khi chạy).
4. Mỗi thành viên làm việc trên nhánh riêng (`feat/tv1-gd`, `feat/tv2-momentum`, `feat/tv3-nesterov`, `feat/tv4-runner-adam`) và chạy `pytest -q` trước khi mở Pull Request.
