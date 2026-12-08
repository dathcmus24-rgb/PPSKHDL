"""Điểm vào duy nhất tái sinh toàn bộ kết quả cốt lõi của đồ án (Mục 5.2 & 6.7).

Phụ trách tích hợp: TV4 (phối hợp cùng TV1, TV2, TV3).

Cách gọi bắt buộc từ thư mục gốc dự án:
    python scripts/run_all.py --config config.yaml

Yêu cầu bắt buộc trước khi nộp:
1. Đọc tham số dòng lệnh `--config` (mặc định `config.yaml`), chỉ dùng đường dẫn tương đối,
   không truy cập mạng, hoàn thành DƯỚI 15 PHÚT trên CPU máy phòng thực hành.
2. Sinh lại từ đầu toàn bộ thư mục `results/`, bao gồm:
   - `results/ket_qua.csv` (đúng 7 cột bắt buộc:
     `phuong_an,bai_toan,kich_co,sai_so,thoi_gian_s,bo_nho_byte,ghi_chu`)
   - Các bảng CSV chuyên đề và toàn bộ hình `.png` trích dẫn trong báo cáo
     (đặc biệt hình kết quả chính `results/figures/main_stability_result.png`).
3. Đảm bảo tính tất định: hai lần chạy liên tiếp cùng `config.yaml` cho `results/ket_qua.csv`
   giống hệt nhau ở mọi cột trừ `thoi_gian_s` và `bo_nho_byte`.
"""
