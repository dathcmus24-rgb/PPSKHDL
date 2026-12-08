"""Hệ thống điều phối thực nghiệm dùng chung (Runner).

Phụ trách chính: TV4 (Giai đoạn 2 — Làm sớm trong Tuần 8–9 để bàn giao cho TV1–TV3).

Nhiệm vụ cần cài đặt:
1. Đọc cấu hình từ `config.yaml` (đường dẫn tương đối từ thư mục gốc dự án) và cố định
   số luồng BLAS (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`) theo `runtime.blas_threads`.
2. Chuẩn hóa hàm điểm vào:
       result = run_experiment(problem, optimizer, x0, config)
   Trả về cấu trúc dữ liệu thống nhất gồm:
   - `x_final`, `loss_final`, `solution_error`, `objective_gap`, `gradient_norm`
   - `iterations`, `function_calls`, `gradient_calls`
   - `elapsed_time`, `memory_bytes` (tách phép đo thời gian và bộ nhớ đỉnh `tracemalloc`)
   - `status`, `history`, `run_id`, `seed`, `owner`
3. Cung cấp hàm xuất bảng kết quả chính `results/ket_qua.csv` đảm bảo ĐÚNG VÀ CHỈ ĐÚNG 7 cột
   bắt buộc theo Mục 5.3 & 6.7:
       phuong_an, bai_toan, kich_co, sai_so, thoi_gian_s, bo_nho_byte, ghi_chu
   Trong đó `ghi_chu` lưu chuỗi khóa-giá trị có tên người phụ trách khớp `report/phan_cong.md`
   (ví dụ: `owner=...;seed=11;iters=142;status=converged;run_id=...`).
"""
