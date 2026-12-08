"""Kiểm thử tính tái lập tích hợp hai lần chạy liên tiếp (Mục 5.4 & Tiêu chí T5 Xuất sắc).

Phụ trách: TV4 (TV1 hỗ trợ kiểm thử).

Các ca kiểm thử cần viết:
1. Chạy cùng một cấu hình thu nhỏ hai lần liên tiếp từ `config.yaml`: mọi cột xác định
   (`phuong_an, bai_toan, kich_co, sai_so, ghi_chu`) phải giống hệt nhau giữa hai lần chạy
   (chỉ cho phép sai khác ở `thoi_gian_s` và `bo_nho_byte`).
2. Kiểm tra không có đường dẫn tuyệt đối nào bị ghi cứng trong cấu hình đầu ra.
"""
