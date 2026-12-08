"""Bộ đo sai số, bộ đếm lời gọi hàm/gradient và kiểm tra tính hợp lệ của bảng số liệu.

Phụ trách chính: TV4 (Giai đoạn 2).

Nhiệm vụ cần cài đặt:
1. Bộ bọc (wrapper) hoặc bộ đếm chính xác số lần gọi `problem.loss(x)` và `problem.grad(x)`
   (đếm cả gradient phục vụ kiểm tra tiêu chuẩn dừng và loss phục vụ dò đường Armijo).
2. Các hàm đo sai số chuẩn hóa:
   - Sai số nghiệm: `||x_k - x_ref||_2` ( và sai số tương đối khi `||x_ref||_2 > 0`).
   - Độ lệch giá trị hàm (objective gap): `f(x_k) - f(x_ref)`.
   - Chuẩn Euclid của gradient: `||grad f(x_k)||_2`.
3. Hàm kiểm tra schema `results/ket_qua.csv` (đúng 7 cột bắt buộc, không NaN bất hợp lệ).
"""
