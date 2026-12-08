"""Kiểm thử thuật toán Adam full-batch.

Phụ trách: TV4.

Các ca kiểm thử cần viết:
1. Đối chiếu chính xác bước đầu tiên tính tay trên `f = 0.5*x_1^2 + 2.5*x_2^2, x0 = (5, 1), alpha = 0.1`
   cho `x1 ≈ (4.9, 0.9)` nhờ hiệu chỉnh độ chệch (Slide Bài 7, trang 24).
2. Khi gradient bằng `0` và mômen khởi tạo bằng `0`, điểm lặp giữ nguyên không đổi và không chia cho `0`.
3. Tính bất biến xấp xỉ với phép nhân dương hàm mục tiêu `c * f(x)` khi `epsilon` rất nhỏ.
"""
