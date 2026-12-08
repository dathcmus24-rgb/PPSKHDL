"""Kiểm thử thuật toán Nesterov Accelerated Gradient (NAG) hệ số cố định.

Phụ trách: TV3.

Các ca kiểm thử cần viết:
1. Khi `beta = 0.0`, quỹ đạo NAG trùng khít với GD bước cố định.
2. Đối chiếu bước tính tay và kiểm chứng trên ví dụ thung lũng hẹp `diag(1, 100)` (Slide Bài 6, trang 27).
3. Kiểm chứng phản ví dụ E10 (`L = 10, beta = 0.9, alpha = 0.16`): NAG phân kỳ trong khi GD và HB hội tụ.
"""
