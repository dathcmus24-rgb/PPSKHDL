"""Kiểm thử họ bài toán P2 Ridge Regression.

Phụ trách: TV2.

Các ca kiểm thử cần viết:
1. Tính xác định dữ liệu `(X, y)` theo hạt giống.
2. Gradient giải tích chuẩn hóa `1/m` khớp sai phân hữu hạn trung tâm; Hessian xác định dương và khớp `L, mu`.
3. Tại nghiệm đối chứng `w*` từ `lstsq` mở rộng: `||grad(w*)||_2` xấp xỉ ngưỡng epsilon máy (`~1e-13`).
"""
