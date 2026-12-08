"""Kiểm thử họ bài toán P3 Logistic Regression L2.

Phụ trách: TV3.

Các ca kiểm thử cần viết:
1. Tính ổn định số học: `loss(w)` và `grad(w)` không sinh `NaN` hoặc `Inf` khi logit `|z|` rất lớn (ví dụ `+-500`).
2. Gradient và Hessian giải tích chuẩn hóa `1/m` khớp sai phân hữu hạn trung tâm.
3. Nghiệm tham chiếu `w_ref` có chuẩn gradient rất nhỏ và thỏa mãn chứng chỉ cận sai số lồi mạnh.
"""
