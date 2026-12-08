"""Kiểm thử họ bài toán P1 Quadratic SPD.

Phụ trách: TV1.

Các ca kiểm thử cần viết:
1. Tính xác định theo seed: cùng hạt giống sinh ra cùng ma trận `A`, nghiệm `x*` và điểm đầu `x0`.
2. Phổ trị riêng của `Hessian` khớp chính xác với `L` và `kappa` thiết kế (kiểm bằng `np.linalg.eigvalsh`).
3. Tại `x*`: `loss(x*) == 0` và `||grad(x*)||_2 == 0` tới mức sai số máy; kiểm chứng `grad` bằng sai phân trung tâm.
"""
