"""Kiểm thử Armijo Backtracking và kiểm thử bắt lỗi đo cố ý (Tiêu chí T1 Xuất sắc).

Phụ trách: TV1 (phối hợp bộ đếm với TV4).

Các ca kiểm thử cần viết:
1. Mọi bước học `alpha_k` được chấp nhận đều thỏa bất đẳng thức giảm đủ Armijo.
2. Số lần gọi `loss` bằng tổng số bước thử Armijo cộng các lần đánh giá đầu vòng.
3. KIỂM THỬ BẮT LỖI ĐO CỐ Ý (yêu cầu mức Xuất sắc của T1, trang 14 Mô tả):
   Giả lập một bộ đếm lỗi (ví dụ bỏ sót không đếm các lần gọi `f` bị từ chối trong vòng lặp co bước
   của Backtracking) và khẳng định hàm kiểm toán bộ đếm phát hiện, ném ngoại lệ chính xác.
"""
