# Ghi chép lý thuyết GĐ1 — Adam, Sai số số học & Định lượng bất định

- **Phụ trách:** TV4
- **Tài liệu đối chiếu:** Slide Bài 1, 2, 5, 6, 7 (`Bai07_Toi_uu_so_2.pdf` trang 23–26); Kingma & Ba (2015); Reddi et al. (2018); Cohen et al. (2022).

## 1. Cơ chế bước học thích nghi theo tọa độ và lý do chọn Adam đại diện nhóm thích nghi
- `[TV4 trình bày công thức m_t, v_t, hiệu chỉnh độ chệch 1 - beta^t, và giải thích vì sao Adam là đại diện tổng quát nhất trong Bài 7 (tích hợp chuẩn hóa trung bình trượt bình phương gradient kiểu RMSProp với mômen bậc nhất)]`

## 2. Vì sao ngưỡng $2/L$ cổ điển không áp dụng trực tiếp cho Adam?
- `[TV4 phân tích tính bất biến theo thang đo hàm mục tiêu (khi bỏ qua epsilon), vai trò của hằng số mẫu số epsilon khi gradient tiến về 0, hiện tượng dao động quanh cực tiểu và sự phụ thuộc vào hệ trục tọa độ khi Hessian bị xoay chéo]`

## 3. Khung tách nguồn sai số và dựng khoảng tin cậy khi số hạt giống $n \ge 5$
- `[TV4 nêu công thức tách 4 nguồn sai số (tối ưu, dấu chấm động float32/float64, độ phân giải lưới ngưỡng, sai số nghiệm tham chiếu P3 <= ||grad||/lambda) và phương pháp dựng khoảng tin cậy kèm giả định thống kê]`
