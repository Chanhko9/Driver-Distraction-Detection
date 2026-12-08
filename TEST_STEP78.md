# Step 78 – Kiểm thử đóng gói

Kiểm thử trong môi trường CPU: Python 3.11/3.12 (xem phiên bản thực tế dưới đây), torch 2.10.0+cpu, torchvision 0.25.0+cpu, OpenCV 4.13.0, NumPy 2.3.5, pandas 2.2.3, Pillow 12.3.0. Requirements cho phép khoảng phiên bản tương thích, không khẳng định đã kiểm thử mọi tổ hợp.

- `test_checkpoint`: save/load checkpoint ngẫu nhiên MobileNetV3-Small 2 lớp, chạy suy luận ảnh điện thoại và ROI mắt: PASS.
- `test_gamma`: ảnh tối chọn gamma .7, ảnh sáng giữ nguyên, CLAHE giữ kích thước: PASS.
- `test_sync`: giữ mẫu gần nhất, trạng thái UNKNOWN khi mouth ratio thiếu: PASS.
- `test_render`: render video 6 frame 640×480 thành H.264, đọc lại đủ 6 frame 1020×480: PASS.

Các kiểm thử không sử dụng weights thật hay video YawDD thật. Chưa kiểm thử toàn bộ `replay` trên máy mới, chưa thực thi script xuất ZIP riêng tư trong Colab. Không có phát hiện nào về Accuracy mới.
Python 3.13.5
