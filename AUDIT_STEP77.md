# STEP 77 — Rà soát notebook

## Kiểm kê

| Notebook | Cell gốc | Cell code sau chuẩn hóa | Cell có output lỗi cũ | Cell sửa code | Cell bỏ trùng |
|---|---:|---:|---:|---:|---:|
| 01 | 8 | 8 | 0 | 0 | 0 |
| 02 | 98 | 98 | 2 | 1 | 0 |
| 03 | 9 | 9 | 0 | 0 | 0 |
| 04 | 40 | 40 | 1 | 0 | 0 |
| 05 | 20 | 20 | 0 | 0 | 0 |
| 06 | 16 | 16 | 0 | 0 | 0 |
| 07 | 38 | 37 | 1 | 1 | 1 |

Tổng 229 cell code gốc, 228 sau chuẩn hóa. Cell mount Drive trùng ở notebook 04 (1 và 20) được giữ vì có thể phục vụ kết nối lại. Notebook 05 bỏ đuôi .ipynb thừa. Tất cả notebook được kiểm tra schema nbformat, cú pháp từng cell code qua IPython input transformer; không thực thi training/inference. Output lỗi cũ được ghi chú, không đưa vào notebook clean. Không thay đổi các checkpoint hoặc dữ liệu gốc. Không tìm thấy chuỗi khớp mẫu token phổ biến trong kiểm tra tĩnh giới hạn; cần kiểm tra lại trước khi public.

## Thay đổi code
- Notebook 02, cell gốc 70: Sửa assertion số tham số theo cell 71.
- Notebook 07, cell gốc 22: Sửa lệnh Kaggle CLI; giữ nguyên phần còn lại.
- Notebook 07, cell gốc 32: Bỏ cell tích hợp trùng nguyên văn cell 31.

## Thông số xác minh từ code
- Điện thoại (06, cell 1, 2, 8, 10): MobileNetV3-Small, 2 lớp; bắt đầu từ Control E3, mở block 10–12 và classifier, AdamW LR backbone 1e-5, classifier 1e-4, weight decay 1e-4; batch 32, seed 42. E4 là epoch tiếp theo, không phải 4 epoch Adaptive Gamma riêng. BatchNorm backbone ở eval khi fine-tune. Train augmentation cuối cùng: Resize 224x224, RandomRotation 5°, ColorJitter brightness/contrast 0.15, saturation 0.10, ToTensor, Normalize ImageNet. Validation không augmentation ngẫu nhiên nhưng Dataset Gamma vẫn áp dụng Gamma thích nghi.
- Gamma (06 cell 2 và eda_adaptive_gamma_v1_config.json): kênh L trong LAB, dark = % L<40, bright = % L>215. Điều kiện mean L<88.5432438151 AND dark>40.421875% AND bright<=18.3385416667%. Nếu không thỏa: gamma=1; nếu thỏa và dark>59.311767578125%: gamma=.70; còn lại gamma=.85. Ngưỡng lấy từ Train 15.899 ảnh. LUT trên kênh L, giữ a,b trước chuyển về RGB.
- Điện thoại Validation: 3439 ảnh. Matched recall: Control E4 F1 79.756956%, CLAHE E4 F1 77.1181%, Gamma E4 + Gamma F1 79.426752%, threshold 0.968746. Gamma E4 + Original tại paired comparison: TP=1252 TN=1546 FP=508 FN=133 (F1 khoảng 79.62%); đây là điều kiện phù hợp với suy luận không Gamma của demo. Không gộp hai điều kiện. Không tuyên bố Gamma vượt Control.
- Mắt (07 cell 17–18): SIZE 96, grayscale 3 kênh, Normalize ImageNet, seed 42, batch train 64 / val-test 128, 3 epoch dự kiến, E1 head LR 3e-4, E2–E3 backbone 1e-5 / head 1e-4, AdamW weight decay 1e-4. Train rotation 5°, ColorJitter brightness/contrast .10. Best E2, test 12847 ảnh 5 người, ACC 89.8576%, F1 closed 90.2841%.
- Ngáp (07 cell 13–15, 30–31): so sánh Original/CLAHE/Gamma, CLAHE LAB L clipLimit 2.0, tiles 8x8; chọn Original. Mouth ratio ngưỡng .32, min 1.2 s, gap .35 s. Replay khôi phục Step 52 sử dụng median 7 frame, centered, ngoại tuyến.

## Phạm vi
Giữ nguyên nghiên cứu và thứ tự cell thay vì tự tái cấu trúc thành pipeline chạy mới. Notebook 07 thiếu cell Step 76 audit gốc, cell 76.1 phụ thuộc runtime history; đã đánh dấu. Step 72 là replay ngoại tuyến; chưa có xác nhận độc lập nhắm mắt dài dương tính; điện thoại demo dương tính chỉ trên ảnh. Không gộp các kết quả pilot với Holdout Test.
