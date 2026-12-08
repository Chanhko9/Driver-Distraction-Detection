# Driver Distraction Detection

Nguyên mẫu đồ án Machine Learning + Digital Image Processing: nhận diện hành vi dùng điện thoại, phân loại trạng thái mắt và phát hiện khoảng mở miệng ứng viên ngáp. **Đây là nguyên mẫu học thuật ngoại tuyến, không phải hệ thống an toàn đã được kiểm định, không dùng khi lái xe.**

## Cấu trúc repository

```text
notebooks/              7 notebook nghiên cứu đã chuẩn hóa (Step 77)
src/                    Xử lý ảnh, suy luận ảnh, dựng lại demo ngoại tuyến
configs/                Cấu hình đã lưu từ thực nghiệm
results/                Bảng số liệu gốc chọn lọc, không có ảnh/video người tham gia
scripts/                Xuất dữ liệu demo riêng tư từ Colab
tests/                  Kiểm thử mô phỏng
demo.py                 Giao diện dòng lệnh
requirements.txt        Phụ thuộc cho demo, không phải toàn bộ môi trường training
AUDIT_STEP77.md         Lịch sử chuẩn hóa notebook
TEST_STEP78.md          Phạm vi kiểm thử source code
```

## Phương pháp

- Điện thoại: MobileNetV3-Small hai lớp, khởi tạo từ Control E3 rồi fine-tune thêm một epoch với Adaptive Gamma trên kênh L của LAB. Ngưỡng 0.968746, resize 224×224 và chuẩn hóa ImageNet. Demo sử dụng ảnh Original; tùy chọn `--gamma` dùng điều kiện đầu vào của Validation Gamma. Control E4 và CLAHE E4 là đối chứng, không tuyên bố Gamma vượt Control.
- Mắt: MediaPipe trích ROI hai mắt, grayscale ba kênh, resize 96×96, chuẩn hóa ImageNet, MobileNetV3-Small MRL. Cả hai xác suất closed >=0.5; cảnh báo khi chuỗi quan sát liên tục đạt 0.8 s. EAR là đối chứng. `eye` CLI nhận ảnh mắt đã crop, không phải ảnh mặt toàn phần.
- Ngáp: MediaPipe trên ảnh Original; tỷ lệ khoảng cách môi 13–14 / khoảng cách khóe miệng 61–291 (tọa độ pixel), median 7 frame centered, threshold .32, thời lượng tối thiểu 1.2 s, nối khoảng ngắn .35 s. Đây là ứng viên mở miệng, xử lý hồi cứu, không phải ngáp đã xác nhận.
- Tích hợp: Step 72 chạy suy luận điện thoại khoảng 2 FPS; dùng kết quả mắt Step 68 khoảng 10 FPS và ứng viên ngáp Step 72.2 trên video YawDD nữ 2741 frame. CLI replay tái dựng đúng kiểu offline này, không chạy mới MediaPipe/CNN mắt và không nhận video tùy ý.

## Kết quả đã lưu

| Thí nghiệm | Phạm vi | Accuracy | F1 |
|---|---|---:|---:|
| Control E4 | Validation 3439 ảnh, matched recall | 81.59% | 79.76% |
| CLAHE E4 | Validation 3439 ảnh, matched recall | 78.48% | 77.12% |
| Adaptive Gamma E4 + Gamma | Validation 3439 ảnh, matched recall | 81.22% | 79.43% |
| Adaptive Gamma E4 + Original | Paired Validation 3439 ảnh | 81.36% | 79.62% |
| MRL Eye CNN | Holdout Test 12847 ảnh / 5 người | 89.86% | 90.28% |
| Eye CNN | 13 frame YawDD chọn lọc | 100% | 100% |
| EAR | Cùng 13 frame YawDD | 76.92% | 72.73% |
| Phone demo | 12 ảnh, split chưa xác minh | 83.33% | 87.50% |

Bảng gốc ở `results/`. Gamma+Gamma và Gamma+Original là hai điều kiện riêng, không gộp. Các số liệu demo nhỏ không phải kết quả Test độc lập. Chưa xác nhận dương tính cảnh báo nhắm mắt kéo dài trên video hoặc sử dụng điện thoại trong video tích hợp. Không dùng các chỉ số này để suy ra an toàn giao thông.

## 1. Cài môi trường chạy demo

Python 3.11 được đề xuất. Cài FFmpeg có encoder `libx264` và đảm bảo `ffmpeg` nằm trong PATH (cần cho lệnh replay). Ví dụ trong terminal tại thư mục repo:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py --help
python -m unittest discover -s tests -v
```

Nếu sử dụng GPU, cài cặp PyTorch/torchvision tương thích CUDA theo hướng dẫn PyTorch; thêm `--device cuda` khi chạy. Chỉ load checkpoint tin cậy của chính dự án (định dạng PyTorch có thể chứa pickle).

## 2. Chạy demo điện thoại hoặc mắt trên ảnh

Sao chép checkpoint từ Drive vào thư mục `private_demo/Models/` theo đúng cây thư mục (không commit). Đặt ảnh được phép sử dụng vào `data/`.

```bash
python demo.py phone --image data/driver.jpg --checkpoint private_demo/Models/mobilenetv3_adaptive_gamma_epoch4.pth
python demo.py phone --image data/driver.jpg --checkpoint private_demo/Models/mobilenetv3_adaptive_gamma_epoch4.pth --gamma
python demo.py eye --image data/eye_crop.jpg --checkpoint private_demo/Models/MediaPipe_Eye_Yawn/mobilenetv3_mrl_eye_best.pth
```

Lệnh trả JSON điểm softmax, ngưỡng và trạng thái dự đoán. Không coi score là xác suất đã hiệu chuẩn. Lệnh `eye` chỉ phân loại một ROI mắt, không phát cảnh báo thời gian.

## 3. Xem video đã có hoặc tái dựng Step 72

Video thật đã xuất ở Drive:
`Driver Distraction-Detection/Results/MediaPipe_Eye_Yawn/Step72_Integrated_Demo/step72_integrated_demo.mp4`.
Có thể xem trực tiếp hoặc tải video này để nộp riêng theo quy định môn học.

Nếu muốn chạy lại trên máy khác, dùng `scripts/export_private_demo_colab.py` (chạy trong Colab hoặc copy nội dung vào một cell). Script tạo ZIP riêng từ đúng 10 tệp Drive đã có, bao gồm weights, video nguồn, dữ liệu replay và video kết quả cũ. **Không upload ZIP này lên GitHub công khai.** Giải nén vào `private_demo/`, sao cho có `private_demo/Models/` và `private_demo/Results/`.

```bash
python demo.py replay --project private_demo --output outputs/replay
```

Trên Colab có thể trỏ `--project` trực tiếp tới `/content/drive/MyDrive/Driver Distraction-Detection` sau khi mount Drive. CLI yêu cầu cache video bản nữ đúng 2741 frame và các CSV/JSON đã lưu, kiểm tra frame alignment rồi xuất `integrated_demo.mp4`, `frame_timeline.csv`, `phone_scores.csv`, `report.json`. Không cần train lại. Nếu chỉ muốn xem video cũ, không cần cài Python hay chạy lệnh.

## 4. Notebook nghiên cứu

Dùng Colab. Các notebook lưu lịch sử thực nghiệm theo thứ tự, không phải pipeline một nút. Mount Drive tại `/content/drive`, giữ thư mục `MyDrive/Driver Distraction-Detection`. Không dùng Run all nếu đã có kết quả/checkpoint. Notebook 01: môi trường; 02: State Farm; 03: khảo sát MediaPipe; 04: CLAHE; 05: EDA; 06: Adaptive Gamma; 07: MRL, YawDD và tích hợp. Xem `AUDIT_STEP77.md` để biết thay đổi và hạn chế.

## Dữ liệu và quyền sử dụng

Dataset dùng trong nghiên cứu: State Farm Distracted Driver Detection (Kaggle), MRL Eye Dataset, YawDD. Tuân thủ điều kiện sử dụng của từng nguồn; không đưa dữ liệu gốc, ảnh/video người tham gia, model weights hoặc Kaggle token lên repo công khai khi chưa xác định quyền chia sẻ. `KAGGLE_API_TOKEN` được đọc từ Colab Secrets trong notebook, không hard-code. Các file kết quả tổng hợp nhỏ đi kèm là số liệu nghiên cứu đã xuất, không phải dữ liệu huấn luyện.

## Phạm vi kiểm thử

Step 72–75 đã thực hiện trong Colab theo log và minh chứng của dự án. Source CLI Step 78 là bản đóng gói mới, đã thử bằng checkpoint ngẫu nhiên đúng kiến trúc và video mô phỏng; chưa chạy lại với checkpoint thật/dữ liệu thật. Xem `TEST_STEP78.md`. Không tuyên bố CLI đã được kiểm chứng end-to-end trên dữ liệu thật.
