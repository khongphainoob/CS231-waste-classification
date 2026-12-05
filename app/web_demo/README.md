# Web demo phân loại rác tại nguồn

Giao diện web chạy trên máy (FastAPI + HTML/JS thuần, không dùng Streamlit, không cần Internet khi chạy).

## Chạy

```
run_demo.bat                      (bấm đúp ở thư mục gốc đồ án)
python app/web_demo/server.py     (hoặc chạy bằng lệnh)
```

Trình duyệt tự mở `http://127.0.0.1:8000`. Nên dùng Chrome hoặc Edge. Dừng bằng `Ctrl+C` trong cửa sổ lệnh.

Tùy chọn:

| Tham số | Ý nghĩa |
| --- | --- |
| `--cnn weights/xxx.pth` | Dùng checkpoint CNN khác (ResNet-18, ResNet-50, MobileNetV4…) |
| `--svm weights/xxx.pkl` | Dùng pipeline SVM khác |
| `--tau-cnn 0.8`, `--tau-svm 0.3` | Ghi đè ngưỡng từ chối |
| `--port 8080`, `--no-browser` | Đổi cổng, không tự mở trình duyệt |

Checkpoint và ngưỡng mặc định nằm trong [`demo_config.json`](demo_config.json).

## Ba cách đưa ảnh vào

1. **Camera trực tiếp** (phím `1`): bật camera, đưa vật vào khung vuông. Nhãn, màu khung và thanh xác suất cập nhật liên tục, có làm mượt qua các khung để không nhảy nhãn.
   - `Space`: chụp và phân tích đầy đủ (cả hai mô hình, Grad-CAM, HOG).
   - `Esc`: chạy tiếp camera.
   - "Lưu vào thư mục demo": lưu ảnh vừa chụp vào `data/demo_images/`.
   - Muốn dùng camera điện thoại thì cài DroidCam hoặc Iriun rồi chọn camera trong ô chọn.
2. **Tải ảnh lên** (phím `2`): kéo thả ảnh vào bất kỳ đâu trên trang, bấm để chọn file, hoặc `Ctrl+V` để dán ảnh.
3. **Thư viện ảnh** (phím `3`):
   - Ảnh demo: ảnh trong `data/demo_images/`, tự làm mới sau vài giây.
   - Tập test: 8 ảnh mỗi lớp.
   - Ngoài phạm vi: pin, giày, quần áo, rác còn lại.

## "Không xác định" là gì?

Mô hình 6 lớp luôn chọn một trong 6 nhãn, kể cả khi camera thấy mặt người hay tờ tiền. Demo dùng xác suất lớn nhất làm độ tin cậy. Nếu độ tin cậy thấp hơn ngưỡng τ, demo trả về **Không xác định** thay vì gợi ý sai thùng.

τ được chọn trên tập validation sao cho vẫn giữ 95% ảnh hợp lệ (`scripts/evaluate_open_set.py`). Ngưỡng của từng mô hình hiện ở thanh trên cùng và trên mỗi thẻ kết quả (vạch đen trên thanh xác suất).
