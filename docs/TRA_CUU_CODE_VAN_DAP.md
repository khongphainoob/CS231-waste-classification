# Bảng Tra Cứu Nhanh Mã Nguồn Khi Vấn Đáp (CS231 - UIT)

Tài liệu này giúp bạn mở đúng file và đúng hàm trong 2 giây khi Giảng viên hỏi chi tiết cài đặt.

---

## 1. Kiến trúc chung & Đảm bảo công bằng (2 thành viên)

| Câu hỏi của thầy / cô | File cần mở | Hàm / Lớp cần chỉ |
| :--- | :--- | :--- |
| Làm sao 2 nhánh ghép chung vào demo & benchmark không lỗi? | `src/base_predictor.py` | `BasePredictor.predict(image_rgb_224, with_explanation=True)` quy định dictionary đầu ra chuẩn 8 trường. |
| Quy đổi 6 lớp sang thùng rác Việt Nam ở đâu? | `src/base_predictor.py` & `configs/config.yaml` | `BIN_MAPPING` và `BasePredictor.get_action_bin()`. |
| Đọc/ghi ảnh đường dẫn tiếng Việt trên Windows thế nào? | `src/utils.py` | `read_image_bgr()` / `read_image_rgb()` dùng `np.fromfile` + `cv2.imdecode` thay cho `cv2.imread`. |
| Chia dữ liệu train/val/test thế nào để 2 bạn dùng chung? | `data/download_and_split.py` | `process_and_split()` gom 12 lớp Kaggle về 6 lớp, sắp xếp rồi shuffle cố định theo `seed=42`. |
| Kiểm tra rò rỉ dữ liệu (data leakage) giữa train/val/test? | `src/member2_deeplearning/audit_data.py` | `audit_dataset()` băm SHA-256 từng file ảnh, báo lỗi ngay nếu trùng byte chéo giữa các tập. |

---

## 2. Nhánh 1 — Thị giác cổ điển & Học máy (`src/member1_classical/`)

| Câu hỏi của thầy / cô | File cần mở | Hàm / Bước cần chỉ |
| :--- | :--- | :--- |
| Tiền xử lý & 3 đặc trưng (HSV, LBP, HOG) code ở đâu? | `src/member1_classical/feature_extractor.py` | `WasteFeatureExtractor`: `preprocess()` (B1) → `color_histogram()` 512d (B2) → `lbp_histogram()` 26d (B3) → `hog_features()` 1764d (B4) → `extract()` 2302d (B5). |
| Vẽ nét vàng HOG đè lên ảnh như thế nào? | `src/member1_classical/feature_extractor.py` | `hog_overlay(image_rgb, hog_img)`. |
| Chuẩn hóa, nén PCA & chọn siêu tham số `(C, gamma)` ở đâu? | `src/member1_classical/train_ml.py` | `build_pipeline()` (`StandardScaler` → `PCA(0.95)` → `SVC`/`XGBClassifier`); `tune_svm()` thử 12 cặp trên **Val** (tuyệt đối không dùng Test). |
| Thí nghiệm bỏ bớt từng đặc trưng (Ablation) ở đâu? | `src/member1_classical/ablation.py` | `COMBOS` thử 7 tổ hợp HSV / LBP / HOG và xuất `results/member1/ablation.csv`. |
| Code suy luận của TV1 (kế thừa `BasePredictor`)? | `src/member1_classical/predictor_ml.py` | `ClassicalPredictor.predict()` (tách riêng `latency_ms` phân loại và `explanation_latency_ms` vẽ HOG). |

---

## 3. Nhánh 2 — Mạng tích chập sâu CNN & Grad-CAM (`src/member2_deeplearning/`)

| Câu hỏi của thầy / cô | File cần mở | Hàm / Bước cần chỉ |
| :--- | :--- | :--- |
| Data Augmentation & chuẩn hóa ImageNet code ở đâu? | `src/member2_deeplearning/dataset_aug.py` | `SimpleTransform.__call__()` (B1 resize → B2 lật/xoay ±15°/đổi sáng chỉ khi train → B3 chuẩn hóa `IMAGENET_MEAN`/`STD`). |
| Định nghĩa 3 kiến trúc CNN (`light_cnn`, `resnet18`, `mobilenetv4`)? | `src/member2_deeplearning/model_factory.py` | `LightWasteCNN` và `build_model()`. Không fallback sang model khác khi lỗi. |
| Đóng băng backbone khi warm-up (`freeze_epochs`) ở đâu? | `src/member2_deeplearning/model_factory.py` & `train_cnn.py` | `set_backbone_trainable()` + `_freeze_bn_if_backbone_frozen()` giữ BatchNorm ở `eval()`. |
| Quy trình train, tiêu chí chọn best model & EarlyStopping? | `src/member2_deeplearning/train_cnn.py` | `train_cnn_model()` (B1→B5): chọn checkpoint tốt nhất theo **Validation Macro F1** (ưu tiên `val_loss` thấp hơn nếu bằng nhau). |
| Grad-CAM lấy activation & tính gradient ở tầng nào? | `src/member2_deeplearning/model_factory.py` & `gradcam_viz.py` | `gradcam_target_layer()` (`features[-1]`, `layer4[-1]`, `blocks[-1]`); `GradCAMVisualizer.generate_heatmap()` dùng `torch.autograd.grad` → GAP → ReLU. |
| Code suy luận của TV2 (kiểm tra checkpoint thật)? | `src/member2_deeplearning/predictor_dl.py` | `DeepLearningPredictor`: kiểm tra `checkpoint_kind == "trained"`, tách `latency_ms` và `explanation_latency_ms`. |

---

## 4. Đánh giá đối sánh & Demo (`src/evaluation/`, `app/`)

| Câu hỏi của thầy / cô | File cần mở | Hàm / Bước cần chỉ |
| :--- | :--- | :--- |
| Đo tốc độ (latency/FPS) giữa 2 nhánh có công bằng không? | `src/evaluation/benchmark.py` | `_warmup_predictors()` warm-up 3 lần; `_predict_fast()` chạy `with_explanation=False` (không tính thời gian vẽ HOG/Grad-CAM) trên cùng CPU. |
| Xuất các ca "TV1 sai nhưng TV2 đúng" ở đâu? | `src/evaluation/benchmark.py` | `save_disagreement_cases()`. |
| Demo Web Dashboard & Live Webcam chạy file nào? | `app/streamlit_dashboard.py` & `app/webcam_split_demo.py` | Chạy `streamlit run app/streamlit_dashboard.py` hoặc `python app/webcam_split_demo.py --source 0`. |
