"""Dự đoán bằng nhánh Thị giác cổ điển (Thành viên 1).

Kế thừa BasePredictor nên dùng chung được với demo webcam, Streamlit và benchmark.
Các bước khi dự đoán 1 ảnh:
    B1. Chuẩn hóa ảnh về RGB 224x224
    B2. Trích đặc trưng HSV (512) + LBP (26) + HOG (1764) -> vector 2302 chiều
    B3. Đưa qua Pipeline: StandardScaler -> PCA -> SVM/XGBoost -> xác suất 6 lớp
    B4. (Nếu with_explanation=True) Vẽ nét biên dạng HOG đè lên ảnh để trực quan hóa
"""

import os
import sys
import time

import joblib
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.base_predictor import BasePredictor
from src.member1_classical.feature_extractor import WasteFeatureExtractor, hog_overlay
from src.utils import resolve_path


class ClassicalPredictor(BasePredictor):
    def __init__(self, weight_path="weights/classical_svm_pipeline.pkl"):
        weight_path = resolve_path(weight_path)
        if not os.path.exists(weight_path):
            raise FileNotFoundError(
                f"Chưa có model: {weight_path}\n"
                "Hãy train trước: python src/member1_classical/train_ml.py"
            )

        bundle = joblib.load(weight_path)
        super().__init__(class_names=bundle["class_names"])
        self.pipeline = bundle["pipeline"]
        self.model_type = bundle["model_type"]
        # Dùng đúng tham số trích đặc trưng như lúc train để vector khớp 100%
        self.extractor = WasteFeatureExtractor(**bundle["extractor_params"])
        print(
            f"[ClassicalPredictor] Đã load {self.model_type.upper()} từ {weight_path} "
            f"(test acc lúc train: {bundle['test_acc'] * 100:.1f}%)"
        )

    def predict(self, image_rgb_224, with_explanation=True):
        """Dự đoán 1 ảnh RGB 224x224; đặt with_explanation=False để đo thuần tốc độ phân loại."""
        img = self.validate_input(image_rgb_224)

        # B1 + B2 + B3: Trích đặc trưng và suy luận qua Scaler -> PCA -> Classifier
        t0 = time.perf_counter()
        features = self.extractor.extract(img)
        probs = self.pipeline.predict_proba(features.reshape(1, -1))[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Lấy nhãn dự đoán (hỗ trợ cả trường hợp pipeline.classes_ có thứ tự bất kỳ)
        best_idx = int(np.argmax(probs))
        class_id = int(self.pipeline.classes_[best_idx]) if hasattr(self.pipeline, "classes_") else best_idx
        class_name = self.class_names[class_id]

        # B4: Tạo ảnh giải thích HOG (tách riêng thời gian để benchmark công bằng)
        explanation = img.copy()
        explanation_ms = 0.0
        if with_explanation:
            t_exp = time.perf_counter()
            _, hog_img = self.extractor.hog_features(
                self.extractor.preprocess(img)[2], visualize=True
            )
            explanation = hog_overlay(img, hog_img)
            explanation_ms = (time.perf_counter() - t_exp) * 1000.0

        return {
            "class_id": class_id,
            "class_name": class_name,
            "confidence": round(float(probs[best_idx]), 4),
            "probabilities": [round(float(p), 4) for p in probs],
            "latency_ms": round(latency_ms, 2),
            "explanation_latency_ms": round(explanation_ms, 2),
            "visual_explanation": explanation,
            "action_bin": self.get_action_bin(class_name),
        }
