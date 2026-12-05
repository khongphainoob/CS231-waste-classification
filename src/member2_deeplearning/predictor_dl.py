"""Dự đoán bằng nhánh Học sâu CNN + Grad-CAM (Thành viên 2).

Kế thừa BasePredictor nên dùng chung giao diện với TV1, demo webcam, Streamlit và benchmark.
Các bước khi dự đoán 1 ảnh:
    B1. Kiểm tra checkpoint thật (checkpoint_kind == 'trained') và nạp đúng kiến trúc
    B2. Tiền xử lý ảnh RGB 224x224 theo chuẩn ImageNet -> Tensor (1, 3, 224, 224)
    B3. Forward qua CNN (torch.inference_mode) -> xác suất 6 lớp & đo latency_ms
    B4. (Nếu with_explanation=True) Tính Grad-CAM trên tầng Conv cuối & phủ màu lên ảnh
"""

from pathlib import Path
from time import perf_counter
from typing import Optional

import numpy as np
import torch

from src.base_predictor import BasePredictor, CLASS_NAMES
from src.member2_deeplearning.dataset_aug import IMAGENET_MEAN, IMAGENET_STD
from src.member2_deeplearning.gradcam_viz import GradCAMVisualizer
from src.member2_deeplearning.model_factory import build_model, gradcam_target_layer
from src.utils import resolve_path


class DeepLearningPredictor(BasePredictor):
    """Bộ suy luận CNN (ResNet18 / MobileNetV4 / LightWasteCNN) kèm Grad-CAM."""

    def __init__(
        self,
        weight_path: str = "weights/mobilenetv4_best.pth",
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        fallback_mode: bool = False,
    ):
        super().__init__(class_names=CLASS_NAMES)
        self.weight_path = resolve_path(str(weight_path))
        if not Path(self.weight_path).is_file():
            raise FileNotFoundError(
                f"Real trained checkpoint required: {self.weight_path}. "
                "Mock predictions are not permitted."
            )

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # B1. Đọc & xác thực checkpoint thật (tự động nhận diện tên kiến trúc từ checkpoint)
        checkpoint = torch.load(self.weight_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("checkpoint_kind") != "trained":
            raise ValueError("Unverified/legacy/mock checkpoint. Retrain using train_cnn.py")
        if checkpoint.get("class_names") != list(CLASS_NAMES):
            raise ValueError("Checkpoint class order differs from src.base_predictor.CLASS_NAMES")

        ckpt_arch = checkpoint.get("model_name")
        if model_name is not None and model_name != ckpt_arch:
            raise ValueError(f"Requested architecture {model_name} != checkpoint {ckpt_arch}")

        self.model_name = ckpt_arch
        self.img_size = int(checkpoint.get("img_size", 224))
        if self.img_size != 224:
            raise ValueError("Repo BasePredictor interface requires 224x224 input")

        self.model = build_model(self.model_name, len(CLASS_NAMES), pretrained=False)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.gradcam: Optional[GradCAMVisualizer] = None  # Chỉ gắn hook khi cần giải thích

    def preprocess(self, image_rgb_224: np.ndarray) -> torch.Tensor:
        """B2. Chuẩn hóa ảnh RGB [0..255] theo ImageNet mean/std -> Tensor (1, 3, 224, 224)."""
        normalized = (image_rgb_224.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).unsqueeze(0)
        return tensor.to(self.device)

    def predict(self, image_rgb_224: np.ndarray, with_explanation: bool = True):
        """Dự đoán 1 ảnh RGB 224x224; đặt with_explanation=False để đo thuần tốc độ phân loại."""
        rgb = self.validate_input(image_rgb_224)

        # B3. Suy luận thuần (tách riêng thời gian khỏi Grad-CAM để benchmark công bằng với TV1)
        t0 = perf_counter()
        x = self.preprocess(rgb)
        with torch.inference_mode():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (perf_counter() - t0) * 1000.0

        class_id = int(probs.argmax())

        # B4. Sinh bản đồ nhiệt Grad-CAM nếu cần hiển thị trực quan
        explanation = rgb.copy()
        explanation_ms = 0.0
        if with_explanation:
            start = perf_counter()
            if self.gradcam is None:
                target_layer = gradcam_target_layer(self.model, self.model_name)
                self.gradcam = GradCAMVisualizer(self.model, target_layer)
            heatmap = self.gradcam.generate_heatmap(x, target_class=class_id)
            explanation = self.gradcam.create_overlay(rgb, heatmap)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            explanation_ms = (perf_counter() - start) * 1000.0

        cls = self.class_names[class_id]
        return {
            "class_id": class_id,
            "class_name": cls,
            "confidence": float(probs[class_id]),
            "probabilities": probs.astype(float).tolist(),
            "latency_ms": round(latency_ms, 3),
            "explanation_latency_ms": round(explanation_ms, 3),
            "visual_explanation": explanation,
            "action_bin": self.get_action_bin(cls),
        }

    def close(self) -> None:
        """Gỡ hook Grad-CAM khi kết thúc phiên chạy."""
        if self.gradcam is not None:
            self.gradcam.remove_hooks()
            self.gradcam = None
