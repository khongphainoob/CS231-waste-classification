"""Grad-CAM (Gradient-weighted Class Activation Mapping) - Thành viên 2.

Nguyên lý giải thích quyết định của CNN:
    1. Forward ảnh qua mạng và giữ lại feature map A^k ở tầng Conv cuối
    2. Tính gradient của điểm số lớp dự đoán y^c theo A^k: d(y^c)/d(A^k)
    3. Global Average Pooling gradient theo không gian -> trọng số quan trọng alpha_k^c
    4. Tổng có trọng số ReLU(sum_k alpha_k^c * A^k) -> phóng to thành bản đồ nhiệt 224x224
"""

import cv2
import numpy as np
import torch
from torch import nn


class GradCAMVisualizer:
    """Tính toán bản đồ nhiệt Grad-CAM thật từ gradient của tầng Conv đích."""

    def __init__(self, model: nn.Module, target_layer: nn.Module = None):
        self.model = model
        if target_layer is None:
            candidates = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
            if not candidates:
                raise ValueError("No convolutional layer found for Grad-CAM")
            target_layer = candidates[-1]
        self.target_layer = target_layer
        self.activations = None
        self.handle = self.target_layer.register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise ValueError("Grad-CAM target must return 4D spatial activations")
        self.activations = output

    def remove_hooks(self):
        """Gỡ hook khỏi mô hình để giải phóng bộ nhớ."""
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def generate_heatmap(self, input_tensor: torch.Tensor, target_class: int = None) -> np.ndarray:
        """Trả về heatmap 2D (H, W) chuẩn hóa trong [0, 1]."""
        self.model.eval()
        self.activations = None

        with torch.enable_grad():
            # Bước 1: Forward để thu activation map A^k của tầng đích
            x = input_tensor.detach().clone().requires_grad_(True)
            logits = self.model(x)
            if self.activations is None:
                raise RuntimeError("Grad-CAM did not capture activations")
            if target_class is None:
                target_class = int(logits.argmax(1).item())

            # Bước 2: Lấy đạo hàm d(y^c)/d(A^k) và Global Average Pooling thành alpha_k^c
            gradients = torch.autograd.grad(logits[0, target_class], self.activations)[0]
            weights = gradients.mean(dim=(2, 3), keepdim=True)

            # Bước 3: Tổ hợp tuyến tính các kênh đặc trưng + ReLU (chỉ giữ vùng đóng góp dương)
            cam = torch.relu((weights * self.activations).sum(dim=1))[0]
            cam = cam / cam.max().clamp_min(1e-12)

            # Bước 4: Nội suy về đúng kích thước ảnh đầu vào (224x224)
            heatmap = cv2.resize(
                cam.detach().float().cpu().numpy(),
                (input_tensor.shape[3], input_tensor.shape[2]),
            )
        return heatmap.astype(np.float32)

    @staticmethod
    def create_overlay(image_rgb_224: np.ndarray, heatmap: np.ndarray, alpha: float = 0.55) -> np.ndarray:
        """Phủ bản đồ nhiệt Jet lên ảnh gốc RGB để hiển thị trực quan."""
        colored = cv2.cvtColor(
            cv2.applyColorMap(np.uint8(np.clip(heatmap, 0, 1) * 255), cv2.COLORMAP_JET),
            cv2.COLOR_BGR2RGB,
        )
        return cv2.addWeighted(image_rgb_224, alpha, colored, 1 - alpha, 0)
