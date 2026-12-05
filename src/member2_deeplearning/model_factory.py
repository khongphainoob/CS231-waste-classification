"""Định nghĩa kiến trúc mạng CNN và chọn tầng đích Grad-CAM (Thành viên 2).

Hỗ trợ đúng 3 kiến trúc để đối sánh công bằng:
  1. light_cnn              : CNN 5 block tự xây, train từ đầu (baseline không pretrained)
  2. resnet18               : ResNet-18 pretrained ImageNet (tối ưu độ chính xác)
  3. mobilenetv4_conv_small : MobileNetV4 Conv Small pretrained ImageNet (tối ưu tốc độ/nhẹ)
"""

import torch
from torch import nn

SUPPORTED_MODELS = ("light_cnn", "resnet18", "resnet50", "mobilenetv4_conv_small")


class LightWasteCNN(nn.Module):
    """Mạng CNN nhẹ 5 tầng tích chập (3 -> 32 -> 64 -> 128 -> 256 -> 384), train từ đầu."""

    def __init__(self, num_classes: int = 6):
        super().__init__()
        layers = []
        channels = (3, 32, 64, 128, 256, 384)
        for in_c, out_c in zip(channels[:-1], channels[1:]):
            layers += [
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            ]
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(384, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(torch.flatten(x, 1))


def build_model(model_name: str = "light_cnn", num_classes: int = 6, pretrained: bool = False) -> nn.Module:
    """Khởi tạo đúng kiến trúc yêu cầu; báo lỗi rõ ràng nếu thiếu thư viện (không tự đổi model)."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from {SUPPORTED_MODELS}")

    if model_name == "light_cnn":
        if pretrained:
            raise ValueError("light_cnn must train from scratch (pretrained=False).")
        return LightWasteCNN(num_classes=num_classes)

    try:
        import timm
    except ImportError as exc:
        raise ImportError("Install timm: pip install timm>=1.0.8") from exc

    try:
        return timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot create {model_name!r} (pretrained={pretrained}); "
            "check timm version / internet / weight cache. No fallback is allowed."
        ) from exc


def set_backbone_trainable(model: nn.Module, model_name: str, trainable: bool) -> None:
    """Đóng băng hoặc mở khóa backbone khi warm-up tầng phân loại (Transfer Learning)."""
    if model_name == "light_cnn":
        return
    for p in model.parameters():
        p.requires_grad_(trainable)
    if not trainable:
        head = model.get_classifier()
        if head is None:
            raise RuntimeError(f"{model_name} has no detectable classifier")
        for p in head.parameters():
            p.requires_grad_(True)


def gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Chọn tầng Conv không gian 4D cuối cùng (trước Global Average Pooling) cho Grad-CAM."""
    if model_name == "light_cnn":
        return model.features[-1]
    if model_name in ("resnet18", "resnet50"):
        return model.layer4[-1]
    if model_name == "mobilenetv4_conv_small":
        # MobileNetV4 ConvSmall trong timm dùng cấu trúc `blocks` (khối cuối trước pooling)
        if hasattr(model, "blocks") and len(model.blocks):
            return model.blocks[-1]
    raise ValueError(f"Cannot determine Grad-CAM target for {model_name}")
