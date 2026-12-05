"""Tiền xử lý chuẩn ImageNet và Tăng cường dữ liệu (Data Augmentation) - Thành viên 2.

Quy trình biến đổi 1 ảnh BGR đầu vào:
    B1. Resize về 224x224 và chuyển sang RGB [0, 1]
    B2. (Chỉ khi train) Lật ngang, xoay +-15 độ, đổi độ sáng/tương phản nhẹ
    B3. Chuẩn hóa theo mean/std của ImageNet -> Tensor (3, 224, 224)
"""

import os
import sys
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.utils import read_image_bgr

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class SimpleTransform:
    """Pipeline tiền xử lý ảnh BGR -> Tensor (3, H, W) dùng OpenCV/NumPy."""

    def __init__(self, is_train: bool = True, img_size: int = 224):
        self.is_train = bool(is_train)
        self.img_size = int(img_size)

    def __call__(self, img_bgr: np.ndarray) -> torch.Tensor:
        if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
            raise ValueError("Expected valid 3-channel BGR image")

        # B1. Đưa về 224x224 RGB trong khoảng [0, 1]
        img = cv2.resize(img_bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # B2. Tăng cường dữ liệu (chỉ bật khi train, không bật cho val/test)
        if self.is_train:
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
            if np.random.rand() < 0.5:
                angle = float(np.random.uniform(-15, 15))
                m = cv2.getRotationMatrix2D((self.img_size / 2, self.img_size / 2), angle, 1.0)
                rgb = cv2.warpAffine(
                    rgb, m, (self.img_size, self.img_size),
                    borderMode=cv2.BORDER_REFLECT_101,
                )
            if np.random.rand() < 0.7:
                alpha = float(np.random.uniform(0.85, 1.15))  # Tương phản
                beta = float(np.random.uniform(-0.08, 0.08))  # Độ sáng
                rgb = np.clip(rgb * alpha + beta, 0.0, 1.0)

        # B3. Chuẩn hóa ImageNet và đổi trục (H, W, C) -> (C, H, W)
        normalized = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).float()


def get_transforms(is_train: bool = True, img_size: int = 224) -> Callable:
    """Trả về hàm biến đổi ảnh cho tập train (is_train=True) hoặc val/test (False)."""
    return SimpleTransform(is_train, img_size)


class WasteDataset(Dataset):
    """PyTorch Dataset đọc ảnh từ thư mục chia theo từng lớp."""

    def __init__(
        self,
        data_dir: str,
        class_names: List[str],
        transform: Optional[Callable] = None,
        max_samples_per_class: Optional[int] = None,
    ):
        self.data_dir = str(data_dir)
        self.class_names = list(class_names)
        self.transform = transform or get_transforms(False)
        self.samples: List[Tuple[str, int]] = []

        for class_id, name in enumerate(self.class_names):
            folder = Path(self.data_dir) / name
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing class folder: {folder}")
            paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
            if max_samples_per_class is not None:
                paths = paths[:max_samples_per_class]
            self.samples.extend((str(p), class_id) for p in paths)

        if not self.samples:
            raise ValueError(f"No images found in {self.data_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        # Dùng read_image_bgr để không bị lỗi khi đường dẫn Windows có tiếng Việt (vd: ĐỒ ÁN)
        image = read_image_bgr(path)
        if image is None:
            raise ValueError(f"Unreadable/corrupted image: {path}")
        return self.transform(image), label
