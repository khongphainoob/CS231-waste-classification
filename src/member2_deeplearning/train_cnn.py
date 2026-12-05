"""Huấn luyện nhánh Học sâu CNN (Thành viên 2).

Hỗ trợ 3 kiến trúc: light_cnn (tự xây), resnet18, mobilenetv4_conv_small.
Quy trình 5 bước:
    B1. Đọc config & kiểm tra tham số (epochs, batch_size, lr, freeze_epochs)
    B2. Audit chống trùng lặp ảnh giữa train/val/test & tạo DataLoader (seed=42)
    B3. Khởi tạo CNN (tùy chọn warm-up đóng băng backbone ở các epoch đầu)
    B4. Train từng epoch -> chọn best checkpoint theo Validation Macro F1 (không đụng tập Test!)
    B5. Áp dụng EarlyStopping -> lưu history.csv, summary.json & weights/*.pth

Chạy từ thư mục gốc đồ án:
    python -m src.member2_deeplearning.train_cnn --model resnet18 --epochs 20 --freeze_epochs 3
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.base_predictor import CLASS_NAMES
from src.member2_deeplearning.audit_data import audit_dataset
from src.member2_deeplearning.dataset_aug import WasteDataset, get_transforms
from src.member2_deeplearning.model_factory import (
    SUPPORTED_MODELS,
    build_model,
    set_backbone_trainable,
)


def seed_everything(seed: int) -> None:
    """Cố định seed cho Python, NumPy và PyTorch để kết quả tái lập được."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        pass


def worker_seed(worker_id: int) -> None:
    worker_seed_value = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed_value)
    random.seed(worker_seed_value)


def _freeze_bn_if_backbone_frozen(model: nn.Module) -> None:
    """Giữ BatchNorm ở eval() khi đóng băng backbone để thống kê running mean/var không bị trôi."""
    head_prefixes = ("fc.", "classifier.", "head.")
    backbone_trainable = any(
        p.requires_grad for name, p in model.named_parameters()
        if not any(tag in name for tag in head_prefixes)
    )
    if not backbone_trainable:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()


def one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, float]:
    """Chạy 1 epoch train (nếu có optimizer) hoặc validation (optimizer=None)."""
    is_training = optimizer is not None
    model.train(is_training)
    if is_training:
        _freeze_bn_if_backbone_frozen(model)

    total_loss, n_total, n_correct = 0.0, 0, 0
    true_labels: List[int] = []
    predictions: List[int] = []

    with torch.set_grad_enabled(is_training):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if is_training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, targets)
            if is_training:
                loss.backward()
                optimizer.step()

            pred = logits.argmax(1)
            bs = targets.shape[0]
            total_loss += float(loss.item()) * bs
            n_total += bs
            n_correct += int((pred == targets).sum().item())
            true_labels.extend(targets.cpu().tolist())
            predictions.extend(pred.detach().cpu().tolist())

    if not n_total:
        raise ValueError("Empty training/validation dataloader")

    macro_f1 = float(
        f1_score(true_labels, predictions, labels=list(range(len(CLASS_NAMES))), average="macro", zero_division=0)
    )
    return {
        "loss": total_loss / n_total,
        "accuracy": n_correct / n_total,
        "macro_f1": macro_f1,
    }


def _weight_name(model_name: str) -> str:
    return "mobilenetv4_best.pth" if model_name == "mobilenetv4_conv_small" else f"{model_name}_best.pth"


def _resolve_train_settings(
    config_path: str,
    model_name: Optional[str],
    epochs: Optional[int],
    batch_size: Optional[int],
    lr: Optional[float],
    freeze_epochs: int,
    patience: Optional[int],
    workers: Optional[int],
    pretrained: Optional[bool],
    seed: Optional[int],
    label_smoothing: Optional[float] = None,
) -> Dict[str, Any]:
    """B1. Hợp nhất tham số CLI với configs/config.yaml và kiểm tra điều kiện biên."""
    cfg_file = Path(config_path)
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
    cfg = cfg or {}
    dl_cfg = cfg.get("deep_learning", {})

    resolved_model = model_name or dl_cfg.get("model_name", "resnet18")
    if resolved_model not in SUPPORTED_MODELS:
        raise ValueError(f"Supported: {SUPPORTED_MODELS}")

    use_pretrained = (
        (resolved_model != "light_cnn" and dl_cfg.get("pretrained", True))
        if pretrained is None
        else pretrained
    )
    n_epochs = int(epochs if epochs is not None else dl_cfg.get("epochs", 30))
    n_batch = int(batch_size if batch_size is not None else dl_cfg.get("batch_size", 32))
    learning_rate = float(lr if lr is not None else dl_cfg.get("learning_rate", 0.0003))
    # Label smoothing: nhãn đúng nhận 1 - eps + eps/K thay vì 1, giảm mô hình quá tự tin
    smoothing = float(label_smoothing if label_smoothing is not None else dl_cfg.get("label_smoothing", 0.0))
    es_patience = int(patience if patience is not None else dl_cfg.get("early_stopping_patience", 7))
    n_workers = int(workers if workers is not None else dl_cfg.get("num_workers", 0))
    run_seed = int(seed if seed is not None else cfg.get("project", {}).get("random_seed", 42))

    if n_epochs < 1 or n_batch < 1 or freeze_epochs < 0 or freeze_epochs >= n_epochs:
        raise ValueError("Require epochs>=1, batch_size>=1, 0<=freeze_epochs<epochs")
    if resolved_model == "light_cnn" and (use_pretrained or freeze_epochs):
        raise ValueError("light_cnn must train from scratch without freeze_epochs")
    if not 0.0 <= smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")

    return {
        "model_name": resolved_model,
        "pretrained": bool(use_pretrained),
        "epochs": n_epochs,
        "batch_size": n_batch,
        "lr": learning_rate,
        "weight_decay": float(dl_cfg.get("weight_decay", 1e-4)),
        "label_smoothing": smoothing,
        "patience": es_patience,
        "workers": n_workers,
        "seed": run_seed,
    }


def _build_dataloaders(
    data_root: Path, batch_size: int, workers: int, seed: int, device: torch.device
) -> Tuple[DataLoader, DataLoader]:
    """B2. Tạo DataLoader cho tập train (có Augmentation) và val (không Augmentation)."""
    train_ds = WasteDataset(str(data_root / "train"), CLASS_NAMES, get_transforms(is_train=True))
    val_ds = WasteDataset(str(data_root / "val"), CLASS_NAMES, get_transforms(is_train=False))

    generator = torch.Generator().manual_seed(seed)
    common = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": worker_seed,
        "generator": generator,
    }
    return DataLoader(train_ds, shuffle=True, **common), DataLoader(val_ds, shuffle=False, **common)


def _write_training_outputs(
    out_dir: Path,
    rows: List[Dict[str, Any]],
    summary: Dict[str, Any],
) -> None:
    """B5. Ghi history.csv và summary.json phục vụ vẽ đồ thị & báo cáo."""
    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def train_cnn_model(
    config_path: str = "configs/config.yaml",
    model_name: Optional[str] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    freeze_epochs: int = 0,
    patience: Optional[int] = None,
    workers: Optional[int] = None,
    data_root: Optional[str] = None,
    output_root: str = ".",
    pretrained: Optional[bool] = None,
    allow_synthetic: bool = False,
    seed: Optional[int] = None,
    label_smoothing: Optional[float] = None,
) -> Dict[str, Any]:
    """Chạy toàn bộ pipeline huấn luyện CNN và lưu checkpoint tốt nhất theo Val Macro F1."""
    # B1. Đọc cấu hình & kiểm tra điều kiện
    opts = _resolve_train_settings(
        config_path, model_name, epochs, batch_size, lr,
        freeze_epochs, patience, workers, pretrained, seed, label_smoothing,
    )
    root = Path(data_root or "data/standard_split")
    out_root = Path(output_root)

    # B2. Audit dữ liệu chống rò rỉ train/val/test & khởi tạo DataLoader
    audit = audit_dataset(root, allow_synthetic=allow_synthetic)
    seed_everything(opts["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = _build_dataloaders(
        root, opts["batch_size"], opts["workers"], opts["seed"], device
    )
    print(
        f"[DL] model={opts['model_name']} device={device} "
        f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
        f"seed={opts['seed']} pretrained={opts['pretrained']}"
    )

    # B3. Khởi tạo mạng, hàm mất mát (Cross-Entropy), Optimizer (AdamW) & Scheduler
    model = build_model(opts["model_name"], len(CLASS_NAMES), pretrained=opts["pretrained"]).to(device)
    if freeze_epochs:
        set_backbone_trainable(model, opts["model_name"], False)

    criterion = nn.CrossEntropyLoss(label_smoothing=opts["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts["lr"], weight_decay=opts["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opts["epochs"], eta_min=1e-6)

    ckpt_path = out_root / "weights" / _weight_name(opts["model_name"])
    out_dir = out_root / "results" / "dl" / opts["model_name"]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # B4. Vòng lặp huấn luyện & chọn checkpoint tốt nhất dựa trên Validation Macro F1
    rows: List[Dict[str, Any]] = []
    best_f1, best_loss, best_epoch, stale = -1.0, float("inf"), 0, 0

    for epoch in range(1, opts["epochs"] + 1):
        if freeze_epochs and epoch == freeze_epochs + 1:
            set_backbone_trainable(model, opts["model_name"], True)
            print("[DL] Unfrozen all backbone parameters")

        t0 = time.perf_counter()
        tr = one_epoch(model, train_loader, criterion, device, optimizer)
        va = one_epoch(model, val_loader, criterion, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "stage": "frozen" if epoch <= freeze_epochs else "finetune",
            "train_loss": tr["loss"],
            "train_accuracy": tr["accuracy"],
            "train_macro_f1": tr["macro_f1"],
            "val_loss": va["loss"],
            "val_accuracy": va["accuracy"],
            "val_macro_f1": va["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": round(time.perf_counter() - t0, 2),
        }
        rows.append(row)
        print(
            f"Epoch {epoch:02d}/{opts['epochs']}: train={tr['accuracy']:.3f} "
            f"val_acc={va['accuracy']:.3f} val_F1={va['macro_f1']:.3f} "
            f"val_loss={va['loss']:.4f} time={row['seconds']}s"
        )

        improved = (
            va["macro_f1"] > best_f1 + 1e-7
            or (abs(va["macro_f1"] - best_f1) <= 1e-7 and va["loss"] < best_loss - 1e-7)
        )
        if improved:
            best_f1, best_loss, best_epoch, stale = va["macro_f1"], va["loss"], epoch, 0
            torch.save(
                {
                    "checkpoint_kind": "trained",
                    "model_name": opts["model_name"],
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "class_names": list(CLASS_NAMES),
                    "img_size": 224,
                    "val_accuracy": va["accuracy"],
                    "val_macro_f1": va["macro_f1"],
                    "seed": opts["seed"],
                    "dataset_manifest_sha256": audit["manifest_sha256"],
                    "pretrained_initialization": opts["pretrained"],
                },
                ckpt_path,
            )
        else:
            stale += 1
            if stale >= opts["patience"]:
                print(f"[DL] Early stopping at epoch {epoch}")
                break

    # B5. Lưu lịch sử & tóm tắt quá trình train
    result = {
        "model_name": opts["model_name"],
        "checkpoint": str(ckpt_path),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_loss": best_loss,
        "epochs_completed": len(rows),
        "seed": opts["seed"],
        "label_smoothing": opts["label_smoothing"],
        "pretrained_initialization": opts["pretrained"],
        "data_audit": audit,
        "device": str(device),
    }
    _write_training_outputs(out_dir, rows, result)
    print(f"[DL] Checkpoint: {ckpt_path} | best val macro F1 = {best_f1:.4f}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--label_smoothing", type=float, default=None)
    parser.add_argument("--freeze_epochs", type=int, default=0)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--output_root", default=".")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--allow_synthetic", action="store_true", help="DEBUG ONLY")
    parser.add_argument("--no_pretrained", action="store_true")
    args = parser.parse_args()

    train_cnn_model(
        config_path=args.config,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        freeze_epochs=args.freeze_epochs,
        patience=args.patience,
        workers=args.workers,
        data_root=args.data,
        output_root=args.output_root,
        pretrained=False if args.no_pretrained else None,
        allow_synthetic=args.allow_synthetic,
        seed=args.seed,
        label_smoothing=args.label_smoothing,
    )
