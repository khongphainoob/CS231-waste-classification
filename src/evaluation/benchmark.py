"""Đánh giá đối sánh công bằng giữa Nhánh 1 (Thị giác cổ điển) và Nhánh 2 (Học sâu CNN).

Chạy cả 2 mô hình trên cùng 1 tập kiểm thử (Standard Test & VN Real Test),
tách riêng thời gian phân loại (with_explanation=False) khỏi phần trực quan hóa HOG/Grad-CAM.

Kết quả lưu vào results/:
  - benchmark_comparison.csv : Accuracy, Macro F1, Latency (ms), FPS, Size (MB)
  - benchmark_per_class.csv  : Precision / Recall / F1 từng lớp của 2 mô hình
  - cm_classical_*.png, cm_dl_*.png
  - case_tv1_wrong_tv2_right_*.png, case_tv1_right_tv2_wrong_*.png
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.base_predictor import CLASS_NAMES
from src.member1_classical.predictor_ml import ClassicalPredictor
from src.member2_deeplearning.audit_data import audit_dataset
from src.member2_deeplearning.predictor_dl import DeepLearningPredictor
from src.utils import list_class_images, read_image_rgb, resolve_path


def compute_metrics(y_true: List[int], y_pred: List[int], num_classes: int = 6):
    """Tính Accuracy, Macro F1, chỉ số từng lớp và Confusion Matrix."""
    if not y_true:
        return 0.0, 0.0, [], np.zeros((num_classes, num_classes), dtype=int)

    cm = np.zeros((num_classes, num_classes), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if 0 <= yt < num_classes and 0 <= yp < num_classes:
            cm[yt, yp] += 1

    total = np.sum(cm)
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class, f1_list = [], []
    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(np.sum(cm[:, c]) - tp)
        fn = int(np.sum(cm[c, :]) - tp)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_list.append(f1)
        per_class.append({
            "class_name": CLASS_NAMES[c],
            "precision": round(prec * 100, 1),
            "recall": round(rec * 100, 1),
            "f1": round(f1 * 100, 1),
            "support": support,
        })

    return accuracy, float(np.mean(f1_list)), per_class, cm


def plot_confusion_matrix(cm: np.ndarray, title: str, save_path: str) -> None:
    """Vẽ và lưu ma trận nhầm lẫn."""
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title, fontsize=12, fontweight="bold")
    plt.colorbar()
    ticks = np.arange(len(CLASS_NAMES))
    plt.xticks(ticks, CLASS_NAMES, rotation=45)
    plt.yticks(ticks, CLASS_NAMES)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[+] Saved confusion matrix: {save_path}")


def _predict_fast(predictor, rgb_224: np.ndarray) -> Dict[str, Any]:
    """Gọi predict(with_explanation=False) thống nhất; giữ nhánh fallback cho mock SimpleNamespace."""
    if hasattr(predictor, "predict"):
        return predictor.predict(rgb_224, with_explanation=False)

    start = perf_counter()
    features = predictor.extractor.extract(rgb_224)
    probs = predictor.pipeline.predict_proba(features.reshape(1, -1))[0]
    labels = predictor.pipeline.classes_
    return {
        "class_id": int(labels[np.argmax(probs)]),
        "confidence": float(np.max(probs)),
        "latency_ms": (perf_counter() - start) * 1000.0,
    }


def evaluate_model(
    predictor, dataset: List[Tuple[str, int]], model_label: str
) -> Dict[str, Any]:
    """Đánh giá 1 mô hình trên danh sách ảnh (img_path, label)."""
    y_true, y_pred, confs, latencies, valid_paths = [], [], [], [], []

    print(f"\n[*] Evaluating '{model_label}' on {len(dataset)} samples...")
    for img_path, gt in dataset:
        rgb = read_image_rgb(img_path)
        if rgb is None:
            continue
        rgb_224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        result = _predict_fast(predictor, rgb_224)

        valid_paths.append(img_path)
        y_true.append(gt)
        y_pred.append(result["class_id"])
        confs.append(result["confidence"])
        latencies.append(result["latency_ms"])

    acc, macro_f1, per_class, cm = compute_metrics(y_true, y_pred, len(CLASS_NAMES))
    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    fps = (1000.0 / avg_latency) if avg_latency > 0 else 0.0
    print(
        f"    - Accuracy: {acc * 100:.1f}% | Macro F1: {macro_f1 * 100:.1f}% | "
        f"Latency: {avg_latency:.1f} ms ({fps:.1f} FPS)"
    )

    return {
        "model": model_label,
        "accuracy": round(acc * 100, 1),
        "macro_f1": round(macro_f1 * 100, 1),
        "avg_latency_ms": round(avg_latency, 1),
        "fps": round(fps, 1),
        "per_class": per_class,
        "cm": cm,
        "paths": valid_paths,
        "y_true": y_true,
        "y_pred": y_pred,
        "confs": confs,
    }


def save_disagreement_cases(
    p_ml: ClassicalPredictor,
    p_dl: DeepLearningPredictor,
    res_ml: Dict[str, Any],
    res_dl: Dict[str, Any],
    save_path: str,
    title: str,
    pick_ml_wrong_dl_right: bool = True,
    max_cases: int = 4,
) -> None:
    """Vẽ lưới [Ảnh gốc | TV1 HOG+SVM | TV2 CNN+GradCAM] cho các ca 2 mô hình dự đoán lệch nhau."""
    indices = [
        i for i, (yt, p1, p2) in enumerate(zip(res_ml["y_true"], res_ml["y_pred"], res_dl["y_pred"]))
        if (pick_ml_wrong_dl_right and p1 != yt and p2 == yt)
        or (not pick_ml_wrong_dl_right and p1 == yt and p2 != yt)
    ]
    if not indices:
        return

    rng = np.random.RandomState(42)
    picked = rng.choice(indices, size=min(max_cases, len(indices)), replace=False)

    fig, axes = plt.subplots(len(picked), 3, figsize=(11, 3.3 * len(picked)))
    if len(picked) == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.suptitle(f"{title} (Tổng: {len(indices)} ca)", fontsize=13, fontweight="bold")

    for row_idx, idx in enumerate(picked):
        rgb = read_image_rgb(res_ml["paths"][idx])
        rgb_224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        out1 = p_ml.predict(rgb_224, with_explanation=True)
        out2 = p_dl.predict(rgb_224, with_explanation=True)
        gt_name = CLASS_NAMES[res_ml["y_true"][idx]]

        axes[row_idx, 0].imshow(rgb_224)
        axes[row_idx, 0].set_title(f"Ảnh gốc | Nhãn thật: {gt_name}", fontsize=10)
        axes[row_idx, 1].imshow(out1["visual_explanation"])
        axes[row_idx, 1].set_title(
            f"TV1 (SVM): {out1['class_name']} ({out1['confidence'] * 100:.1f}%)",
            fontsize=10,
            color="red" if out1["class_name"] != gt_name else "green",
        )
        axes[row_idx, 2].imshow(out2["visual_explanation"])
        axes[row_idx, 2].set_title(
            f"TV2 (CNN): {out2['class_name']} ({out2['confidence'] * 100:.1f}%)",
            fontsize=10,
            color="red" if out2["class_name"] != gt_name else "green",
        )
        for ax in axes[row_idx]:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[+] Saved disagreement case grid: {save_path} ({len(indices)} cases found)")


def _file_size_mb(path: str) -> float:
    return round(os.path.getsize(path) / (1024 * 1024), 1) if os.path.exists(path) else 0.0


def _warmup_predictors(p_ml: Optional[ClassicalPredictor], p_dl: DeepLearningPredictor, sample_path: str) -> None:
    """Chạy nháp 3 lần trước khi bấm giờ để tránh cộng chi phí khởi tạo lần đầu vào latency."""
    warmup = cv2.resize(read_image_rgb(sample_path), (224, 224))
    for _ in range(3):
        p_dl.predict(warmup, with_explanation=False)
        if p_ml is not None:
            p_ml.predict(warmup, with_explanation=False)


def _save_reports(
    summary_rows: List[Dict[str, Any]],
    per_class_rows: List[Dict[str, Any]],
    out_abs: str,
) -> None:
    """Lưu file CSV tổng hợp, CSV từng lớp và in bảng so sánh ra terminal."""
    csv_path = os.path.join(out_abs, "benchmark_comparison.csv")
    fieldnames = [
        "Evaluation Dataset", "Samples", "Model",
        "Accuracy (%)", "Macro F1 (%)", "Latency (ms)", "Throughput (FPS)", "Size (MB)",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    if per_class_rows:
        pc_path = os.path.join(out_abs, "benchmark_per_class.csv")
        with open(pc_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_class_rows)
        print(f"[+] Saved per-class report: {pc_path}")

    print("\n" + "=" * 86)
    print("SUMMARY BENCHMARK REPORT:")
    print("=" * 86)
    header = f"{'Dataset':<26} | {'Model':<28} | {'Acc(%)':<6} | {'F1(%)':<6} | {'Lat(ms)':<7} | {'FPS':<5} | {'MB':<5}"
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        print(
            f"{r['Evaluation Dataset']:<26} | {r['Model']:<28} | "
            f"{r['Accuracy (%)']:<6.1f} | {r['Macro F1 (%)']:<6.1f} | "
            f"{r['Latency (ms)']:<7.1f} | {r['Throughput (FPS)']:<5.1f} | {r['Size (MB)']:<5.1f}"
        )
    print(f"\n[+] Saved summary CSV to: {csv_path}")


def run_full_benchmark(
    test_dir: str = "data/standard_split/test",
    vn_test_dir: str = "data/vn_real_test",
    output_dir: str = "results",
    svm_weights: str = "weights/classical_svm_pipeline.pkl",
    dl_weights: str = "weights/mobilenetv4_best.pth",
    dl_only: bool = False,
    allow_synthetic: bool = False,
    dl_device: str = "cpu",
) -> None:
    """Thực thi đối sánh đầy đủ trên Standard Test và VN Real Test."""
    out_abs = resolve_path(output_dir)
    os.makedirs(out_abs, exist_ok=True)
    svm_abs = resolve_path(svm_weights)
    dl_abs = resolve_path(dl_weights)

    print("\n" + "=" * 70)
    print("CS231 BENCHMARK: CLASSICAL ML vs DEEP LEARNING COMPARISON")
    print("=" * 70)

    split_root = Path(resolve_path(test_dir)).parent
    if (split_root / "train").is_dir() and (split_root / "val").is_dir():
        audit_dataset(split_root, allow_synthetic=allow_synthetic)

    p_ml: Optional[ClassicalPredictor] = None if dl_only else ClassicalPredictor(svm_abs)
    p_dl = DeepLearningPredictor(
        weight_path=dl_abs,
        fallback_mode=False,
        device=None if dl_device == "auto" else dl_device,
    )

    try:
        ml_size_mb, dl_size_mb = _file_size_mb(svm_abs), _file_size_mb(dl_abs)
        datasets = [("Standard Test Set", test_dir), ("Vietnam Real-World Test Set", vn_test_dir)]
        summary_rows, per_class_rows = [], []

        for set_name, set_path in datasets:
            data = list_class_images(set_path, CLASS_NAMES)
            if not data:
                print(f"[!] Warning: No images found in '{set_path}' ({set_name}). Skipping.")
                continue
            if not allow_synthetic and any(Path(p).name.startswith(("synth_", "vn_")) for p, _ in data):
                raise ValueError("Synthetic/debug images require --allow_synthetic")

            _warmup_predictors(p_ml, p_dl, data[0][0])
            slug = set_name.lower().replace(" ", "_")
            print(f"\n>>> BENCHMARKING ON: {set_name.upper()} ({len(data)} items)")

            res_ml = None
            if p_ml is not None:
                res_ml = evaluate_model(p_ml, data, "Member 1 (HSV+LBP+HOG+SVM)")
                plot_confusion_matrix(
                    res_ml["cm"], f"Confusion Matrix: Classical ML ({set_name})",
                    os.path.join(out_abs, f"cm_classical_{slug}.png"),
                )
                summary_rows.append({
                    "Evaluation Dataset": set_name, "Samples": len(res_ml["y_true"]),
                    "Model": "Member 1 (HSV+LBP+HOG+SVM)", "Accuracy (%)": res_ml["accuracy"],
                    "Macro F1 (%)": res_ml["macro_f1"], "Latency (ms)": res_ml["avg_latency_ms"],
                    "Throughput (FPS)": res_ml["fps"], "Size (MB)": ml_size_mb,
                })

            res_dl = evaluate_model(p_dl, data, f"Member 2 ({p_dl.model_name} + Grad-CAM)")
            plot_confusion_matrix(
                res_dl["cm"], f"Confusion Matrix: Deep Learning ({set_name})",
                os.path.join(out_abs, f"cm_dl_{slug}.png"),
            )
            summary_rows.append({
                "Evaluation Dataset": set_name, "Samples": len(res_dl["y_true"]),
                "Model": f"Member 2 ({p_dl.model_name} + Grad-CAM)", "Accuracy (%)": res_dl["accuracy"],
                "Macro F1 (%)": res_dl["macro_f1"], "Latency (ms)": res_dl["avg_latency_ms"],
                "Throughput (FPS)": res_dl["fps"], "Size (MB)": dl_size_mb,
            })

            if res_ml is not None:
                for c_ml, c_dl in zip(res_ml["per_class"], res_dl["per_class"]):
                    per_class_rows.append({
                        "Dataset": set_name, "Class": c_ml["class_name"], "Support": c_ml["support"],
                        "TV1 Precision (%)": c_ml["precision"], "TV1 Recall (%)": c_ml["recall"],
                        "TV1 F1 (%)": c_ml["f1"], "TV2 Precision (%)": c_dl["precision"],
                        "TV2 Recall (%)": c_dl["recall"], "TV2 F1 (%)": c_dl["f1"],
                    })
                save_disagreement_cases(
                    p_ml, p_dl, res_ml, res_dl,
                    os.path.join(out_abs, f"case_tv1_wrong_tv2_right_{slug}.png"),
                    f"{set_name}: TV1 sai nhưng TV2 đúng", pick_ml_wrong_dl_right=True,
                )
                save_disagreement_cases(
                    p_ml, p_dl, res_ml, res_dl,
                    os.path.join(out_abs, f"case_tv1_right_tv2_wrong_{slug}.png"),
                    f"{set_name}: TV1 đúng nhưng TV2 sai", pick_ml_wrong_dl_right=False,
                )

        if summary_rows:
            _save_reports(summary_rows, per_class_rows, out_abs)
        else:
            print("[!] No evaluation images found.")
    finally:
        p_dl.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_dir", default="data/standard_split/test")
    parser.add_argument("--vn_dir", default="data/vn_real_test")
    parser.add_argument("--out", default="results")
    parser.add_argument("--dl_weights", default="weights/mobilenetv4_best.pth")
    parser.add_argument("--ml_weights", "--svm_weights", default="weights/classical_svm_pipeline.pkl")
    parser.add_argument("--dl_only", action="store_true")
    parser.add_argument("--allow_synthetic", action="store_true", help="DEBUG ONLY")
    parser.add_argument("--dl_device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()

    run_full_benchmark(
        test_dir=args.test_dir,
        vn_test_dir=args.vn_dir,
        output_dir=args.out,
        svm_weights=args.ml_weights,
        dl_weights=args.dl_weights,
        dl_only=args.dl_only,
        allow_synthetic=args.allow_synthetic,
        dl_device=args.dl_device,
    )
