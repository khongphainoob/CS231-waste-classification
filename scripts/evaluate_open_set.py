"""Đánh giá các độ đo sát thực tế cho bài toán phân loại rác tại nguồn.

Ngoài Accuracy / Macro-F1, script đo thêm:
  1. Độ đo theo THÙNG RÁC: nhầm trong cùng thùng tái chế (vd plastic -> glass) không làm
     bỏ sai thùng, còn nhầm giữa thùng tái chế và thùng hữu cơ mới gây hậu quả thật.
       - bin_accuracy, số ảnh tái chế bị đưa vào thùng hữu cơ và ngược lại.
  2. Recall thấp nhất trong 6 lớp (lớp yếu nhất quyết định trải nghiệm người dùng).
  3. Độ tin cậy có đáng tin không (calibration): ECE 15 bin.
  4. Ảnh NGOÀI PHẠM VI (open-set): camera tại thùng rác có thể thấy pin, quần áo, tiền,
     mặt người, khung hình trống... Mô hình 6 lớp luôn trả về 1 trong 6 nhãn, nên ta dùng
     xác suất lớn nhất (MSP) làm điểm "trong phạm vi" và đo:
       - AUROC phân biệt ảnh test trong phạm vi với từng nhóm ảnh ngoài phạm vi.
       - Ngưỡng tau chọn trên VALIDATION sao cho giữ lại 95% ảnh hợp lệ; với tau đó báo
         tỷ lệ ảnh ngoài phạm vi bị từ chối, tỷ lệ vượt ngưỡng rồi bị gợi ý vào thùng hữu cơ /
         tái chế, và độ chính xác trên phần ảnh test được nhận.

Cấu trúc thư mục ảnh ngoài phạm vi: <ood_root>/<tên nhóm>/*.jpg|png

Ví dụ:
    python scripts/evaluate_open_set.py --model svm --weights weights/classical_svm_pipeline.pkl \
        --ood_root data/ood --out results/open_set/svm
    python scripts/evaluate_open_set.py --model cnn --weights weights/mobilenetv4_best.pth \
        --ood_root data/ood --out results/open_set/mobilenetv4
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.base_predictor import CLASS_NAMES  # noqa: E402
from src.utils import read_image_rgb  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
ORGANIC = CLASS_NAMES.index("biological")


def load_predictor(kind, weights):
    if kind in ("svm", "xgboost"):
        from src.member1_classical.predictor_ml import ClassicalPredictor
        return ClassicalPredictor(weights)
    from src.member2_deeplearning.predictor_dl import DeepLearningPredictor
    return DeepLearningPredictor(weights)


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in EXTS)


def predict_probs(predictor, paths):
    """Trả về ma trận xác suất (N, 6) theo đúng thứ tự CLASS_NAMES."""
    order = None
    pipe = getattr(predictor, "pipeline", None)
    if pipe is not None and hasattr(pipe, "classes_"):
        order = [int(c) for c in pipe.classes_]
    out = []
    for p in paths:
        rgb = read_image_rgb(str(p))
        if rgb is None:
            raise ValueError(f"Không đọc được ảnh: {p}")
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        probs = np.asarray(predictor.predict(rgb, with_explanation=False)["probabilities"], dtype=np.float64)
        if order is not None:
            full = np.zeros(len(CLASS_NAMES))
            full[order] = probs
            probs = full
        out.append(probs / probs.sum())
    return np.vstack(out)


def labelled_split(predictor, split_dir):
    paths, labels = [], []
    for cid, name in enumerate(CLASS_NAMES):
        files = list_images(Path(split_dir) / name)
        paths += files
        labels += [cid] * len(files)
    return predict_probs(predictor, paths), np.asarray(labels)


def ece_score(probs, labels, n_bins=15):
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def closed_set_metrics(probs, labels):
    pred = probs.argmax(1)
    is_org_true, is_org_pred = labels == ORGANIC, pred == ORGANIC
    recalls = recall_score(labels, pred, labels=list(range(len(CLASS_NAMES))), average=None, zero_division=0)
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "per_class_recall": {n: float(r) for n, r in zip(CLASS_NAMES, recalls)},
        "worst_class": CLASS_NAMES[int(np.argmin(recalls))],
        "worst_class_recall": float(recalls.min()),
        "bin_accuracy": float((is_org_true == is_org_pred).mean()),
        "recyclable_to_organic": int((~is_org_true & is_org_pred).sum()),
        "organic_to_recyclable": int((is_org_true & ~is_org_pred).sum()),
        "same_bin_confusions": int(((pred != labels) & (is_org_true == is_org_pred)).sum()),
        "ece": ece_score(probs, labels),
        "mean_confidence": float(probs.max(1).mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["svm", "xgboost", "cnn"], required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split_root", default=str(ROOT / "data" / "standard_split"))
    ap.add_argument("--ood_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tpr", type=float, default=0.95, help="Tỷ lệ ảnh hợp lệ trên validation cần giữ lại")
    args = ap.parse_args()

    predictor = load_predictor(args.model, args.weights)
    val_p, val_y = labelled_split(predictor, Path(args.split_root) / "val")
    test_p, test_y = labelled_split(predictor, Path(args.split_root) / "test")

    tau = float(np.quantile(val_p.max(1), 1 - args.tpr))
    test_conf = test_p.max(1)
    accepted = test_conf >= tau
    test_pred = test_p.argmax(1)

    report = {
        "model": args.model,
        "weights": os.path.basename(args.weights),
        "closed_set_test": closed_set_metrics(test_p, test_y),
        "threshold": {
            "tau": tau,
            "chosen_on": "validation",
            "target_tpr": args.tpr,
            "test_coverage": float(accepted.mean()),
            "test_accuracy_on_accepted": float((test_pred[accepted] == test_y[accepted]).mean()),
            "test_accuracy_no_threshold": float((test_pred == test_y).mean()),
        },
        "ood": {},
    }

    examples = {}
    for group_dir in sorted(p for p in Path(args.ood_root).iterdir() if p.is_dir()):
        paths = list_images(group_dir)
        if not paths:
            continue
        probs = predict_probs(predictor, paths)
        conf = probs.max(1)
        y_true = np.r_[np.ones(len(test_conf)), np.zeros(len(conf))]
        scores = np.r_[test_conf, conf]
        pred = probs.argmax(1)
        pred_counts = np.bincount(pred, minlength=len(CLASS_NAMES))
        passed = conf >= tau  # vượt ngưỡng => hệ thống vẫn gợi ý một thùng rác
        report["ood"][group_dir.name] = {
            "n": len(paths),
            "auroc": float(roc_auc_score(y_true, scores)),
            "rejected_at_tau": float((~passed).mean()),
            "mean_confidence": float(conf.mean()),
            "share_conf_above_0_9": float((conf > 0.9).mean()),
            "predicted_as": {n: int(c) for n, c in zip(CLASS_NAMES, pred_counts)},
            "predicted_organic_bin": float((pred == ORGANIC).mean()),
            "passed_to_organic_bin": float((passed & (pred == ORGANIC)).mean()),
            "passed_to_recycle_bin": float((passed & (pred != ORGANIC)).mean()),
        }
        i = int(np.argmax(conf))  # ví dụ mô hình tự tin nhất (ca nguy hiểm nhất)
        examples[group_dir.name] = (paths[i], CLASS_NAMES[int(probs[i].argmax())], float(conf[i]))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "open_set_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "ood_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "n", "auroc", "rejected_at_tau", "passed_to_organic_bin", "passed_to_recycle_bin",
                    "mean_confidence", "share_conf_above_0_9", "top_predicted"])
        for g, r in report["ood"].items():
            top = max(r["predicted_as"], key=r["predicted_as"].get)
            w.writerow([g, r["n"], f"{r['auroc']:.4f}", f"{r['rejected_at_tau']:.4f}",
                        f"{r['passed_to_organic_bin']:.4f}", f"{r['passed_to_recycle_bin']:.4f}",
                        f"{r['mean_confidence']:.4f}", f"{r['share_conf_above_0_9']:.4f}", top])
    with (out / "examples.json").open("w", encoding="utf-8") as f:
        json.dump({g: {"path": str(p), "pred": c, "conf": s} for g, (p, c, s) in examples.items()}, f,
                  indent=2, ensure_ascii=False)
    np.savez_compressed(out / "scores.npz", val_conf=val_p.max(1), test_conf=test_conf,
                        test_correct=(test_pred == test_y), tau=tau)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
