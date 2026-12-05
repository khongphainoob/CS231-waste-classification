"""Sinh hình và số liệu bổ sung cho slide báo cáo (slides_latex/).

Chạy MobileNetV4 (weights/mobilenetv4_30ep_local.pth) và SVM (weights/classical_svm_pipeline.pkl)
trên tập test 689 ảnh của data/standard_split, rồi lưu:
  - results/slide_figures/{cnn,svm}_predictions.csv   : dự đoán từng ảnh
  - results/slide_figures/cnn_per_class.csv            : Precision / Recall / F1 theo lớp
  - slides_latex/images/cm_mobilenetv4.png             : ma trận nhầm lẫn MobileNetV4
  - slides_latex/images/tiles/*.jpg                    : ô ảnh 224x224 cho slide Grad-CAM và phân tích lỗi

Ví dụ:
    python scripts/make_slide_figures.py
"""
import csv
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.base_predictor import CLASS_NAMES  # noqa: E402
from src.utils import read_image_rgb  # noqa: E402

TEST_DIR = ROOT / "data" / "standard_split" / "test"
OUT = ROOT / "results" / "slide_figures"
IMG = ROOT / "slides_latex" / "images"
TILES = IMG / "tiles"
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_test():
    paths, labels = [], []
    for cid, name in enumerate(CLASS_NAMES):
        files = sorted(p for p in (TEST_DIR / name).iterdir() if p.suffix.lower() in EXTS)
        paths += files
        labels += [cid] * len(files)
    return paths, np.asarray(labels)


def rgb224(path):
    rgb = read_image_rgb(str(path))
    return cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)


def save_tile(name, rgb):
    TILES.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite không ghi được vào đường dẫn có dấu tiếng Việt trên Windows -> dùng imencode
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError(f"Không mã hóa được ảnh {name}")
    buf.tofile(str(TILES / name))


def save_predictions(name, paths, labels, preds, confs):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "pred", "confidence"])
        for p, y, yh, c in zip(paths, labels, preds, confs):
            w.writerow([p.relative_to(ROOT).as_posix(), CLASS_NAMES[y], CLASS_NAMES[yh], f"{c:.4f}"])


def plot_cm(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=200)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=40, ha="right", fontsize=11)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=11)
    thr = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > thr else "black")
    ax.set_xlabel("Dự đoán", fontsize=12)
    ax.set_ylabel("Nhãn thật", fontsize=12)
    ax.set_title(title, fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    paths, labels = load_test()
    print(f"Test: {len(paths)} ảnh")

    # ---------------- MobileNetV4 ----------------
    from src.member2_deeplearning.predictor_dl import DeepLearningPredictor
    cnn = DeepLearningPredictor("weights/mobilenetv4_30ep_local.pth", device="cpu")
    probs = []
    for p in paths:
        probs.append(cnn.predict(rgb224(p), with_explanation=False)["probabilities"])
    probs = np.asarray(probs)
    preds, confs = probs.argmax(1), probs.max(1)
    save_predictions("cnn_predictions.csv", paths, labels, preds, confs)

    prec, rec, f1, sup = precision_recall_fscore_support(labels, preds, labels=range(6), zero_division=0)
    with open(OUT / "cnn_per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "correct", "support", "precision", "recall", "f1"])
        for k, name in enumerate(CLASS_NAMES):
            correct = int(((preds == k) & (labels == k)).sum())
            w.writerow([name, correct, int(sup[k]), f"{prec[k]:.4f}", f"{rec[k]:.4f}", f"{f1[k]:.4f}"])
        w.writerow(["macro", int((preds == labels).sum()), len(labels),
                    f"{prec.mean():.4f}", f"{rec.mean():.4f}", f"{f1.mean():.4f}"])
    cm = confusion_matrix(labels, preds, labels=range(6))
    plot_cm(cm, "Ma trận nhầm lẫn — MobileNetV4 (test)", IMG / "cm_mobilenetv4.png")
    print(f"MobileNetV4 acc={np.mean(preds == labels):.4f}  macroF1={f1.mean():.4f}")

    # Grad-CAM, ảnh đúng: mỗi lớp lấy ảnh đúng đầu tiên có độ tin cậy >= 0,9.
    # biological_0000 có watermark "© Can Stock Photo" nên chọn tay ảnh biological_0004 (bánh mì mốc).
    preferred = {"biological": "biological_0004.jpg"}
    for k, name in enumerate(CLASS_NAMES):
        idx = next(i for i in range(len(paths))
                   if labels[i] == k and preds[i] == k and confs[i] >= 0.9
                   and paths[i].name == preferred.get(name, paths[i].name))
        rgb = rgb224(paths[idx])
        out = cnn.predict(rgb, with_explanation=True)
        save_tile(f"cam_ok_{name}_rgb.jpg", rgb)
        save_tile(f"cam_ok_{name}_cam.jpg", out["visual_explanation"])
        if name in preferred:  # thay ảnh minh họa bài toán ở slide "Minh họa bài toán"
            shutil.copyfile(paths[idx], IMG / f"sample_{name}.jpg")
        print(f"  Grad-CAM đúng {name}: {paths[idx].name} ({confs[idx]:.2f})")

    # Grad-CAM, ảnh sai: 5 ảnh sai tự tin nhất, mỗi cặp (thật, dự đoán) lấy tối đa 1 ảnh
    wrong = sorted(np.where(preds != labels)[0], key=lambda i: -confs[i])
    seen, picked = set(), []
    for i in wrong:
        pair = (labels[i], preds[i])
        if pair not in seen:
            seen.add(pair)
            picked.append(i)
        if len(picked) == 5:
            break
    for r, i in enumerate(picked):
        rgb = rgb224(paths[i])
        out = cnn.predict(rgb, with_explanation=True)
        save_tile(f"cam_wrong_{r}_rgb.jpg", rgb)
        save_tile(f"cam_wrong_{r}_cam.jpg", out["visual_explanation"])
        print(f"  CNN sai {r}: {CLASS_NAMES[labels[i]]} -> {CLASS_NAMES[preds[i]]} "
              f"({confs[i]:.2f}) {paths[i].name}")
    cnn.close()
    pairs = Counter((CLASS_NAMES[a], CLASS_NAMES[b]) for a, b in zip(labels, preds) if a != b)
    print("  Cặp nhầm CNN:", pairs.most_common(5))

    # ---------------- SVM ----------------
    from src.member1_classical.predictor_ml import ClassicalPredictor
    svm = ClassicalPredictor("weights/classical_svm_pipeline.pkl")
    s_pred, s_conf = [], []
    for p in paths:
        out = svm.predict(rgb224(p), with_explanation=False)
        s_pred.append(out["class_id"])
        s_conf.append(out["confidence"])
    s_pred, s_conf = np.asarray(s_pred), np.asarray(s_conf)
    save_predictions("svm_predictions.csv", paths, labels, s_pred, s_conf)
    print(f"SVM acc={np.mean(s_pred == labels):.4f}")
    s_pairs = Counter((labels[i], s_pred[i]) for i in range(len(paths)) if labels[i] != s_pred[i])
    print("  Cặp nhầm SVM:", [((CLASS_NAMES[a], CLASS_NAMES[b]), n) for (a, b), n in s_pairs.most_common(5)])

    # 5 ô ảnh sai: lấy ảnh sai tự tin nhất của 5 cặp nhầm nhiều nhất
    for r, ((a, b), _) in enumerate(s_pairs.most_common(5)):
        cand = [i for i in range(len(paths)) if labels[i] == a and s_pred[i] == b]
        i = max(cand, key=lambda j: s_conf[j])
        save_tile(f"svm_wrong_{r}.jpg", rgb224(paths[i]))
        print(f"  SVM sai {r}: {CLASS_NAMES[a]} -> {CLASS_NAMES[b]} ({s_conf[i]:.2f}) {paths[i].name}")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
