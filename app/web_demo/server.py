"""Web demo phân loại rác tại nguồn (FastAPI + giao diện HTML/JS, không dùng Streamlit).

Chạy:
    python app/web_demo/server.py                # mở http://127.0.0.1:8000
    python app/web_demo/server.py --port 8080 --no-browser
    python app/web_demo/server.py --cnn weights/resnet18_best.pth --tau-cnn 0.8

Ba nguồn ảnh trong giao diện:
    1. Camera trực tiếp (webcam laptop, hoặc điện thoại qua DroidCam / Iriun).
    2. Kéo thả, chọn file hoặc dán (Ctrl+V) ảnh.
    3. Thư viện: ảnh nhóm tự chụp trong data/demo_images/, ảnh tập test,
       và ảnh ngoài phạm vi (pin, giày, quần áo, rác khác) để minh họa chức năng từ chối.

Quyết định cuối cùng dùng mô hình chính (CNN nếu có, không thì SVM). Nếu độ tin cậy thấp hơn
ngưỡng tau (chọn trên validation bằng scripts/evaluate_open_set.py) thì trả về
"Không xác định" thay vì ép vào một trong sáu lớp.
"""
import argparse
import base64
import json
import random
import sys
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.base_predictor import CLASS_NAMES  # noqa: E402

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
CONFIG_PATH = HERE / "demo_config.json"
DEMO_DIR = ROOT / "data" / "demo_images"
RAW_DIR = ROOT / "data" / "raw" / "garbage_classification"
TEST_DIR = ROOT / "data" / "standard_split" / "test"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

LABEL_VI = {
    "cardboard": "Bìa carton",
    "glass": "Thủy tinh",
    "metal": "Kim loại",
    "paper": "Giấy",
    "plastic": "Nhựa",
    "biological": "Rác hữu cơ",
}
OOD_DIR = ROOT / "data" / "ood_eval"
OUTSIDE_VI = {"battery": "Pin", "shoes": "Giày", "clothes": "Quần áo", "trash": "Rác còn lại"}
OOD_VI = {"hand_camera": "Tay trước camera", "hand_plain": "Bàn tay", "face": "Mặt người",
          "phone": "Điện thoại", "wallet": "Ví", "money": "Tiền", "blank": "Khung hình trống"}
ARCH_VI = {
    "mobilenetv4_conv_small": "MobileNetV4 Conv Small",
    "resnet18": "ResNet-18",
    "resnet50": "ResNet-50",
    "light_cnn": "LightWasteCNN",
}


# ---------------------------------------------------------------------------
# Nạp mô hình
# ---------------------------------------------------------------------------
class ModelSlot:
    """Một mô hình + khóa riêng (Grad-CAM gắn hook nên không chạy song song được)."""

    def __init__(self, key, display, predictor, tau, tau_source):
        self.key = key
        self.display = display
        self.predictor = predictor
        self.tau = tau
        self.tau_source = tau_source
        self.lock = threading.Lock()


def load_config():
    if CONFIG_PATH.is_file():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {}


def resolve(p):
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def build_models(args):
    cfg = load_config()
    thresholds = cfg.get("thresholds", {})
    default_tau = float(cfg.get("default_tau", 0.6))
    slots, errors = {}, {}

    cnn_path = resolve(args.cnn or cfg.get("cnn_weights", "weights/mobilenetv4_best.pth"))
    try:
        from src.member2_deeplearning.predictor_dl import DeepLearningPredictor
        pred = DeepLearningPredictor(str(cnn_path))
        name = ARCH_VI.get(pred.model_name, pred.model_name)
        tau, src = pick_tau(args.tau_cnn, thresholds, cnn_path.name, default_tau)
        slots["cnn"] = ModelSlot("cnn", name, pred, tau, src)
    except Exception as exc:  # demo vẫn chạy với mô hình còn lại
        errors["cnn"] = f"{cnn_path.name}: {exc}"

    svm_path = resolve(args.svm or cfg.get("svm_weights", "weights/classical_svm_pipeline.pkl"))
    try:
        from src.member1_classical.predictor_ml import ClassicalPredictor
        pred = ClassicalPredictor(str(svm_path))
        tau, src = pick_tau(args.tau_svm, thresholds, svm_path.name, default_tau)
        slots["svm"] = ModelSlot("svm", "HSV + LBP + HOG → SVM", pred, tau, src)
    except Exception as exc:
        errors["svm"] = f"{svm_path.name}: {exc}"
    return slots, errors


def pick_tau(cli_value, thresholds, weight_name, default_tau):
    if cli_value is not None:
        return float(cli_value), "dòng lệnh"
    if weight_name in thresholds:
        return float(thresholds[weight_name]), "validation"
    return default_tau, "mặc định"


# ---------------------------------------------------------------------------
# Tiện ích ảnh
# ---------------------------------------------------------------------------
def decode_upload(raw: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "Không đọc được ảnh. Hãy dùng JPG, PNG hoặc WEBP.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_file_rgb(path: Path) -> Optional[np.ndarray]:
    data = np.fromfile(str(path), dtype=np.uint8)  # an toàn với đường dẫn tiếng Việt
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_data_url(rgb: np.ndarray, quality=88) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def bin_of(class_name: str) -> str:
    return "organic" if class_name == "biological" else "recycle"


def run_model(slot: ModelSlot, rgb224: np.ndarray, explain: bool):
    with slot.lock:
        out = slot.predictor.predict(rgb224, with_explanation=explain)
    probs = np.asarray(out["probabilities"], dtype=float)
    pipe = getattr(slot.predictor, "pipeline", None)
    if pipe is not None and hasattr(pipe, "classes_"):  # SVM: sắp lại theo CLASS_NAMES
        full = np.zeros(len(CLASS_NAMES))
        full[[int(c) for c in pipe.classes_]] = probs
        probs = full
    probs = probs / probs.sum()
    cid = int(probs.argmax())
    conf = float(probs[cid])
    accepted = conf >= slot.tau
    res = {
        "model": slot.display,
        "class_name": CLASS_NAMES[cid],
        "label_vi": LABEL_VI[CLASS_NAMES[cid]],
        "confidence": conf,
        "probs": [{"name": n, "label_vi": LABEL_VI[n], "p": float(p)} for n, p in zip(CLASS_NAMES, probs)],
        "latency_ms": float(out.get("latency_ms", 0.0)),
        "explain_ms": float(out.get("explanation_latency_ms", 0.0)),
        "tau": slot.tau,
        "tau_source": slot.tau_source,
        "accepted": bool(accepted),
        "bin": bin_of(CLASS_NAMES[cid]) if accepted else "unknown",
    }
    if explain:
        res["explanation"] = to_data_url(out["visual_explanation"])
    return res


# ---------------------------------------------------------------------------
# Thư viện ảnh
# ---------------------------------------------------------------------------
def gallery_roots():
    return {"demo": DEMO_DIR, "test": TEST_DIR, "outside": RAW_DIR, "ood": OOD_DIR}


def safe_path(src: str, rel: str) -> Path:
    roots = gallery_roots()
    if src not in roots:
        raise HTTPException(404, "Nguồn ảnh không tồn tại")
    root = roots[src].resolve()
    path = (root / rel).resolve()
    if root not in path.parents or not path.is_file() or path.suffix.lower() not in EXTS:
        raise HTTPException(404, "Không tìm thấy ảnh")
    return path


def list_gallery(src: str):
    items = []
    if src == "demo":
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        files = [p for p in DEMO_DIR.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in files:
            rel = p.relative_to(DEMO_DIR)
            group = rel.parts[0] if len(rel.parts) > 1 else ""
            items.append({"rel": rel.as_posix(), "name": p.name, "group": group})
    elif src == "test":
        rng = random.Random(7)
        for name in CLASS_NAMES:
            folder = TEST_DIR / name
            if not folder.is_dir():
                continue
            files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
            for p in rng.sample(files, min(8, len(files))):
                items.append({"rel": f"{name}/{p.name}", "name": p.name, "group": LABEL_VI[name]})
    elif src == "outside":
        rng = random.Random(7)
        # Người và đồ hay đưa trước camera (data/ood_eval), rồi tới rác ngoài 6 lớp (bộ Kaggle gốc)
        for name, vi in OOD_VI.items():
            folder = OOD_DIR / name
            if not folder.is_dir():
                continue
            files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
            for p in rng.sample(files, min(6, len(files))):
                items.append({"src": "ood", "rel": f"{name}/{p.name}", "name": p.name, "group": vi})
        for name, vi in OUTSIDE_VI.items():
            folder = RAW_DIR / name
            if not folder.is_dir():
                continue
            files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
            for p in rng.sample(files, min(6, len(files))):
                items.append({"src": "outside", "rel": f"{name}/{p.name}", "name": p.name, "group": vi})
    else:
        raise HTTPException(404, "Nguồn ảnh không tồn tại")
    return items


# ---------------------------------------------------------------------------
# Ứng dụng
# ---------------------------------------------------------------------------
def create_app(slots, errors, device_label):
    app = FastAPI(title="CS231 — Phân loại rác tại nguồn")
    primary = "cnn" if "cnn" in slots else ("svm" if "svm" in slots else None)
    thumb_cache = {}

    @app.middleware("http")
    async def no_cache_static(request, call_next):
        # Sửa HTML/CSS/JS xong chỉ cần tải lại trang, không bị trình duyệt giữ bản cũ
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def status():
        return {
            "primary": primary,
            "device": device_label,
            "models": {k: {"name": s.display, "tau": s.tau, "tau_source": s.tau_source} for k, s in slots.items()},
            "errors": errors,
            "demo_dir": str(DEMO_DIR),
            "labels": LABEL_VI,
        }

    @app.post("/api/predict")
    async def predict(image: UploadFile = File(...), explain: bool = Form(False), models: str = Form("cnn,svm")):
        if primary is None:
            raise HTTPException(503, "Chưa nạp được mô hình nào: " + "; ".join(errors.values()))
        t0 = time.perf_counter()
        rgb = decode_upload(await image.read())
        h, w = rgb.shape[:2]
        rgb224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        wanted = [m for m in models.split(",") if m in slots] or [primary]
        if primary not in wanted:
            wanted.insert(0, primary)
        results = {m: run_model(slots[m], rgb224, explain) for m in wanted}
        main = results[primary]
        return {
            "image_size": [w, h],
            "primary": primary,
            "decision": {"bin": main["bin"], "class_name": main["class_name"], "label_vi": main["label_vi"],
                         "confidence": main["confidence"], "tau": main["tau"], "model": main["model"]},
            "results": results,
            "total_ms": (time.perf_counter() - t0) * 1000,
        }

    @app.get("/api/gallery")
    def gallery(src: str = Query("demo")):
        return {"src": src, "items": list_gallery(src)}

    @app.get("/api/image")
    def image(src: str, rel: str):
        return FileResponse(safe_path(src, rel))

    @app.get("/api/thumb")
    def thumb(src: str, rel: str):
        path = safe_path(src, rel)
        key = (str(path), path.stat().st_mtime)
        if key not in thumb_cache:
            rgb = read_file_rgb(path)
            if rgb is None:
                raise HTTPException(404, "Ảnh hỏng")
            h, w = rgb.shape[:2]
            s = 260 / max(h, w)
            small = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
            thumb_cache[key] = buf.tobytes()
        return Response(thumb_cache[key], media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.post("/api/demo/save")
    async def save_capture(image: UploadFile = File(...)):
        rgb = decode_upload(await image.read())
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("chup_%Y%m%d_%H%M%S.jpg")
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise HTTPException(500, "Không lưu được ảnh")
        buf.tofile(str(DEMO_DIR / name))
        return {"saved": name}

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main():
    ap = argparse.ArgumentParser(description="Web demo phân loại rác tại nguồn")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--cnn", default=None, help="Checkpoint CNN (mặc định lấy trong demo_config.json)")
    ap.add_argument("--svm", default=None, help="Pipeline SVM (.pkl)")
    ap.add_argument("--tau-cnn", type=float, default=None, help="Ngưỡng từ chối cho CNN")
    ap.add_argument("--tau-svm", type=float, default=None, help="Ngưỡng từ chối cho SVM")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    print("[demo] Đang nạp mô hình...")
    slots, errors = build_models(args)
    for k, s in slots.items():
        print(f"[demo] {k}: {s.display} | ngưỡng tau = {s.tau:.3f} ({s.tau_source})")
    for k, e in errors.items():
        print(f"[demo] KHÔNG nạp được {k}: {e}")

    try:
        import torch
        device_label = f"GPU · {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU"
    except Exception:
        device_label = "CPU"

    # Chạy thử một ảnh để lần dự đoán đầu tiên trên giao diện không bị chậm
    dummy = np.full((224, 224, 3), 127, np.uint8)
    for s in slots.values():
        try:
            run_model(s, dummy, explain=True)
        except Exception as exc:
            print(f"[demo] Cảnh báo khi chạy thử {s.key}: {exc}")

    app = create_app(slots, errors, device_label)
    url = f"http://{args.host}:{args.port}"
    print(f"[demo] Mở trình duyệt tại {url}  (Ctrl+C để dừng)")
    print(f"[demo] Thư mục ảnh demo: {DEMO_DIR}")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
