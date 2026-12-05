"""Streamlit Dashboard for CS231 Waste Classification Project.

Interactive comparison interface between:
  - Member 1: Classical CV (HSV + LBP + HOG + PCA + SVM)
  - Member 2: Deep Learning (CNN + Grad-CAM)
"""

import glob
import os
import sys

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.base_predictor import CLASS_NAMES
from src.member1_classical.predictor_ml import ClassicalPredictor
from src.member2_deeplearning.predictor_dl import DeepLearningPredictor
from src.utils import read_image_rgb, resolve_path


st.set_page_config(
    page_title="CS231 - Phân loại rác tại nguồn",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_classical_model(svm_path: str):
    if not os.path.exists(svm_path):
        return None, f"Chưa có trọng số: {svm_path}"
    try:
        return ClassicalPredictor(weight_path=svm_path), None
    except Exception as exc:
        return None, str(exc)


@st.cache_resource
def load_dl_model(dl_path: str):
    if not os.path.exists(dl_path):
        return None, f"Chưa có trọng số: {dl_path}"
    try:
        return DeepLearningPredictor(weight_path=dl_path, fallback_mode=False), None
    except Exception as exc:
        return None, str(exc)


def load_csv_df(rel_path: str):
    abs_path = resolve_path(rel_path)
    if not os.path.exists(abs_path):
        return None
    return pd.read_csv(abs_path)


def crop_center_224(image_rgb: np.ndarray) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    side = min(h, w)
    sy, sx = (h - side) // 2, (w - side) // 2
    roi = image_rgb[sy:sy + side, sx:sx + side]
    return cv2.resize(roi, (224, 224), interpolation=cv2.INTER_AREA)


def render_bin_badge(action_bin: str) -> None:
    if "Hữu Cơ" in action_bin:
        st.success(f"Phân loại: {action_bin}")
    else:
        st.info(f"Phân loại: {action_bin}")


# --- Sidebar: Chọn trọng số & nguồn ảnh ---
st.sidebar.header("CS231 - Đồ án môn học")
st.sidebar.caption("Nhập môn Thị giác máy tính (UIT)")

svm_abs = resolve_path("weights/classical_svm_pipeline.pkl")
p_ml, ml_err = load_classical_model(svm_abs)

pth_files = sorted(glob.glob(resolve_path("weights/*.pth")))
default_dl = resolve_path("weights/mobilenetv4_best.pth")
if pth_files:
    default_idx = pth_files.index(default_dl) if default_dl in pth_files else 0
    chosen_dl_path = st.sidebar.selectbox(
        "Checkpoint Deep Learning", pth_files, index=default_idx, format_func=os.path.basename
    )
else:
    chosen_dl_path = default_dl
p_dl, dl_err = load_dl_model(chosen_dl_path)

dl_label = p_dl.model_name if p_dl is not None else "chưa nạp"
st.sidebar.markdown(
    "**Nhánh 1 (TV1):** HSV + LBP + HOG + SVM\n\n"
    f"**Nhánh 2 (TV2):** `{dl_label}` + Grad-CAM"
)
st.sidebar.divider()

input_mode = st.sidebar.radio(
    "Nguồn ảnh đầu vào",
    ["Ảnh mẫu trong tập Test", "Tải ảnh từ máy", "Chụp từ Webcam"],
)

selected_gt = None
input_image_rgb = None

if input_mode == "Ảnh mẫu trong tập Test":
    test_root = resolve_path("data/standard_split/test")
    chosen_cls = st.sidebar.selectbox("Chọn lớp rác", CLASS_NAMES)
    cls_files = sorted(set(glob.glob(os.path.join(test_root, chosen_cls, "*.*"))))
    if cls_files:
        file_names = [os.path.basename(f) for f in cls_files[:30]]
        chosen_name = st.sidebar.selectbox("Chọn ảnh", file_names)
        input_image_rgb = read_image_rgb(os.path.join(test_root, chosen_cls, chosen_name))
        selected_gt = chosen_cls
    else:
        st.sidebar.warning("Chưa có dữ liệu trong data/standard_split/test.")

# --- Main Header ---
st.title("Phân loại rác thải rắn sinh hoạt tại nguồn")
st.caption("Đối sánh phương pháp Trích xuất đặc trưng thủ công (ML) và Mạng tích chập sâu (CNN)")

tab_demo, tab_bench, tab_rules = st.tabs([
    "Thử nghiệm & So sánh",
    "Kết quả thực nghiệm",
    "Phạm vi & Quy chuẩn",
])

res_ml = None
res_dl = None

with tab_demo:
    col_input, col_models = st.columns([1, 2.2], gap="large")

    with col_input:
        st.subheader("Ảnh đầu vào")
        if input_mode == "Tải ảnh từ máy":
            uploaded = st.file_uploader("Chọn file ảnh (.jpg, .png)", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                input_image_rgb = np.array(Image.open(uploaded).convert("RGB"))
        elif input_mode == "Chụp từ Webcam":
            cam_img = st.camera_input("Đưa 1 vật thể vào giữa khung hình")
            if cam_img is not None:
                input_image_rgb = np.array(Image.open(cam_img).convert("RGB"))

        if input_image_rgb is not None:
            roi_224 = crop_center_224(input_image_rgb)
            caption = f"ROI 224x224 (Nhãn thật: {selected_gt})" if selected_gt else "ROI chuẩn hóa 224x224"
            st.image(roi_224, caption=caption, use_container_width=True)
        else:
            st.info("Chọn ảnh ở thanh bên trái hoặc tải ảnh lên để chạy thử.")

    with col_models:
        st.subheader("Kết quả hai mô hình")
        if input_image_rgb is not None:
            res_ml = p_ml.predict(roi_224) if p_ml is not None else None
            res_dl = p_dl.predict(roi_224, with_explanation=True) if p_dl is not None else None

            c1, c2 = st.columns(2, gap="medium")

            with c1:
                with st.container(border=True):
                    st.markdown("**Nhánh 1: Cổ điển (HSV + LBP + HOG + SVM)**")
                    if res_ml is not None:
                        st.metric(
                            label="Dự đoán",
                            value=res_ml["class_name"].upper(),
                            delta=f"{res_ml['confidence'] * 100:.1f}% | {res_ml['latency_ms']:.1f} ms",
                            delta_color="off",
                        )
                        st.progress(float(res_ml["confidence"]))
                        render_bin_badge(res_ml["action_bin"])
                        st.image(
                            res_ml["visual_explanation"],
                            caption="Biên dạng HOG đè lên ảnh",
                            use_container_width=True,
                        )
                    else:
                        st.warning(ml_err or "Không thể nạp mô hình TV1.")

            with c2:
                with st.container(border=True):
                    st.markdown(f"**Nhánh 2: Học sâu ({dl_label} + Grad-CAM)**")
                    if res_dl is not None:
                        st.metric(
                            label="Dự đoán",
                            value=res_dl["class_name"].upper(),
                            delta=f"{res_dl['confidence'] * 100:.1f}% | {res_dl['latency_ms']:.1f} ms",
                            delta_color="off",
                        )
                        st.progress(float(res_dl["confidence"]))
                        render_bin_badge(res_dl["action_bin"])
                        st.image(
                            res_dl["visual_explanation"],
                            caption=f"Grad-CAM ({res_dl.get('explanation_latency_ms', 0):.1f} ms)",
                            use_container_width=True,
                        )
                    else:
                        st.warning(dl_err or "Không thể nạp mô hình TV2.")

            st.divider()
            st.subheader("Phân phối xác suất 6 lớp")
            p1, p2 = st.columns(2, gap="medium")
            with p1:
                st.caption("Nhánh 1 (SVM)")
                if res_ml is not None:
                    df_p1 = pd.DataFrame({"Lớp": CLASS_NAMES, "Xác suất": res_ml["probabilities"]})
                    st.bar_chart(df_p1, x="Lớp", y="Xác suất")
            with p2:
                st.caption(f"Nhánh 2 ({dl_label})")
                if res_dl is not None:
                    df_p2 = pd.DataFrame({"Lớp": CLASS_NAMES, "Xác suất": res_dl["probabilities"]})
                    st.bar_chart(df_p2, x="Lớp", y="Xác suất")

with tab_bench:
    st.subheader("Bảng đối sánh tổng hợp (Local Benchmark)")
    df_bench = load_csv_df("results/benchmark_comparison.csv")
    if df_bench is not None:
        st.dataframe(df_bench, hide_index=True, use_container_width=True)
    else:
        st.info("Chưa có results/benchmark_comparison.csv. Chạy `python -m src.evaluation.benchmark` để tạo.")

    df_colab = load_csv_df("results/colab_20261119/three_model_comparison/comparison.csv")
    if df_colab is not None:
        st.subheader("Đối sánh 3 kiến trúc Deep Learning (Colab 15 epochs)")
        st.dataframe(df_colab, hide_index=True, use_container_width=True)

    df_pc = load_csv_df("results/benchmark_per_class.csv")
    if df_pc is not None:
        with st.expander("So sánh chi tiết từng lớp (Precision / Recall / F1)", expanded=False):
            st.dataframe(df_pc, hide_index=True, use_container_width=True)

    st.divider()
    st.subheader("Ma trận nhầm lẫn (Confusion Matrix)")
    cm1 = resolve_path("results/cm_classical_standard_test_set.png")
    cm2 = resolve_path("results/cm_dl_standard_test_set.png")
    col_cm1, col_cm2 = st.columns(2)
    if os.path.exists(cm1):
        col_cm1.image(cm1, caption="Nhánh 1: Cổ điển (SVM)", use_container_width=True)
    if os.path.exists(cm2):
        col_cm2.image(cm2, caption="Nhánh 2: Deep Learning (CNN)", use_container_width=True)

    ablation_img = resolve_path("results/member1/ablation.png")
    if os.path.exists(ablation_img):
        st.divider()
        st.subheader("Thí nghiệm Ablation (Nhánh 1)")
        st.image(ablation_img, caption="Đóng góp của HSV, LBP, HOG khi ghép dần", use_container_width=True)

    pipeline_imgs = sorted(glob.glob(resolve_path("results/member1/pipeline_*.png")))
    if pipeline_imgs:
        st.subheader("Minh họa từng bước trích xuất đặc trưng (Nhánh 1)")
        chosen_pipe = st.selectbox("Chọn ảnh minh họa", pipeline_imgs, format_func=os.path.basename)
        st.image(chosen_pipe, use_container_width=True)

    case_img = resolve_path("results/case_tv1_wrong_tv2_right_standard_test_set.png")
    wrong_svm = resolve_path("results/member1/wrong_examples_svm.png")
    if os.path.exists(case_img) or os.path.exists(wrong_svm):
        st.divider()
        st.subheader("Phân tích ca lỗi")
        if os.path.exists(case_img):
            st.image(case_img, caption="Các ca TV1 sai nhưng TV2 đúng", use_container_width=True)
        if os.path.exists(wrong_svm):
            st.image(wrong_svm, caption="Một số ca dự đoán sai của SVM trên tập test", use_container_width=True)

with tab_rules:
    st.subheader("Phạm vi bài toán")
    st.markdown(
        "- **Đơn vật thể (Single-item):** Mỗi ảnh hoặc khung ROI chỉ chứa 1 món rác chính.\n"
        "- **Tiền xử lý chung:** Ảnh đầu vào được crop vùng trung tâm và chuẩn hóa về kích thước `224 x 224 x 3`.\n"
        "- **Tập dữ liệu:** Kaggle Garbage Classification (lọc 6 lớp, audit không trùng lặp chéo) + tập kiểm thử thực tế tại Việt Nam (`data/vn_real_test`)."
    )

    st.divider()
    st.subheader("Quy chuẩn phân loại rác tại nguồn (Việt Nam)")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            "**Thùng Tái Chế (Trắng / Xanh Dương)**\n"
            "- `cardboard`: Bìa cứng, thùng carton\n"
            "- `glass`: Chai lọ thủy tinh\n"
            "- `metal`: Vỏ lon nhôm, hộp thiếc\n"
            "- `paper`: Giấy in, báo, tập vở\n"
            "- `plastic`: Chai nhựa PET, ly nhựa, hộp nhựa"
        )
    with col_b:
        st.markdown(
            "**Thùng Hữu Cơ (Xanh Lá)**\n"
            "- `biological`: Vỏ trái cây, rau củ, thức ăn thừa, lá cây"
        )
