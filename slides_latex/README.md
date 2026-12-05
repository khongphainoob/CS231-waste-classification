# Bộ Slide Báo Cáo Đồ Án CS231 (Overleaf)

File nguồn: [`main.tex`](main.tex). Bản đã biên dịch sẵn: [`main.pdf`](main.pdf) (50 trang).

Ma trận nhầm lẫn MobileNetV4 (`images/cm_mobilenetv4.png`), bảng Precision / Recall / F1 theo lớp, các ô ảnh Grad-CAM và ảnh lỗi (`images/tiles/`) do [`scripts/make_slide_figures.py`](../scripts/make_slide_figures.py) sinh ra từ `weights/mobilenetv4_30ep_local.pth` và `weights/classical_svm_pipeline.pkl` trên 689 ảnh test. Số liệu đi kèm nằm ở `results/slide_figures/`. Chạy lại: `python scripts/make_slide_figures.py`.

Mục 4.2 và 4.5 có thêm các độ đo sát thực tế: Accuracy theo thùng rác, số ảnh sai thùng, recall thấp nhất, ECE, và đánh giá ảnh không phải rác (tỷ lệ từ chối, AUROC). Số liệu lấy từ `results/open_set/` do [`scripts/evaluate_open_set.py`](../scripts/evaluate_open_set.py) sinh ra. Hai hình `ood_rejection.png` và `ood_examples.png` vẽ từ kết quả đó.

Số liệu CNN lấy từ lần chạy Colab ngày 23/11/2026 trên nhánh `feat/member2-deeplearning-integration` (`results/colab_20261123/`): 30 epoch, label smoothing 0,05, thêm ResNet-50, TTA và ensemble. Hình đường cong huấn luyện và ma trận nhầm lẫn ResNet-18 vẫn là của lần chạy 15 epoch ngày 19/11 và được ghi rõ trên slide là "lần chạy đầu".

Slide dựng theo đúng format của slide mẫu [`CV (4).pdf`](../CV%20(4).pdf):

| Thành phần | Giá trị |
| --- | --- |
| Khổ giấy | Beamer `aspectratio=169`, cỡ chữ gốc `11pt` |
| Theme | `Madrid`, màu mặc định |
| Phông chữ | **DejaVu Sans Condensed**; tên lớp, tên hàm dùng Latin Modern Mono |
| Compiler | **XeLaTeX** |
| Footer | `CS231 (Computer Vision)` \| tên phần hiện tại \| số trang |
| Bố cục | Trang bìa, mục lục, 5 phần, mỗi phần có slide chuyển mục tự động |
| Số liệu | Dấu phẩy thập phân (`76,5%`), dấu chấm hàng nghìn (`2.302`) |

---

## 1. Đưa lên Overleaf

1. Vào [Overleaf](https://www.overleaf.com) → **New Project** → **Upload Project** → chọn [`overleaf_slides.zip`](overleaf_slides.zip) (gồm `main.tex` và thư mục `images/`).
2. **Bắt buộc:** vào **Menu → Settings → Compiler** và chọn **XeLaTeX**.
3. Bấm **Recompile**.

Nếu để nguyên pdfLaTeX, Overleaf sẽ báo lỗi `Sai compiler: slide nay can XeLaTeX...` và chữ ra sai phông. Đổi compiler sang XeLaTeX là hết.

Sau khi sửa `main.tex` hoặc thêm ảnh, nén lại `main.tex` cùng thư mục `images/` thành file zip mới để upload.

---

## 2. Việc cần làm trước khi báo cáo

- Điền tên hai thành viên ở dòng `\author{...}` (đang là `Thành viên 1, Thành viên 2`).
- Kiểm tra ngày báo cáo ở dòng `\date{...}`.

---

## 3. Các lệnh dùng chung trong `main.tex`

| Lệnh | Công dụng |
| --- | --- |
| `\heading{...}` | Tiêu đề nhỏ màu xanh kèm đường kẻ, dùng trong slide hai cột |
| `\refline{...}` | Dòng tham khảo cỡ nhỏ ở cuối slide |
| `\rlink{url}{chữ}` | Liên kết màu xanh trong dòng tham khảo |
| `\cls{...}` | Tên lớp, tên hàm (phông mono) |
| `\sample{file}{chú thích}` | Một ô ảnh minh họa có chú thích |
| style `fbox`, `obox`, `arr` | Khối, khối kết quả và mũi tên của sơ đồ TikZ |

Bảng dùng `booktabs`, kéo hết chiều ngang slide bằng `tabular*` hoặc `tabularx` (cột `Y` tự xuống dòng).

---

## 4. Ảnh trong `images/`

- `sample_*.jpg`: 6 ảnh minh họa sáu lớp rác.
- `hog_3panel.png`: ảnh RGB, ảnh xám và trực quan hóa HOG.
- `pipeline_metal_0017.png`: các bước trích đặc trưng thủ công trên một mẫu.
- `aug_5panel.png`: minh họa tăng cường dữ liệu.
- `confusion_matrix_svm.png`, `ablation.png`, `wrong_examples_svm.png`: kết quả SVM.
- `dl_learning_curves.png`, `cm_resnet18.png`: kết quả CNN.
- `ood_rejection.png`, `ood_examples.png`: kết quả trên 11 nhóm ảnh không phải rác. Bộ ảnh nằm ở `data/ood_eval/` (không đưa lên git):

  | Nhóm | Nguồn |
  | --- | --- |
  | Bàn tay | 11k Hands (Afifi, 2019) |
  | Người đưa tay trước camera | HaGRID (CC BY-SA 4.0) |
  | Mặt người | LFW |
  | Điện thoại, ví | ImageNet |
  | Tiền polymer | 13 ảnh cắt từ `CV (4).pdf` |
  | Pin, quần áo, giày, rác còn lại | 4 lớp bị loại của bộ Kaggle |
  | Khung hình trống | Ảnh tổng hợp |
