# Kịch bản thuyết trình và chuẩn bị vấn đáp — CS231

Dành cho hai thành viên tập trước buổi báo cáo. Đi kèm slide [`slides_latex/main.pdf`](../slides_latex/main.pdf) (50 trang) và bảng tra cứu file code [`TRA_CUU_CODE_VAN_DAP.md`](TRA_CUU_CODE_VAN_DAP.md).

Tài liệu gồm 5 phần:

1. [Phân vai và thời gian](#1-phân-vai-và-thời-gian)
2. [Lời nói cho từng slide](#2-lời-nói-cho-từng-slide)
3. [Ngân hàng câu hỏi vấn đáp](#3-ngân-hàng-câu-hỏi-vấn-đáp)
4. [Điểm rủi ro cần xử lý trước buổi báo cáo](#4-điểm-rủi-ro-cần-xử-lý-trước-buổi-báo-cáo)
5. [Checklist trước giờ báo cáo](#5-checklist-trước-giờ-báo-cáo)

Mọi con số trong tài liệu này đã được đối chiếu với code và file kết quả trong repo.

---

## 1. Phân vai và thời gian

Giả định buổi báo cáo có khoảng **20 phút trình bày**. Nếu thầy cô cho ít thời gian hơn, đi nhanh qua các slide đánh dấu ⏩.

| Phần | Slide | Người nói | Thời gian |
| --- | --- | --- | --- |
| Mở đầu, lý do, bài toán | 1–8 | TV1 (nhánh cổ điển) | 2 phút |
| Phương pháp cổ điển: HSV, LBP, HOG, SVM | 9–18 | TV1 | 4 phút |
| Phương pháp CNN, ResNet, Grad-CAM | 19–25 | TV2 (nhánh học sâu) | 3,5 phút |
| Dữ liệu, độ đo, kết quả SVM | 26–36 | TV1 | 4 phút |
| Kết quả CNN, Grad-CAM, đánh giá thực tế | 37–47 | TV2 | 4,5 phút |
| So sánh, kết luận, demo | 48–50 | TV2 nói, TV1 chạy demo | 2 phút |

**Câu chuyển lượt** (nói nguyên văn để chuyển mượt):

- Slide 18 → 19 (TV1 → TV2): *"Đó là nhánh đặc trưng do con người thiết kế. Nhánh thứ hai, mô hình tự học đặc trưng, bạn [tên TV2] sẽ trình bày."*
- Slide 25 → 26 (TV2 → TV1): *"Phần phương pháp đến đây là hết. Phần thực nghiệm, bạn [tên TV1] trình bày dữ liệu và kết quả nhánh cổ điển trước."*
- Slide 36 → 37 (TV1 → TV2): *"SVM dừng ở khoảng 76%. Phần tiếp theo cho thấy CNN cải thiện được bao nhiêu."*

**Ba thông điệp chính**, cả hai người phải nói được nếu bị hỏi bất ngờ:

1. CNN pretrained vượt hẳn đặc trưng thủ công. Trên **cùng 689 ảnh test**, MobileNetV4 đạt 92,5% so với SVM 76,9%.
2. Sai lớp chưa chắc sai thùng. MobileNetV4 sai 52 ảnh nhưng chỉ 7 ảnh bị gợi ý sai thùng rác.
3. Mô hình 6 lớp không tự biết "đây không phải rác". Ngưỡng độ tin cậy giúp được một phần, nhưng chưa đủ.

---

## 2. Lời nói cho từng slide

Mỗi slide gồm lời nói (2–4 câu, nói bằng lời của mình, không đọc chữ trên slide) và điểm cần nhấn mạnh.

### Phần 1–2. Mở đầu và bài toán (TV1)

**Slide 1 — Trang bìa.** *"Chúng em xin trình bày đồ án phân loại rác thải rắn sinh hoạt đơn lẻ tại nguồn. Nhóm so sánh hai hướng: đặc trưng thủ công với học máy, và mạng tích chập sâu."*

**Slide 2 — Nội dung.** Nói lướt 5 phần, không quá 10 giây.

**Slide 3 — Chuyển phần.** Không nói gì, chuyển luôn.

**Slide 4 — Lý do chọn đề tài.** *"Rác phải phân loại tại nguồn, nhưng người bỏ rác dễ bỏ nhầm thùng. Về mặt thị giác, các loại rác khác nhau ở màu, kết cấu bề mặt và hình dạng. Đây chính là ba thứ mà đặc trưng thủ công mô tả được, nên bài toán này phù hợp để so sánh đặc trưng thủ công với CNN."*

**Slide 6 — Phát biểu bài toán.** *"Đầu vào là một ảnh RGB chứa một vật thể rác. Đầu ra là một trong 6 nhãn chất liệu kèm độ tin cậy. Từ nhãn suy ra thùng: biological vào thùng hữu cơ, năm lớp còn lại vào thùng tái chế."*
- Nhấn mạnh: đầu ra có **độ tin cậy p**, phần 4.5 sẽ dùng p để từ chối ảnh lạ.

**Slide 7 — Phạm vi và giả định.** *"Nhóm chỉ xử lý một vật thể trong mỗi ảnh hoặc vùng cắt. Ảnh nhiều vật thể chồng lấn nằm ngoài phạm vi."*
- Nói rõ giả định ngay từ đầu, để khi bị hỏi "sao không detect nhiều vật" thì đã có câu trả lời.

**Slide 8 — Minh họa.** *"Đây là một ảnh mẫu cho mỗi lớp, lấy từ tập test."* ⏩

### Phần 3a. Phương pháp cổ điển (TV1)

**Slide 10 — Tổng quan.** *"Cả hai nhánh nhận cùng một ảnh 224 × 224. Nhánh trên: con người thiết kế đặc trưng, SVM chỉ học cách phân lớp. Nhánh dưới: CNN tự học đặc trưng từ pixel. Hai nhánh cài đặt chung một giao diện `BasePredictor`, nên demo và benchmark gọi giống hệt nhau."*

**Slide 11 — HSV, ý tưởng.** *"Histogram màu đếm có bao nhiêu pixel rơi vào mỗi khoảng màu. Nhóm dùng HSV thay vì RGB vì kênh V tách riêng độ sáng, nên ít bị ảnh hưởng khi ánh sáng thay đổi."*
- Nhấn mạnh dòng cuối slide: histogram **mất thông tin vị trí**. Đây là gốc của lỗi ở slide 36.

**Slide 12 — HSV, cách áp dụng.** *"8 bin mỗi kênh, tổng cộng 512 bin, chuẩn hóa để tổng bằng 1, không phụ thuộc kích thước ảnh. Lưu ý OpenCV lưu kênh H trong khoảng 0–179."* ⏩

**Slide 13 — LBP.** *"LBP so sánh mỗi pixel với các điểm lân cận để tạo mã nhị phân, rồi đếm histogram các mã. Đặc trưng này mô tả kết cấu: nhám như giấy, carton hay láng như nhựa, thủy tinh. Nhóm dùng P = 24, R = 3, chế độ uniform, ra 26 chiều. Trước đó làm mờ Gaussian 3 × 3 để giảm nhiễu nén JPEG."*

**Slide 14 — HOG, ý tưởng.** *"HOG mô tả đường nét: tính hướng gradient, gom theo từng ô thành histogram, rồi chuẩn hóa theo block để ít phụ thuộc độ sáng."*

**Slide 15 — HOG, cách áp dụng.** *"Ảnh xám thu về 128 × 128, ô 16 × 16, 9 hướng, block 2 × 2, ra 1.764 chiều. Ghép ba nhóm được 2.302 chiều, chuẩn hóa rồi PCA giữ 95% phương sai, còn 693 chiều. Scaler và PCA chỉ fit trên train."*
- Nhấn mạnh "**chỉ fit trên train**", để chủ động trả lời trước câu hỏi về rò rỉ dữ liệu.

**Slide 16 — SVM, ý tưởng.** *"SVM tìm biên phân cách sao cho lề rộng nhất. C cân bằng giữa lề rộng và mức phạt điểm vi phạm. Kernel RBF cho biên cong, gamma quyết định độ cong. XGBoost dùng làm mô hình đối chiếu."*

**Slide 17 — SVM, cách áp dụng.** *"Nhóm thử 12 cặp C và gamma, chọn trên validation."* ⏩

**Slide 18 — Minh họa trên một mẫu thật.** *"Đây là toàn bộ pipeline trên một ảnh kim loại: ảnh mã LBP, HOG, ba histogram, và SVM dự đoán metal với xác suất 99%."* → câu chuyển lượt sang TV2.

### Phần 3b. Phương pháp CNN (TV2)

**Slide 19 — CNN, ý tưởng.** *"CNN dùng các bộ lọc tích chập dùng chung trọng số. Tầng đầu học cạnh và màu, tầng sau học hình dạng và chất liệu. Khác với nhánh trước, ở đây không ai thiết kế đặc trưng bằng tay."*

**Slide 20 — LightWasteCNN.** *"Đây là mạng nhóm tự xây, 5 khối Conv stride 2, khoảng 1,3 triệu tham số, train từ đầu. Mục đích là trả lời câu hỏi: không có pretrained thì CNN có thắng SVM không?"*

**Slide 21 — Cách huấn luyện.** *"AdamW, learning rate 2 × 10⁻⁴, giảm theo cosine, label smoothing 0,05, tối đa 30 epoch, early stopping. Checkpoint chọn theo Macro-F1 trên validation, không đụng đến test."*

**Slide 22 — Augmentation.** *"Chỉ áp dụng cho train: lật ngang, xoay ±15°, đổi độ sáng và tương phản nhẹ. Nhóm cố ý không đổi hue mạnh, vì màu là dấu hiệu quan trọng. Đổi hue có thể làm carton nâu trông giống rác hữu cơ."*

**Slide 23 — ResNet.** *"Mạng càng sâu thì gradient càng khó truyền ngược về các tầng đầu. ResNet học phần dư F(x) rồi cộng thêm đường tắt x, nên gradient đi thẳng về được các tầng đầu."*

**Slide 24 — Transfer learning.** *"Ba mạng pretrained trên ImageNet, thay lớp cuối thành 6 đầu ra. 3 epoch đầu chỉ train lớp phân loại, sau đó mới mở toàn mạng, để gradient lớn từ lớp mới khởi tạo không phá trọng số pretrained."*

**Slide 25 — Grad-CAM.** *"Grad-CAM lấy gradient của điểm số lớp dự đoán theo bản đồ đặc trưng ở tầng tích chập cuối, tính trung bình thành trọng số, rồi tổng có trọng số và ReLU. Kết quả cho biết vùng nào đẩy điểm của lớp đó lên. Nhóm nói rõ: Grad-CAM chỉ cho thấy vùng mô hình chú ý, không chứng minh quan hệ nhân quả."* → câu chuyển lượt.

### Phần 4a. Dữ liệu, độ đo, SVM (TV1)

**Slide 27 — Nguồn và gộp lớp.** *"Bộ Kaggle 12 lớp, nhóm gộp ba loại thủy tinh thành glass, lấy tối đa 800 ảnh mỗi lớp cho cân bằng. Bốn lớp pin, quần áo, giày, rác khác không dùng để train, mà để kiểm tra ở mục 4.5."*

**Slide 28 — Phân bố theo lớp.** *"Mỗi lớp 560/120/120 ảnh. Riêng metal chỉ có 769 ảnh nên test còn 89."* ⏩

**Slide 29 — Phân chia.** *"Băm SHA-256 từng file, không có ảnh trùng giữa ba tập. Có hai lần chia: máy cá nhân 689 ảnh test, Colab 716 ảnh test. SVM, XGBoost và MobileNetV4 ở 4.4–4.5 dùng chung lần chia trên máy cá nhân, nên so sánh trực tiếp được."*
- Đây là câu hỏi gần như chắc chắn bị hỏi. Xem câu D1 ở phần 3.

**Slide 30 — Độ đo.** *"Ngoài Accuracy, nhóm dùng Macro-F1 để lớp nào cũng có trọng số bằng nhau, và đo độ trễ trên CPU."* ⏩

**Slide 31 — Vì sao đo theo thùng.** *"Nhầm nhựa thành thủy tinh thì vẫn đúng thùng tái chế. Nhầm nhựa thành rác hữu cơ thì làm bẩn thùng hữu cơ. Accuracy không phân biệt được hai lỗi này, nên nhóm đo thêm Accuracy theo thùng, số ảnh sai thùng, Recall thấp nhất và ECE."*

**Slide 32 — Ảnh không phải rác.** *"Softmax luôn cộng lại bằng 1, nên mô hình 6 lớp luôn chọn một nhãn, kể cả khi camera nhìn thấy bàn tay. Nhóm đặt ngưỡng τ trên độ tin cậy, chọn trên validation sao cho vẫn giữ 95% ảnh rác hợp lệ. Dưới ngưỡng thì trả về 'Không xác định'."*

**Slide 33 — Chọn tham số SVM.** *"C = 3, gamma = 0,0005, Accuracy validation 72,6%. Gamma lớn hơn thì biên quá hẹp, Accuracy giảm hơn 12 điểm."*

**Slide 34 — SVM trên test.** *"Accuracy 76,5%, hơn XGBoost gần 10 điểm trên cùng bộ đặc trưng, và nhanh hơn: 31,5 ms mỗi ảnh."*

**Slide 35 — Ablation.** *"Từng nhóm đặc trưng riêng lẻ chỉ đạt 45–65%. Ghép màu với hình dạng tăng khoảng 10 điểm. Thêm LBP tăng thêm 1,2 điểm. Nghĩa là ba nhóm bổ sung cho nhau."*

**Slide 36 — Lỗi SVM.** *"Lỗi nhiều nhất là nhựa bị đoán thành thủy tinh, 17 ảnh, vì cùng trong suốt. Nguyên nhân chính: histogram HSV tính trên toàn ảnh, nên khi vật thể trong suốt thì màu nền chi phối."* → câu chuyển lượt.

### Phần 4b. CNN và đánh giá thực tế (TV2)

**Slide 37 — Lần chạy đầu.** *"Sau 15 epoch, ResNet-18 đạt 93,6% trên test. Train đạt 99,1% nhưng validation chỉ 94,9%, nên cần cải thiện khả năng tổng quát hóa."* ⏩

**Slide 38 — ResNet-18 lần đầu.** ⏩ Chỉ nói: *"biological đúng cả 120 ảnh, lỗi dồn vào glass, metal, plastic, giống SVM."*

**Slide 39 — Sau khi tối ưu.** *"Tăng lên 30 epoch, giảm learning rate, thêm label smoothing. Cả ba mô hình đều tăng, MobileNetV4 tăng nhiều nhất. ResNet-50 chính xác nhất, 95,3%, nhưng chậm gấp đôi ResNet-18 trên CPU."*

**Slide 40 — TTA và ensemble.** *"TTA lật ngang tăng 0,4–0,7 điểm nhưng gấp đôi thời gian. Ensemble không vượt ResNet-50 + TTA, nên nhóm không chọn."*

**Slide 41 — MobileNetV4 theo lớp.** *"Đây là mô hình dùng cho demo, chạy trên cùng 689 ảnh test với SVM: 92,5%. Yếu nhất là glass, Recall 85,8%, chủ yếu do bị nhầm sang plastic."*

**Slide 42 — Grad-CAM ảnh đúng.** *"Vùng nóng nằm trên vật thể: cổ lọ thủy tinh, mặt tờ giấy, mặt bánh mì mốc. Riêng plastic, mô hình nhìn nhiều vào nhãn dán. Đây là dấu hiệu mô hình học cả những gợi ý không phải chất liệu."*

**Slide 43 — Grad-CAM ảnh sai.** *"Các ảnh này sai dù độ tin cậy trên 90%. Lọ thủy tinh có nắp kim loại bị đoán là metal: Grad-CAM cho thấy vùng nóng nằm đúng ở hàng nắp. Dù vậy, 45 trên 52 ảnh sai vẫn đúng thùng tái chế."*

**Slide 44 — Theo thùng rác.** *"Accuracy theo thùng 99,0%, chỉ 7/689 ảnh bị gợi ý sai thùng, so với 44 ảnh của SVM. SVM có ECE thấp hơn, nhưng vì độ tin cậy của SVM thấp đều nên khó dùng để từ chối ảnh lạ."*

**Slide 45 — Bộ ảnh không phải rác.** *"Nhóm gom 11 nhóm ảnh: bàn tay, mặt người, điện thoại, ví, tiền, và bốn lớp rác bị loại. CNN tách ảnh lạ tốt hơn SVM ở 10/11 nhóm, trừ khung hình trống."*

**Slide 46 — Tỷ lệ bị từ chối.** *"Với ngưỡng τ = 0,54, MobileNetV4 từ chối 13–54% ảnh lạ. Ca khó nhất là người đưa tay trước camera, chỉ bị từ chối 23%."*

**Slide 47 — Ví dụ.** *"Ví dụ: ảnh mặt người bị SVM gợi ý vào thùng hữu cơ. Kết luận: ngưỡng giúp được một phần nhưng chưa đủ."* ⏩

### Phần 5. Kết luận (TV2)

**Slide 49 — So sánh.** *"Tổng kết: ResNet-50 chính xác nhất, MobileNetV4 cân bằng nhất cho demo: 92,9% ở 56 FPS trên CPU. LightWasteCNN train từ đầu vẫn hơn SVM 2,4 điểm và nhanh hơn khoảng 3,4 lần."*
- Lưu ý dòng chú thích: SVM đo trên 689 ảnh, CNN đo trên 716 ảnh. Đọc ra chủ động, đừng để bị hỏi.

**Slide 50 — Kết luận.** Đọc 3 kết quả, 3 hạn chế. Kết thúc: *"Đó là phần trình bày của nhóm. Nhóm xin demo nhanh, sau đó xin nhận câu hỏi."*

**Demo (1 phút):** chạy `run_demo.bat`. Thứ tự đã tập trước: một chai nhựa (đúng), một tờ giấy (đúng), rồi đưa bàn tay vào khung để thấy "Không xác định" hoặc thấy mô hình bị lừa. Cả hai trường hợp đều nói được: *"đây đúng là hạn chế nhóm đã nêu ở slide 46."*

---

## 3. Ngân hàng câu hỏi vấn đáp

Mỗi câu gồm **trả lời ngắn** (nói trong 20–30 giây) và, nếu có, **file cần mở**. Câu có dấu ⚠️ là câu dễ bị bắt lỗi, nên tập kỹ.

### A. Bài toán và dữ liệu

**A1. Sao không dùng object detection như YOLO để xử lý nhiều vật thể?**
Phạm vi đồ án là phân loại một vật thể trong vùng cắt (slide 7). Mục tiêu là so sánh đặc trưng thủ công với CNN trên cùng bài toán phân loại. Detection là hướng mở rộng: detector cắt từng vật, rồi đưa vào bộ phân loại hiện tại.

**A2. Vì sao chọn bộ Kaggle này, nó có hạn chế gì?** ⚠️
Bộ có nhãn sẵn, đủ 6 chất liệu cần thiết, và có thêm 4 lớp dùng làm ảnh lạ. Hạn chế: ảnh **thu thập từ web**, nhiều ảnh nền trắng, chụp đẹp, có cả watermark, nên khác ảnh camera tại thùng rác. Đây là rủi ro domain shift. Có nghiên cứu cho thấy mô hình đạt khoảng 97% trên TrashNet chỉ còn khoảng 37% trên ảnh rác thực tế ở Sri Lanka. Nhóm nêu điều này ở hạn chế: chưa đủ ảnh tự chụp tại Việt Nam.

**A3. Vì sao lấy 800 ảnh mỗi lớp mà không dùng hết?**
Để cân bằng lớp. Glass sau khi gộp có 2.011 ảnh, gấp đôi các lớp khác; nếu dùng hết, mô hình sẽ thiên về glass. Metal chỉ có 769 ảnh nên test của metal còn 89.
File: `data/download_and_split.py` → `process_and_split()`.

**A4. Làm sao chắc không rò rỉ dữ liệu giữa train và test?** ⚠️
Băm SHA-256 từng file, không có file trùng byte giữa ba tập. Scaler, PCA và siêu tham số chỉ fit hoặc chọn trên train và validation. Test chỉ chạy một lần ở cuối.
Thừa nhận nếu bị hỏi sâu: SHA-256 chỉ bắt **ảnh giống hệt từng byte**. Hai ảnh của cùng một vật chụp khác góc, hay cùng ảnh nhưng resize khác, thì không bắt được. Muốn chặt hơn cần perceptual hash.
File: `src/member2_deeplearning/audit_data.py` → `audit_dataset()`.

**A5. Vì sao chỉ có 2 thùng, trong khi luật bắt chia 3 nhóm?**
Luật BVMT 2020 chia thành tái chế, thực phẩm và còn lại. Bộ dữ liệu chỉ có nhãn cho hai nhóm đầu, nên hệ thống chỉ phủ hai nhóm đó (chú thích slide 45). Lớp "trash" (rác còn lại) của Kaggle quá đa dạng nên nhóm để làm ảnh kiểm tra.

### B. Đặc trưng thủ công và SVM

**B1. Vì sao HSV mà không phải RGB?**
RGB trộn màu với độ sáng: cùng một vật dưới đèn sáng và tối cho giá trị RGB rất khác. HSV tách độ sáng ra kênh V, kênh H giữ sắc màu ổn định hơn.

**B2. Vì sao 8 bin mỗi kênh?**
8³ = 512 bin. Ít bin quá thì không phân biệt được màu; nhiều quá (ví dụ 16³ = 4.096) thì vector thưa, mỗi bin có ít pixel, nhiễu hơn. 512 là mức thường dùng, cân bằng hai bên.

**B3. LBP "uniform" là gì, vì sao 26 chiều?**
Mẫu uniform có tối đa 2 lần chuyển 0↔1 khi đọc theo vòng. Đó là các mẫu cạnh, góc, vùng phẳng. Với P = 24 có P + 1 = 25 mẫu uniform, cộng 1 ô gộp tất cả mẫu còn lại, ra 26. Chế độ `uniform` trong scikit-image còn bất biến khi xoay.
File: `src/member1_classical/feature_extractor.py` → `lbp_histogram()`.

**B4. HOG có bất biến khi xoay không?**
Không. HOG bất biến một phần với độ sáng (nhờ chuẩn hóa L2-Hys theo block), nhưng xoay vật là histogram hướng thay đổi. Vì vậy HOG một mình chỉ đạt 65,2% (ablation, slide 35).

**B5. Vì sao HOG chạy trên ảnh 128 × 128 mà không phải 224?**
Để vector HOG không quá dài so với màu và LBP. Ở 224 với ô 16 × 16, vector khoảng 6.000 chiều, lấn át 512 chiều HSV và 26 chiều LBP. Ở 128 còn 1.764 chiều.

**B6. Vì sao cần StandardScaler trước PCA?**
PCA tìm hướng có phương sai lớn nhất. Nếu không chuẩn hóa, nhóm đặc trưng nào có thang giá trị lớn sẽ chiếm hết các thành phần chính. SVM RBF cũng tính khoảng cách, nên cũng cần cùng thang đo.

**B7. Vì sao PCA giữ 95% phương sai, còn 693 chiều?**
Giảm từ 2.302 xuống 693 chiều giúp SVM train nhanh hơn và bớt nhiễu, mà vẫn giữ gần hết thông tin. 95% là ngưỡng hay dùng. Nhóm **chưa thử** các mức khác như 90% hay 99%; nếu bị hỏi thì nói thẳng là hướng thử tiếp.

**B8. C và gamma của SVM RBF nghĩa là gì?**
C lớn thì phạt nặng điểm vi phạm, biên ôm sát dữ liệu train, dễ overfit. Gamma lớn thì mỗi điểm chỉ ảnh hưởng vùng rất gần, biên ngoằn ngoèo. Slide 33 cho thấy gamma = 0,002 làm Accuracy rơi hơn 12 điểm, đúng dấu hiệu overfit.

**B9. Vì sao SVM thắng XGBoost?**
Sau PCA, các đặc trưng là tổ hợp tuyến tính, dày đặc, liên tục. SVM RBF làm việc tốt với khoảng cách trong không gian như vậy. XGBoost chia theo từng ngưỡng của từng chiều riêng lẻ, mạnh với dữ liệu dạng bảng có ý nghĩa từng cột, kém hơn khi từng chiều PCA không có nghĩa riêng.

**B10. SVM 76,5% hay 76,9%? Sao slide có hai số?** ⚠️
- 76,5% là nhãn từ `predict()`, tức theo biên quyết định của SVM.
- 76,9% là nhãn có xác suất cao nhất từ `predict_proba()`.
- SVM không tự có xác suất: `probability=True` khiến scikit-learn fit thêm Platt scaling, dùng cross-validation nội bộ, nên hai cách có thể ra nhãn khác nhau ở vài ảnh.
- Mục 4.5 cần xác suất để đặt ngưỡng, nên dùng 76,9%.

File: `src/member1_classical/train_ml.py` → `build_pipeline(..., probability=True)`.

**B11. Sao Accuracy SVM trên test (76,5%) lại cao hơn validation (72,6%)?**
Hai tập chỉ khoảng 700 ảnh. Với Accuracy khoảng 75% trên 700 ảnh, khoảng tin cậy 95% xấp xỉ ±3,2 điểm, nên chênh 4 điểm gần với mức dao động ngẫu nhiên. Test cũng ít ảnh metal hơn (89 ảnh), mà metal là lớp khó.

**B12. Vì sao không dùng cross-validation?**
Nhóm dùng một tập validation cố định để hai nhánh chọn mô hình theo cùng một cách. CNN train mỗi lần mất nhiều thời gian, nên k-fold rất tốn. Với SVM có thể làm 5-fold. Đây là điểm cải thiện nếu có thêm thời gian.

### C. CNN, transfer learning, Grad-CAM

**C1. Vì sao CNN thắng đặc trưng thủ công?**
Đặc trưng thủ công bị cố định: histogram màu toàn ảnh không biết đâu là vật, đâu là nền. CNN học được đặc trưng phân cấp và theo vị trí. Pretrained ImageNet đã thấy hơn một triệu ảnh, nên đã biết về cạnh, kết cấu, hình dạng vật thể. Bằng chứng: trên cùng 689 ảnh test, 92,5% so với 76,9%.

**C2. Vậy đặc trưng thủ công còn dùng làm gì?**
Nhẹ, nhanh, không cần GPU, dễ giải thích từng chiều. Không cần dữ liệu lớn để học đặc trưng. Nhưng LightWasteCNN đã nhanh hơn SVM (9,3 ms so với 31,5 ms) mà vẫn chính xác hơn, nên trong bài toán này lợi thế tốc độ của đặc trưng thủ công không còn.

**C3. Transfer learning khác train từ đầu thế nào? Bằng chứng trong đồ án?**
Transfer learning khởi tạo bằng trọng số đã học trên ImageNet, chỉ cần tinh chỉnh. LightWasteCNN train từ đầu đạt 78,9%. MobileNetV4 pretrained, chỉ nặng gấp khoảng 2 lần, đạt 92,9%. Với 3.360 ảnh train thì pretrained là rất quan trọng.

**C4. Warm-up đóng băng backbone 3 epoch để làm gì?**
Lớp cuối mới thay có trọng số ngẫu nhiên, gradient ban đầu rất lớn. Nếu mở toàn mạng ngay, gradient này phá hỏng trọng số pretrained. Train lớp cuối trước 3 epoch, sau đó mới fine-tune toàn mạng. Khi đóng băng, BatchNorm cũng giữ ở chế độ eval để không cập nhật thống kê.
File: `src/member2_deeplearning/model_factory.py` → `set_backbone_trainable()`; `train_cnn.py` → `_freeze_bn_if_backbone_frozen()`.

**C5. Label smoothing là gì, sao dùng?** ⚠️
Với hệ số 0,05 và 6 lớp, nhãn đúng được đặt mục tiêu khoảng 0,958 thay vì 1, mỗi lớp còn lại khoảng 0,008 thay vì 0. Mô hình không bị ép đẩy xác suất về 100%. Kết quả là bớt quá tự tin, tổng quát hóa tốt hơn.
File: `train_cnn.py` → `nn.CrossEntropyLoss(label_smoothing=...)`.

**C6. Vì sao chọn checkpoint theo Macro-F1 mà không theo Accuracy hay loss?**
Macro-F1 cho mỗi lớp trọng số như nhau, không để lớp dễ che lớp khó. Loss có thể giảm trong khi số ảnh đúng không đổi. Nếu Macro-F1 bằng nhau thì chọn checkpoint có validation loss thấp hơn.
File: `train_cnn.py`, đoạn so sánh `va["macro_f1"] > best_f1`.

**C7. Dấu hiệu overfitting và cách xử lý?**
Lần chạy đầu, ResNet-18 đạt 99,1% trên train nhưng validation chỉ 94,9% (slide 37). Cách xử lý: augmentation, weight decay 10⁻⁴, label smoothing, giảm learning rate, early stopping, chọn checkpoint theo validation.

**C8. Vì sao demo dùng MobileNetV4 mà không dùng ResNet-50 chính xác nhất?**
ResNet-50 mất 130 ms mỗi ảnh trên CPU (7,7 FPS), MobileNetV4 mất 17,7 ms (56,5 FPS). Đổi lại chỉ thua 2,4 điểm Accuracy. Camera tại thùng rác chạy trên CPU cần thời gian thực.

**C9. Vì sao ảnh vào là 224 × 224, chuẩn hóa theo ImageNet?**
Các mạng pretrained được huấn luyện với kích thước và mean/std đó; đầu vào khác phân phối thì trọng số pretrained hoạt động kém. LightWasteCNN cũng dùng chung để hai nhánh nhận cùng đầu vào.

**C10. Grad-CAM lấy ở tầng nào, vì sao?**
Tầng không gian cuối trước global pooling: `blocks[-1]` cho MobileNetV4, `layer4[-1]` cho ResNet, `features[-1]` cho LightWasteCNN. Tầng cuối có ngữ nghĩa cao nhất mà vẫn còn thông tin vị trí (7 × 7); sau pooling thì mất vị trí.
File: `model_factory.py` → `gradcam_target_layer()`; `gradcam_viz.py` → `generate_heatmap()`.

**C11. Grad-CAM có hạn chế gì?** ⚠️
- Độ phân giải thô: bản đồ 7 × 7 phóng lên 224 × 224, nên không chính xác đến pixel.
- Bước lấy trung bình gradient khiến Grad-CAM không đảm bảo phản ánh đúng vùng mô hình thực sự dùng. Có bài báo đề xuất HiResCAM để khắc phục.
- Chỉ cho biết tương quan, không phải nhân quả. Nhóm đã ghi điều này trên slide 25.

**C12. Grad-CAM cho thấy plastic dựa vào nhãn dán. Đó là vấn đề không?**
Có. Đó là "shortcut": nhiều chai nhựa trong bộ dữ liệu có nhãn dán, nên mô hình học nhãn dán thay vì chất liệu. Chai nhựa không nhãn hoặc chai thủy tinh có nhãn có thể bị nhầm. Hướng xử lý: thêm ảnh đa dạng, hoặc augmentation che bớt vùng nhãn (random erasing).

**C13. TTA là gì, vì sao không dùng trong demo?**
Dự đoán trên ảnh gốc và ảnh lật ngang, rồi lấy trung bình xác suất. Tăng 0,4–0,7 điểm nhưng gấp đôi thời gian. Với demo thời gian thực thì không đáng.

### D. Đánh giá và số liệu

**D1. SVM đo trên 689 ảnh, CNN đo trên 716 ảnh. So sánh vậy có công bằng không?** ⚠️ Câu này gần như chắc chắn bị hỏi.
Đúng là bảng slide 49 trộn hai lần chia, nên nhóm ghi rõ ở chú thích. Để so sánh công bằng, nhóm train lại MobileNetV4 trên máy cá nhân với **đúng lần chia của SVM** (cùng mã băm danh sách file `d6adbd5e…`) và đánh giá trên **cùng 689 ảnh**: 92,5% so với 76,9% (slide 41, 44). Khoảng cách 15 điểm lớn hơn nhiều so với chênh lệch do khác tập test.

**D2. 95,3% (ResNet-50) và 94,3% (ResNet-18) khác nhau có ý nghĩa không?**
Không chắc. Trên 716 ảnh, đó là 682 so với 675 ảnh đúng, tức chênh 7 ảnh. Khoảng tin cậy khoảng ±1,6 điểm, nên chênh 1 điểm chưa đủ kết luận. Nhóm chỉ kết luận chắc chắn ở các khoảng cách lớn: CNN pretrained so với SVM, pretrained so với train từ đầu.

**D3. ECE là gì? Sao SVM có ECE tốt hơn mà nhóm vẫn chọn CNN?**
ECE đo độ lệch giữa độ tin cậy mô hình báo ra và tỷ lệ đúng thật (chia 15 khoảng). SVM ECE 2,8%, CNN 4,7%: độ tin cậy của SVM khớp thực tế hơn. Nhưng độ tin cậy của SVM thấp đều cho mọi ảnh, nên không tách được ảnh rác với ảnh lạ (AUROC thấp hơn ở 10/11 nhóm). Hiệu chỉnh tốt không đồng nghĩa với phân biệt tốt.

**D4. AUROC trong mục 4.5 đo gì?**
Lấy độ tin cậy cao nhất làm điểm số. AUROC là xác suất một ảnh rác ngẫu nhiên có điểm cao hơn một ảnh lạ ngẫu nhiên. Bằng 1 là tách hoàn toàn, 0,5 là đoán bừa. Ưu điểm: không phụ thuộc ngưỡng τ.

**D5. τ chọn thế nào, sao không chọn trên tập ảnh lạ?**
Chọn trên validation (chỉ có ảnh rác) sao cho giữ 95% ảnh rác hợp lệ. Không chọn trên ảnh lạ, vì thực tế không biết trước người dùng sẽ đưa vật lạ gì vào. Chọn theo tập ảnh lạ là gian lận, giống tune trên test. MobileNetV4: τ = 0,537; SVM: τ = 0,305.
File: `app/web_demo/demo_config.json`; `scripts/evaluate_open_set.py`.

**D6. Khung hình trống thì SVM tốt hơn CNN (0,91 so với 0,59), vì sao?**
Khung trống gần như không có cạnh hay kết cấu, nên đặc trưng của SVM rất khác ảnh rác và độ tin cậy thấp. CNN lại đoán tự tin là cardboard (94/100 ảnh), có thể vì bộ dữ liệu nhiều ảnh carton nền trơn. Trong demo, có thể chặn trường hợp này bằng cách kiểm tra phương sai ảnh trước khi gọi mô hình.

**D7. Độ trễ đo thế nào cho công bằng?**
Cùng CPU, warm-up 3 lần trước khi đo, chỉ tính tiền xử lý và suy luận. Không tính đọc file, resize, hay vẽ HOG và Grad-CAM (`with_explanation=False`).
File: `src/evaluation/benchmark.py` → `_warmup_predictors()`, `_predict_fast()`.

### E. Thực tế, demo, hướng phát triển

**E1. Đưa vào thực tế thì cần gì thêm?**
1. Thu ảnh tự chụp tại Việt Nam để đo và giảm domain shift.
2. Thêm lớp "không phải rác" huấn luyện trực tiếp, thay vì chỉ dựa vào ngưỡng.
3. Detector để xử lý nhiều vật thể.
4. Nhóm thứ ba "rác còn lại" theo luật BVMT 2020.

**E2. Nếu camera thấy bàn tay đang cầm rác thì sao?**
Đây là ca khó nhất: "người đưa tay trước camera" chỉ bị từ chối 23%. Ảnh train không có tay người, nên mô hình chưa học bỏ qua tay. Cần thêm ảnh có tay cầm rác vào train.

**E3. Demo chạy được trên máy yếu không?**
MobileNetV4 17,7 ms mỗi ảnh trên CPU, checkpoint 9,7 MiB, chạy được trên laptop không GPU. Demo có làm mượt qua nhiều khung hình để nhãn không nhảy liên tục.

**E4. Hai thành viên chia việc thế nào, làm sao ghép được?**
TV1 làm nhánh cổ điển (`src/member1_classical/`), TV2 làm nhánh CNN (`src/member2_deeplearning/`). Cả hai kế thừa `BasePredictor`, trả về cùng một dictionary 8 trường, nên demo và benchmark gọi giống nhau mà không cần biết bên trong.
File: `src/base_predictor.py`.

### F. Câu hỏi về code

Bảng tra file và hàm đã có ở [`TRA_CUU_CODE_VAN_DAP.md`](TRA_CUU_CODE_VAN_DAP.md). Dưới đây là những câu thầy cô hay bắt mở code và giải thích từng dòng.

**F1. "Mở code chỗ trích đặc trưng."** → `src/member1_classical/feature_extractor.py`, hàm `extract()`: gọi `preprocess()` → `color_histogram()` → `lbp_histogram()` → `hog_features()` → `np.concatenate`. Nhớ trỏ vào `cv2.calcHist` với miền `[0, 180, 0, 256, 0, 256]` và giải thích H chỉ đến 180.

**F2. "Chứng minh PCA chỉ fit trên train."** → `src/member1_classical/train_ml.py`: `build_pipeline()` gói Scaler, PCA, SVC vào một `Pipeline`. `pipe.fit(X_train, y_train)` chỉ nhận train; val và test chỉ đi qua `predict`.

**F3. "Chỗ nào chọn siêu tham số, có dùng test không?"** → `tune_svm(X_train, y_train, X_val, y_val, cfg)`: chữ ký hàm không nhận test.

**F4. "Augmentation chỉ áp cho train ở đâu?"** → `src/member2_deeplearning/dataset_aug.py`, `SimpleTransform.__call__`: khối `if self.is_train:`. Val và test tạo với `get_transforms(False)`.

**F5. "Grad-CAM tính thế nào, chỉ từng bước."** → `gradcam_viz.py`, `generate_heatmap()`:
1. Forward hook lưu activation `A`.
2. `torch.autograd.grad(logits[0, c], A)` lấy gradient.
3. `.mean(dim=(2, 3))` tính trọng số α.
4. `relu((α · A).sum(dim=1))` rồi chia max để chuẩn hóa.
5. `cv2.resize` lên 224.

**F6. "Mô hình nhận ra checkpoint giả thế nào?"** → `predictor_dl.py`: kiểm tra `checkpoint_kind == "trained"` và thứ tự `class_names` khớp `CLASS_NAMES`, sai là báo lỗi ngay. Checkpoint MobileNetV4 dùng trong demo còn lưu mã băm danh sách file dữ liệu `d6adbd5e…`, khớp với `results/dataset_audit.json`.

**F7. "Đường dẫn tiếng Việt đọc ảnh thế nào?"** → `src/utils.py`, `read_image_bgr()`: dùng `np.fromfile` + `cv2.imdecode`, vì `cv2.imread` không đọc được đường dẫn có dấu trên Windows.

**F8. "Ngưỡng 'Không xác định' trong demo nằm đâu?"** → `app/web_demo/server.py`: `accepted = conf >= slot.tau`. Giá trị τ đọc từ `demo_config.json`.

**F9. "LightWasteCNN không có MaxPool à?"** → Đúng. `model_factory.py` dùng Conv stride 2 để vừa trích đặc trưng vừa giảm kích thước, rồi `AdaptiveAvgPool2d(1)` ở cuối. Ít tầng hơn, ít tham số hơn (khoảng 1,28 triệu).

**F10. "Vì sao kết quả chạy lại giống nhau?"** → seed 42 cho chia dữ liệu, `random_state=42` cho PCA và SVC, seed khi train CNN. Riêng CNN trên GPU có thể chênh nhẹ do thuật toán cuDNN không tất định.

---

## 4. Điểm rủi ro cần xử lý trước buổi báo cáo

Các điểm dưới đây là chỗ slide nói một đằng mà code trên nhánh `main` lại khác. Nếu thầy cô yêu cầu mở code, nhóm sẽ bị lúng túng.

**R1. Label smoothing và ResNet-50.** ✅ Đã merge nhánh `feat/member2-deeplearning-integration` vào `main` trên máy (chưa push lên GitHub).
- Khi bị hỏi, mở `src/member2_deeplearning/train_cnn.py` và chỉ dòng `criterion = nn.CrossEntropyLoss(label_smoothing=opts["label_smoothing"])`.
- ResNet-50 nằm trong `SUPPORTED_MODELS` ở `model_factory.py`.
- Lệnh huấn luyện thật của lần chạy báo cáo nằm trong `notebooks/04_Colab_Local_Content_Comparison.ipynb`: `--lr 0.0002 --label_smoothing 0.05 --epochs 30 --patience 8`.

**R2. `configs/config.yaml`.** ✅ Đã sửa cho khớp slide 21: `learning_rate: 0.0002`, `epochs: 30`, `early_stopping_patience: 8`, `label_smoothing: 0.05`, batch 32, weight decay 10⁻⁴.

**R3. Tên thành viên và ngày trên trang bìa.** ✅ Đã điền `Huy Hoàng, Thành Huy` và `Ngày 05 tháng 12 năm 2026`. Đổi lại ngày nếu lịch báo cáo khác.

**R4. Hai lần chia dữ liệu.** Đã có câu trả lời D1. Cả hai người phải trả lời được giống nhau.

---

## 5. Checklist trước giờ báo cáo

**Trước một ngày**
- [ ] Xử lý R3 (R1, R2 đã xong).
- [ ] Mỗi người tập riêng phần mình 2 lần, bấm giờ.
- [ ] Tập chung 1 lần, có người đóng vai thầy cô hỏi các câu ⚠️.
- [ ] Mỗi người tự trả lời được 3 thông điệp chính ở phần 1 và câu D1.

**Trước 30 phút**
- [ ] Mở sẵn VS Code với: `feature_extractor.py`, `train_ml.py`, `dataset_aug.py`, `train_cnn.py`, `gradcam_viz.py`, `base_predictor.py`, `app/web_demo/server.py`.
- [ ] Chạy thử `run_demo.bat`: camera bật được, mô hình tải xong, thấy đủ hai mô hình.
- [ ] Chuẩn bị sẵn vật demo: chai nhựa, tờ giấy, một vật lạ.
- [ ] Mở sẵn `slides_latex/main.pdf` ở chế độ trình chiếu, kiểm tra slide 41–43 hiện rõ ảnh.
- [ ] Phương án dự phòng nếu camera lỗi: bấm phím `3` (Thư viện ảnh) trong web demo, chọn "Tập test" hoặc "Ngoài phạm vi". `data/demo_images/` hiện đang trống, nên đừng dựa vào mục "Ảnh demo".

**Khi bị hỏi câu không biết:** nói thẳng *"phần này nhóm chưa thử"*, rồi nêu cách sẽ làm. Đừng đoán số liệu.

---

## Nguồn tham khảo cho phần chuẩn bị câu hỏi

- [Câu hỏi phỏng vấn thị giác máy tính (compile-n-run)](https://compile-n-run.pages.dev/docs/fundamental/interview/machine-learning-interviews/computer-vision-questions)
- [HOG vs. CNN (Medium)](https://medium.com/@entrepreneurbilal10/hog-vs-cnn-unveiling-the-power-of-image-classification-a3d1585d76e8)
- [Draelos và Carin — Use HiResCAM instead of Grad-CAM (arXiv 2011.08891)](https://arxiv.org/pdf/2011.08891)
- [Hạn chế của Grad-CAM (Coding Ninjas)](https://www.naukri.com/code360/library/grad-cam)
- [Transfer learning trong phỏng vấn (Educative)](https://www.educative.io/courses/ai-engineer-interview-prep/transfer-learning)
- [The Garbage Dataset (GD) — arXiv 2602.10500](https://arxiv.org/html/2602.10500v1): nêu bộ Kaggle 12 lớp dựa trên ảnh tuyển chọn hoặc lấy từ web.
- [Phân loại rác ở Sri Lanka (Hugging Face)](https://huggingface.co/datasets/logeesan21112/waste-classification-sri-lanka) và [arXiv 2602.07463](https://arxiv.org/html/2602.07463v1): domain shift giữa bộ dữ liệu công khai và rác thực tế.
- [CS231n tiếng Việt — Phân loại ảnh](https://damminhtien.github.io/cs231n-vietnamese/classification)
