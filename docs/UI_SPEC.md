# TÀI LIỆU ĐẶC TẢ GIAO DIỆN & TRẢI NGHIỆM NGƯỜI DÙNG (UI/UX SPECIFICATION)
## Plant Disease Detection AI — Sprint 05: Frontend Hardening, Demo Readiness & Dual-Model Integration
**Học phần:** Xử lý ảnh và Thị giác máy tính  
**Nhóm thực hiện:** Nhóm 11  
**Tác giả:** Lead Frontend Engineer & UI/UX Designer  
**Phiên bản:** `5.0.0-sprint05`  
**Ngày cập nhật:** 25/10/2026  

---

## 1. TỔNG QUAN DỰ ÁN & MỤC TIÊU SPRINT 05

### 1.1. Bối cảnh dự án
Hệ thống **Plant Disease Detection AI** là ứng dụng hỗ trợ phát hiện sớm và chẩn đoán mầm bệnh trên lá cây nông nghiệp thông qua hình ảnh số, kết hợp giữa kỹ thuật xử lý ảnh truyền thống và mạng nơ-ron học sâu (Deep Convolutional Neural Networks). Dự án nghiên cứu thực nghiệm đối chuẩn 2 kiến trúc:
1. **CNN Baseline:** Mạng tích chập 3 khối (Conv2D-BN-ReLU-MaxPool) tùy biến từ đầu (huấn luyện trên Machine A).
2. **MobileNetV2:** Mạng học chuyển giao (Transfer Learning) tối ưu hóa cho thiết bị biên với Inverted Residuals và Linear Bottlenecks (huấn luyện trên Machine B).

### 1.2. Trọng tâm Sprint 05 — Frontend Hardening, Demo Readiness & Dual-Model Integration
- **Gia cố & Ổn định hóa Giao diện (Frontend Hardening):** Đảm bảo 100% tiếng Việt chuyên nghiệp, xử lý xoay ảnh EXIF tự động, kiểm soát toàn diện các trạng thái trống, lỗi, loading và chẩn đoán thành công.
- **Sẵn sàng tiếp nhận Mô hình Kép (Dual Model Readiness):** Bộ điều hợp `InferenceAdapter` kiểm định nghiêm ngặt metadata (`class_names`, `preprocessing`, `input_shape`) theo hợp đồng ML. Tự động phát hiện mô hình từ `artifacts/models/` hoặc `artifacts/runs/`, không nhầm lẫn giữa CNN và MobileNetV2.
- **Phân định rõ ràng Thang đo (Confidence vs Test Accuracy):** Phân biệt tường minh giữa điểm tin cậy Softmax trên ảnh đang xét với độ chính xác kiểm nghiệm trên toàn bộ tập dữ liệu (Test Accuracy).
- **Tích hợp Hợp đồng Dữ liệu EDA:** Đọc trực tiếp và trực quan hóa kết quả FAST EDA đã xác minh từ Kaggle (54.305 ảnh, 38 lớp) cùng ánh xạ nhãn chuẩn đã khóa (`datasets/splits/class_names.json`).
- **Tối ưu hóa Trình diễn (Demo & Presentation Readiness):** Hoàn thiện Chế độ Thuyết trình 3 bước trực quan, độc lập hoàn toàn với internet khi demo và kiên quyết không sinh nhãn giả khi chưa có trọng số thật.

---

## 2. HỆ THỐNG GIAO DIỆN & CHẾ ĐỘ THUYẾT TRÌNH (PRESENTATION MODE)

### 2.1. Triết lý Thiết kế (Agri-Tech & Projector Optimization)
- **Chuẩn hiển thị máy chiếu:** Tăng kích thước phông chữ cơ bản lên 1.15rem, tiêu đề lên 1.85rem - 2.2rem, độ dày đường viền thẻ card tăng lên 1.5px - 2px với độ tương phản cao, giúp người nghe ở cự ly xa dễ dàng theo dõi.
- **Thanh điều hướng trạng thái 3 bước:**
  $$\text{Bước 1: Chọn ảnh lá} \longrightarrow \text{Bước 2: Chọn mô hình} \longrightarrow \text{Bước 3: Xem kết quả chẩn đoán}$$

### 2.2. Bảng màu chuẩn (Color Palette)

| Vai trò màu | Tên màu | Mã HEX | Mục đích sử dụng |
| :--- | :--- | :--- | :--- |
| **Primary (Chủ đạo)** | Forest Green | `#2E7D32` | Header chính, nút hành động, đường viền thẻ kết quả lành tính |
| **Primary Dark** | Deep Botanical | `#1B5E20` | Tiêu đề lớn, text thương hiệu, hover buttons |
| **Accent / Ready** | Vibrant Leaf | `#4CAF50` | Huy hiệu trạng thái "Sẵn sàng", thanh tiến trình xác suất cao |
| **Soft Background** | Mint Cream | `#E8F5E9` | Nền hero banner, nền thẻ chẩn đoán thành công |
| **Warning / Pending** | Amber Orange | `#FFA000` | Thông báo mô hình chưa sẵn sàng, dữ liệu đang chờ phân tích |
| **Warning Soft** | Light Cream | `#FFFDE7` | Nền cảnh báo, disclaimer miễn trừ trách nhiệm |
| **Danger / Error** | Crimson Red | `#D32F2F` | Lỗi giải mã ảnh, ảnh quá dung lượng, suy luận thất bại |
| **Info / Tech** | Ocean Cobalt | `#1976D2` | Thông số kỹ thuật, huy hiệu MobileNetV2, phân tích dữ liệu |
| **Surface (Bề mặt)** | Crisp White | `#FFFFFF` | Thẻ nội dung, nền thẻ thống kê |
| **Text Primary** | Dark Slate | `#1E293B` | Văn bản nội dung chính |
| **Text Muted** | Slate Gray | `#64748B` | Chú thích kỹ thuật, metadata ảnh |

---

## 3. ĐẶC TẢ BỘ HƯỚNG DẪN CHỤP ẢNH LÁ (PHOTOGRAPHY GUIDELINES)

Tích hợp thành phần `render_photography_guide()` tại trang Nhận diện bệnh và trang Giải thích AI:

1. 🎯 **Đúng loài cây mục tiêu:** Chọn lá thuộc danh mục loài cây mô hình đã học (Cà chua, Khoai tây, Ngô, Táo, Nho,...). Nhận diện trên cây chưa học sẽ dẫn đến chẩn đoán sai lệch (Out-of-Distribution).
2. ☀️ **Ánh sáng tự nhiên, rõ nét:** Chụp vào ban ngày với ánh sáng tán xạ vừa đủ. Tránh chụp ngược sáng gắt gây cháy ảnh hoặc bóng râm quá tối che khuất sắc thái vết bệnh; giữ chắc tay để không nhòe viền.
3. 🔍 **Ưu tiên cận cảnh một phiến lá (60-80% khung hình):** Đặt phiến lá nghi nhiễm bệnh ở vị trí trung tâm, lấp đầy phần lớn khung hình để mạng nơ-ron tập trung trích xuất đặc trưng hình thái bệnh.
4. 🚫 **Tránh nhiều lá chồng chéo & hậu cảnh rối:** Không chụp chùm nhiều lá đan xen, cuống cành rườm rà hoặc nền đất cát nhiều sỏi đá có thể gây nhiễu đặc trưng không gian.
5. ⚠️ **Tham khảo kỹ thuật, không thay thế chuyên gia:** Kết quả phân tích từ AI là công cụ hỗ trợ sàng lọc sơ bộ. Tuyệt đối không thay thế cho xét nghiệm sinh học thực vật hay chỉ định từ kỹ sư nông nghiệp.

---

## 4. ĐẶC TẢ CHI TIẾT 6 MÀN HÌNH CHỨC NĂNG

### 4.1. Màn hình 1: Trang chủ (`app/pages/home.py`)
- Hero Banner cập nhật Sprint 03: Tổng quan đề tài Nhóm 11, đối chiếu kiến trúc CNN Baseline và MobileNetV2.
- Nút CTA chuyển nhanh sang chẩn đoán bệnh.
- Thẻ trạng thái sẵn sàng kết nối mô-đun suy luận và cam kết minh bạch khoa học.

### 4.2. Màn hình 2: Nhận diện bệnh (`app/pages/detection.py`)
- **Ba phương thức cung cấp ảnh linh hoạt:**
  1. `📁 Tải tệp ảnh lên`: Hỗ trợ JPG/JPEG/PNG/WEBP dung lượng tối đa 10MB. Tự động chuẩn hóa hướng ảnh qua EXIF transpose cho ảnh chụp từ điện thoại thông minh.
  2. `📷 Chụp từ Camera`: Hỗ trợ chụp trực tiếp từ webcam/camera điện thoại qua `st.camera_input`.
     - *Cơ chế Bật/Tắt & Giải phóng phần cứng:* Tích hợp công tắc `st.toggle("🔴 Kích hoạt Camera thiết bị")`. Khi tắt, widget bị unmount giúp trình duyệt giải phóng hoàn toàn luồng camera phần cứng.
     - *Hướng dẫn truy cập thiết bị:* Chạy `http://localhost:8501` cho máy tính cá nhân. Với điện thoại di động qua Wi-Fi mạng LAN, cung cấp chỉ dẫn bảo mật HTTPS hoặc gợi ý dùng chức năng tải tệp ảnh để chụp từ app máy ảnh gốc của điện thoại.
  3. `🍃 Ảnh mẫu thuyết trình`: Cho phép nạp tức thì ảnh mẫu demo (Lá cà chua, Lá ngô, Lá táo) phục vụ thuyết trình nhanh trên máy chiếu.
- **Thanh hướng dẫn chụp ảnh thực địa:** Tích hợp bộ 5 nguyên tắc vàng dạng `st.expander` thu gọn.
- **Bộ chọn kiến trúc mô hình:** Lựa chọn nhanh giữa `CNN Baseline (Custom 3-Block)` và `MobileNetV2 (Transfer Learning)` kèm huy hiệu trạng thái sống (`🟢 Sẵn sàng` hoặc `🟡 Chờ weights`) và thanh trượt Top-K.
- **Cam kết trung thực khoa học & Checkpoint chuẩn hóa:** Chỉ nạp checkpoint đã qua importer và xác minh SHA-256 checksum tại `artifacts/models/<model>/<model>.keras` với metadata 38 lớp hợp lệ. Tuyệt đối không tự động nạp checkpoint thô chưa qua kiểm duyệt; từ chối hiển thị nhãn giả hay độ tin cậy giả khi chưa sẵn sàng.
- **Cơ chế Rerun Cache Control:** Chỉ gọi `adapter.predict()` khi người dùng nhấn nút phân tích. Khi Streamlit rerun do tương tác khác, kết quả trong `session_state` được giữ nguyên mà không gọi lại inference.
- **Xử lý 5 trạng thái vận hành:** Loading, Model Unavailable, Input Invalid, Prediction Failed, Successful Prediction.

### 4.3. Màn hình 3: Dữ liệu tổng quan (`app/pages/dataset_overview.py`)
- Nạp tự động tệp `dataset_summary.json` và `class_distribution.csv` từ thư mục `datasets/processed/eda/`, `dataset_kaggle/` hoặc `artifacts/metrics/`.
- Cơ chế phòng thủ schema: Tự động chuyển đổi chuỗi số thành số nguyên, bỏ qua dòng CSV dị thường.
- Hiển thị các chỉ số thống kê, biểu đồ phân bố mẫu (`st.bar_chart`) và danh mục các lớp bệnh kèm bộ lọc tìm kiếm trực tiếp.

### 4.4. Màn hình 4: So sánh mô hình (`app/pages/model_comparison.py`)
- Nạp số liệu thực nghiệm từ `artifacts/metrics/preliminary_model_comparison.csv`, `comparison.json`, hoặc các file run artifacts.
- **Phân định rõ 3 trạng thái thực nghiệm:**
  1. `NOT_RUN`: Khi chưa có dữ liệu huấn luyện, hiển thị chính xác chữ `NOT_RUN` cho toàn bộ 5 chỉ số: **Accuracy, Loss, Precision, Recall, F1-Score**.
  2. `PRELIMINARY_VALIDATION_ONLY`: Đánh dấu rõ các chỉ số đo trên tập Validation (selection set) và cảnh báo chưa phải là kết quả kiểm định không thiên vị trên tập Test chính thức.
  3. `OFFICIAL_TEST`: Đánh dấu kết quả kiểm định độc lập trên tập Test chuẩn mực.
- **5 Thẻ chỉ số trọng yếu:** Accuracy, Loss, Macro Precision, Macro Recall, Macro F1-Score cho cả 2 mô hình.
- **Bảng đối chuẩn tiêu chí chi tiết:** So sánh toàn diện trạng thái, 5 chỉ số, độ trễ (latency), dung lượng file `.keras`, phương pháp tiền xử lý và kiến trúc mạng.
- **Khám phá biểu đồ thực nghiệm đa nguồn (Training Figures Discovery):** Quét tự động từ `artifacts/figures/`, `datasets/processed/eda/`, và cả các thư mục run thực tế `artifacts/runs/<run_id>/` (bao gồm thư mục con `figures/`). Tự động dán nhãn phân biệt minh bạch giữa biểu đồ Validation Sơ bộ (`[⚠️ Validation Sơ Bộ]`) và Test Chính thức (`[✅ Test Chính Thức]`). Có trạng thái chờ (empty state) chỉ dẫn đường dẫn file mong đợi khi chưa có biểu đồ.

### 4.5. Màn hình 5: Giải thích AI (`app/pages/ai_explanation.py`) — MỚI
- **5 chuyên đề khoa học trực quan:**
  1. *CNN Baseline:* Nguyên lý tích chập, trường tiếp nhận cục bộ, cấu trúc 3 khối Conv-BN-ReLU-MaxPool và vai trò của GAP/Dropout.
  2. *MobileNetV2:* Inverted Residuals, Linear Bottlenecks, Depthwise Separable Convolutions (giảm 8-9 lần FLOPs) và cơ chế Transfer Learning từ ImageNet.
  3. *Quy trình Tiền xử lý:* Chuyển đổi RGB, resize 224×224 px bằng Bilinear Interpolation, phép chuẩn hóa toán học $[0, 1]$ của CNN vs $[-1, 1]$ của MobileNetV2.
  4. *Bản chất Confidence:* Giải thích công thức hàm Softmax, sự khác biệt giữa điểm số xếp hạng và xác suất hiệu chuẩn (Calibrated Probability), cảnh báo hiện tượng Overconfidence.
  5. *Thách thức thực địa (In-the-wild vs PlantVillage):* Bảng so sánh 6 chiều về phông nền, ánh sáng, tư thế lá, bệnh ghép, độ rung nhòe và phạm vi loài cây.

### 4.6. Màn hình 6: Giới thiệu dự án (`app/pages/about.py`)
- Thông tin học thuật Nhóm 11, mục tiêu đề tài, kiến trúc hệ thống, phạm vi & giới hạn và tuyên bố miễn trừ trách nhiệm y tế thực vật học thuật.

---

## 5. CƠ CHẾ BẢO VỆ SUY LUẬN TRÊN STREAMLIT (RERUN CACHE CONTROL)

```
[Người dùng tương tác] ──▶ Có nhấn "Bắt đầu phân tích"?
       │
       ├── KHÔNG ──▶ Sử dụng kết quả lưu trong st.session_state["last_prediction_result"]
       │             (KHÔNG GỌI PREDICTOR)
       │
       └── CÓ ─────▶ Kiểm tra tính toàn vẹn của ảnh
                     ├── Ảnh lỗi/quá cỡ ──▶ Báo lỗi Input Invalid
                     └── Ảnh hợp lệ ─────▶ Gọi adapter.predict() ──▶ Lưu session_state
```

- **Mục tiêu:** Tiết kiệm tài nguyên tính toán, ngăn chặn độ trễ không cần thiết và chống suy luận lặp vô hạn khi người dùng thao tác các widget khác.

---

## 6. KIẾN TRÚC PHÁT HIỆN TỰ ĐỘNG ARTIFACTS & ĐIỂM KẾT NỐI ML PIPELINE

Tầng Frontend Sprint 05 hoàn thiện bộ điều hợp `InferenceAdapter` và `artifact_loader` hỗ trợ toàn diện cơ chế phát hiện và thẩm định an toàn:

```
[UI / InferenceAdapter]
         │
         ├── 1. Kiểm tra Deployment chuẩn: artifacts/models/{model_key}/{model_key}.keras
         │      └── Thẩm định Metadata nghiêm ngặt (validate_model_metadata)
         │
         ├── 2. Kiểm tra Kết quả Training tự động: artifacts/runs/{run_id}/{model_key}.keras
         │      ├── Bỏ qua các run bị hỏng hoặc sai lệch preprocessing
         │      └── Đọc đồng bộ: class_names.json, metrics.json, training_history.csv
         │
         └── 3. Đọc Hợp đồng Dữ liệu EDA:
                ├── datasets/splits/class_names.json (Khóa 38 lớp từ FAST EDA)
                └── dataset_kaggle/dataset_summary.json & class_distribution.csv (54.305 ảnh thật)
```

1. **Đường dẫn trọng số Keras & Thẩm định Metadata:**
   - Ưu tiên 1 (Deployment): `artifacts/models/{model_key}/{model_key}.keras` kèm `class_names.json`.
   - Ưu tiên 2 (Training Run): Quét các thư mục trong `artifacts/runs/`. Chỉ chấp nhận run thỏa mãn: tệp trọng số tồn tại và metadata đáp ứng đầy đủ quy chuẩn hợp đồng `ML_INTERFACE.md` (đúng `preprocessing`, `[224, 224, 3]`, nhãn không trùng lặp). Không bao giờ chọn nhầm run chỉ vì mtime mới hơn.
2. **Hợp đồng Dữ liệu & Trạng thái Manifest:**
   - Khi có `manifest.csv` và `dataset_contract.json`: Trạng thái `MANIFEST_READY`.
   - Khi đã khóa `class_names.json` từ EDA nhưng chưa có tệp ảnh gốc: Trạng thái `MANIFEST_PENDING_DATASET`.
   - Khi chưa có hợp đồng: Trạng thái `PENDING_CODEX_CONTRACT`.
3. **Phân biệt Thang đo:**
   - Phân biệt rõ ràng **Độ tin cậy dự đoán (Top-1 Confidence)** của hàm Softmax trên mẫu ảnh cụ thể với **Độ chính xác kiểm nghiệm (Test Accuracy)** trên toàn bộ tập dữ liệu độc lập.
4. **Nguyên tắc Đạo đức AI:**
   - Tuyệt đối không sinh nhãn giả hoặc số liệu metrics giả khi chưa có mô hình được huấn luyện hoàn tất.
