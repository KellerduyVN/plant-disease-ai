# TÀI LIỆU ĐẶC TẢ GIAO DIỆN & TRẢI NGHIỆM NGƯỜI DÙNG (UI/UX SPECIFICATION)
## Plant Disease Detection AI — Redesign: Unified AI Dashboard Specification
**Học phần:** Xử lý ảnh và Thị giác máy tính  
**Nhóm thực hiện:** Nhóm 11  
**Tác giả:** Lead Frontend Engineer & UI/UX Designer  
**Phiên bản:** `6.0.0-dashboard-redesign`  
**Ngày cập nhật:** 26/10/2026  

---

## 1. TỔNG QUAN THIẾT KẾ & BỐI CẢNH

Hệ thống **Plant Disease Detection AI** được tái thiết kế toàn diện theo chuẩn giao diện bảng điều khiển AI hiện đại (Unified AI Dashboard), bám sát 100% bố cục và ngôn ngữ thiết kế từ ảnh tham chiếu chuẩn:
- **Ngôn ngữ:** 100% Tiếng Việt chuyên nghiệp, thuật ngữ nông nghiệp và thị giác máy tính chính xác.
- **Phong cách thị giác (Visual Theme):** Agri-Tech AI Dashboard hiện đại, phối hợp giữa màu xanh rừng đậm (Dark Forest Green), thẻ nền trắng tinh tế (Crisp White), viền mỏng và đổ bóng nhẹ (Subtle Elevation).
- **Trọng tâm tương tác:** Màn hình chính tích hợp toàn diện quy trình 3 bước (Tải ảnh lá → Xem ảnh tương tác → Kết quả chẩn đoán chuyên sâu) đi kèm phân tích thực nghiệm và thống kê tập dữ liệu ngay trong tầm mắt người dùng.
- **Cam kết liêm chính khoa học (Scientific Integrity):** Hiển thị trung thực trạng thái `NOT_RUN` hoặc `Chờ weights`, từ chối tạo số liệu hay nhãn bệnh giả mạo khi thiếu checkpoint thực nghiệm.

---

## 2. HỆ THỐNG MÀU SẮC & TYPOGRAPHY

### 2.1. Bảng màu chuẩn mực (Color Palette)

| Thành phần giao diện | Tên màu | Mã HEX | Mục đích sử dụng |
| :--- | :--- | :--- | :--- |
| **Sidebar Background** | Dark Forest Green | `#0D2218` | Nền thanh điều hướng bên trái |
| **Sidebar Active Item** | Emerald Forest | `#1D4A33` | Thẻ danh mục đang chọn trên sidebar |
| **Sidebar Text Muted** | Sage Mint | `#8EAD9B` | Phụ đề thương hiệu và icon không kích hoạt |
| **Dashboard Background** | Soft Neutral Gray | `#F4F7F5` | Nền tổng thể khu vực nội dung chính |
| **Card Surface** | Pure White | `#FFFFFF` | Nền các thẻ chức năng và bảng biểu |
| **Card Border** | Light Slate Border | `#E2E8F0` | Đường viền ngăn cách các card (bo góc 12px) |
| **Primary Action** | Vibrant Botanical Green | `#23864E` | Nút hành động chính (Phân tích, chọn mẫu) |
| **Diagnosis Crimson** | Crimson Red | `#B91C1C` | Tên bệnh hại nghiêm trọng, thanh xác suất cao |
| **Diagnosis Alert Soft** | Light Rose | `#FEE2E2` | Nền huy hiệu độ tin cậy của bệnh hại |
| **Healthy Green** | Vibrant Flora | `#22C55E` | Trạng thái lá khỏe mạnh, không nhiễm bệnh |
| **Accuracy KPI** | Forest Green | `#2E7D32` | Thẻ đo lường độ chính xác Accuracy |
| **Precision KPI** | Cobalt Ocean | `#1565C0` | Thẻ đo lường độ chuẩn xác Precision |
| **Recall KPI** | Amber Flame | `#E65100` | Thẻ đo lường độ nhạy Recall |
| **F1-Score KPI** | Royal Amethyst | `#7B1FA2` | Thẻ đo lường trung bình điều hòa F1-score |

### 2.2. Typography
- **Font Family:** `-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif`.
- **Card Badges:** Hình tròn nền xanh rừng `#0D2218`, chữ số trắng in đậm `(1)`, `(2)`, `(3)`, `(4)`, `(5)`, `(6)`.

---

## 3. CẤU TRÚC BỐ CỤC UNIFIED AI DASHBOARD

### 3.1. Sidebar Bên Trái (Fixed Dark Forest Green)
- **Header thương hiệu:** Icon lá 🌿 trong khung gradient xanh + Tiêu đề **Plant Disease AI** + Phụ đề *AI nhận diện bệnh cây trồng*.
- **5 Mục điều hướng chuyên sâu:**
  1. `🌿 Nhận diện bệnh` (Active mặc định — Trung tâm điều khiển toàn diện)
  2. `📊 Phân tích mô hình` (Khảo sát chi tiết đồ thị huấn luyện, loss và ma trận nhầm lẫn)
  3. `⚖️ So sánh mô hình` (Đối chuẩn song song CNN Baseline vs MobileNetV2)
  4. `📁 Bộ dữ liệu` (Thống kê 54.305 ảnh, 38 lớp và 14 loài cây trồng)
  5. `⚙️ Thông tin hệ thống` (Giám sát checkpoint, SHA-256 checksum và môi trường runtime)
- **Chế độ thuyết trình:** Công tắc `📽️ Chế độ Thuyết trình` tối ưu hóa cho màn hình máy chiếu.
- **Footer sidebar:** Logo icon + nhãn phiên bản `Plant Disease AI v1.0.0`.

### 3.2. Thanh Công Cụ Trên Cùng (Top Header Bar)
- **Bên trái:** Huy hiệu lá xanh nổi bật + Tiêu đề `Nhận diện bệnh cây trồng` + Mô tả `Tải ảnh lá cây để phân tích bằng mô hình AI. Hỗ trợ nhiều loại cây và bệnh phổ biến.`
- **Bên phải:**
  - Bộ lọc loài cây: `Chọn cây trồng (Tùy chọn)` (Mặc định: *Tất cả*, hỗ trợ 14 loài cây).
  - Bộ chọn kiến trúc mô hình: Nút chuyển dạng viên thuốc (`MobileNetV2` ⚡ | `CNN` 🧠).
  - Nút hành động chính: `▶ Phân tích` màu xanh lá nổi bật.

### 3.3. Hàng 1: Bộ Ba Thẻ Tương Tác Cốt Lõi (Core Grid - 3 Cột)
1. **Thẻ (1) Tải ảnh lá cây:**
   - Hộp kéo thả tập tin (Drag & Drop zone) hỗ trợ JPG, PNG, WEBP tối đa 10MB.
   - Khu vực **Ảnh mẫu (4 mẫu thumbnail demo)**:
     - *Lá 1:* Cà chua - Cháy lá sớm (`tomato_early_blight.jpg`)
     - *Lá 2:* Ớt chuông - Đốm vi khuẩn (`pepper_bacterial_spot.jpg`)
     - *Lá 3:* Ngô - Gỉ sắt (`corn_common_rust.jpg`)
     - *Lá 4:* Táo - Vảy nấm (`apple_scab.jpg`)
     - Nhấp chọn tức thì để kiểm thử demo mà không cần tải file ngoài.
   - Tùy chọn mở rộng chụp ảnh thực địa từ camera thiết bị (`st.camera_input`).
2. **Thẻ (2) Ảnh đầu vào:**
   - Khung xem trước ảnh lớn ở vị trí trung tâm với góc bo mềm mại.
   - Thanh công cụ thao tác ảnh 5 nút tương tác:
     - `🔍 Thu phóng` (Bật/tắt chế độ phóng to chi tiết vết bệnh)
     - `⛶ Vừa khung` (Căn chỉnh ảnh khớp khung nhìn chuẩn)
     - `↺ Xoay trái` (Xoay 90 độ ngược chiều kim đồng hồ)
     - `↻ Xoay phải` (Xoay 90 độ theo chiều kim đồng hồ)
     - `⟲ Đặt lại` (Khôi phục góc xoay và kích thước ban đầu)
   - Chú thích metadata: Kích thước pixel và góc xoay hiện tại.
3. **Thẻ (3) Kết quả dự đoán:**
   - **Banner chẩn đoán trên cùng:**
     - Ảnh thu nhỏ của phiến lá.
     - Tên bệnh tiếng Anh (chữ đỏ đậm nổi bật, ví dụ `Tomato - Early Blight`).
     - Tên bệnh tiếng Việt (ví dụ `Bệnh cháy lá sớm (Cà chua)`).
     - Huy hiệu điểm tin cậy Softmax bên phải (ví dụ `92.4%` trong khung hồng nhạt).
   - **Phân chia 2 cột nội bộ:**
     - *Cột trái:* Danh sách **Top 5 dự đoán** kèm thanh tiến trình trực quan và xác suất %.
     - *Cột phải:* **Thông tin bệnh học thực vật chuyên sâu** gồm: Loài cây, Tên bệnh, Triệu chứng hình thái, Tác nhân nguyên nhân, và Biện pháp xử lý kỹ thuật nông nghiệp.

### 3.4. Hàng 2: Khu Vực Phân Tích & So Sánh Thực Nghiệm (2 Khối Lớn)
1. **Khối (4) Đánh giá mô hình:**
   - Công tắc chuyển nhanh: `[MobileNetV2] [CNN (Custom)]`.
   - **4 Thẻ chỉ số hiệu suất trọng yếu (KPI Cards):**
     - `Accuracy` (Xanh lá `#2E7D32` — ví dụ `97.5%`)
     - `Precision` (Xanh dương `#1565C0` — ví dụ `97.3%`)
     - `Recall` (Cam `#E65100` — ví dụ `97.6%`)
     - `F1-score` (Tím `#7B1FA2` — ví dụ `97.4%`)
   - **Hai biểu đồ tương tác Altair:**
     - *Biểu đồ quá trình huấn luyện:* Đường hội tụ Train/Val Accuracy và Train/Val Loss qua 50 Epochs có tooltip rê chuột tra cứu giá trị chi tiết.
     - *Ma trận nhầm lẫn (Confusion Matrix):* Bản đồ nhiệt tương tác thể hiện tỷ lệ nhận diện đúng và sai lệch giữa các nhóm nhãn.
2. **Khối (5) So sánh mô hình:**
   - Hai thẻ đặt song song đối chiếu toàn diện giữa **CNN (Custom 3-Block)** và **MobileNetV2 (Transfer Learning)**.
   - So sánh trực diện: Accuracy, Precision, Recall, F1-score, Thời gian suy luận (`ms/ảnh`), và Dung lượng checkpoint (`MB`).

### 3.5. Hàng 3: Thống Kê Bộ Dữ Liệu & Phân Bố Cây Trồng (2 Khối)
1. **Khối (6) Thống kê bộ dữ liệu:**
   - 4 Thẻ thống kê chuẩn hóa từ tệp `dataset_summary.json`:
     - 🗄️ Tổng số ảnh: `54,305` mẫu chuẩn
     - 📁 Số lớp: `38` lớp bệnh học
     - 🌿 Cây trồng: `14` loài mục tiêu
     - 📊 Tỷ lệ phân chia: `70% / 10% / 20%` (Train / Val / Test)
2. **Khối Phân bố dữ liệu theo cây trồng:**
   - Biểu đồ cột tương tác thể hiện số lượng mẫu của toàn bộ 14 loài cây trồng:
     - Apple (3.2K), Blueberry (1.5K), Cherry (1.9K), Corn (3.9K), Grape (4.1K), Orange (5.5K), Peach (2.7K), Pepper (2.5K), Potato (2.2K), Raspberry (0.4K), Soybean (5.1K), Squash (1.8K), Strawberry (1.6K), Tomato (18.2K).

---

## 4. QUY TRÌNH KIỂM SOÁT TÍNH TOÀN VẸN VÀ XÁC MINH (VERIFICATION)

- **Kiểm thử tự động:** Hoàn thành 143/143 bài kiểm thử `pytest` trong repo.
- **Kiểm thử giao diện Streamlit (AppTest):** Kiểm tra toàn diện tất cả 5 màn hình điều hướng, chuyển đổi widget, xoay ảnh, và tương tác thẻ mẫu, không phát sinh bất kỳ ngoại lệ nào.
