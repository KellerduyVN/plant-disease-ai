"""AI Explanation page (Giải thích AI) for Plant Disease Detection AI.

Provides comprehensive visual, scientific explanations:
- CNN Architecture & Convolution Fundamentals
- MobileNetV2, Inverted Residuals, and Transfer Learning
- Input Preprocessing & Normalization Schemes ([0, 1] vs [-1, 1])
- Softmax Confidence vs Calibrated Probability
- In-the-wild Challenges vs PlantVillage Laboratory Conditions
- Transparent distinction between deployed architecture and pending experimental metrics
"""

import streamlit as st
from app.components.cards import render_callout, render_step_card


def render() -> None:
    """Render the Explainable AI page."""
    st.markdown("## 💡 Giải Thích Khoa Học & Kiến Trúc AI")
    st.markdown(
        "Khám phá cơ chế hoạt động bên trong của các mô hình học sâu, quy trình biến đổi dữ liệu ảnh "
        "và những thách thức thị giác máy tính trong nông nghiệp chính xác."
    )

    # Overview Callout
    render_callout(
        "Cam kết Minh bạch Khoa học (Scientific Transparency)",
        "Dự án phân biệt rõ ràng giữa hai khái niệm: "
        "(1) Kiến trúc mô hình và pipeline suy luận đã được lập trình hoàn thiện 100% trong mã nguồn; "
        "(2) Các số liệu thực nghiệm (Accuracy, F1-Score) trên tập Test hiện đang chờ kết quả huấn luyện "
        "từ môi trường GPU Kaggle/Colab của Codex. Hệ thống tuyệt đối không công bố các số liệu phỏng đoán.",
        level="info",
        icon="🔬",
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Tabbed exploration
    tab_cnn, tab_mob, tab_prep, tab_conf, tab_wild = st.tabs([
        "🧱 1. CNN Baseline",
        "⚡ 2. MobileNetV2",
        "🔄 3. Tiền Xử Lý Ảnh",
        "🎯 4. Bản Chất Confidence",
        "🌾 5. Thách Thức Thực Địa",
    ])

    # =========================================================================
    # TAB 1: CNN BASELINE
    # =========================================================================
    with tab_cnn:
        st.markdown("### 🧱 Mạng Tích Chập Tùy Biến (Custom CNN Baseline)")
        st.markdown(
            "Mạng nơ-ron tích chập (Convolutional Neural Network) là kiến trúc nền tảng trong thị giác máy tính, "
            "hoạt động dựa trên nguyên lý trích xuất đặc trưng cục bộ (Local Receptive Fields) thông qua các ma trận lọc (Kernels)."
        )

        col_c1, col_c2 = st.columns([3, 2], gap="medium")
        with col_c1:
            st.markdown(
                """
                <div class="agri-card">
                    <h4 style="color: #2E7D32; margin-top: 0;">Luồng Kiến Trúc 3 Khối Conv-BN-ReLU-MaxPool</h4>
                    <p style="color: #37474F; font-size: 0.9rem; line-height: 1.6;">
                        Mô hình được thiết kế từ đầu (from scratch) với 3 khối tích chập liên tiếp nhằm nắm bắt đặc trưng hình thái vết bệnh theo thứ bậc:
                    </p>
                    <ul style="color: #37474F; font-size: 0.88rem; line-height: 1.6;">
                        <li><strong>Khối 1 (32 filters, 3×3):</strong> Nắm bắt các đặc trưng hình học cơ bản như đường biên lá, góc nhọn và độ tương phản viền.</li>
                        <li><strong>Khối 2 (64 filters, 3×3):</strong> Học các hoa văn cục bộ (texture) như gân lá, vết đốm hoại tử ban đầu.</li>
                        <li><strong>Khối 3 (128 filters, 3×3):</strong> Tổng hợp các cấu trúc vết bệnh phức tạp (đốm mắt cua, cháy lá, phấn trắng).</li>
                        <li><strong>Batch Normalization:</strong> Chuẩn hóa phân phối kích hoạt sau mỗi lớp tích chập, giúp tăng tốc độ hội tụ và ổn định gradient.</li>
                        <li><strong>Global Average Pooling (GAP):</strong> Thay thế Flatten truyền thống để gom trung bình toàn cục ma trận đặc trưng, giảm mạnh số tham số và ngăn chặn overfitting.</li>
                        <li><strong>Dropout (0.3):</strong> Tắt ngẫu nhiên 30% nơ-ron trong quá trình huấn luyện nhằm chống phụ thuộc quá mức vào một vài đặc trưng riêng lẻ.</li>
                        <li><strong>Lớp Dense Softmax:</strong> Ánh xạ đặc trưng về không gian $C$ lớp bệnh để tính xác suất phân lớp.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_c2:
            st.markdown(
                """
                <div class="agri-stat-card">
                    <div class="agri-stat-label">Đầu vào</div>
                    <div class="agri-stat-value" style="font-size: 1.4rem;">224 × 224 × 3</div>
                    <div class="agri-stat-sub">Ảnh màu RGB chuẩn hóa [0, 1]</div>
                </div>
                <div class="agri-stat-card">
                    <div class="agri-stat-label">Số khối Conv</div>
                    <div class="agri-stat-value" style="font-size: 1.4rem;">3 Blocks</div>
                    <div class="agri-stat-sub">32 → 64 → 128 Filters (Kernel 3×3)</div>
                </div>
                <div class="agri-stat-card">
                    <div class="agri-stat-label">Cơ chế Gom Cụm</div>
                    <div class="agri-stat-value" style="font-size: 1.4rem;">GAP + Dropout</div>
                    <div class="agri-stat-sub">Global Average Pooling + 0.3 Rate</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # =========================================================================
    # TAB 2: MOBILENETV2
    # =========================================================================
    with tab_mob:
        st.markdown("### ⚡ MobileNetV2: Học Chuyển Giao & Tối Ưu Cho Thiết Bị Biên")
        st.markdown(
            "MobileNetV2 là kiến trúc mạng nơ-ron sâu được Google phát triển đặc biệt cho các thiết bị di động "
            "và hệ thống nhúng với tài nguyên tính toán giới hạn."
        )

        col_m1, col_m2 = st.columns([1, 1], gap="medium")
        with col_m1:
            st.markdown(
                """
                <div class="agri-card" style="height: 100%;">
                    <h4 style="color: #1565C0; margin-top: 0;">1. Tích Chập Tách Biệt Theo Chiều Sâu (Depthwise Separable Conv)</h4>
                    <p style="color: #37474F; font-size: 0.88rem; line-height: 1.6;">
                        Khác với tích chập tiêu chuẩn tính toán đồng thời cả không gian và số kênh màu, Depthwise Separable Convolution tách thành hai bước:
                    </p>
                    <ul style="color: #37474F; font-size: 0.86rem; line-height: 1.5;">
                        <li><strong>Depthwise Convolution:</strong> Áp dụng 1 filter duy nhất cho mỗi kênh đầu vào để lọc đặc trưng không gian.</li>
                        <li><strong>Pointwise Convolution (1×1 Conv):</strong> Kết hợp tuyến tính các kênh màu để tạo ra biểu diễn đặc trưng mới.</li>
                    </ul>
                    <p style="color: #1B5E20; font-size: 0.86rem; font-weight: 600; background-color: #E8F5E9; padding: 0.4rem 0.6rem; border-radius: 4px;">
                        💡 Giảm khối lượng tính toán (FLOPs) từ 8 đến 9 lần mà chỉ làm giảm nhẹ độ chính xác so với Conv thông thường.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_m2:
            st.markdown(
                """
                <div class="agri-card" style="height: 100%;">
                    <h4 style="color: #1565C0; margin-top: 0;">2. Inverted Residuals & Linear Bottlenecks</h4>
                    <p style="color: #37474F; font-size: 0.88rem; line-height: 1.6;">
                        MobileNetV2 giới thiệu khối Residual ngược độc đáo:
                    </p>
                    <ul style="color: #37474F; font-size: 0.86rem; line-height: 1.5;">
                        <li><strong>Mở rộng (Expansion):</strong> Tăng số kênh đặc trưng lên gấp 6 lần bằng 1×1 Conv để thực hiện tích chập hiệu quả trong không gian số chiều cao.</li>
                        <li><strong>Nút thắt tuyến tính (Linear Bottleneck):</strong> Loại bỏ hàm kích hoạt phi tuyến (ReLU) ở lớp nén cuối cùng để tránh phá hủy thông tin đa chiều.</li>
                        <li><strong>Đường tắt tắt (Shortcut Connection):</strong> Nối trực tiếp giữa các nút thắt hẹp nhằm bảo toàn thông tin gradient khi truyền qua mạng sâu.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        render_callout(
            "Chiến lược Transfer Learning (Học chuyển giao)",
            "Mô hình tận dụng trọng số đã huấn luyện trước trên tập dữ liệu ImageNet (với hơn 1.4 triệu ảnh tổng quát). "
            "Pha 1: Đóng băng toàn bộ backbone để huấn luyện riêng lớp phân loại đầu ra. "
            "Pha 2: Fine-tuning có kiểm soát các khối tích chập sâu nhất với learning rate cực nhỏ ($10^{-5}$) để thích nghi hoàn hảo với vân bệnh lá cây.",
            level="info",
            icon="🧠",
        )

    # =========================================================================
    # TAB 3: TIỀN XỬ LÝ ẢNH
    # =========================================================================
    with tab_prep:
        st.markdown("### 🔄 Quy Trình Tiền Xử Lý Ảnh (Preprocessing Pipeline)")
        st.markdown(
            "Hình ảnh thô thu thập từ điện thoại hoặc camera kỹ thuật số phải trải qua chuỗi chuẩn hóa toán học nghiêm ngặt "
            "trước khi được nạp vào tensor đầu vào của mô hình."
        )

        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            render_step_card(
                1,
                "Chuyển đổi Hệ màu RGB",
                "Giải mã các định dạng JPG/PNG và chuyển đổi sang chuẩn 3 kênh màu đỏ, lục, lam (RGB), loại bỏ kênh Alpha nếu có.",
                "🎨",
            )
        with col_p2:
            render_step_card(
                2,
                "Định kích thước 224×224 px",
                "Resize ảnh về kích thước đồng nhất 224×224 px bằng thuật toán Bilinear Interpolation nhằm đảm bảo tính liên tục của điểm ảnh.",
                "📐",
            )
        with col_p3:
            render_step_card(
                3,
                "Chuẩn hóa Biên độ Số học",
                "Áp dụng phép chuẩn hóa đặc thù theo từng kiến trúc nhằm tránh hiện tượng bão hòa gradient.",
                "🔢",
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 🔬 Phép Chuẩn Hóa Khác Biệt Giữa 2 Mô Hình:")

        col_norm1, col_norm2 = st.columns(2)
        with col_norm1:
            st.markdown(
                """
                <div class="agri-card" style="border-left: 4px solid #2E7D32;">
                    <strong style="color: #2E7D32; font-size: 1rem;">CNN Baseline: Chuẩn hóa [0, 1]</strong>
                    <div style="font-family: monospace; font-size: 1.1rem; background-color: #F8FAF8; padding: 0.5rem; border-radius: 4px; margin: 0.5rem 0;">
                        X_norm = X / 255.0
                    </div>
                    <p style="color: #546E7A; font-size: 0.85rem; margin: 0;">
                        Biến đổi ma trận điểm ảnh từ thang nguyên [0, 255] sang thang số thực liên tục [0.0, 1.0], phù hợp cho lớp Conv2D khởi tạo ngẫu nhiên.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_norm2:
            st.markdown(
                """
                <div class="agri-card" style="border-left: 4px solid #1565C0;">
                    <strong style="color: #1565C0; font-size: 1rem;">MobileNetV2: Chuẩn hóa [-1, 1]</strong>
                    <div style="font-family: monospace; font-size: 1.1rem; background-color: #F8FAF8; padding: 0.5rem; border-radius: 4px; margin: 0.5rem 0;">
                        X_norm = (X / 127.5) - 1.0
                    </div>
                    <p style="color: #546E7A; font-size: 0.85rem; margin: 0;">
                        Căn giữa dữ liệu quanh giá trị 0 (Zero-centered) trong đoạn [-1.0, 1.0], đúng chuẩn tiền xử lý của ImageNet backbone.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # =========================================================================
    # TAB 4: BẢN CHẤT CONFIDENCE
    # =========================================================================
    with tab_conf:
        st.markdown("### 🎯 Bản Chất Của Điểm Tin Cậy (Confidence) & Hàm Softmax")
        st.markdown(
            "Trong các bài toán phân loại đa lớp, đầu ra cuối cùng của mạng nơ-ron là một vector logits "
            "$z = [z_1, z_2, ..., z_C]$. Hàm Softmax chuyển đổi vector này thành phân bố xác suất:"
        )

        st.latex(r"P(y = i \mid x) = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}} \quad \text{với } \sum_{i=1}^{C} P(y = i \mid x) = 1.0")

        st.markdown("<br>", unsafe_allow_html=True)

        col_cf1, col_cf2 = st.columns(2, gap="medium")
        with col_cf1:
            st.markdown(
                """
                <div class="agri-card">
                    <h4 style="color: #1B5E20; margin-top: 0;">Ý Nghĩa Thực Tế Của Confidence</h4>
                    <ul style="color: #37474F; font-size: 0.88rem; line-height: 1.6;">
                        <li><strong>Thứ bậc tương đối:</strong> Lớp có điểm số Softmax cao nhất (Top-1) đại diện cho lớp mà mô hình tìm thấy nhiều đặc trưng tương đồng nhất trong tập dữ liệu đã học.</li>
                        <li><strong>Độ phân vân của mô hình:</strong> Khi Top-1 đạt 98%, mô hình rất dứt khoát. Nhưng nếu Top-1 chỉ đạt 45% và Top-2 đạt 42%, mô hình đang phân vân giữa hai mầm bệnh có biểu hiện tương tự.</li>
                        <li><strong>Danh sách Top-K:</strong> Cung cấp cái nhìn bao quát về các mầm bệnh có triệu chứng lâm sàng gần giống nhau (ví dụ: Đốm sớm vs Đốm muộn).</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_cf2:
            st.markdown(
                """
                <div class="agri-card" style="border-left: 4px solid #FFA000; background-color: #FFFDE7;">
                    <h4 style="color: #E65100; margin-top: 0;">⚠️ Cảnh Báo "Tự Tin Thái Quá" (Overconfidence)</h4>
                    <p style="color: #424242; font-size: 0.88rem; line-height: 1.5;">
                        Các nghiên cứu thị giác máy tính hiện đại chỉ ra rằng mạng nơ-ron sâu thường mắc lỗi <strong>Overconfidence</strong>:
                    </p>
                    <ul style="color: #424242; font-size: 0.86rem; line-height: 1.5;">
                        <li>Hàm Softmax có hàm số mũ $e^z$, phóng đại khoảng cách giữa logit lớn nhất và các logit còn lại.</li>
                        <li>Khi gặp ảnh lạ ngoài phạm vi huấn luyện (Out-of-Distribution - OOD), mạng vẫn có thể gán nhãn với confidence cao (ví dụ: đưa ảnh lá xoài vào mô hình chỉ học cà chua).</li>
                        <li><strong>Kết luận:</strong> Điểm số Softmax chưa qua hiệu chuẩn (Calibration) chỉ nên được xem là thước đo xếp hạng, không phải xác suất chắc chắn 100%.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # =========================================================================
    # TAB 5: THÁCH THỨC THỰC ĐỊA (IN-THE-WILD)
    # =========================================================================
    with tab_wild:
        st.markdown("### 🌾 Thách Thức Khi Đưa Mô Hình Ra Thực Địa (In-The-Wild)")
        st.markdown(
            "Tập dữ liệu chuẩn **PlantVillage** mang lại kết quả học thuật rất cao trong phòng thí nghiệm. "
            "Tuy nhiên, việc triển khai ứng dụng thực tế trên ruộng vườn đặt ra nhiều thử thách thị giác máy tính khắc nghiệt:"
        )

        comparison_table = """
| Yếu tố so sánh | Môi trường Phòng Thí Nghiệm (PlantVillage) | Môi trường Ruộng Vườn Thực Tế (In-the-Wild) | Tác động tới Mô Hình AI |
| :--- | :--- | :--- | :--- |
| **Phông nền (Background)** | Đơn sắc đồng nhất (tấm bìa màu xám hoặc đen sạch) | Đất cát, cỏ dại, rơm rạ, ngón tay người cầm lá | Dễ học nhầm đặc trưng nền (Spurious Correlation) |
| **Ánh sáng (Illumination)** | Đèn studio khuếch tán, đồng đều, không bóng đổ | Nắng gắt chói lóa, ngược sáng, bóng râm thay đổi | Biến dạng màu sắc và sắc thái vết bệnh |
| **Tư thế lá (Leaf Pose)** | Phiến lá ngắt rời, ép phẳng chính diện | Lá cong queo, cuộn tròn, đung đưa theo gió | Mất góc nhìn trực diện đặc trưng |
| **Tình trạng bệnh (Pathology)** | Vết bệnh điển hình, đơn mầm bệnh | Nhiễm kép (Nấm + Vi khuẩn + Bọ phấn + Thiếu chất) | Phân vân dự đoán, giảm độ tin cậy Top-1 |
| **Mật độ tiêu cự (Focus/Blur)** | Máy ảnh tripod cố định, cực kỳ sắc nét | Rung tay khi bấm máy ngoài vườn, out nét | Mờ viền vết bệnh, khó trích xuất cạnh |
| **Phạm vi loài cây (Domain Scope)** | Hữu hạn trong các lớp đã định danh | Vô số loài cỏ dại và cây trồng lân cận | Nguy cơ dự đoán sai lệch trên mẫu lạ (OOD) |
"""
        st.markdown(comparison_table)

        st.markdown("<br>", unsafe_allow_html=True)
        render_callout(
            "Định hướng Khắc phục trong Nghiên cứu Nâng cao",
            "Để thu hẹp khoảng cách giữa Lab và Thực địa: "
            "(1) Áp dụng các kỹ thuật tăng cường dữ liệu mạnh mẽ (Data Augmentation) như xoay, đổi sáng, che một phần (Cutout/Mixup); "
            "(2) Thu thập dữ liệu thực tế ngoài đồng để fine-tuning; "
            "(3) Thiết lập ngưỡng tin cậy (Confidence Thresholding, ví dụ < 0.60 thì từ chối kết luận); "
            "(4) Hướng dẫn người dùng chụp ảnh theo đúng 5 nguyên tắc chuẩn mực đã quy định.",
            level="info",
            icon="🚀",
        )

