"""About Project page (Giới thiệu dự án) for Plant Disease Detection AI."""

import streamlit as st

from app.components.cards import render_callout
from app.config import APP_NAME, APP_VERSION, COURSE_NAME, TEAM_NAME


def render() -> None:
    """Render the About Project page."""
    st.markdown("## ℹ️ Giới Thiệu Dự Án")
    st.markdown(
        f"**{APP_NAME}** là đề tài tiểu luận học thuật thuộc học phần "
        f"**{COURSE_NAME}**, do **{TEAM_NAME}** nghiên cứu và phát triển."
    )

    # 1. Project Mission & Objectives
    st.markdown(
        """
        <div class="agri-card" style="border-left: 5px solid #2E7D32;">
            <h4 style="color: #1B5E20; margin-top: 0;">🎯 Mục Tiêu Đề Tài</h4>
            <p style="color: #37474F; font-size: 0.95rem; line-height: 1.6; margin-bottom: 0;">
                Xây dựng ứng dụng thị giác máy tính và học sâu có khả năng nhận diện, phân loại các loại bệnh trên lá cây trồng
                từ hình ảnh kỹ thuật số. Dự án tập trung vào việc nghiên cứu thực nghiệm, so sánh hiệu năng giữa một mạng tích chập
                tùy biến (Custom CNN) và một mô hình tối ưu hóa thiết bị biên (MobileNetV2), từ đó rút ra những kết luận khoa học
                về tốc độ, dung lượng và độ tin cậy trong nông nghiệp số.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # 2. Tech Stack & Architecture
    st.markdown("### 🛠️ Công Nghệ & Kiến Trúc Kỹ Thuật")

    col_tech1, col_tech2 = st.columns(2)

    with col_tech1:
        st.markdown(
            """
            <div class="agri-card" style="height: 100%;">
                <h4 style="color: #1565C0; margin-top: 0;">💻 Công Nghệ Cốt Lõi</h4>
                <ul style="color: #37474F; font-size: 0.88rem; line-height: 1.6;">
                    <li><strong>Ngôn ngữ lập trình:</strong> Python 3.12</li>
                    <li><strong>Thị giác máy tính & Xử lý ảnh:</strong> OpenCV (cv2), Pillow (PIL), NumPy</li>
                    <li><strong>Framework Học sâu:</strong> TensorFlow / Keras (CNN, MobileNetV2)</li>
                    <li><strong>Giao diện ứng dụng:</strong> Streamlit Multi-page Foundation</li>
                    <li><strong>Môi trường huấn luyện:</strong> Kaggle GPU / Google Colab (Codex)</li>
                    <li><strong>Kiến trúc mã nguồn:</strong> Phân tách độc lập tầng giao diện (app/) và tầng ML (src/)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_tech2:
        st.markdown(
            """
            <div class="agri-card" style="height: 100%;">
                <h4 style="color: #2E7D32; margin-top: 0;">🔄 Quy Trình Xử Lý Ảnh (Pipeline)</h4>
                <ol style="color: #37474F; font-size: 0.88rem; line-height: 1.6;">
                    <li><strong>Thu nhận ảnh:</strong> Tải tệp JPG/PNG hoặc chụp từ camera cảm biến.</li>
                    <li><strong>Kiểm duyệt & Xác thực:</strong> Kiểm tra dung lượng (≤10MB), giải mã ma trận điểm ảnh RGB.</li>
                    <li><strong>Tiền xử lý & Chuẩn hóa:</strong> Resize về 224×224 px, chuẩn hóa kênh màu ([0,1] cho CNN; [-1,1] cho MobileNetV2).</li>
                    <li><strong>Trích xuất đặc trưng & Dự đoán:</strong> Tích chập đa tầng trích xuất đốm bệnh, phân loại bằng hàm Softmax.</li>
                    <li><strong>Hậu xử lý & Hiển thị:</strong> Xếp hạng Top-K xác suất, trực quan hóa trên giao diện Streamlit.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # 3. Scope & Limitations
    st.markdown("### ⚠️ Phạm Vi & Giới Hạn Của Hệ Thống")

    col_lim1, col_lim2 = st.columns(2)

    with col_lim1:
        st.markdown(
            """
            <div class="agri-card" style="height: 100%;">
                <h4 style="color: #D32F2F; margin-top: 0;">🔍 Giới Hạn Kỹ Thuật</h4>
                <ul style="color: #37474F; font-size: 0.88rem; line-height: 1.5;">
                    <li><strong>Điều kiện ánh sáng:</strong> Ảnh bị chói sáng gắt, thiếu sáng nghiêm trọng hoặc rung mờ có thể làm giảm đáng kể độ tin cậy của mạng nơ-ron.</li>
                    <li><strong>Góc chụp:</strong> Hệ thống yêu cầu ảnh chụp chính diện hoặc rõ nét bề mặt phiến lá có biểu hiện vết bệnh.</li>
                    <li><strong>Bối cảnh phức tạp:</strong> Hậu cảnh chứa nhiều tạp chất, đất cát hoặc nhiều loại cây trồng đan xen có thể gây nhiễu đặc trưng không gian.</li>
                    <li><strong>Tập nhãn hữu hạn:</strong> Mô hình chỉ có thể phân loại chính xác các bệnh nằm trong tập dữ liệu huấn luyện đã định danh.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_lim2:
        st.markdown(
            """
            <div class="agri-card" style="height: 100%;">
                <h4 style="color: #F57F17; margin-top: 0;">🌱 Khuyến Cáo Thực Tế</h4>
                <ul style="color: #37474F; font-size: 0.88rem; line-height: 1.5;">
                    <li><strong>Khám phá nhiều lá:</strong> Nên chụp nhiều ảnh trên cùng một cây trồng hoặc các lá lân cận để có kết quả đối chiếu khách quan.</li>
                    <li><strong>Làm sạch ống kính:</strong> Đảm bảo camera điện thoại hoặc máy ảnh được lau sạch trước khi tác nghiệp tại vườn.</li>
                    <li><strong>Quan sát tổng thể:</strong> Kết hợp quan sát triệu chứng thân, rễ và điều kiện thổ nhưỡng xung quanh thay vì chỉ phụ thuộc vào ảnh lá.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # 4. Official Academic Disclaimer
    render_callout(
        "Tuyên bố Miễn trừ Trách nhiệm Chuyên môn (Crucial Disclaimer)",
        f"Hệ thống '{APP_NAME}' là sản phẩm nghiên cứu trong khuôn khổ môn học '{COURSE_NAME}' của {TEAM_NAME}. "
        "Mọi kết quả suy luận, phân loại từ mô hình AI chỉ mang tính chất tham khảo kỹ thuật và học thuật sơ bộ. "
        "Hệ thống KHÔNG THAY THẾ cho ý kiến chuyên môn của các kỹ sư nông nghiệp, bác sĩ cây trồng hay các xét nghiệm sinh hóa chuyên sâu. "
        "Nhóm phát triển không chịu trách nhiệm đối với các quyết định can thiệp phân bón, thuốc bảo vệ thực vật diện rộng phát sinh từ kết quả dự đoán của phần mềm.",
        level="warning",
        icon="🚨",
    )
