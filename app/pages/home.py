"""Home page (Trang chủ) for Plant Disease Detection AI."""

import streamlit as st

from app.components.cards import render_callout, render_step_card
from app.config import AVAILABLE_MODELS
from app.services.artifact_loader import check_system_readiness


def render() -> None:
    """Render the Home page."""
    # Hero Introduction
    st.markdown(
        """
        <div class="agri-card" style="background: linear-gradient(135deg, #E8F5E9 0%, #FFFFFF 100%); border-left: 5px solid #2E7D32;">
            <h2 style="color: #1B5E20; margin-top: 0; margin-bottom: 0.5rem;">
                Chào mừng đến với Hệ thống Nhận diện Bệnh Lá cây
            </h2>
            <p style="color: #37474F; font-size: 1.05rem; line-height: 1.6; margin-bottom: 1rem;">
                Giải pháp ứng dụng kỹ thuật <strong>Xử lý ảnh số</strong> và <strong>Mạng nơ-ron tích chập (Deep Convolutional Neural Networks)</strong> 
                nhằm phát hiện sớm và phân loại các loại bệnh trên bề mặt lá cây nông nghiệp.
                Hệ thống hỗ trợ đối sánh giữa mô hình học sâu tùy biến (CNN Baseline) và mô hình học chuyển giao tối ưu cho biên (MobileNetV2).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Call to action button to go to detection
    col_cta1, col_cta2 = st.columns([1, 3])
    with col_cta1:
        if st.button("🔬 Bắt đầu chẩn đoán bệnh", type="primary", use_container_width=True):
            st.session_state["selected_page"] = "detection"
            st.rerun()
    with col_cta2:
        st.caption("👈 Nhấp để chuyển trực tiếp đến màn hình chẩn đoán ảnh hoặc chọn từ menu bên trái.")

    st.markdown("<br>", unsafe_allow_html=True)

    # 1. Giới thiệu 2 kiến trúc mô hình
    st.markdown("### 🧠 Hai Kiến Trúc Học Sâu Trọng Tâm")
    st.markdown(
        "Dự án triển khai và đối chuẩn hai hướng tiếp cận đặc trưng trong thị giác máy tính:"
    )

    col_cnn, col_mob = st.columns(2)

    with col_cnn:
        cnn_info = AVAILABLE_MODELS["cnn"]
        st.markdown(
            f"""
            <div class="agri-card" style="height: 100%;">
                <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;">
                    <span style="font-size: 1.5rem;">🧱</span>
                    <h4 style="margin: 0; color: #2E7D32;">{cnn_info['display_name']}</h4>
                </div>
                <p style="color: #546E7A; font-size: 0.88rem; line-height: 1.5;">
                    {cnn_info['description']}
                </p>
                <hr style="margin: 0.75rem 0; border: none; border-top: 1px dashed #CFD8DC;">
                <ul style="color: #37474F; font-size: 0.84rem; padding-left: 1.2rem; margin: 0;">
                    <li><strong>Kiến trúc:</strong> 3 khối Conv2D (32, 64, 128) + Batch Normalization + ReLU + MaxPool</li>
                    <li><strong>Bộ gom đặc trưng:</strong> Global Average Pooling + Dropout(0.3)</li>
                    <li><strong>Chuẩn hóa ảnh:</strong> Rescaling [0, 1]</li>
                    <li><strong>Ưu điểm:</strong> Kiến trúc tinh gọn, dễ theo dõi đặc trưng không gian, kiểm soát overfitting tốt.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_mob:
        mob_info = AVAILABLE_MODELS["mobilenetv2"]
        st.markdown(
            f"""
            <div class="agri-card" style="height: 100%;">
                <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;">
                    <span style="font-size: 1.5rem;">⚡</span>
                    <h4 style="margin: 0; color: #1565C0;">{mob_info['display_name']}</h4>
                </div>
                <p style="color: #546E7A; font-size: 0.88rem; line-height: 1.5;">
                    {mob_info['description']}
                </p>
                <hr style="margin: 0.75rem 0; border: none; border-top: 1px dashed #CFD8DC;">
                <ul style="color: #37474F; font-size: 0.84rem; padding-left: 1.2rem; margin: 0;">
                    <li><strong>Kiến trúc:</strong> Inverted Residuals & Linear Bottlenecks, Depthwise Separable Convolutions</li>
                    <li><strong>Chiến lược:</strong> Transfer Learning từ ImageNet (giai đoạn 1 đóng băng backbone, giai đoạn 2 fine-tune)</li>
                    <li><strong>Chuẩn hóa ảnh:</strong> Rescaling [-1, 1] (theo chuẩn MobileNetV2)</li>
                    <li><strong>Ưu điểm:</strong> Tốc độ suy luận siêu tốc, số lượng tham số thấp, độ chính xác khái quát hóa cao.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # 2. Quy trình sử dụng
    st.markdown("### 📋 Hướng Dẫn Quy Trình Sử Dụng")
    st.markdown("Quy trình 4 bước chẩn đoán nhanh chóng và chuẩn mực:")

    col_s1, col_s2, col_s3, col_s4 = st.columns(4)

    with col_s1:
        render_step_card(
            1,
            "Cung cấp ảnh lá",
            "Tải lên tệp ảnh (JPG/PNG dưới 10MB) hoặc sử dụng camera thiết bị chụp trực tiếp vết bệnh.",
            "📸",
        )
    with col_s2:
        render_step_card(
            2,
            "Chọn mô hình",
            "Lựa chọn giữa CNN Baseline hoặc MobileNetV2 và thiết lập số lượng Top-K kết quả mong muốn.",
            "⚙️",
        )
    with col_s3:
        render_step_card(
            3,
            "Suy luận AI",
            "Bấm 'Bắt đầu phân tích'. Hệ thống tự động tiền xử lý, định kích thước 224x224 và đưa qua mạng nơ-ron.",
            "⚡",
        )
    with col_s4:
        render_step_card(
            4,
            "Xem báo cáo",
            "Nhận diện tên bệnh, điểm tin cậy xác suất và biểu đồ phân bố khả năng giữa các lớp bệnh.",
            "📊",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # 3. Trạng thái Sprint 05
    st.markdown("### 🛠️ Trạng Thái Triển Khai Hiện Tại")
    readiness = check_system_readiness()
    if not readiness["any_model_ready"]:
        contract_status = readiness.get("dataset_contract_status", "PENDING_CODEX_CONTRACT")
        status_note = "Đã xác minh số liệu EDA 54.305 ảnh (38 lớp)" if contract_status == "MANIFEST_PENDING_DATASET" else "Đang khóa hợp đồng dữ liệu"
        render_callout(
            "Giai đoạn Sprint 05 — Frontend Hardening & Demo Readiness",
            f"Ứng dụng Streamlit đã hoàn thiện toàn diện, sẵn sàng trình chiếu thuyết trình với Chế độ Thuyết trình (Presentation Mode), "
            f"hỗ trợ camera/upload/ảnh mẫu demo và kết nối trực tiếp với pipeline suy luận. "
            f"Trạng thái hợp đồng dữ liệu: <code>{contract_status}</code> ({status_note}). "
            f"Hai mô hình CNN và MobileNetV2 đang chờ huấn luyện trên Machine A & Machine B. "
            f"Hệ thống kiên quyết tuân thủ đạo đức khoa học: tuyệt đối không hiển thị kết quả chẩn đoán giả định.",
            level="warning",
            icon="📽️",
        )
    else:
        render_callout(
            "Hệ thống đã sẵn sàng suy luận",
            "Đã phát hiện mô hình hợp lệ trong hệ thống. Bạn có thể tiến hành chẩn đoán bệnh ngay bây giờ.",
            level="success",
            icon="🎉",
        )
