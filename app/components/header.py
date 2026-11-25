"""Header toolbar component for Plant Disease Detection AI.

Renders the top branding bar and controls matching the target UI design:
- Left: Title 'Nhận diện bệnh cây trồng' + subtitle
- Right: Crop selection dropdown, model architecture pills, and Analyze button
"""

from typing import Tuple
import streamlit as st

# 14 Canonical PlantVillage crops
CROP_OPTIONS = [
    "Tất cả",
    "Cà chua (Tomato)",
    "Ngô (Corn)",
    "Khoai tây (Potato)",
    "Táo (Apple)",
    "Nho (Grape)",
    "Ớt chuông (Pepper)",
    "Cam (Orange)",
    "Đào (Peach)",
    "Dâu tây (Strawberry)",
    "Đậu nành (Soybean)",
    "Bí (Squash)",
    "Việt quất (Blueberry)",
    "Mâm xôi (Raspberry)",
]


def render_header() -> Tuple[str, str, bool]:
    """Render the application top brand bar and controls.

    Returns:
        Tuple of (selected_crop: str, selected_model: str, analyze_clicked: bool)
    """
    if "selected_crop_filter" not in st.session_state:
        st.session_state["selected_crop_filter"] = "Tất cả"
    if "selected_model_architecture" not in st.session_state:
        st.session_state["selected_model_architecture"] = "mobilenetv2"
    if "header_crop_select" not in st.session_state:
        st.session_state["header_crop_select"] = "Tất cả"
    if "header_model_radio" not in st.session_state:
        st.session_state["header_model_radio"] = "MobileNetV2"

    # Header layout using Streamlit columns for full responsiveness
    col_title, col_crop, col_model, col_btn = st.columns([4.2, 2.2, 2.2, 1.4], gap="small")

    with col_title:
        header_title_html = (
            '<div style="display: flex; align-items: center; gap: 0.85rem; padding-top: 0.2rem;">'
            '<div class="header-icon-badge">🌿</div>'
            '<div>'
            '<h2 class="header-title-text">Nhận diện bệnh cây trồng</h2>'
            '<p class="header-subtitle-text">Tải ảnh lá cây để phân tích bằng mô hình AI. Hỗ trợ nhiều loại cây và bệnh phổ biến.</p>'
            '</div>'
            '</div>'
        )
        st.markdown(header_title_html, unsafe_allow_html=True)

    with col_crop:
        selected_crop = st.selectbox(
            "Lọc ảnh mẫu",
            options=CROP_OPTIONS,
            index=CROP_OPTIONS.index(st.session_state["selected_crop_filter"])
            if st.session_state["selected_crop_filter"] in CROP_OPTIONS
            else 0,
            key="header_crop_select",
        )
        st.session_state["selected_crop_filter"] = selected_crop

    with col_model:
        model_display = st.radio(
            "Chọn mô hình",
            options=["MobileNetV2", "CNN"],
            horizontal=True,
            index=0 if st.session_state["selected_model_architecture"] == "mobilenetv2" else 1,
            key="header_model_radio",
        )
        model_key = "mobilenetv2" if model_display == "MobileNetV2" else "cnn"
        st.session_state["selected_model_architecture"] = model_key

    with col_btn:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        analyze_clicked = st.button(
            "▶ Phân tích",
            width="stretch",
            key="header_analyze_btn",
            help="Bắt đầu phân tích hình ảnh với mô hình đã chọn",
            disabled=st.session_state.get("active_image") is None,
        )

    st.markdown("<div style='margin-bottom: 0.75rem;'></div>", unsafe_allow_html=True)

    return selected_crop, model_key, analyze_clicked
