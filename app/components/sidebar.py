"""Sidebar navigation and branding component for Plant Disease Detection AI.

Implements the single, official navigation system matching the target UI specification:
- Top logo: Leaf icon + 'Plant Disease AI' + 'AI nhận diện bệnh cây trồng'
- 5 Core navigation items with sleek pill indicators
- Atmospheric botanical branding
- System readiness indicator and version footer
"""

import textwrap
import streamlit as st

from app.config import APP_NAME, APP_VERSION, PAGES
from app.services.artifact_loader import check_system_readiness


def render_sidebar(current_page_key: str) -> str:
    """Render the application sidebar matching the reference UI design.

    Args:
        current_page_key: Currently active page key.

    Returns:
        Selected page key.
    """
    with st.sidebar:
        # 1. Top Logo & Branding Header
        brand_html = (
            f'<div class="sidebar-brand-box">'
            f'<div class="sidebar-logo-icon">🌿</div>'
            f'<div>'
            f'<h3 class="sidebar-brand-title">{APP_NAME}</h3>'
            f'<p class="sidebar-brand-sub">AI nhận diện bệnh cây trồng</p>'
            f'</div>'
            f'</div>'
        )
        st.markdown(brand_html, unsafe_allow_html=True)

        # 2. Five Core Navigation Items
        page_keys = list(PAGES.keys())
        page_labels = [f"{PAGES[k]['icon']}  {PAGES[k]['title']}" for k in page_keys]

        try:
            curr_idx = page_keys.index(current_page_key)
        except ValueError:
            curr_idx = 0

        target_label = page_labels[curr_idx]
        if (
            "sidebar_navigation_radio" not in st.session_state
            or st.session_state.get("_synced_page") != current_page_key
        ):
            st.session_state["sidebar_navigation_radio"] = target_label

        selected_label = st.radio(
            "Điều hướng ứng dụng",
            options=page_labels,
            label_visibility="collapsed",
            key="sidebar_navigation_radio",
        )
        selected_key = page_keys[page_labels.index(selected_label)]
        st.session_state["_synced_page"] = selected_key

        # 3. Compact Presentation Mode Toggle
        st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
        pres_mode = st.toggle(
            "📽️ Chế độ Thuyết trình",
            value=st.session_state.get("presentation_mode", False),
            key="presentation_mode_toggle",
            help="Tối ưu độ tương phản và cỡ chữ cho màn hình máy chiếu.",
        )
        st.session_state["presentation_mode"] = pres_mode

        # 4. Botanical Atmosphere & System Status
        readiness = check_system_readiness()
        cnn_ready = readiness["cnn"]["ready"]
        mob_ready = readiness["mobilenetv2"]["ready"]

        cnn_badge = (
            "<span style='color: #4ADE80; font-weight: 600;'>Sẵn sàng</span>"
            if cnn_ready
            else "<span style='color: #FBBF24;'>Chưa được duyệt</span>"
        )
        mob_badge = (
            "<span style='color: #4ADE80; font-weight: 600;'>Sẵn sàng</span>"
            if mob_ready
            else "<span style='color: #FBBF24;'>Chưa được duyệt</span>"
        )

        status_box_html = (
            f'<div style="background-color: rgba(255, 255, 255, 0.04); border-radius: 8px; padding: 0.65rem 0.85rem; margin-top: 1rem; border: 1px solid rgba(255, 255, 255, 0.06); font-size: 0.78rem; color: #94A3B8;">'
            f'<div style="display: flex; justify-content: space-between; margin-bottom: 0.25rem;">'
            f'<span>🧠 CNN:</span><span>{cnn_badge}</span>'
            f'</div>'
            f'<div style="display: flex; justify-content: space-between;">'
            f'<span>⚡ MobileNetV2:</span><span>{mob_badge}</span>'
            f'</div>'
            f'</div>'
        )
        st.markdown(status_box_html, unsafe_allow_html=True)

        # 5. Bottom Logo Branding Footer
        footer_decor_html = (
            f'<div class="sidebar-footer-decor">'
            f'<span style="font-size: 1.1rem;">🌱</span>'
            f'<div>'
            f'<strong style="color: #E2E8F0; display: block;">Plant Disease AI</strong>'
            f'<span style="font-size: 0.72rem; color: #64748B;">v1.0.0</span>'
            f'</div>'
            f'</div>'
        )
        st.markdown(footer_decor_html, unsafe_allow_html=True)

    return selected_key
