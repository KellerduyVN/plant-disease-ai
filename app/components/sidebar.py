"""Sidebar navigation, presentation mode toggle, and system status monitor component."""

from typing import Dict
import streamlit as st

from app.config import APP_NAME, APP_VERSION, COURSE_NAME, PAGES, TEAM_NAME
from app.services.artifact_loader import check_system_readiness


def render_sidebar(current_page_key: str) -> str:
    """Render the application sidebar with navigation, presentation mode, and live system status.

    Args:
        current_page_key: Currently active page key.

    Returns:
        Selected page key.
    """
    with st.sidebar:
        # 1. Branding
        st.markdown(
            f"""
            <div class="agri-sidebar-brand">
                <div style="font-size: 1.8rem; line-height: 1; margin-bottom: 0.25rem;">🌿 🍃</div>
                <h3 class="agri-brand-title">{APP_NAME}</h3>
                <p class="agri-brand-sub">{TEAM_NAME} • {COURSE_NAME}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2. Presentation Mode Switch
        st.caption("CHẾ ĐỘ HIỂN THỊ")
        pres_mode = st.toggle(
            "📽️ Chế độ Thuyết trình",
            value=st.session_state.get("presentation_mode", False),
            help="Tối ưu độ tương phản, tăng kích thước chữ và quy trình 3 bước rõ ràng cho màn hình máy chiếu.",
            key="presentation_mode_toggle",
        )
        st.session_state["presentation_mode"] = pres_mode

        if pres_mode:
            st.info("💡 Đang bật Chế độ Thuyết trình (Projector Mode). Giao diện tối ưu trực quan cho người nghe.")

        st.markdown("---")

        # 3. Page Navigation Radio
        page_options = list(PAGES.keys())
        page_labels = [f"{PAGES[k]['icon']}  {PAGES[k]['title']}" for k in page_options]

        try:
            curr_idx = page_options.index(current_page_key)
        except ValueError:
            curr_idx = 0

        target_label = page_labels[curr_idx]
        if "sidebar_navigation_radio" not in st.session_state or st.session_state.get("_synced_page") != current_page_key:
            st.session_state["sidebar_navigation_radio"] = target_label

        st.caption("ĐIỀU HƯỚNG ỨNG DỤNG")
        selected_label = st.radio(
            "Chọn chuyên mục",
            options=page_labels,
            label_visibility="collapsed",
            key="sidebar_navigation_radio",
        )
        selected_key = page_options[page_labels.index(selected_label)]
        st.session_state["_synced_page"] = selected_key

        st.markdown("---")

        # 4. Live System Readiness Monitor
        readiness = check_system_readiness()
        st.caption("TRẠNG THÁI HỆ THỐNG")

        cnn_ready = readiness["cnn"]["ready"]
        mob_ready = readiness["mobilenetv2"]["ready"]
        data_ready = readiness["dataset_summary_ready"]
        class_count = readiness["classes"]["count"]

        # CNN status
        cnn_badge = (
            '<span class="agri-badge agri-badge-ready">Sẵn sàng</span>'
            if cnn_ready
            else '<span class="agri-badge agri-badge-pending">Chờ weights</span>'
        )
        # MobileNetV2 status
        mob_badge = (
            '<span class="agri-badge agri-badge-ready">Sẵn sàng</span>'
            if mob_ready
            else '<span class="agri-badge agri-badge-pending">Chờ weights</span>'
        )
        # Data summary status
        data_badge = (
            '<span class="agri-badge agri-badge-ready">Đã nạp</span>'
            if data_ready
            else '<span class="agri-badge agri-badge-pending">Chờ EDA</span>'
        )

        st.markdown(
            f"""
            <div style="font-size: 0.83rem; background-color: #F8FAF8; padding: 0.75rem; border-radius: 6px; border: 1px solid #E0E0E0;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem;">
                    <span>🧠 CNN Baseline:</span>
                    {cnn_badge}
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem;">
                    <span>⚡ MobileNetV2:</span>
                    {mob_badge}
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem;">
                    <span>📊 Dữ liệu EDA:</span>
                    {data_badge}
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span>🏷️ Nhãn phân lớp:</span>
                    <strong style="color: #2E7D32;">{class_count if class_count > 0 else 'Chưa nạp'}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")

        # 5. Footer info
        st.caption(f"Sprint 05 • v{APP_VERSION}")
        st.caption("AI Lead: Codex | UI Lead: Group 11")

    return selected_key
