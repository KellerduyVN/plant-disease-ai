"""Header component for Plant Disease Detection AI."""

import streamlit as st
from app.config import APP_NAME, APP_SUBTITLE, APP_VERSION, COURSE_NAME, TEAM_NAME


def render_header() -> None:
    """Render the application top brand bar."""
    is_pres_mode = st.session_state.get("presentation_mode", False)

    pres_badge = ""
    if is_pres_mode:
        pres_badge = '<span class="agri-badge agri-badge-ready" style="font-size: 0.85rem; padding: 0.3rem 0.7rem; border-color: #2E7D32;">📽️ Chế độ Thuyết trình</span>'

    header_html = f"""
    <div style="margin-bottom: 1.5rem; padding-bottom: 0.75rem; border-bottom: 2px solid #E8F5E9;">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 0.5rem;">
            <div>
                <h1 style="margin: 0; color: #1B5E20; font-size: 1.85rem; display: flex; align-items: center; gap: 0.5rem;">
                    <span>🌿</span> {APP_NAME}
                </h1>
                <p style="margin: 0.25rem 0 0 0; color: #546E7A; font-size: 0.95rem;">
                    {APP_SUBTITLE}
                </p>
            </div>
            <div style="display: flex; gap: 0.4rem; align-items: center; margin-top: 0.25rem; flex-wrap: wrap;">
                <span class="agri-badge agri-badge-ready">{TEAM_NAME}</span>
                <span class="agri-badge agri-badge-info">{COURSE_NAME}</span>
                <span class="agri-badge agri-badge-ready">Sprint 03 Presentation</span>
                {pres_badge}
            </div>
        </div>
    </div>
    """
    st.markdown(header_html, unsafe_allow_html=True)
