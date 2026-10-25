"""Footer component for Plant Disease Detection AI."""

import streamlit as st
from app.config import APP_NAME, APP_VERSION, COURSE_NAME, TEAM_NAME


def render_footer() -> None:
    """Render the standardized academic disclaimer and footer."""
    footer_html = f"""
    <div class="agri-footer">
        <div style="background-color: #FFFDE7; border: 1px solid #FFF59D; border-radius: 6px; padding: 0.75rem 1rem; margin-bottom: 1rem; text-align: left;">
            <strong style="color: #F57F17; display: block; margin-bottom: 0.2rem;">
                ⚠️ Tuyên bố miễn trừ trách nhiệm (Academic Disclaimer):
            </strong>
            <span style="color: #616161; font-size: 0.8rem; line-height: 1.4;">
                Dự án được xây dựng phục vụ tiểu luận học phần <strong>{COURSE_NAME}</strong> do <strong>{TEAM_NAME}</strong> thực hiện.
                Hệ thống ứng dụng học sâu (CNN & MobileNetV2) nhằm mục đích nghiên cứu học thuật và hỗ trợ tham khảo sơ bộ.
                Kết quả chẩn đoán <strong>KHÔNG</strong> thay thế cho các quy trình xét nghiệm sinh học thực vật chuyên sâu hoặc tư vấn kỹ thuật từ kỹ sư nông nghiệp.
            </span>
        </div>
        <div>
            <span>{APP_NAME} • Phiên bản <code>{APP_VERSION}</code> • Nhóm 11</span>
        </div>
    </div>
    """
    st.markdown(footer_html, unsafe_allow_html=True)
