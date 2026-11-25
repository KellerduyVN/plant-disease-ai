"""Entrypoint for Plant Disease Detection AI Streamlit Application.

Group 11: Xử lý ảnh và Thị giác máy tính
Sprint 05: Complete Frontend Redesign matching target AI Dashboard reference
"""

import sys
from pathlib import Path
import streamlit as st

# Ensure project root is in sys.path for clean imports
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.footer import render_footer
from app.components.header import render_header
from app.components.sidebar import render_sidebar
from app.config import PAGE_CONFIG, STYLE_CSS_FILE
from app.pages import (
    about,
    ai_explanation,
    dataset_overview,
    dataset_review,
    detection,
    home,
    model_analysis,
    model_comparison,
    system_info,
)


def load_custom_css() -> None:
    """Inject custom CSS stylesheet for agri-tech UI theme."""
    if STYLE_CSS_FILE.exists():
        try:
            css_content = STYLE_CSS_FILE.read_text(encoding="utf-8")
            st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
        except Exception:
            pass


def apply_presentation_mode_css() -> None:
    """Inject projector-friendly typography and high-contrast styles if presentation mode is active."""
    if st.session_state.get("presentation_mode", False):
        st.markdown(
            """
            <style>
            /* Presentation Mode: High-contrast & Projector Typography */
            h1 { font-size: 2.2rem !important; }
            h2 { font-size: 1.85rem !important; color: #1B5E20 !important; }
            h3 { font-size: 1.5rem !important; }
            p, span, label, li { font-size: 1.05rem !important; line-height: 1.6 !important; }
            .stButton > button { 
                font-size: 1.15rem !important; 
                font-weight: 700 !important; 
                padding: 0.65rem 1.25rem !important;
                border-radius: 8px !important;
            }
            .agri-card { 
                box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1) !important; 
                border: 1.5px solid #C8E6C9 !important; 
            }
            .agri-stat-value { font-size: 2.2rem !important; }
            .agri-badge { font-size: 0.85rem !important; padding: 0.35rem 0.75rem !important; }
            </style>
            """,
            unsafe_allow_html=True,
        )


def init_session_state() -> None:
    """Initialize necessary Streamlit session state variables."""
    if "selected_page" not in st.session_state:
        st.session_state["selected_page"] = "detection"
    if "presentation_mode" not in st.session_state:
        st.session_state["presentation_mode"] = False
    if "active_image" not in st.session_state:
        st.session_state["active_image"] = None
    if "image_metadata" not in st.session_state:
        st.session_state["image_metadata"] = {}
    if "last_prediction_result" not in st.session_state:
        st.session_state["last_prediction_result"] = None
    if "prediction_signature" not in st.session_state:
        st.session_state["prediction_signature"] = None


def main() -> None:
    """Main application routine."""
    # 1. Set Streamlit Page Configuration
    st.set_page_config(**PAGE_CONFIG)

    # 2. Inject CSS Theme & Presentation Mode Styles
    load_custom_css()
    apply_presentation_mode_css()

    # 3. Initialize Session State
    init_session_state()

    # 4. Render Sidebar & Handle Page Selection
    chosen_page = render_sidebar(st.session_state["selected_page"])
    if chosen_page != st.session_state["selected_page"]:
        st.session_state["selected_page"] = chosen_page
        st.rerun()

    current_page = st.session_state["selected_page"]

    # 5. Route to Selected Page
    try:
        if current_page in ["detection", "home"]:
            _, _, analyze_clicked = render_header()
            st.session_state["run_inference_requested"] = analyze_clicked
            detection.render()
        elif current_page in ["model_analysis", "ai_explanation"]:
            model_analysis.render()
        elif current_page == "comparison":
            model_comparison.render()
        elif current_page == "dataset":
            dataset_overview.render()
        elif current_page == "dataset_review":
            dataset_review.render()
        elif current_page in ["system_info", "about"]:
            system_info.render()
        else:
            _, _, analyze_clicked = render_header()
            st.session_state["run_inference_requested"] = analyze_clicked
            detection.render()
    except Exception as exc:
        st.error(f"❌ Đã xảy ra lỗi khi hiển thị giao diện: {str(exc)}")
        st.caption("Chi tiết lỗi đã được ghi nhận. Vui lòng làm mới trang hoặc liên hệ nhóm phát triển.")

    # 6. Render Footer
    render_footer()


if __name__ == "__main__":
    main()
