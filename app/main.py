"""Entrypoint for Plant Disease Detection AI Streamlit Application.

Group 11: Xử lý ảnh và Thị giác máy tính
Sprint 05: Complete Frontend Redesign matching target AI Dashboard reference
"""

import sys
import os
from pathlib import Path

# Ensure project root is in sys.path for clean imports
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Streamlit's Windows runner can spawn the script with the base Python
# executable. Make the repository virtualenv's packages and native DLLs
# available before any ML module is imported.
VENV_DIR = ROOT_DIR / ".venv"
VENV_SITE = VENV_DIR / "Lib" / "site-packages"
VENV_SCRIPTS = VENV_DIR / "Scripts"
if VENV_SITE.is_dir() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))
if os.name == "nt" and hasattr(os, "add_dll_directory"):
    for dll_dir in (VENV_SCRIPTS, Path(sys.base_prefix)):
        if dll_dir.is_dir():
            try:
                os.add_dll_directory(str(dll_dir))
            except OSError:
                pass

try:
    import tensorflow as _tensorflow_runtime
except ImportError:
    _tensorflow_runtime = None

import streamlit as st

from app.config import PAGE_CONFIG, STYLE_CSS_FILE
from app.pages import detection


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

    # 4. Render the single diagnosis workspace.
    try:
        detection.render()
    except Exception as exc:
        st.error(f"❌ Đã xảy ra lỗi khi hiển thị giao diện: {str(exc)}")
        st.caption("Chi tiết lỗi đã được ghi nhận. Vui lòng làm mới trang hoặc liên hệ nhóm phát triển.")


if __name__ == "__main__":
    main()
