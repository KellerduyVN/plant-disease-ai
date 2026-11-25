"""Interactive Image Viewer component for Card 2 (Ảnh đầu vào).

Provides image preview with zoom, rotation (left/right), fit to frame, and reset controls.
"""

from typing import Optional
from PIL import Image
import streamlit as st


def render_image_viewer(image: Optional[Image.Image]) -> Optional[Image.Image]:
    """Render the input image preview and interactive manipulation toolbar.

    Args:
        image: PIL Image object or None.

    Returns:
        Transformed PIL Image object or None.
    """
    if "image_rotation_angle" not in st.session_state:
        st.session_state["image_rotation_angle"] = 0
    st.markdown(
        """
        <div class="card-title-group" style="margin-bottom: 0.75rem;">
            <span class="step-num-badge">2</span>
            <div>
                <h3 class="card-main-title">Ảnh đầu vào</h3>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if image is None:
        st.markdown(
            """
            <div class="image-preview-wrapper" style="flex-direction: column; color: #94A3B8; text-align: center; padding: 2rem;">
                <span style="font-size: 3rem; margin-bottom: 0.5rem;">🍃</span>
                <p style="font-size: 0.95rem; margin: 0; color: #64748B;">Chưa có ảnh đầu vào</p>
                <small style="color: #94A3B8;">Vui lòng tải ảnh lên hoặc chọn ảnh mẫu ở cột bên trái</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return None

    # Apply rotation transformation
    current_angle = st.session_state["image_rotation_angle"] % 360
    display_image = image
    if current_angle != 0:
        display_image = image.rotate(-current_angle, expand=True)

    # Render image preview
    preview_col1, preview_center, preview_col2 = st.columns([0.05, 0.9, 0.05])
    with preview_center:
        st.image(
            display_image,
            width="stretch",
            caption=f"Kích thước: {display_image.width} × {display_image.height} px • Xoay: {current_angle}°",
            alt="Ảnh lá cây đầu vào",
        )

    # Interactive Toolbar
    btn_cols = st.columns(4, gap="small")
    with btn_cols[0]:
        with st.popover("🔍 Phóng to", width="stretch"):
            st.image(display_image, width="stretch", alt="Ảnh lá cây ở chế độ phóng to")
            st.caption(f"{display_image.width} × {display_image.height} px")
    with btn_cols[1]:
        if st.button("↺ Xoay trái", key="tb_rot_left_btn", width="stretch"):
            st.session_state["image_rotation_angle"] = (st.session_state["image_rotation_angle"] - 90) % 360
            st.rerun()
    with btn_cols[2]:
        if st.button("↻ Xoay phải", key="tb_rot_right_btn", width="stretch"):
            st.session_state["image_rotation_angle"] = (st.session_state["image_rotation_angle"] + 90) % 360
            st.rerun()
    with btn_cols[3]:
        if st.button("⟲ Đặt lại", key="tb_reset_btn", width="stretch"):
            st.session_state["image_rotation_angle"] = 0
            st.rerun()

    return display_image


def render_image_preview(image: Optional[Image.Image], *args, **kwargs) -> Optional[Image.Image]:
    """Backward-compatible alias for render_image_viewer."""
    return render_image_viewer(image)
