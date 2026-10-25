"""Image viewer and metadata display component."""

from typing import Any, Dict
from PIL import Image
import streamlit as st


def render_image_preview(
    image: Image.Image,
    metadata: Dict[str, Any],
    caption: str = "Ảnh lá cây đầu vào",
) -> None:
    """Render preview of an uploaded image alongside technical metadata."""
    st.image(image, caption=caption, use_container_width=True)

    # Metadata pills
    res = metadata.get("resolution", f"{image.width} × {image.height} px")
    size_kb = metadata.get("file_size_kb", 0)
    fmt = metadata.get("format", "IMG")
    mode = metadata.get("mode", image.mode)

    meta_html = f"""
    <div style="display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.5rem; justify-content: center;">
        <span class="agri-meta-pill">📐 {res}</span>
        <span class="agri-meta-pill">💾 {size_kb} KB</span>
        <span class="agri-meta-pill">🎨 {mode}</span>
        <span class="agri-meta-pill">📄 {fmt}</span>
    </div>
    """
    st.markdown(meta_html, unsafe_allow_html=True)
