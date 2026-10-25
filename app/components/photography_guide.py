"""Photography Guidelines component for Plant Disease Detection AI.

Renders standardized field photography recommendations:
- Species scope awareness
- Illumination and clarity
- Macro close-up framing (60-80% leaf coverage)
- Clutter and multi-leaf occlusion prevention
- Academic disclaimer
"""

import streamlit as st
from app.config import PHOTOGRAPHY_GUIDELINES


def render_photography_guide(as_expander: bool = True) -> None:
    """Render the leaf photography best-practice guide.

    Args:
        as_expander: If True, wraps the guide inside a collapsible st.expander.
                     If False, renders directly on the page surface.
    """
    content = _generate_guide_html()

    if as_expander:
        with st.expander("📖 Hướng dẫn chụp ảnh lá chuẩn thực địa (Khuyến cáo quan trọng)", expanded=False):
            st.markdown(content, unsafe_allow_html=True)
    else:
        st.markdown(content, unsafe_allow_html=True)


def _generate_guide_html() -> str:
    """Generate HTML snippet for photography rules."""
    cards_html = ""
    for item in PHOTOGRAPHY_GUIDELINES:
        css_type = item["type"]
        card_class = "guide-card-do" if css_type == "do" else ("guide-card-dont" if css_type == "dont" else "guide-card-warn")
        title_color = "#1B5E20" if css_type == "do" else ("#C62828" if css_type == "dont" else "#F57F17")

        cards_html += f"""
        <div class="guide-card {card_class}">
            <span style="font-size: 1.5rem; line-height: 1.2;">{item['icon']}</span>
            <div>
                <strong style="color: {title_color}; font-size: 0.95rem; display: block; margin-bottom: 0.2rem;">
                    {item['title']}
                </strong>
                <span style="color: #37474F; font-size: 0.86rem; line-height: 1.45;">
                    {item['description']}
                </span>
            </div>
        </div>
        """

    return f"""
    <div style="margin-bottom: 1rem;">
        <p style="color: #546E7A; font-size: 0.88rem; margin-bottom: 0.75rem;">
            Chất lượng ảnh đầu vào quyết định trực tiếp độ chính xác của mạng nơ-ron tích chập.
            Tuân thủ 5 nguyên tắc sau để tối ưu hóa hiệu quả chẩn đoán:
        </p>
        {cards_html}
    </div>
    """

