"""Reusable UI card components for Plant Disease Detection AI.

Provides modular card widgets, status badges, metrics containers, and empty states.
All components follow the agri-tech visual theme and render gracefully across screen sizes.
"""

from typing import Optional
import streamlit as st


def render_metric_card(
    label: str,
    value: str,
    subtext: Optional[str] = None,
    badge: Optional[str] = None,
    badge_type: str = "pending",
) -> None:
    """Render an agri-themed statistical metric card."""
    badge_html = ""
    if badge:
        badge_html = f'<span class="agri-badge agri-badge-{badge_type}" style="float: right;">{badge}</span>'

    sub_html = f'<div class="agri-stat-sub">{subtext}</div>' if subtext else ""

    card_html = f"""
    <div class="agri-stat-card">
        {badge_html}
        <div class="agri-stat-label">{label}</div>
        <div class="agri-stat-value">{value}</div>
        {sub_html}
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def render_callout(
    title: str,
    message: str,
    level: str = "info",
    icon: Optional[str] = None,
) -> None:
    """Render an informational, warning, or danger callout box."""
    default_icons = {
        "info": "💡",
        "warning": "⚠️",
        "danger": "🚨",
        "success": "✅",
    }
    use_icon = icon or default_icons.get(level, "📌")

    css_class = f"agri-callout agri-callout-{level}" if level != "success" else "agri-callout agri-callout-info"

    html = f"""
    <div class="{css_class}">
        <span style="font-size: 1.3rem; line-height: 1.2;">{use_icon}</span>
        <div>
            <strong style="display: block; margin-bottom: 0.2rem; font-size: 0.95rem;">{title}</strong>
            <span style="font-size: 0.88rem; line-height: 1.4;">{message}</span>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_empty_state(
    title: str,
    description: str,
    icon: str = "⏳",
    hint: Optional[str] = None,
) -> None:
    """Render a clean empty state container indicating pending processing or data."""
    hint_html = ""
    if hint:
        hint_html = f"""
        <div style="margin-top: 0.75rem; font-size: 0.82rem; color: #546E7A; background-color: #ECEFF1; padding: 0.4rem 0.8rem; border-radius: 4px; display: inline-block;">
            <strong>Vị trí xuất dự kiến:</strong> <code>{hint}</code>
        </div>
        """

    html = f"""
    <div class="agri-card" style="text-align: center; padding: 2.5rem 1.5rem; background-color: #FAFAFA; border: 1.5px dashed #CFD8DC;">
        <div style="font-size: 2.5rem; margin-bottom: 0.75rem;">{icon}</div>
        <h4 style="color: #37474F; margin-bottom: 0.4rem;">{title}</h4>
        <p style="color: #607D8B; font-size: 0.9rem; max-width: 600px; margin: 0 auto;">{description}</p>
        {hint_html}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_step_card(
    step_num: int,
    title: str,
    description: str,
    icon: str = "🌱",
) -> None:
    """Render a guided workflow step card."""
    html = f"""
    <div class="agri-step-card">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
            <span class="agri-step-number">{step_num}</span>
            <span style="font-size: 1.25rem;">{icon}</span>
        </div>
        <strong style="color: #2E7D32; font-size: 0.95rem; margin-bottom: 0.3rem;">{title}</strong>
        <p style="color: #546E7A; font-size: 0.84rem; margin: 0; line-height: 1.4;">{description}</p>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)
