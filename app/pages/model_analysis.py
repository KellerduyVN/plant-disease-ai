"""Model Analysis Page (Phân tích mô hình) for Plant Disease AI.

Provides deep-dive inspection of training dynamics, loss convergence,
confusion matrices, and evaluation figures from actual experimental runs.

Strictly adheres to Scientific Integrity:
- NEVER fabricates synthetic metrics or fake benchmark curves.
- When metrics are missing, displays 'Chưa có kết quả đánh giá'.
"""

from typing import Any
import streamlit as st

from app.config import AVAILABLE_MODELS
from app.services.artifact_loader import (
    get_model_metrics,
    list_evaluation_figures,
)


def render() -> None:
    """Render the dedicated Model Analysis page."""
    if "analysis_model_radio" not in st.session_state:
        st.session_state["analysis_model_radio"] = "mobilenetv2"

    st.markdown("## 📊 Phân Tích Chuyên Sâu Mô Hình")
    st.markdown(
        "Xem các artifact huấn luyện và chỉ số đã được đo. Phạm vi validation sơ bộ được gắn nhãn rõ ràng; "
        "không có dữ liệu thì biểu đồ và chỉ số sẽ để trống thay vì dựng mẫu."
    )

    # 1. Model Selection Header
    col_sel, _ = st.columns([3, 2])
    with col_sel:
        selected_model = st.radio(
            "Chọn kiến trúc mô hình cần phân tích:",
            options=["mobilenetv2", "cnn"],
            format_func=lambda x: "⚡ MobileNetV2 (Transfer Learning)" if x == "mobilenetv2" else "🧠 CNN Baseline (Custom 3-Block)",
            horizontal=True,
            key="analysis_model_radio",
        )

    # 2. Key Metrics Bar (Strictly Real or Unmeasured)
    metrics = get_model_metrics(selected_model)

    def format_metric(value: Any, percentage: bool = False) -> str:
        if not isinstance(value, (int, float)):
            return "Chưa có dữ liệu"
        return f"{value * 100:.2f}%" if percentage else f"{value:.4f}"

    is_preliminary = bool(metrics and metrics.get("is_preliminary"))
    accuracy_label = "Validation accuracy" if is_preliminary else "Test accuracy"
    loss_label = "Validation loss" if is_preliminary else "Test loss"
    acc_str = format_metric(metrics.get("accuracy"), percentage=True) if metrics else "Chưa có dữ liệu"
    loss_str = format_metric(metrics.get("test_loss")) if metrics else "Chưa có dữ liệu"
    prec_str = format_metric(metrics.get("precision"), percentage=True) if metrics else "Chưa có dữ liệu"
    rec_str = format_metric(metrics.get("recall"), percentage=True) if metrics else "Chưa có dữ liệu"
    f1_str = format_metric(metrics.get("f1_score"), percentage=True) if metrics else "Chưa có dữ liệu"

    if is_preliminary:
        st.warning(
            "Các chỉ số hiện có được đo trên validation để chọn checkpoint. "
            "Đây chưa phải đánh giá độc lập trên tập test chính thức."
        )

    m_cols = st.columns(5)
    with m_cols[0]:
        st.metric(f"🎯 {accuracy_label}", acc_str)
    with m_cols[1]:
        st.metric(f"📉 {loss_label}", loss_str)
    with m_cols[2]:
        st.metric("⚖️ Precision", prec_str)
    with m_cols[3]:
        st.metric("🔍 Recall", rec_str)
    with m_cols[4]:
        st.metric("⚡ F1-score", f1_str)

    if not metrics:
        st.info(
            f"ℹ️ Mô hình **{selected_model.upper()}** hiện chưa có tệp metrics đánh giá trong `artifacts/metrics/` hoặc `artifacts/runs/`. "
            "Theo nguyên tắc liêm chính khoa học, hệ thống **tuyệt đối không hiển thị chỉ số giả mạo**."
        )

    st.markdown("---")

    # 3. Dual Charts: Training History & Confusion Matrix
    col_chart1, col_chart2 = st.columns([1, 1], gap="medium")

    # Check for real evaluation figures
    figures = list_evaluation_figures()
    model_figures = [
        f for f in figures
        if selected_model in str(f.get("source_run", "")).lower()
        or f.get("model_type") in [selected_model, "both"]
    ]
    history_figs = [f for f in model_figures if f.get("category") in ["training_curves", "training_history"]]
    cm_figs = [f for f in model_figures if f.get("category") == "confusion_matrix"]

    with col_chart1:
        st.markdown("### 📈 Biểu Đồ Huấn Luyện & Kiểm Định")
        if history_figs:
            for fig in history_figs:
                scope_tag = fig.get("tag_display", "Chưa xác minh")
                st.image(fig["path"], caption=f"{fig['title']} • [{scope_tag}]", width="stretch", alt=f"Đường cong huấn luyện {selected_model}, phạm vi {scope_tag}")
        else:
            st.markdown(
                '<div style="background-color: #F8FAFC; border: 1.5px dashed #CBD5E1; border-radius: 10px; padding: 2.5rem 1.5rem; text-align: center; color: #64748B;">'
                '<div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📈</div>'
                '<strong style="display: block; color: #1E293B; margin-bottom: 0.35rem;">Chưa có dữ liệu quá trình huấn luyện</strong>'
                '<span style="font-size: 0.86rem; line-height: 1.4;">'
                'Chưa tìm thấy hình đồ thị trong <code>artifacts/figures/</code> hoặc <code>artifacts/runs/</code>. '
                'Không dựng đường cong thay thế khi thiếu artifact.'
                '</span>'
                '</div>',
                unsafe_allow_html=True,
            )

    with col_chart2:
        st.markdown("### 🎯 Ma trận nhầm lẫn validation" if is_preliminary else "### 🎯 Ma trận nhầm lẫn")
        if cm_figs:
            for fig in cm_figs:
                scope_tag = fig.get("tag_display", "Chưa xác minh")
                st.image(fig["path"], caption=f"{fig['title']} • [{scope_tag}]", width="stretch", alt=f"Ma trận nhầm lẫn {selected_model}, phạm vi {scope_tag}")
        else:
            st.markdown(
                '<div style="background-color: #F8FAFC; border: 1.5px dashed #CBD5E1; border-radius: 10px; padding: 2.5rem 1.5rem; text-align: center; color: #64748B;">'
                '<div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🎯</div>'
                '<strong style="display: block; color: #1E293B; margin-bottom: 0.35rem;">Chưa có ma trận nhầm lẫn</strong>'
                '<span style="font-size: 0.86rem; line-height: 1.4;">'
                'Chưa tìm thấy artifact ma trận nhầm lẫn cho phạm vi đã chọn. '
                'Tập test chính thức hiện chưa được mở.'
                '</span>'
                '</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # 4. Other Available Evaluation Artifacts
    st.markdown("### 🖼️ Các Biểu Đồ Thực Nghiệm Khác")
    other_figures = [
        f for f in figures
        if f in model_figures and f not in history_figs and f not in cm_figs
    ]

    if other_figures:
        fig_cols = st.columns(min(3, len(other_figures)))
        for i, fig in enumerate(other_figures):
            with fig_cols[i % len(fig_cols)]:
                scope_tag = fig.get("tag_display", "Chưa xác minh")
                st.image(fig["path"], caption=f"{fig['title']} • [{scope_tag}]", width="stretch", alt=fig["name"])
    else:
        st.caption("Chưa có thêm biểu đồ phụ nào trong thư mục artifacts.")
