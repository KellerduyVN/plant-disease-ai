"""Model Comparison page (So sánh mô hình) for Plant Disease Detection AI.

Rigorously benchmarks performance between CNN Baseline and MobileNetV2:
- Reads evaluation metrics from artifacts/metrics/
- Displays side-by-side comparison tables (Accuracy, Precision, Recall, F1, Latency, Size)
- Renders confusion matrices and loss/accuracy curves from artifacts/figures/
- Resilient against missing models, partial metrics, or corrupted schemas
- Strictly avoids generating synthetic metrics
"""

from typing import Any, Dict, List, Optional
import streamlit as st

from app.components.cards import render_callout, render_empty_state, render_metric_card
from app.config import FIGURES_DIR, METRICS_DIR
from app.services.artifact_loader import (
    get_comparison_summary,
    get_model_metrics,
    list_evaluation_figures,
)


def _fmt(val: Any, decimals: int = 4) -> str:
    """Format floating point numbers or return clean fallback."""
    if val is None:
        return "--"
    if isinstance(val, (int, float)):
        return f"{val:.{decimals}f}" if isinstance(val, float) else str(val)
    return str(val)


def render() -> None:
    """Render the Model Comparison page."""
    st.markdown("## ⚖️ Đối Sánh Hiệu Năng Mô Hình")
    st.markdown(
        "So sánh chuyên sâu giữa **CNN Baseline (3-Block Custom)** và "
        "**MobileNetV2 (Transfer Learning)** dựa trên các thang đo khoa học chuẩn mực: "
        "Accuracy, Precision, Recall, F1-Score, thời gian suy luận và kích thước tệp trọng số."
    )

    # 1. Fetch real artifacts
    cnn_metrics = get_model_metrics("cnn")
    mob_metrics = get_model_metrics("mobilenetv2")
    comparison_data = get_comparison_summary()
    figures = list_evaluation_figures()

    # Filter figures by category
    confusion_matrices = [f for f in figures if f["category"] == "confusion_matrix"]
    training_curves = [f for f in figures if f["category"] == "training_curves"]
    other_figures = [f for f in figures if f["category"] not in ["confusion_matrix", "training_curves", "class_distribution", "eda_samples"]]

    has_metrics = cnn_metrics is not None or mob_metrics is not None or comparison_data is not None

    if not has_metrics and not confusion_matrices and not training_curves:
        render_callout(
            "Chưa có số liệu thực nghiệm từ quá trình huấn luyện",
            "Mô hình đang được cấu hình và huấn luyện trên môi trường GPU Kaggle/Colab bởi Codex. "
            "Theo nguyên tắc trung thực khoa học, hệ thống từ chối hiển thị số liệu ảo. "
            "Bảng so sánh và các đồ thị hội tụ sẽ tự động cập nhật ngay khi xuất hiện tệp kết quả thực nghiệm.",
            level="warning",
            icon="🔬",
        )

        st.markdown("### 📋 Bảng Khung Đối Sánh Tiêu Chí (Đang chờ kết quả)")
        st.caption("Bảng cấu trúc sẽ tự động hiển thị số liệu thực nghiệm sau khi đánh giá tập Test:")

        comparison_table_md = """
| Tiêu chí đánh giá | CNN Baseline (Custom 3-Block) | MobileNetV2 (Transfer Learning) | Đơn vị / Ý nghĩa |
| :--- | :---: | :---: | :--- |
| **Test Accuracy** | `--` | `--` | Tỉ lệ dự đoán đúng toàn bộ |
| **Macro Precision** | `--` | `--` | Độ chính xác trung bình giữa các lớp |
| **Macro Recall** | `--` | `--` | Độ nhạy / Tỉ lệ phát hiện bệnh |
| **Macro F1-Score** | `--` | `--` | Trung bình điều hòa Precision & Recall |
| **Inference Latency** | `--` | `--` | Thời gian suy luận trung bình (ms/ảnh) |
| **Model Size** | `--` | `--` | Dung lượng tệp trọng số lưu trữ (MB) |
| **Chiến lược huấn luyện** | Train from scratch, Adam | Transfer Learning + Fine-tuning | Bộ tối ưu hóa & Cơ chế học |
"""
        st.markdown(comparison_table_md)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 📈 Khu Vực Biểu Đồ Thực Nghiệm")

        col_fig1, col_fig2 = st.columns(2)
        with col_fig1:
            render_empty_state(
                "Đường cong Huấn luyện (Loss & Accuracy)",
                "Biểu đồ biểu diễn quá trình học qua từng Epoch của mô hình.",
                icon="📉",
                hint=f"{FIGURES_DIR / 'training_curves_*.png'}",
            )
        with col_fig2:
            render_empty_state(
                "Ma trận nhầm lẫn (Confusion Matrix)",
                "Ma trận đánh giá độ nhầm lẫn giữa các lớp bệnh trên tập Test.",
                icon="🎯",
                hint=f"{FIGURES_DIR / 'confusion_matrix_*.png'}",
            )

        return

    # Real experimental metrics arrived!
    st.markdown("### 📊 Kết Quả Thực Nghiệm Trên Tập Test")

    # Metrics summary cards
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown("#### 🧱 CNN Baseline (Custom 3-Block)")
        if cnn_metrics:
            acc = cnn_metrics.get("accuracy")
            f1 = cnn_metrics.get("f1_score")
            lat = cnn_metrics.get("latency_ms")

            c1, c2 = st.columns(2)
            with c1:
                render_metric_card("Accuracy", _fmt(acc), "Độ chính xác Test", badge="CNN", badge_type="info")
            with c2:
                render_metric_card("Macro F1", _fmt(f1), "F1-Score tổng thể", badge="CNN", badge_type="info")
            if lat is not None:
                st.caption(f"⚡ Độ trễ suy luận: **{lat:.1f} ms/ảnh**")
        else:
            st.info("Chưa nạp metrics cho CNN Baseline.")

    with col_c2:
        st.markdown("#### ⚡ MobileNetV2 (Transfer Learning)")
        if mob_metrics:
            acc = mob_metrics.get("accuracy")
            f1 = mob_metrics.get("f1_score")
            lat = mob_metrics.get("latency_ms")

            m1, m2 = st.columns(2)
            with m1:
                render_metric_card("Accuracy", _fmt(acc), "Độ chính xác Test", badge="MobileNet", badge_type="ready")
            with m2:
                render_metric_card("Macro F1", _fmt(f1), "F1-Score tổng thể", badge="MobileNet", badge_type="ready")
            if lat is not None:
                st.caption(f"⚡ Độ trễ suy luận: **{lat:.1f} ms/ảnh**")
        else:
            st.info("Chưa nạp metrics cho MobileNetV2.")

    # Side-by-side Comparative Table
    st.markdown("### 📋 Bảng So Sánh Chi Tiết")
    cnn_m = cnn_metrics or {}
    mob_m = mob_metrics or {}

    comp_table = f"""
| Tiêu chí đánh giá | CNN Baseline | MobileNetV2 | Chênh lệch (Delta) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | {_fmt(cnn_m.get('accuracy'))} | {_fmt(mob_m.get('accuracy'))} | {f"{(mob_m.get('accuracy', 0) - cnn_m.get('accuracy', 0)):+.4f}" if cnn_m.get('accuracy') is not None and mob_m.get('accuracy') is not None else '--'} |
| **Macro Precision** | {_fmt(cnn_m.get('precision'))} | {_fmt(mob_m.get('precision'))} | {f"{(mob_m.get('precision', 0) - cnn_m.get('precision', 0)):+.4f}" if cnn_m.get('precision') is not None and mob_m.get('precision') is not None else '--'} |
| **Macro Recall** | {_fmt(cnn_m.get('recall'))} | {_fmt(mob_m.get('recall'))} | {f"{(mob_m.get('recall', 0) - cnn_m.get('recall', 0)):+.4f}" if cnn_m.get('recall') is not None and mob_m.get('recall') is not None else '--'} |
| **Macro F1-Score** | {_fmt(cnn_m.get('f1_score'))} | {_fmt(mob_m.get('f1_score'))} | {f"{(mob_m.get('f1_score', 0) - cnn_m.get('f1_score', 0)):+.4f}" if cnn_m.get('f1_score') is not None and mob_m.get('f1_score') is not None else '--'} |
| **Độ trễ suy luận (Latency)** | {_fmt(cnn_m.get('latency_ms'), 1)} ms | {_fmt(mob_m.get('latency_ms'), 1)} ms | {f"{(mob_m.get('latency_ms', 0) - cnn_m.get('latency_ms', 0)):+.1f} ms" if cnn_m.get('latency_ms') is not None and mob_m.get('latency_ms') is not None else '--'} |
| **Dung lượng tệp weights** | {_fmt(cnn_m.get('model_size_mb'), 1)} MB | {_fmt(mob_m.get('model_size_mb'), 1)} MB | -- |
"""
    st.markdown(comp_table)

    st.markdown("<br>", unsafe_allow_html=True)

    # Render Visual Figures
    if confusion_matrices or training_curves:
        st.markdown("### 🖼️ Đồ Thị & Ma Trận Nhầm Lẫn Thực Nghiệm")

        col_cm, col_tc = st.columns(2)
        with col_cm:
            if confusion_matrices:
                st.markdown("#### 🎯 Ma Trận Nhầm Lẫn (Confusion Matrix)")
                for f in confusion_matrices:
                    st.image(f["path"], caption=f["name"], use_container_width=True)
            else:
                render_empty_state("Chưa có Ma trận nhầm lẫn", "Đang chờ xuất tệp confusion_matrix_*.png", icon="🎯")

        with col_tc:
            if training_curves:
                st.markdown("#### 📉 Đường Cong Huấn Luyện (Training Curves)")
                for f in training_curves:
                    st.image(f["path"], caption=f["name"], use_container_width=True)
            else:
                render_empty_state("Chưa có Đường cong huấn luyện", "Đang chờ xuất tệp training_curves_*.png", icon="📉")
