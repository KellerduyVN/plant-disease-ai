"""Model Comparison Page (So sánh mô hình) for Plant Disease AI.

Provides side-by-side benchmarking between CNN Baseline and MobileNetV2.

Strictly adheres to Scientific Integrity:
- Displays real metrics from artifacts/metrics/ when runs exist.
- Displays 'Chưa có kết quả đánh giá' when data has not been measured.
- NEVER displays raw HTML text code blocks or fabricated numbers.
"""

from typing import Any, Dict
import altair as alt
import pandas as pd
import streamlit as st

from app.config import AVAILABLE_MODELS
from app.services.artifact_loader import (
    get_model_evaluation_record,
    get_model_metrics,
)


def _fmt(val: Any, is_pct: bool = False) -> str:
    """Format metric value safely without mocking."""
    if val is None or val in ["NOT_RUN", "N/A", ""]:
        return "Chưa có kết quả đánh giá"
    if isinstance(val, (int, float)):
        return f"{val * 100:.2f}%" if is_pct else f"{val:.4f}"
    return str(val)


def render() -> None:
    """Render the dedicated Model Comparison workspace."""
    st.markdown("## ⚖️ Đối Sánh Hiệu Năng Mô Hình")
    st.markdown(
        "So sánh khách quan giữa **CNN Baseline (Custom 3-Block)** và "
        "**MobileNetV2 (Transfer Learning)** trên các chỉ số khoa học thực nghiệm: "
        "**Accuracy, Loss, Precision, Recall, F1-score**, cùng dung lượng checkpoint khi có artifact."
    )

    # 1. Fetch real evaluation records safely
    cnn_rec = get_model_evaluation_record("cnn")
    mob_rec = get_model_evaluation_record("mobilenetv2")

    has_test_data = (
        cnn_rec.get("status") == "COMPLETED"
        or mob_rec.get("status") == "COMPLETED"
        or cnn_rec.get("evaluation_scope") == "official_test"
        or mob_rec.get("evaluation_scope") == "official_test"
    )
    has_preliminary_data = (
        cnn_rec.get("status") == "MEASURED_VALIDATION_ONLY"
        or mob_rec.get("status") == "MEASURED_VALIDATION_ONLY"
        or cnn_rec.get("is_preliminary") is True
        or mob_rec.get("is_preliminary") is True
    )

    if has_test_data:
        st.success(
            "🏆 **Trạng Thái: Đã Kiểm Định Tập Test Chính Thức**\n\n"
            "Các số liệu thực nghiệm dưới đây được trích xuất từ đánh giá độc lập trên tập Test chuẩn mực."
        )
    elif has_preliminary_data:
        st.warning(
            "⚠️ **Trạng thái: Đánh giá sơ bộ trên tập validation**\n\n"
            "Số liệu trích xuất từ tập Validation nhằm chọn lọc checkpoint. Chưa phải là kết quả kiểm định độc lập trên tập Test chính thức."
        )
    else:
        st.info(
            "⏳ **Chưa có artifact đánh giá đã xác minh**\n\n"
            "Trang này chỉ hiển thị số liệu đọc được từ artifact. Khi chưa có dữ liệu, hệ thống không dựng số liệu thay thế."
        )

    st.markdown("---")

    # 2. Parallel Model Overview Cards (Streamlit Native Columns)
    metric_scope = "Validation" if has_preliminary_data else "Test"
    st.markdown(f"### 📊 Chỉ số đo trên {metric_scope if has_test_data or has_preliminary_data else 'phạm vi chưa xác định'}")
    col_cnn, col_mob = st.columns(2, gap="large")

    with col_cnn:
        st.subheader("🧠 CNN Baseline (Custom 3-Block)")
        st.caption("Kiến trúc mạng tích chập tùy biến huấn luyện từ đầu")

        c_acc = _fmt(cnn_rec.get("accuracy"), is_pct=True)
        c_loss = _fmt(cnn_rec.get("test_loss"))
        c_prec = _fmt(cnn_rec.get("precision"), is_pct=True)
        c_rec = _fmt(cnn_rec.get("recall"), is_pct=True)
        c_f1 = _fmt(cnn_rec.get("f1_score"), is_pct=True)

        kpi_c1, kpi_c2 = st.columns(2)
        with kpi_c1:
            st.metric(f"🎯 {metric_scope} accuracy", c_acc)
            st.metric("⚖️ Macro Precision", c_prec)
        with kpi_c2:
            st.metric(f"📉 {metric_scope} loss", c_loss)
            st.metric("🔍 Macro Recall", c_rec)

        st.metric("⚡ Macro F1-Score", c_f1)

    with col_mob:
        st.subheader("⚡ MobileNetV2 (Transfer Learning)")
        st.caption("Kiến trúc học chuyển giao tối ưu cho thiết bị biên")

        m_acc = _fmt(mob_rec.get("accuracy"), is_pct=True)
        m_loss = _fmt(mob_rec.get("test_loss"))
        m_prec = _fmt(mob_rec.get("precision"), is_pct=True)
        m_rec = _fmt(mob_rec.get("recall"), is_pct=True)
        m_f1 = _fmt(mob_rec.get("f1_score"), is_pct=True)

        kpi_m1, kpi_m2 = st.columns(2)
        with kpi_m1:
            st.metric(f"🎯 {metric_scope} accuracy", m_acc)
            st.metric("⚖️ Macro Precision", m_prec)
        with kpi_m2:
            st.metric(f"📉 {metric_scope} loss", m_loss)
            st.metric("🔍 Macro Recall", m_rec)

        st.metric("⚡ Macro F1-Score", m_f1)

    st.markdown("---")

    # 3. Comprehensive Clean Markdown Table
    st.markdown("### 📋 Bảng Đối Sánh Chi Tiết")
    st.caption("Dữ liệu được đọc từ các artifact trong `artifacts/metrics/` và `artifacts/runs/`:")

    cnn_lat = cnn_rec.get("latency_ms")
    mob_lat = mob_rec.get("latency_ms")
    cnn_lat_str = f"{cnn_lat:.1f} ms" if isinstance(cnn_lat, (int, float)) else "Chưa đo"
    mob_lat_str = f"{mob_lat:.1f} ms" if isinstance(mob_lat, (int, float)) else "Chưa đo"

    cnn_size = cnn_rec.get("model_size_mb")
    mob_size = mob_rec.get("model_size_mb")
    cnn_size_str = f"{cnn_size:.2f} MB" if isinstance(cnn_size, (int, float)) else "Chưa có kết quả"
    mob_size_str = f"{mob_size:.2f} MB" if isinstance(mob_size, (int, float)) else "Chưa có kết quả"

    table_data = {
        "Tiêu chí đối chuẩn": [
            "Trạng thái thực nghiệm",
            f"{metric_scope} accuracy",
            f"{metric_scope} loss",
            "Macro Precision",
            "Macro Recall",
            "Macro F1-Score",
            "Thời gian suy luận (Latency)",
            "Kích thước Checkpoint",
            "Tiền xử lý đầu vào",
            "Kiến trúc cốt lõi",
            "Khởi tạo trọng số",
        ],
        "CNN Baseline (Custom 3-Block)": [
            str(cnn_rec.get("status", "NOT_RUN")),
            c_acc,
            c_loss,
            c_prec,
            c_rec,
            c_f1,
            cnn_lat_str,
            cnn_size_str,
            "Rescaling [0, 1]",
            "3 khối Conv2D-BN-ReLU-MaxPool",
            "Scratch (Adam, lr=1e-3)",
        ],
        "MobileNetV2 (Transfer Learning)": [
            str(mob_rec.get("status", "NOT_RUN")),
            m_acc,
            m_loss,
            m_prec,
            m_rec,
            m_f1,
            mob_lat_str,
            mob_size_str,
            "Rescaling [-1, 1]",
            "Inverted Residuals & Bottlenecks",
            "Pretrained ImageNet",
        ],
    }

    st.table(table_data)

    st.markdown("---")

    # 4. Evaluation Figures if Available
    chart_rows = []
    for model_key, model_title, record in (
        ("cnn", "CNN", cnn_rec),
        ("mobilenetv2", "MobileNetV2", mob_rec),
    ):
        prefix = "Validation" if record.get("is_preliminary") else "Test"
        for metric_key, metric_title in (("accuracy", f"{prefix} accuracy"), ("f1_score", "Macro F1")):
            value = record.get(metric_key)
            if isinstance(value, (int, float)):
                chart_rows.append({"Mô hình": model_title, "Chỉ số": metric_title, "Giá trị (%)": value * 100})

    if chart_rows:
        st.markdown("### 📈 So sánh các chỉ số đã đo")
        st.caption("Các cột phản ánh artifact hiện có; mỗi chỉ số giữ nhãn phạm vi validation hoặc test.")
        comparison_chart = (
            alt.Chart(pd.DataFrame(chart_rows))
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Mô hình:N", title=None),
                xOffset=alt.XOffset("Chỉ số:N"),
                y=alt.Y("Giá trị (%):Q", title="Phần trăm", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("Chỉ số:N", scale=alt.Scale(scheme="greens"), legend=alt.Legend(orient="top")),
                tooltip=[alt.Tooltip("Mô hình:N"), alt.Tooltip("Chỉ số:N"), alt.Tooltip("Giá trị (%):Q", format=".2f")],
            )
            .properties(height=280)
        )
        st.altair_chart(
            comparison_chart,
            width="stretch",
            alt="So sánh accuracy và macro F1 của CNN và MobileNetV2 theo phạm vi validation hoặc test đã đo.",
        )
    else:
        st.info("Chưa có chỉ số đủ điều kiện để dựng biểu đồ so sánh.")
