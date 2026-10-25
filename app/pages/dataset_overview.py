"""Dataset Overview page (Dữ liệu tổng quan) for Plant Disease Detection AI.

Dynamically displays real EDA artifacts:
- Reads dataset_summary.json (total images, class counts, splits, duplicates, corruption)
- Reads class_distribution.csv (per-class frequency distributions)
- Displays class list with search filtering
- Displays real EDA figures and distribution charts when available
- Resilient against corrupted files, schema shifts, or incomplete data
- NEVER mocks fake metrics when artifacts are absent
"""

from typing import Dict, List, Optional
import streamlit as st

from app.components.cards import render_callout, render_empty_state, render_metric_card
from app.config import CLASS_NAMES_FILE, EDA_DATA_DIR, METRICS_DIR
from app.services.artifact_loader import (
    get_class_distribution_csv,
    get_class_names,
    get_dataset_summary,
    list_evaluation_figures,
)


def render() -> None:
    """Render the Dataset Overview page."""
    st.markdown("## 📊 Tổng Quan Tập Dữ Liệu Huấn Luyện")
    st.markdown(
        "Khám phá đặc tính thống kê, phân bố mẫu theo từng lớp bệnh và kết quả phân tích khám phá (EDA) "
        "được trích xuất từ tập dữ liệu thực tế."
    )

    # 1. Fetch real artifacts safely
    summary = get_dataset_summary()
    class_dist_csv = get_class_distribution_csv()
    class_names = get_class_names()
    figures = list_evaluation_figures()

    # Consolidate class distribution from either JSON summary or CSV
    class_distribution: Dict[str, int] = {}
    if summary and summary.get("class_distribution"):
        class_distribution = summary["class_distribution"]
    elif class_dist_csv:
        class_distribution = class_dist_csv

    has_real_data = (
        summary is not None
        or len(class_distribution) > 0
        or (class_names is not None and len(class_names) > 0)
    )

    # Filter EDA-specific figures
    eda_figures = [f for f in figures if f["category"] in ["class_distribution", "eda_samples"]]

    # When no real data exists: Display waiting / pending state
    if not has_real_data and not eda_figures:
        render_callout(
            "Đang chờ dữ liệu thực tế từ Notebook EDA",
            "Pipeline khám phá dữ liệu (EDA) trên Kaggle/Colab đang được thực hiện. "
            "Hệ thống tuân thủ nghiêm ngặt nguyên tắc trung thực khoa học: không tạo số liệu tổng quan giả mạo. "
            "Bảng phân bố nhãn, chỉ số thống kê và biểu đồ mẫu sẽ tự động hiển thị ngay khi tệp "
            "`dataset_summary.json` hoặc `class_distribution.csv` được tải về.",
            level="warning",
            icon="⏳",
        )

        st.markdown("### 📐 Cấu Trúc Bố Cục Thống Kê Dự Kiến")
        st.caption("Khung giao diện mẫu sẽ được kích hoạt tự động khi nhận dữ liệu thực từ pipeline:")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            render_metric_card("Tổng số ảnh", "--", "Chờ kiểm kê", badge="Chờ nạp", badge_type="pending")
        with col2:
            render_metric_card("Số lớp bệnh", "--", "Chờ nhãn", badge="Chờ nạp", badge_type="pending")
        with col3:
            render_metric_card("Tỉ lệ phân chia", "-- : -- : --", "Train / Val / Test", badge="Chờ nạp", badge_type="pending")
        with col4:
            render_metric_card("Kích thước đầu vào", "224 × 224", "Chuẩn RGB", badge="Chuẩn hóa", badge_type="info")

        st.markdown("<br>", unsafe_allow_html=True)

        render_empty_state(
            "Chưa có tệp dữ liệu thống kê EDA",
            "Tải kết quả từ Kaggle/Colab và lưu vào thư mục bên dưới để kích hoạt trực quan hóa:",
            icon="📁",
            hint=f"{EDA_DATA_DIR / 'dataset_summary.json'} hoặc {EDA_DATA_DIR / 'class_distribution.csv'}",
        )
        return

    # Real data exists! Safely compute summary figures
    st.markdown("### 📈 Thống Kê Tổng Thể (Dữ Liệu Thực Tế)")

    total_images_val = None
    if summary and summary.get("total_images") is not None:
        total_images_val = summary["total_images"]
    elif class_distribution:
        total_images_val = sum(class_distribution.values())

    num_classes_val = None
    if class_distribution:
        num_classes_val = len(class_distribution)
    elif class_names:
        num_classes_val = len(class_names)
    elif summary and summary.get("num_classes") is not None:
        num_classes_val = summary["num_classes"]

    splits = summary.get("splits", {}) if summary else {}
    train_count = splits.get("train", "--")
    val_count = splits.get("val", "--")
    test_count = splits.get("test", "--")

    split_str = f"{train_count:,} / {val_count:,} / {test_count:,}" if isinstance(train_count, int) else f"{train_count} / {val_count} / {test_count}"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card(
            "Tổng số ảnh",
            f"{total_images_val:,}" if isinstance(total_images_val, int) else "Đang cập nhật",
            "Mẫu ảnh hợp lệ",
            badge="Dữ liệu thật",
            badge_type="ready",
        )
    with col2:
        render_metric_card(
            "Số lớp phân loại",
            str(num_classes_val) if num_classes_val is not None else "--",
            "Cây trồng & Bệnh hại",
            badge="Đã quét",
            badge_type="ready",
        )
    with col3:
        render_metric_card(
            "Phân chia tập mẫu",
            split_str,
            "Train / Val / Test (70/15/15)",
            badge="Stratified",
            badge_type="info",
        )
    with col4:
        render_metric_card(
            "Kích thước chuẩn",
            "224 × 224",
            "RGB 3 kênh màu",
            badge="Kích thước cố định",
            badge_type="ready",
        )

    # Extra data quality insights if exported
    if summary and (summary.get("corrupted_images", 0) > 0 or summary.get("near_duplicate_groups", 0) > 0):
        c_corrupt = summary.get("corrupted_images", 0)
        c_dup = summary.get("near_duplicate_groups", 0)
        render_callout(
            "Chất lượng dữ liệu & Rà soát Data Leakage",
            f"Phát hiện {c_corrupt} ảnh lỗi không đọc được; Gom nhóm {c_dup} cụm ảnh near-duplicate "
            f"(bằng thuật toán average hash 64-bit) nhằm cô lập trong cùng partition, chống rò rỉ dữ liệu giữa Train và Test.",
            level="info",
            icon="🛡️",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Class distribution visual chart
    if class_distribution:
        st.markdown("### 📊 Biểu Đồ Phân Bố Số Lượng Mẫu Theo Lớp")
        st.caption("Biểu đồ thể hiện mức độ cân bằng mẫu giữa các chủng loại cây và mầm bệnh:")
        st.bar_chart(class_distribution)

    # Class listing grid with live search
    available_classes = list(class_distribution.keys()) if class_distribution else (class_names or [])
    if available_classes:
        st.markdown(f"### 🏷️ Danh Sách Các Lớp Phân Loại ({len(available_classes)} lớp)")

        search_query = st.text_input(
            "🔍 Lọc lớp bệnh theo tên:",
            "",
            placeholder="Ví dụ: Tomato, Corn, Rust, Blight, Healthy...",
            key="dataset_class_search",
        )

        filtered = [c for c in available_classes if search_query.lower() in c.lower()]

        cols_per_row = 3
        for i in range(0, len(filtered), cols_per_row):
            row_items = filtered[i : i + cols_per_row]
            cols = st.columns(cols_per_row)
            for idx, cls_name in enumerate(row_items):
                with cols[idx]:
                    clean_name = cls_name.replace("___", " - ").replace("_", " ")
                    is_healthy = "healthy" in cls_name.lower()
                    badge_color = "#2E7D32" if is_healthy else "#C62828"
                    icon = "🍃" if is_healthy else "🍂"
                    count_text = f" ({class_distribution[cls_name]:,} ảnh)" if cls_name in class_distribution else ""

                    st.markdown(
                        f"""
                        <div style="background-color: #FFFFFF; border: 1px solid #E0E0E0; border-left: 4px solid {badge_color}; border-radius: 6px; padding: 0.6rem 0.8rem; margin-bottom: 0.5rem; font-size: 0.86rem;">
                            <span>{icon}</span> <strong>{clean_name}</strong>{count_text}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # Render EDA figures if present
    if eda_figures:
        st.markdown("### 🖼️ Biểu Đồ Khám Phá EDA Đã Xuất")
        for fig in eda_figures:
            st.image(fig["path"], caption=f"Đồ thị: {fig['name']}", use_container_width=True)
