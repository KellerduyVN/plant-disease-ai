"""Dataset Overview Page (Bộ dữ liệu) for Plant Disease AI.

Displays verified statistics from EDA artifacts:
- Reads dataset_summary.json (54,305 images, 38 classes, 14 crops, splits)
- Reads class_distribution.csv (per-class frequency distributions)
- Displays interactive Altair crop distribution chart
- Provides searchable class listing with botanical information
"""

from typing import Dict
import streamlit as st

from app.components.charts import create_crop_distribution_chart
from app.config import CLASS_NAMES_FILE, EDA_DATA_DIR, METRICS_DIR
from app.services.artifact_loader import (
    get_class_distribution_csv,
    get_class_names,
    get_dataset_summary,
    list_evaluation_figures,
)
from app.services.botanical_info import get_disease_info


def _format_count(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def render() -> None:
    """Render the dedicated Dataset Overview workspace."""
    if "dataset_class_search" not in st.session_state:
        st.session_state["dataset_class_search"] = ""

    st.markdown("## 📁 Khám Phá Bộ Dữ Liệu Huấn Luyện")
    st.markdown(
        "Khám phá thống kê và phân bố mẫu được trích xuất từ artifact PlantVillage hiện có."
    )

    # 1. Fetch real artifacts safely
    summary = get_dataset_summary()
    class_dist_csv = get_class_distribution_csv()
    class_names = get_class_names()
    figures = list_evaluation_figures()

    # Calculate real statistics
    class_counts = class_dist_csv or (summary or {}).get("class_distribution", {})
    total_images_val = (summary or {}).get("total_images")
    if total_images_val is None and class_counts:
        total_images_val = sum(class_counts.values())

    class_names = class_names or list(class_counts) or (summary or {}).get("class_names", [])
    num_classes_val = len(class_counts) or (summary or {}).get("num_classes") or len(class_names)
    splits = (summary or {}).get("splits", {})
    split_keys = ("train", "val", "test")
    split_str = (
        " • ".join(f"{key}: {_format_count(splits[key])}" for key in split_keys)
        if all(isinstance(splits.get(key), int) for key in split_keys)
        else "Chưa có"
    )

    crop_counts: Dict[str, int] = {}
    for class_name, count in class_counts.items():
        crop_name = get_disease_info(class_name).get("crop_vi", "Không xác định").split("(")[0].strip()
        crop_counts[crop_name] = crop_counts.get(crop_name, 0) + count

    # 2. Four Top KPI Metric Cards (Streamlit Native Columns)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🗄️ Ảnh trong nguồn", _format_count(total_images_val) if total_images_val is not None else "Chưa có dữ liệu")
    with c2:
        st.metric("📁 Lớp phân loại", f"{num_classes_val} lớp" if num_classes_val else "Chưa có dữ liệu")
    with c3:
        st.metric("🌿 Nhóm cây trồng", f"{len(crop_counts)} loài" if crop_counts else "Chưa có dữ liệu")
    with c4:
        st.metric("📊 Phân chia tập", split_str)

    st.caption(
        "Nguồn: dataset_summary.json và class_distribution.csv. "
        "Không có manifest phân tập đã xác minh nên không hiển thị tỷ lệ train/validation/test."
    )

    st.markdown("---")

    # 3. Interactive Crop Distribution Chart
    st.markdown("### 📊 Phân bố ảnh theo nhóm cây trồng")
    st.caption("Số lượng được cộng từ class_distribution.csv; biểu đồ không tạo dữ liệu mặc định.")

    crop_chart = create_crop_distribution_chart(crop_counts)
    if crop_chart is not None:
        try:
            st.altair_chart(
                crop_chart,
                width="stretch",
                alt="Biểu đồ cột số ảnh theo từng nhóm cây trồng, được cộng từ class_distribution.csv.",
            )
        except Exception as chart_err:
            st.info(f"Không thể hiển thị biểu đồ tương tác ({chart_err}).")
    else:
        st.info("Chưa có tệp phân bố lớp hợp lệ để dựng biểu đồ.")

    st.markdown("---")

    # 4. Searchable Class Listing
    available_classes = list(class_counts) if class_counts else (class_names or [])
    st.markdown(f"### 🏷️ Danh Mục Chi Tiết Các Lớp Bệnh ({len(available_classes)} lớp)")

    search_query = st.text_input(
        "🔍 Tìm kiếm nhanh lớp bệnh theo tên:",
        "",
        placeholder="Nhập tên cây hoặc bệnh (ví dụ: Tomato, Corn, Rust, Blight, Healthy...)",
        key="dataset_class_search",
    )

    filtered_classes = [c for c in available_classes if search_query.lower() in c.lower()]

    cols_per_row = 3
    for i in range(0, len(filtered_classes), cols_per_row):
        row_items = filtered_classes[i : i + cols_per_row]
        cols = st.columns(cols_per_row)
        for idx, cls_name in enumerate(row_items):
            with cols[idx]:
                b_info = get_disease_info(cls_name)
                is_healthy = b_info.get("is_healthy", False)
                border_col = "#22C55E" if is_healthy else "#EF4444"
                icon = "🍃" if is_healthy else "🍂"
                cnt = f"{_format_count(class_counts[cls_name])} ảnh" if cls_name in class_counts else "Số lượng chưa có dữ liệu"

                card_box = (
                    f'<div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; border-left: 4px solid {border_col}; border-radius: 8px; padding: 0.65rem 0.85rem; margin-bottom: 0.5rem; font-size: 0.86rem;">'
                    f'<div><strong>{icon} {b_info["crop_vi"].split("(")[0].strip()}</strong> - {b_info["disease_vi"]}</div>'
                    f'<div style="font-size: 0.78rem; color: #64748B; margin-top: 0.15rem;"><code>{cls_name}</code> • <strong>{cnt}</strong></div>'
                    f'</div>'
                )
                st.markdown(card_box, unsafe_allow_html=True)

    # 5. EDA Figures if Exported
    eda_figures = [f for f in figures if f.get("category") in ["class_distribution", "eda_samples"]]
    if eda_figures:
        st.markdown("---")
        st.markdown("### 🖼️ Đồ Thị Khám Phá EDA Đã Xuất")
        for fig in eda_figures:
            st.image(fig["path"], caption=f"Đồ thị EDA: {fig['name']}", width="stretch", alt=fig["name"])
