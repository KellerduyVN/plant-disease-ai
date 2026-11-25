"""System Info Page (Thông tin hệ thống) for Plant Disease AI.

Displays hardware environment, runtime framework, model checkpoint status,
checksums, data contracts, and technical boundaries.

Strictly adheres to Scientific Integrity:
- Displays honest device and runtime specs without fabricating CUDA/GPU specs.
"""

import platform
import sys
from pathlib import Path
import streamlit as st

from app.config import (
    APP_NAME,
    APP_VERSION,
    COURSE_NAME,
    TEAM_NAME,
)
from app.services.artifact_loader import check_system_readiness, get_class_names, get_dataset_summary


def render() -> None:
    """Render the dedicated System Information page."""
    st.markdown("## ⚙️ Thông Tin Môi Trường & Trạng Thái Hệ Thống")
    st.markdown(
        "Giám sát cấu hình phần cứng, phiên bản framework, tính toàn vẹn checkpoint mô hình "
        "và các ràng buộc kỹ thuật của hệ thống Plant Disease AI."
    )

    readiness = check_system_readiness()
    class_names = get_class_names() or []
    dataset_summary = get_dataset_summary() or {}
    image_total = dataset_summary.get("total_images")
    image_total_display = f"{image_total:,}".replace(",", ".") if isinstance(image_total, int) else "chưa có thống kê ảnh đã xác minh"
    any_model_ready = readiness.get("any_model_ready", False)

    # 1. Hardware & Environment Specs (Streamlit Native Columns)
    st.markdown("### 💻 Môi Trường Phần Cứng & Runtime")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Hệ Điều Hành", f"{platform.system()} {platform.release()}")
    with c2:
        st.metric("Python Runtime", f"v{platform.python_version()}")
    with c3:
        st.metric("Streamlit", f"v{st.__version__}")
    with c4:
        st.metric("Suy luận", "CPU" if any_model_ready else "Chưa chạy")

    st.markdown("---")

    # 2. Model Checkpoint & Integrity Status
    st.markdown("### 🧠 Trạng Thái Checkpoint Mô Hình & Checksum")

    col_cnn, col_mob = st.columns(2, gap="medium")

    with col_cnn:
        cnn_info = readiness["cnn"]
        cnn_ready = cnn_info["ready"]
        status_text = "🟢 Đã có checkpoint được duyệt" if cnn_ready else "🟠 Chưa có checkpoint được duyệt"
        border_col = "#1E3A8A"

        cnn_card = (
            f'<div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 4px solid {border_col}; border-radius: 10px; padding: 1.25rem;">'
            f'<h4 style="margin: 0 0 0.5rem 0; color: #1E3A8A;">🧱 CNN Baseline (Custom 3-Block)</h4>'
            f'<p style="margin: 0 0 0.75rem 0; font-weight: 600;">{status_text}</p>'
            f'<div style="font-size: 0.85rem; line-height: 1.6; color: #334155;">'
            f'<div><strong>Kiến trúc:</strong> 3 khối Conv2D-BN-ReLU-MaxPool + GlobalAveragePooling</div>'
            f'<div><strong>Input Shape:</strong> <code>(224, 224, 3)</code></div>'
            f'<div><strong>Tiền xử lý:</strong> Rescaling <code>[0, 1]</code></div>'
            f'<div><strong>Đường dẫn weights:</strong> <code>artifacts/models/cnn/cnn.keras</code></div>'
            f'<div><strong>Độ trễ:</strong> Chưa đo</div>'
            f'</div>'
            f'</div>'
        )
        st.markdown(cnn_card, unsafe_allow_html=True)

    with col_mob:
        mob_info = readiness["mobilenetv2"]
        mob_ready = mob_info["ready"]
        status_text = "🟢 Đã có checkpoint được duyệt" if mob_ready else "🟠 Chưa có checkpoint được duyệt"
        border_col = "#15803D"

        mob_card = (
            f'<div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 4px solid {border_col}; border-radius: 10px; padding: 1.25rem;">'
            f'<h4 style="margin: 0 0 0.5rem 0; color: #15803D;">⚡ MobileNetV2 (Transfer Learning)</h4>'
            f'<p style="margin: 0 0 0.75rem 0; font-weight: 600;">{status_text}</p>'
            f'<div style="font-size: 0.85rem; line-height: 1.6; color: #334155;">'
            f'<div><strong>Kiến trúc:</strong> Inverted Residuals & Linear Bottlenecks (ImageNet pre-trained)</div>'
            f'<div><strong>Input Shape:</strong> <code>(224, 224, 3)</code></div>'
            f'<div><strong>Tiền xử lý:</strong> Rescaling <code>[-1, 1]</code></div>'
            f'<div><strong>Đường dẫn weights:</strong> <code>artifacts/models/mobilenetv2/mobilenetv2.keras</code></div>'
            f'<div><strong>Độ trễ:</strong> Chưa đo</div>'
            f'</div>'
            f'</div>'
        )
        st.markdown(mob_card, unsafe_allow_html=True)

    if not any_model_ready and any(
        readiness.get(name, {}).get("metrics_available") for name in ("cnn", "mobilenetv2")
    ):
        st.info(
            "Đã có kết quả validation sơ bộ để phân tích; các checkpoint này chưa được duyệt để chạy inference. "
            "Vì vậy trang nhận diện vẫn hiển thị trạng thái chưa sẵn sàng."
        )

    st.markdown("---")

    # 3. Data Contract & Integrity Rules
    st.markdown("### 📋 Hợp Đồng Dữ Liệu & Quy Chuẩn Khoa Học")
    st.markdown(
        f"""
        - **Bộ dữ liệu:** PlantVillage; {image_total_display} ảnh nguồn.
        - **Số lớp:** {len(class_names)} lớp trong danh sách nhãn hiện có.
        - **Chống rò rỉ dữ liệu:** nhóm ảnh gần trùng đã được rà soát; trạng thái phân tách vẫn cần review, tập test chính thức chưa được mở.
        - **Manifest phân tập:** {'đã có' if readiness.get('manifest_ready') else 'chưa có'}; trạng thái hợp đồng: `{readiness.get('dataset_contract_status', 'UNKNOWN')}`.
        - **Checkpoint suy luận:** chỉ checkpoint được duyệt trong `artifacts/models/` mới được phép chạy inference.
        - **Nguyên tắc fail-closed:** không sinh nhãn hoặc độ tin cậy khi chưa có checkpoint được duyệt.
        """
    )

    st.markdown("---")
    st.caption(f"{APP_NAME} • Phiên bản {APP_VERSION} • {TEAM_NAME} • {COURSE_NAME}")
