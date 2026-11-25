"""Preliminary Demo / Internal Test Only Entrypoint for Plant Disease AI.

Provides an isolated, dedicated demonstration interface for internal technical testing
of the trained MobileNetV2 preliminary checkpoint (artifacts/runs/mobilenetv2-prelim-5ep)
WITHOUT altering the official dataset contract, metadata or production fail-closed gates.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import tensorflow as tf
    TF_AVAILABLE = True
    print(f"DEBUG: sys.executable={sys.executable}, TF={tf.__version__}")
except Exception as tf_err:
    TF_AVAILABLE = False
    print(f"DEBUG: sys.executable={sys.executable}, TF import failed: {tf_err}")

import altair as alt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

from app.services.botanical_info import get_disease_info
from src.inference.artifacts import validate_run_directory
from src.inference.input_validation import decode_uploaded_image
from src.inference import predictor


RUN_DIR = Path("artifacts/runs/mobilenetv2-prelim-5ep")
VAL_MANIFEST_PATH = Path("artifacts/kaggle_bridge/local_preflight_sprint11/manifest.csv")
COLOR_ROOT = Path("datasets/raw/PlantVillage_Dataset/plantvillage dataset/color")


def _init_page():
    st.set_page_config(
        page_title="Plant Disease AI · Demo Preliminary (Internal Test)",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1200px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }
        .demo-badge {
            display: inline-block;
            background-color: #FEF3C7;
            color: #92400E;
            font-size: 0.82rem;
            font-weight: 700;
            padding: 4px 10px;
            border-radius: 9999px;
            border: 1px solid #FCD34D;
            margin-bottom: 0.5rem;
        }
        .disclaimer-box {
            background-color: #FFFBEB;
            border-left: 4px solid #F59E0B;
            padding: 1rem 1.25rem;
            border-radius: 6px;
            margin-bottom: 1.5rem;
            font-size: 0.9rem;
            color: #78350F;
            line-height: 1.5;
        }
        .result-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.5rem;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
            margin-bottom: 1.5rem;
        }
        .result-title {
            font-size: 1.4rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.25rem;
        }
        .result-sub {
            font-size: 1rem;
            color: #64748B;
            margin-bottom: 1rem;
        }
        .stat-badge {
            display: inline-block;
            font-weight: 700;
            padding: 4px 12px;
            border-radius: 8px;
            font-size: 1.1rem;
        }
        .stat-badge-high {
            background-color: #DCFCE7;
            color: #166534;
        }
        .stat-badge-med {
            background-color: #FEF3C7;
            color: #92400E;
        }
        .stat-badge-low {
            background-color: #FEE2E2;
            color: #991B1B;
        }
        @media (max-width: 768px) {
            .block-container {
                padding-left: 0.75rem;
                padding-right: 0.75rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Đang nạp trọng số MobileNetV2 vào bộ nhớ CPU...")
def get_cached_model(run_dir: Path):
    from tensorflow.keras.models import load_model
    ckpt = run_dir / "mobilenetv2.keras"
    if not ckpt.is_file():
        ckpt = run_dir / "best_model.keras"
    model = load_model(ckpt, compile=False)
    predictor._MODEL_CACHE[str(ckpt.resolve())] = model
    predictor._MODEL_CACHE[str((run_dir / "mobilenetv2.keras").resolve())] = model
    predictor._MODEL_CACHE[str((run_dir / "best_model.keras").resolve())] = model
    return model


def _load_and_validate_checkpoint():
    """Explicitly validate the preliminary run directory using the sanctioned API."""
    try:
        artifact = validate_run_directory(RUN_DIR, expected_model="mobilenetv2", allow_preliminary=True)
        return artifact, None
    except Exception as exc:
        return None, str(exc)


def _get_curated_samples() -> List[Dict[str, Any]]:
    """Return a curated set of verified validation images for quick interactive testing."""
    samples = []
    # 1. Samples from local raw color tree (if available)
    raw_samples = [
        {"name": "Lá Táo — Vảy táo (Apple Scab)", "rel_path": "Apple___Apple_scab/00075bad-b547-4636-a1a0-e490223d3049___FREC_Scab 3335.JPG", "crop": "Táo"},
        {"name": "Lá Ngô — Gỉ sắt (Common Rust)", "rel_path": "Corn_(maize)___Common_rust_/RS_Rust 1563.JPG", "crop": "Ngô"},
        {"name": "Lá Cà chua — Đốm lá vi khuẩn", "rel_path": "Tomato___Bacterial_spot/00416648-52eb-47f9-bf95-9c4ff05792ab___GCREC_Bact.Sp 3110.JPG", "crop": "Cà chua"},
        {"name": "Lá Đào — Đốm vi khuẩn", "rel_path": "Peach___Bacterial_spot/00344d57-6628-4f5b-9d41-ced741d44c88___Rutg._Bact.S 1230.JPG", "crop": "Đào"},
        {"name": "Lá Khoai tây — Cháy lá sớm", "rel_path": "Potato___Early_blight/001187a0-57ab-4329-baff-e446cc321320___RS_Erly.B 7888.JPG", "crop": "Khoai tây"},
    ]
    for s in raw_samples:
        p = COLOR_ROOT / s["rel_path"]
        if p.is_file():
            samples.append({"label": s["name"], "path": p, "crop": s["crop"]})

    # 2. Bundled app assets
    asset_samples = [
        {"label": "Lá Cà chua — Cháy lá sớm (Asset)", "path": Path("app/assets/sample_leaves/tomato_early_blight.jpg"), "crop": "Cà chua"},
        {"label": "Lá Táo — Bệnh vảy (Asset)", "path": Path("app/assets/sample_leaves/apple_scab.jpg"), "crop": "Táo"},
        {"label": "Lá Ngô — Gỉ sắt (Asset)", "path": Path("app/assets/sample_leaves/corn_common_rust.jpg"), "crop": "Ngô"},
        {"label": "Lá Ớt chuông — Đốm vi khuẩn (Asset)", "path": Path("app/assets/sample_leaves/pepper_bacterial_spot.jpg"), "crop": "Ớt chuông"},
    ]
    for s in asset_samples:
        if s["path"].is_file():
            samples.append(s)

    return samples


def main():
    _init_page()

    # Sidebar: Model and Technical Details
    with st.sidebar:
        st.markdown("### 🌿 Plant Disease AI")
        st.markdown('<span class="demo-badge">PRELIMINARY DEMO</span>', unsafe_allow_html=True)
        st.markdown("**Môi trường thử nghiệm suy luận nội bộ.**")
        st.caption("Dành riêng cho kiểm thử kỹ thuật khả năng dự đoán của MobileNetV2 preliminary.")

        st.markdown("---")
        st.markdown("#### ⚙️ Thông số Checkpoint")
        artifact, err = _load_and_validate_checkpoint()
        if err or artifact is None:
            st.error(f"Lỗi kiểm tra checkpoint: {err}")
            st.stop()

        meta = artifact["metadata"]
        st.write(f"• **Kiến trúc:** `{artifact['model_name']}`")
        st.write(f"• **Run ID:** `{artifact['run_dir'].name}`")
        st.write(f"• **Trạng thái:** `REVIEW_REQUIRED` (Chưa duyệt phát hành)")
        st.write(f"• **Inference eligible:** `{meta.get('inference_eligible', False)}` (Chính thức: Không)")
        st.write(f"• **Số lớp:** `{len(meta['class_names'])} lớp`")
        st.write(f"• **Input shape:** `{meta['input_shape']}`")
        st.write(f"• **Tiền xử lý:** `{meta['preprocessing']}` (chuẩn hóa `[-1, 1]`)")
        st.write(f"• **Tham số:** `{artifact.get('metrics', {}).get('parameter_count', '2.3M'):,}`")

        st.markdown("---")
        st.markdown("#### 🔗 Liên kết hệ thống")
        st.markdown("[← Về Ứng dụng Chính (Port 8501)](http://127.0.0.1:8501)")

    # Main Area Header
    st.markdown('<span class="demo-badge">INTERNAL TEST ONLY</span>', unsafe_allow_html=True)
    st.title("🔬 Thử Nghiệm Suy Luận MobileNetV2 (Preliminary)")
    st.markdown("Thử nghiệm thực tế khả năng nhận diện bệnh cây trồng bằng mô hình **MobileNetV2 Transfer Learning** đã qua huấn luyện sơ bộ (5 epochs).")

    # Fixed Mandatory Disclaimer
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>⚠️ LƯU Ý KHOA HỌC & BẢO VỆ CHÍNH SÁCH DỮ LIỆU:</strong><br/>
            • <strong>DEMO NỘI BỘ:</strong> Checkpoint này là mô hình sơ bộ (preliminary), chưa qua phê duyệt phát hành chính thức. Kết quả chỉ phục vụ thử nghiệm kỹ thuật nội bộ, tuyệt đối không thay thế chẩn đoán chuyên môn hoặc quyết định canh tác.<br/>
            • <strong>ĐIỂM CONFIDENCE ≠ XÁC SUẤT BỆNH THỰC TẾ:</strong> Điểm tin cậy (Confidence) là giá trị hàm phân phối xác suất Softmax tại tầng đầu ra của mạng nơ-ron đối với 38 lớp được gán nhãn, không phản ánh xác suất nhiễm bệnh sinh học tuyệt đối trong thực tế.<br/>
            • <strong>ĐỘ CHÍNH XÁC HUẤN LUYỆN:</strong> Chỉ số 94,59% Validation Accuracy là độ chính xác tổng hợp trên tập kiểm định để lựa chọn checkpoint trong quá trình train, <em>không đồng nghĩa</em> với độ tin cậy của bất kỳ ảnh đơn lẻ nào.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Input Selector: Upload or Pre-selected validation sample
    input_tab1, input_tab2 = st.tabs(["📤 Tải ảnh từ máy tính", "🖼️ Chọn ảnh mẫu kiểm định"])

    selected_image: Optional[Image.Image] = None
    image_source_label = ""

    with input_tab1:
        uploaded_file = st.file_uploader(
            "Chọn file ảnh lá cây (hỗ trợ JPG, PNG, WebP — tối đa 10 MB):",
            type=["jpg", "jpeg", "png", "webp"],
            key="demo_uploader",
        )
        if uploaded_file is not None:
            try:
                selected_image = decode_uploaded_image(uploaded_file)
                image_source_label = f"Tệp tải lên: {uploaded_file.name}"
            except Exception as exc:
                st.error(f"❌ Không thể đọc file ảnh: {exc}")
                selected_image = None

    with input_tab2:
        samples = _get_curated_samples()
        if samples:
            sample_options = [s["label"] for s in samples]
            selected_sample_label = st.selectbox("Chọn ảnh mẫu từ tập dữ liệu kiểm định:", sample_options, key="demo_sample_select")
            if selected_sample_label and uploaded_file is None:
                chosen_sample = next((s for s in samples if s["label"] == selected_sample_label), None)
                if chosen_sample and chosen_sample["path"].is_file():
                    selected_image = Image.open(chosen_sample["path"]).convert("RGB")
                    image_source_label = f"Ảnh mẫu: {chosen_sample['label']}"
        else:
            st.info("Chưa tìm thấy ảnh mẫu cục bộ.")

    # Track current image identity and reset predictions when image changes
    if selected_image is not None and st.session_state.get("last_source_label") != image_source_label:
        st.session_state["last_source_label"] = image_source_label
        st.session_state.pop("last_prediction", None)
        st.session_state.pop("last_elapsed_ms", None)

    st.markdown("---")

    # Workflow Columns: Preview (Left) and Analysis & Output (Right)
    col_preview, col_result = st.columns([1, 1.2])

    with col_preview:
        st.markdown("### 📸 Ảnh Đầu Vào")
        if selected_image is not None:
            # Orientation buttons
            if "rotation_angle" not in st.session_state:
                st.session_state["rotation_angle"] = 0

            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                if st.button("↺ Xoay trái 90°", key="btn_rot_left"):
                    st.session_state["rotation_angle"] = (st.session_state["rotation_angle"] - 90) % 360
            with rc2:
                if st.button("↻ Xoay phải 90°", key="btn_rot_right"):
                    st.session_state["rotation_angle"] = (st.session_state["rotation_angle"] + 90) % 360
            with rc3:
                if st.button("🔄 Đặt lại", key="btn_rot_reset"):
                    st.session_state["rotation_angle"] = 0

            display_img = selected_image
            if st.session_state["rotation_angle"] != 0:
                display_img = display_img.rotate(st.session_state["rotation_angle"], expand=True)

            st.image(
                display_img,
                caption=f"{image_source_label} ({display_img.width}×{display_img.height} px, {st.session_state['rotation_angle']}°)",
                width="stretch",
            )

            # Heuristic Quality Warnings
            if min(display_img.size) < 224:
                st.warning("⚠️ Kích thước ảnh nhỏ hơn 224×224 px; ảnh sẽ được phóng to (upscale) khi đưa vào mạng.")
        else:
            st.info("Chưa có ảnh đầu vào. Vui lòng tải file ảnh hoặc chọn ảnh mẫu ở trên để bắt đầu thử nghiệm.")

    with col_result:
        st.markdown("### 📊 Kết Quả Suy Luận (MobileNetV2)")
        if selected_image is not None:
            analyze_btn = st.button("🚀 Phân Tích Thử Nghiệm", type="primary", width="stretch")

            if analyze_btn or "last_prediction" in st.session_state:
                if analyze_btn:
                    # Run actual inference using predictor
                    with st.spinner("Đang chạy suy luận bằng MobileNetV2 trên CPU..."):
                        get_cached_model(RUN_DIR)
                        t_start = time.perf_counter()
                        pred_res = predictor.predict(
                            display_img,
                            model_name="mobilenetv2",
                            top_k=5,
                            model_dir=RUN_DIR,
                        )
                        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                        st.session_state["last_prediction"] = pred_res
                        st.session_state["last_elapsed_ms"] = elapsed_ms

                pred_res = st.session_state.get("last_prediction")
                elapsed_ms = st.session_state.get("last_elapsed_ms", 0.0)

                if pred_res and pred_res.get("status") == "ok":
                    top_k = pred_res.get("top_k", [])
                    top_1 = top_k[0] if top_k else None
                    top_label = top_1["label"] if top_1 else "Không xác định"
                    top_conf = top_1["confidence"] if top_1 else 0.0

                    botanical = get_disease_info(top_label)
                    crop_vi = botanical.get("crop_vi", "Không xác định")
                    disease_vi = botanical.get("disease_vi", top_label)
                    is_healthy = botanical.get("is_healthy", False)

                    # Top-1 Result Card
                    badge_class = "stat-badge-high" if top_conf >= 0.8 else ("stat-badge-med" if top_conf >= 0.5 else "stat-badge-low")
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <div class="result-title">{'🌿' if is_healthy else '🍂'} {disease_vi}</div>
                                <div class="stat-badge {badge_class}">{top_conf * 100:.1f}%</div>
                            </div>
                            <div class="result-sub">Loài cây: <strong>{crop_vi}</strong> | Nhãn gốc: <code>{top_label}</code></div>
                            <div style="font-size:0.85rem; color:#64748B;">
                                ⏱️ Thời gian suy luận: <strong>{elapsed_ms:.1f} ms</strong> (CPU)
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Low confidence or narrow margin alert
                    if len(top_k) > 1:
                        margin = top_1["confidence"] - top_k[1]["confidence"]
                        if top_conf < 0.60 or margin < 0.15:
                            st.warning(
                                f"⚠️ **Cảnh báo độ tin cậy thấp (Confidence: {top_conf*100:.1f}%, Chênh lệch: {margin*100:.1f}%):** "
                                "Khoảng cách xác suất giữa các lớp dự đoán là khá hẹp. Ảnh có thể chứa dị vật, ánh sáng bất lợi hoặc dấu hiệu bệnh chồng lấn."
                            )

                    # Top-5 Predictions Table / Chart
                    st.markdown("#### 🏆 Top 5 Dự Đoán Có Điểm Số Cao Nhất")
                    records = []
                    for rank, item in enumerate(top_k, start=1):
                        lbl = item["label"]
                        b_info = get_disease_info(lbl)
                        c_vi = b_info.get("crop_vi", "").split("(")[0].strip()
                        d_vi = b_info.get("disease_vi", lbl)
                        records.append({
                            "Thứ hạng": f"#{rank}",
                            "Tên bệnh (Tiếng Việt)": f"{c_vi} — {d_vi}",
                            "Nhãn kỹ thuật": lbl,
                            "Xác suất": item["confidence"],
                            "Tỷ lệ (%)": f"{item['confidence'] * 100:.2f}%",
                        })

                    # Render Altair bar chart for Top-5
                    chart_df = pd.DataFrame([
                        {"Lớp bệnh": f"{r['Tên bệnh (Tiếng Việt)'][:28]}...", "Xác suất": r["Xác suất"]}
                        for r in records
                    ])
                    top_chart = (
                        alt.Chart(chart_df)
                        .mark_bar(cornerRadius=4, color="#1B4D3E")
                        .encode(
                            x=alt.X("Xác suất:Q", title="Phân phối xác suất (Softmax)", scale=alt.Scale(domain=[0, 1])),
                            y=alt.Y("Lớp bệnh:N", title="Lớp", sort="-x"),
                            tooltip=["Lớp bệnh", alt.Tooltip("Xác suất:Q", format=".2%")],
                        )
                        .properties(height=180)
                    )
                    try:
                        st.altair_chart(top_chart, width="stretch")
                    except Exception:
                        pass

                    # Botanical Advice Accordion
                    with st.expander("🌱 Thông tin sinh học & Khuyến nghị canh tác", expanded=True):
                        st.markdown(f"**Tác nhân gây bệnh:** {botanical.get('pathogen', 'Chưa có thông tin')}")
                        st.markdown(f"**Nguyên nhân:** {botanical.get('cause', 'Chưa có thông tin')}")
                        st.markdown("**Triệu chứng điển hình:**")
                        for sym in botanical.get("symptoms", []):
                            st.markdown(f"• {sym}")
                        st.markdown("**Biện pháp xử lý / Phòng ngừa:**")
                        for trt in botanical.get("treatment", []):
                            st.markdown(f"• {trt}")

                elif pred_res:
                    st.error(f"❌ Suy luận không thành công: {pred_res.get('message', 'Lỗi không xác định')}")
        else:
            st.write("Vui lòng tải ảnh lá cây hoặc chọn ảnh mẫu bên trái.")

    # Footer
    # Track current image identity and reset predictions when image changes
    if selected_image is not None and st.session_state.get("last_source_label") != image_source_label:
        st.session_state["last_source_label"] = image_source_label
        st.session_state.pop("last_prediction", None)
        st.session_state.pop("last_elapsed_ms", None)

    st.markdown("---")
    st.caption(
        "Plant Disease AI · Chế độ Demo Thử Nghiệm Nội Bộ (Preliminary Demo). "
        "Mô hình MobileNetV2 (5 epochs, val accuracy 94.59%). Bản quyền nội bộ Nhóm 11."
    )


if __name__ == "__main__":
    main()
