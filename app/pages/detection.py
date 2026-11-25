"""Primary Disease Detection Page (Nhận diện bệnh) for Plant Disease AI.

Focused strictly on the core workflow:
- Card 1: (1) Tải ảnh lá cây (Drag & drop upload + 4 botanical sample thumbnails + camera)
- Card 2: (2) Ảnh đầu vào (Centered preview with 5-action transformation toolbar)
- Card 3: (3) Kết quả dự đoán (Diagnosis banner, Top-5 distribution, Botanical details)

Strictly adheres to Scientific Integrity:
- NEVER mocks fake AI prediction confidence on arbitrary user images when checkpoints are missing.
- Clearly distinguishes between live AI inference and verified botanical sample reference data.
"""

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional
from PIL import Image
import streamlit as st

from app.components.image_viewer import render_image_viewer
from app.config import ASSETS_DIR, MAX_IMAGE_SIZE_BYTES
from app.services.artifact_loader import check_system_readiness
from app.services.botanical_info import get_disease_info
from app.services.image_validator import validate_image_file
from app.services.inference_adapter import adapter

SAMPLE_LEAVES_DIR = ASSETS_DIR / "sample_leaves"

SAMPLE_OPTIONS = [
    {"id": "tomato_early_blight", "file": "tomato_early_blight.jpg", "crop": "Cà chua (Tomato)"},
    {"id": "pepper_bacterial_spot", "file": "pepper_bacterial_spot.jpg", "crop": "Ớt chuông (Pepper)"},
    {"id": "corn_common_rust", "file": "corn_common_rust.jpg", "crop": "Ngô (Corn)"},
    {"id": "apple_scab", "file": "apple_scab.jpg", "crop": "Táo (Apple)"},
]


def _init_detection_state() -> None:
    """Initialize necessary session variables for detection."""
    if "active_sample_id" not in st.session_state:
        st.session_state["active_sample_id"] = None
    if "active_image" not in st.session_state:
        st.session_state["active_image"] = None
    st.session_state.setdefault("image_source", "")
    st.session_state.setdefault("last_uploaded_signature", None)
    st.session_state.setdefault("last_camera_signature", None)
    st.session_state.setdefault("detection_upload_error", None)
    st.session_state.setdefault("last_prediction_result", None)
    st.session_state.setdefault("prediction_signature", None)


def _select_sample(sample: Dict[str, str]) -> None:
    """Select a local reference image without attaching a fabricated prediction."""
    sample_path = SAMPLE_LEAVES_DIR / sample["file"]
    if not sample_path.is_file():
        return
    with Image.open(sample_path) as source_image:
        st.session_state["active_image"] = source_image.convert("RGB")
    st.session_state["image_source"] = "sample"
    st.session_state["active_sample_id"] = sample["id"]
    st.session_state["last_prediction_result"] = None
    st.session_state["prediction_signature"] = None
    st.session_state["last_uploaded_signature"] = None
    st.session_state["detection_upload_error"] = None
    st.session_state["detection_file_uploader"] = None
    st.session_state["image_rotation_angle"] = 0


def render() -> None:
    """Render the primary Disease Detection workspace."""
    _init_detection_state()

    selected_model = st.session_state.get("selected_model_architecture", "mobilenetv2")
    selected_crop = st.session_state.get("selected_crop_filter", "Tất cả")
    readiness = check_system_readiness()
    is_model_ready = readiness[selected_model]["ready"]

    # =========================================================================
    # 3-COLUMN CORE WORKSPACE
    # Col 1: (1) Tải ảnh lá cây
    # Col 2: (2) Ảnh đầu vào
    # Col 3: (3) Kết quả dự đoán
    # =========================================================================
    col1, col2, col3 = st.columns([3.2, 3.4, 4.4], gap="medium")

    # -------------------------------------------------------------------------
    # CARD 1: (1) TẢI ẢNH LÁ CÂY
    # -------------------------------------------------------------------------
    with col1:
        st.markdown(
            '<div class="card-title-group">'
            '<span class="step-num-badge">1</span>'
            '<div>'
            '<h3 class="card-main-title">Tải ảnh lá cây</h3>'
            '<p class="card-subtitle-caption">Kéo thả ảnh vào đây hoặc chọn file</p>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Tải ảnh từ máy tính",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="visible",
            max_upload_size=max(1, MAX_IMAGE_SIZE_BYTES // (1024 * 1024)),
            key="detection_file_uploader",
        )

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            upload_signature = hashlib.sha256(raw_bytes).hexdigest()
            if upload_signature != st.session_state.get("last_uploaded_signature"):
                val_result = validate_image_file(uploaded_file)
                st.session_state["last_uploaded_signature"] = upload_signature
                if val_result.is_valid and val_result.image:
                    st.session_state["active_image"] = val_result.image
                    st.session_state["image_source"] = "uploaded"
                    st.session_state["uploaded_file_name"] = uploaded_file.name
                    st.session_state["active_sample_id"] = None
                    st.session_state["last_prediction_result"] = None
                    st.session_state["prediction_signature"] = None
                    st.session_state["detection_upload_error"] = None
                    st.session_state["image_rotation_angle"] = 0
                    st.rerun()
                else:
                    st.session_state["active_image"] = None
                    st.session_state["image_source"] = "invalid"
                    st.session_state["active_sample_id"] = None
                    st.session_state["last_prediction_result"] = None
                    st.session_state["prediction_signature"] = None
                    st.session_state["detection_upload_error"] = val_result.error_message
        if st.session_state.get("detection_upload_error"):
            st.error(f"Không thể sử dụng ảnh: {st.session_state['detection_upload_error']}")

        # Sample leaves section
        st.markdown(
            "<div style='margin-top: 1rem; margin-bottom: 0.4rem; font-weight: 700; font-size: 0.9rem; color: #1E293B;'>Ảnh mẫu</div>",
            unsafe_allow_html=True,
        )

        visible_samples = [
            sample for sample in SAMPLE_OPTIONS
            if selected_crop == "Tất cả" or sample["crop"] == selected_crop
        ]
        sample_cols = st.columns(min(2, len(visible_samples)), gap="small") if visible_samples else []
        for idx, sample in enumerate(visible_samples):
            with sample_cols[idx % len(sample_cols)]:
                sample_file = SAMPLE_LEAVES_DIR / sample["file"]
                if sample_file.exists():
                    img_thumb = Image.open(sample_file)
                    st.image(img_thumb, width="stretch", alt=f"Ảnh tham khảo {sample['crop']}")
                    btn_label = (
                        f"Đang chọn {sample['crop']}"
                        if st.session_state.get("active_sample_id") == sample["id"]
                        else f"Chọn ảnh mẫu {sample['crop']}"
                    )
                    st.button(
                        btn_label,
                        key=f"btn_sample_{sample['id']}",
                        width="stretch",
                        on_click=_select_sample,
                        args=(sample,),
                    )

        # Optional camera expander
        with st.expander("📷 Chụp ảnh từ Camera thiết bị", expanded=False):
            camera_img = st.camera_input("Chụp ảnh lá", key="detection_cam_input")
            if camera_img:
                camera_signature = hashlib.sha256(camera_img.getvalue()).hexdigest()
                if camera_signature != st.session_state.get("last_camera_signature"):
                    val_result = validate_image_file(camera_img)
                    st.session_state["last_camera_signature"] = camera_signature
                    if val_result.is_valid and val_result.image:
                        st.session_state["active_image"] = val_result.image
                        st.session_state["image_source"] = "camera"
                        st.session_state["active_sample_id"] = None
                        st.session_state["last_prediction_result"] = None
                        st.session_state["prediction_signature"] = None
                        st.session_state["detection_upload_error"] = None
                        st.session_state["image_rotation_angle"] = 0
                        st.rerun()
                    else:
                        st.error(f"Không thể sử dụng ảnh camera: {val_result.error_message}")

    # -------------------------------------------------------------------------
    # CARD 2: (2) ẢNH ĐẦU VÀO
    # -------------------------------------------------------------------------
    with col2:
        current_img = st.session_state.get("active_image")
        display_img = render_image_viewer(current_img)

    # -------------------------------------------------------------------------
    # CARD 3: (3) KẾT QUẢ DỰ ĐOÁN
    # -------------------------------------------------------------------------
    with col3:
        st.markdown(
            '<div class="card-title-group">'
            '<span class="step-num-badge">3</span>'
            '<div>'
            '<h3 class="card-main-title">Kết quả dự đoán</h3>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        active_img = display_img.convert("RGB") if display_img is not None else None
        prediction = None
        prediction_error = None
        current_signature = None

        if active_img is None:
            st.info("Tải ảnh lên hoặc chọn ảnh tham khảo để bắt đầu. Chưa có ảnh nào được phân tích.")
        elif not is_model_ready:
            source_label = "Ảnh tham khảo" if st.session_state.get("image_source") == "sample" else "Ảnh đầu vào"
            st.warning(
                f"{source_label} đã sẵn sàng, nhưng mô hình {selected_model.upper()} chưa có checkpoint được duyệt. "
                "Chưa chạy suy luận; hệ thống không gắn nhãn, độ tin cậy hay thông tin bệnh vào ảnh này."
            )
        else:
            current_signature = hashlib.sha256(
                f"{selected_model}:{active_img.mode}:{active_img.size}".encode("utf-8") + active_img.tobytes()
            ).hexdigest()
            cached_result = st.session_state.get("last_prediction_result")
            cached_signature = st.session_state.get("prediction_signature")
            if st.session_state.get("run_inference_requested"):
                with st.spinner("Đang phân tích ảnh bằng mô hình đã chọn…"):
                    try:
                        cached_result = adapter.predict(active_img, model_name=selected_model)
                    except Exception as exc:
                        cached_result = {"status": "error", "message": str(exc), "label": None, "confidence": None, "top_k": []}
                    st.session_state["last_prediction_result"] = cached_result
                    st.session_state["prediction_signature"] = current_signature
                    cached_signature = current_signature
            if cached_signature == current_signature:
                prediction = cached_result
            else:
                st.info("Ảnh đã sẵn sàng. Nhấn **Phân tích** để chạy mô hình đã chọn.")

        if active_img is not None and not is_model_ready:
            st.caption("Trạng thái này không phải kết quả phân loại.")
        elif prediction and prediction.get("status") != "ok":
            prediction_error = prediction.get("message") or "Mô hình không trả về kết quả hợp lệ."
            st.error(f"Không thể hoàn tất suy luận: {prediction_error}")
        elif prediction and prediction.get("status") == "ok" and prediction.get("label"):
            class_label = str(prediction["label"])
            botanical = get_disease_info(class_label)
            confidence = prediction.get("confidence")
            confidence_text = f"{float(confidence) * 100:.2f}%" if isinstance(confidence, (int, float)) else "Chưa có dữ liệu"
            st.markdown(
                f'<div class="diagnosis-banner"><div><h3 class="diagnosis-disease-en">{botanical["disease_en"]}</h3>'
                f'<p class="diagnosis-disease-vi">{botanical["disease_vi"]}</p></div>'
                f'<div class="confidence-score-badge"><div class="confidence-score-lbl">Độ tin cậy của mô hình</div>'
                f'<div class="confidence-score-val">{confidence_text}</div></div></div>',
                unsafe_allow_html=True,
            )

            detail_left, detail_right = st.columns([1, 1], gap="medium")
            with detail_left:
                st.markdown("#### Các lớp có xác suất cao nhất")
                top_items = prediction.get("top_k", [])
                if top_items:
                    for item in top_items:
                        item_label = str(item.get("label", ""))
                        item_confidence = item.get("confidence")
                        if not item_label or not isinstance(item_confidence, (int, float)):
                            continue
                        item_info = get_disease_info(item_label)
                        item_name = f"{item_info['crop_vi'].split('(')[0].strip()} · {item_info['disease_en']}"
                        safe_value = max(0.0, min(1.0, float(item_confidence)))
                        st.progress(safe_value, text=f"{item_name} · {float(item_confidence) * 100:.2f}%")
                else:
                    st.caption("Mô hình không trả về phân bố top-k.")

            with detail_right:
                st.markdown("#### Thông tin tham khảo")
                st.caption("Thông tin thực vật học tra theo nhãn do mô hình trả về; không thay thế chẩn đoán chuyên gia.")
                st.markdown(f"**Cây:** {botanical.get('crop_vi', 'Chưa có dữ liệu')}")
                st.markdown(f"**Triệu chứng:** {', '.join(botanical.get('symptoms', [])) or 'Chưa có dữ liệu'}")
                st.markdown(f"**Nguyên nhân:** {botanical.get('cause', 'Chưa có dữ liệu')}")
                treatments = botanical.get("treatment", [])
                st.markdown("**Biện pháp tham khảo:**")
                if treatments:
                    for treatment in treatments:
                        st.markdown(f"- {treatment}")
                else:
                    st.caption("Chưa có khuyến nghị trong dữ liệu tham khảo.")
