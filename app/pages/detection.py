"""Single-screen disease diagnosis workflow."""

import hashlib

import streamlit as st

from app.config import AVAILABLE_MODELS, MAX_IMAGE_SIZE_BYTES
from app.services.artifact_loader import check_system_readiness
from app.services.image_validator import validate_image_file
from app.services.model_connection import connect_model_to_dataset
from app.services.inference_adapter import adapter
from src.inference import predictor


_CROP_NAMES = {
    "Apple": "Táo",
    "Blueberry": "Việt quất",
    "Cherry_(including_sour)": "Anh đào",
    "Corn_(maize)": "Ngô",
    "Grape": "Nho",
    "Orange": "Cam",
    "Peach": "Đào",
    "Pepper,_bell": "Ớt chuông",
    "Potato": "Khoai tây",
    "Raspberry": "Mâm xôi",
    "Soybean": "Đậu tương",
    "Squash": "Bí",
    "Strawberry": "Dâu tây",
    "Tomato": "Cà chua",
}


def _init_state() -> None:
    st.session_state.setdefault("diagnosis_image", None)
    st.session_state.setdefault("diagnosis_signature", None)
    st.session_state.setdefault("diagnosis_result", None)
    st.session_state.setdefault("diagnosis_error", None)


def _crop_from_label(label: str) -> str:
    raw_crop = str(label).split("___", 1)[0]
    return _CROP_NAMES.get(raw_crop, raw_crop.replace("_", " "))


def _handle_upload(uploaded_file) -> None:
    if uploaded_file is None:
        if st.session_state.get("diagnosis_image") is not None:
            st.session_state["diagnosis_image"] = None
            st.session_state["diagnosis_signature"] = None
            st.session_state["diagnosis_result"] = None
        return
    raw_bytes = uploaded_file.getvalue()
    signature = hashlib.sha256(raw_bytes).hexdigest()
    if signature == st.session_state.get("diagnosis_signature"):
        return
    validation = validate_image_file(uploaded_file)
    st.session_state["diagnosis_signature"] = signature
    st.session_state["diagnosis_result"] = None
    if validation.is_valid and validation.image is not None:
        st.session_state["diagnosis_image"] = validation.image
        st.session_state["diagnosis_error"] = None
    else:
        st.session_state["diagnosis_image"] = None
        st.session_state["diagnosis_error"] = validation.error_message


def _render_result(result: dict) -> None:
    if result.get("status") != "ok" or not result.get("label"):
        st.error(result.get("message") or "Không thể hoàn tất chẩn đoán.")
        return
    label = str(result["label"])
    disease = label.split("___", 1)[1].replace("_", " ") if "___" in label else label
    crop = _crop_from_label(label)
    st.success("Đã hoàn tất chẩn đoán")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Loại lá / cây", crop)
    with col2:
        st.metric("Bệnh được chẩn đoán", disease)


def _preview_image(image):
    """Bound the displayed copy without changing the inference image."""
    preview = image.copy()
    preview.thumbnail((720, 480))
    return preview


def render() -> None:
    _init_state()
    st.title("🌿 Chẩn đoán bệnh lá cây")
    st.caption("Tải một ảnh lá cây, chọn model và nhận kết quả chẩn đoán.")

    model_key = st.selectbox(
        "Chọn model",
        options=list(AVAILABLE_MODELS),
        format_func=lambda key: AVAILABLE_MODELS[key]["display_name"],
        key="diagnosis_model",
    )
    readiness = check_system_readiness()
    model_ready = readiness.get(model_key, {}).get("ready", False)
    connection = connect_model_to_dataset(model_key)

    uploaded_file = st.file_uploader(
        "Tải ảnh đầu vào",
        type=["jpg", "jpeg", "png", "webp"],
        max_upload_size=max(1, MAX_IMAGE_SIZE_BYTES // (1024 * 1024)),
        key="diagnosis_uploader",
    )
    _handle_upload(uploaded_file)

    image = st.session_state.get("diagnosis_image")
    if st.session_state.get("diagnosis_error"):
        st.error(f"Không thể sử dụng ảnh: {st.session_state['diagnosis_error']}")
    if image is not None:
        st.subheader("Ảnh đã tải")
        st.image(_preview_image(image), width="content", alt="Uploaded leaf image")

        if not model_ready and connection.get("status") != "connected":
            st.warning(
                f"Model {model_key.upper()} chưa có checkpoint được duyệt. "
                "Chưa thể chạy chẩn đoán release trên hệ thống hiện tại."
            )
        elif st.button("Chẩn đoán bệnh", type="primary", width="stretch"):
            with st.spinner("Đang chẩn đoán..."):
                try:
                    if model_ready:
                        result = adapter.predict(image, model_name=model_key)
                    else:
                        result = predictor.predict(
                            image,
                            model_name=model_key,
                            model_dir=connection["model_dir"],
                        )
                        result["preview_warning"] = connection["warning"]
                except Exception as exc:
                    result = {"status": "error", "message": str(exc)}
            st.session_state["diagnosis_result"] = result

    result = st.session_state.get("diagnosis_result")
    if result is not None:
        st.subheader("Kết quả chẩn đoán")
        _render_result(result)
