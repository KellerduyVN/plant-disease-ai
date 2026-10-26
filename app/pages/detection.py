"""Disease Detection page (Nhận diện bệnh) for Plant Disease Detection AI.

Sprint 03 Enhancements:
- Optimized Presentation Mode for projectors (3-step guided flow, large typography, high contrast)
- Full support for live camera input via st.camera_input and file uploads
- Quick presentation test sample leaves for instant demo during presentations
- Integrated Photography Best-Practice Guidelines
- Strict session-state cache control: NEVER re-executes predictor on benign Streamlit reruns
- Comprehensive 5-state handling: loading, model unavailable, input invalid, prediction failed, successful
- Strictly NO synthetic predictions when model weights are missing
"""

import hashlib
import io
from typing import Optional
from PIL import Image, ImageDraw
import streamlit as st

from app.components.cards import render_callout, render_empty_state
from app.components.image_viewer import render_image_preview
from app.components.photography_guide import render_photography_guide
from app.config import AVAILABLE_MODELS
from app.services.artifact_loader import get_model_metrics
from app.services.image_validator import validate_image_file
from app.services.inference_adapter import adapter


def _create_demo_sample_leaf(sample_type: str) -> Image.Image:
    """Generate a clean synthetic botanical leaf demonstration image for presentation mode."""
    img = Image.new("RGB", (224, 224), color=(245, 245, 245))
    draw = ImageDraw.Draw(img)

    if "cà chua" in sample_type.lower() or "tomato" in sample_type.lower():
        # Green leaf base
        draw.ellipse([30, 20, 194, 204], fill=(46, 125, 50), outline=(27, 94, 32), width=3)
        # Main vein
        draw.line([112, 20, 112, 204], fill=(76, 175, 80), width=3)
        # Lesion spots
        draw.ellipse([70, 60, 100, 90], fill=(93, 64, 55), outline=(62, 39, 35), width=2)
        draw.ellipse([120, 110, 150, 140], fill=(121, 85, 72), outline=(62, 39, 35), width=2)
    elif "ngô" in sample_type.lower() or "corn" in sample_type.lower():
        # Long elongated corn leaf
        draw.polygon([(40, 210), (100, 15), (124, 15), (184, 210)], fill=(67, 160, 71), outline=(46, 125, 50))
        # Parallel veins
        draw.line([112, 15, 112, 210], fill=(129, 199, 132), width=3)
        # Rust pustules
        draw.rectangle([95, 70, 129, 85], fill=(230, 81, 0))
        draw.rectangle([90, 120, 134, 135], fill=(239, 108, 0))
    else:
        # Round apple leaf
        draw.ellipse([40, 30, 184, 194], fill=(56, 142, 60), outline=(27, 94, 32), width=3)
        draw.line([112, 30, 112, 194], fill=(102, 187, 106), width=3)
        # Scab spots
        draw.ellipse([80, 80, 110, 110], fill=(40, 53, 64))

    return img


def render() -> None:
    """Render the Disease Detection page."""
    is_pres_mode = st.session_state.get("presentation_mode", False)

    # 1. Header & Presentation Banner
    if is_pres_mode:
        st.markdown(
            """
            <div class="presentation-hero">
                <h2>📽️ Chế Độ Trình Diễn: Nhận Diện Bệnh Lá Cây</h2>
                <p>Quy trình 3 bước trực quan: Chọn ảnh → Lựa chọn kiến trúc mô hình → Quan sát chẩn đoán.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 3-Step visual progress tracker for audience
        has_img = st.session_state.get("active_image") is not None
        has_result = st.session_state.get("last_prediction_result") is not None

        step1_class = "presentation-step-item active" if not has_img else "presentation-step-item"
        step2_class = "presentation-step-item active" if has_img and not has_result else "presentation-step-item"
        step3_class = "presentation-step-item active" if has_result else "presentation-step-item"

        st.markdown(
            f"""
            <div class="presentation-step-bar">
                <div class="{step1_class}">
                    <span style="font-size: 1.5rem;">📸</span>
                    <div class="presentation-step-title">Bước 1: Chọn Ảnh Lá</div>
                    <small style="color: #546E7A;">Upload / Camera / Mẫu demo</small>
                </div>
                <div class="{step2_class}">
                    <span style="font-size: 1.5rem;">⚙️</span>
                    <div class="presentation-step-title">Bước 2: Chọn Mô Hình</div>
                    <small style="color: #546E7A;">CNN Baseline vs MobileNetV2</small>
                </div>
                <div class="{step3_class}">
                    <span style="font-size: 1.5rem;">📊</span>
                    <div class="presentation-step-title">Bước 3: Xem Kết Quả</div>
                    <small style="color: #546E7A;">Top-1, Top-K & Phân bố</small>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown("## 🔬 Nhận Diện Bệnh Trên Lá Cây")
        st.markdown(
            "Tải lên hình ảnh lá cây hoặc sử dụng camera trực tiếp để hệ thống phân tích "
            "và chẩn đoán bệnh bằng mô hình học sâu."
        )

    # 2. Integrated Photography Best Practice Guide (Collapsible expander)
    render_photography_guide(as_expander=True)

    # Two column layout: Left (Input & Model Setup), Right (Preview & Results)
    col_input, col_result = st.columns([1, 1], gap="large")

    active_image: Optional[Image.Image] = None
    image_metadata = {}
    input_validation_error: Optional[str] = None

    with col_input:
        st.markdown("### 📥 1. Cung Cấp Ảnh Đầu Vào")

        # Three input options
        input_mode = st.radio(
            "Phương thức cung cấp ảnh:",
            options=["📁 Tải tệp ảnh lên", "📷 Chụp từ Camera", "🍃 Ảnh mẫu thuyết trình"],
            horizontal=True,
            key="detection_input_mode",
        )

        uploaded_file = None
        if input_mode == "📁 Tải tệp ảnh lên":
            uploaded_file = st.file_uploader(
                "Chọn tệp ảnh lá cây (JPG, JPEG, PNG, WEBP, tối đa 10MB):",
                type=["jpg", "jpeg", "png", "webp"],
                help="Vui lòng chọn ảnh chụp rõ nét bề mặt lá, đủ sáng và tập trung vào vùng nghi nhiễm bệnh. Có thể kéo thả ảnh hoặc chụp từ điện thoại.",
                key="uploader_input",
            )
        elif input_mode == "📷 Chụp từ Camera":
            st.markdown(
                """
                <div style="font-size: 0.85rem; color: #37474F; background: #ECEFF1; padding: 0.6rem 0.8rem; border-radius: 6px; margin-bottom: 0.75rem;">
                    📹 <strong>Hướng dẫn sử dụng Camera:</strong><br>
                    • <strong>Laptop:</strong> Hoạt động trực tiếp trên trình duyệt qua <code>http://localhost:8501</code> (cần cấp quyền webcam).<br>
                    • <strong>Điện thoại:</strong> Nếu kết nối qua Wi-Fi mạng LAN, trình duyệt di động yêu cầu bảo mật HTTPS để mở camera trực tiếp. Quý vị có thể dùng tùy chọn <strong>📁 Tải tệp ảnh lên</strong> trên điện thoại để chụp nhanh qua ứng dụng máy ảnh gốc của máy.<br>
                    • <strong>Giải phóng phần cứng:</strong> Khi không sử dụng, gạt nút tắt camera bên dưới để giải phóng webcam thiết bị.
                </div>
                """,
                unsafe_allow_html=True,
            )

            camera_active = st.toggle(
                "🔴 Kích hoạt Camera thiết bị (Bật / Tắt)",
                value=st.session_state.get("camera_active_state", False),
                help="Bật để kết nối webcam/camera. Tắt để giải phóng phần cứng camera.",
                key="camera_active_toggle",
            )
            st.session_state["camera_active_state"] = camera_active

            if camera_active:
                uploaded_file = st.camera_input(
                    "Chụp ảnh lá cây từ camera thiết bị:",
                    help="Hướng camera vào bề mặt lá cây nghi nhiễm bệnh. Nhấn 'Take Photo' để chụp.",
                    key="camera_input",
                )
            else:
                st.info("📷 Camera đang tắt (đã giải phóng phần cứng). Bật công tắc phía trên khi sẵn sàng chụp ảnh lá.")
        else:
            # Quick demo sample option for presentations
            sample_choice = st.selectbox(
                "Chọn mẫu lá thuyết trình nhanh:",
                options=[
                    "Lá cà chua nghi nhiễm đốm lá (Tomato Sample)",
                    "Lá ngô nghi nhiễm gỉ sắt (Corn Sample)",
                    "Lá táo nghi nhiễm đốm vảy (Apple Sample)",
                ],
                key="demo_sample_select",
            )
            if st.button("📌 Nạp ảnh mẫu này", use_container_width=True):
                sample_img = _create_demo_sample_leaf(sample_choice)
                st.session_state["active_image"] = sample_img
                st.session_state["image_metadata"] = {
                    "filename": f"demo_{sample_choice.split()[1].lower()}.png",
                    "file_size_kb": 32.0,
                    "resolution": "224 × 224 px",
                    "format": "PNG",
                    "mode": "RGB",
                }
                # Reset stale prediction on new image
                st.session_state.pop("last_prediction_result", None)
                st.rerun()

        # Handle uploaded file or camera capture
        if uploaded_file is not None:
            # Check if this is a newly uploaded file compared to last processed
            file_bytes = uploaded_file.getvalue()
            current_file_hash = hashlib.md5(file_bytes).hexdigest()

            if st.session_state.get("_current_file_hash") != current_file_hash:
                val_result = validate_image_file(uploaded_file)
                if not val_result.is_valid:
                    input_validation_error = val_result.error_message
                    active_image = None
                    st.session_state["active_image"] = None
                    st.session_state["image_metadata"] = {}
                    st.session_state.pop("last_prediction_result", None)
                else:
                    active_image = val_result.image
                    image_metadata = val_result.metadata
                    st.session_state["active_image"] = active_image
                    st.session_state["image_metadata"] = image_metadata
                    st.session_state["_current_file_hash"] = current_file_hash
                    # Invalidate previous prediction on new image
                    st.session_state.pop("last_prediction_result", None)
            else:
                active_image = st.session_state.get("active_image")
                image_metadata = st.session_state.get("image_metadata", {})

        elif "active_image" in st.session_state and st.session_state["active_image"] is not None:
            active_image = st.session_state["active_image"]
            image_metadata = st.session_state.get("image_metadata", {})

        # Display input invalid warning if triggered
        if input_validation_error:
            render_callout(
                "Tệp ảnh không hợp lệ (Input Invalid)",
                input_validation_error,
                level="danger",
                icon="❌",
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### ⚙️ 2. Cấu Hình Mô Hình Chẩn Đoán")

        model_keys = list(AVAILABLE_MODELS.keys())

        # Probe real readiness for each model to display live indicators
        model_statuses = {}
        for k in model_keys:
            ready, reason, details = adapter.is_model_ready(k)
            model_statuses[k] = (ready, reason, details)

        # Build options with explicit status badges
        model_display_names = []
        default_index = 0
        for i, k in enumerate(model_keys):
            ready = model_statuses[k][0]
            status_text = "🟢 Sẵn sàng" if ready else "🟡 Chờ weights"
            disp = f"{AVAILABLE_MODELS[k]['display_name']} ({status_text})"
            model_display_names.append(disp)
            # Auto-prioritize ready model if default is unready
            if ready and not model_statuses[model_keys[default_index]][0]:
                default_index = i

        selected_display = st.selectbox(
            "Chọn kiến trúc mô hình suy luận:",
            options=model_display_names,
            index=default_index,
            help="Chuyển đổi linh hoạt giữa CNN Baseline và MobileNetV2.",
            key="model_select_box",
        )
        selected_model_key = model_keys[model_display_names.index(selected_display)]
        selected_model_info = AVAILABLE_MODELS[selected_model_key]
        is_selected_ready, selected_reason, selected_details = model_statuses[selected_model_key]

        # Live status chip under selection
        if is_selected_ready:
            st.markdown(
                f"""
                <div style="font-size: 0.84rem; color: #1B5E20; background-color: #E8F5E9; padding: 0.5rem 0.8rem; border-radius: 6px; border: 1px solid #A5D6A7; margin: 0.35rem 0 0.75rem 0;">
                    ✅ <strong>Mô hình sẵn sàng:</strong> {selected_details.get('class_count', 38)} lớp phân loại | Chuẩn hóa: <code>{selected_details.get('preprocessing', selected_model_info['preprocessing'])}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div style="font-size: 0.84rem; color: #8C5400; background-color: #FFFDE7; padding: 0.6rem 0.85rem; border-radius: 6px; border: 1px solid #FFE082; margin: 0.35rem 0 0.75rem 0;">
                    ⏳ <strong>Trạng thái:</strong> {selected_reason}<br>
                    📁 <em>Đường dẫn trọng số chờ nạp:</em> <code>artifacts/models/{selected_model_key}/{selected_model_key}.keras</code> hoặc <code>artifacts/runs/</code><br>
                    🛡️ <em>Đạo đức AI:</em> Tuyệt đối không tạo dự đoán hoặc confidence giả khi chưa có checkpoint được xác thực.
                </div>
                """,
                unsafe_allow_html=True,
            )

        top_k = st.slider(
            "Số lượng nhãn dự đoán tương tự (Top-K):",
            min_value=1,
            max_value=5,
            value=3,
            help="Hiển thị K nhãn bệnh có xác suất cao nhất.",
            key="top_k_slider",
        )

        st.caption(f"ℹ️ Chuẩn hóa: `{selected_model_info['preprocessing']}` | Kích thước: `{selected_model_info['input_shape']}`")

        # Action buttons
        st.markdown("<br>", unsafe_allow_html=True)
        btn_col1, btn_col2 = st.columns([2, 1])

        with btn_col1:
            btn_label = "⚡ Bắt Đầu Phân Tích Lá Cây" if is_pres_mode else "⚡ Bắt đầu phân tích lá cây"
            analyze_clicked = st.button(
                btn_label,
                type="primary",
                use_container_width=True,
                disabled=(active_image is None or input_validation_error is not None),
                key="btn_run_inference",
            )
        with btn_col2:
            if st.button("🔄 Làm mới", use_container_width=True, key="btn_reset_detection"):
                st.session_state.pop("active_image", None)
                st.session_state.pop("image_metadata", None)
                st.session_state.pop("last_prediction_result", None)
                st.session_state.pop("_current_file_hash", None)
                st.rerun()

    with col_result:
        st.markdown("### 🖼️ 3. Xem Trước & Kết Quả Chẩn Đoán")

        if active_image is not None:
            render_image_preview(
                active_image,
                image_metadata,
                caption=f"Ảnh đầu vào ({image_metadata.get('filename', 'leaf.png')})",
            )
        else:
            render_empty_state(
                "Chưa có ảnh đầu vào",
                "Vui lòng tải ảnh lên, bật camera hoặc chọn ảnh mẫu demo ở cột bên trái.",
                icon="🍃",
            )

        st.markdown("<hr style='margin: 1.25rem 0;'>", unsafe_allow_html=True)

        # RERUN PROTECTION: Only execute predictor when button was clicked
        if analyze_clicked and active_image is not None:
            with st.spinner("Đang tiền xử lý ảnh và chạy suy luận mạng nơ-ron..."):
                result = adapter.predict(
                    image=active_image,
                    model_name=selected_model_key,
                    top_k=top_k,
                )
                st.session_state["last_prediction_result"] = result

        # Display Result or Error States
        if "last_prediction_result" in st.session_state and st.session_state["last_prediction_result"] is not None:
            result = st.session_state["last_prediction_result"]
            status = result.get("status")

            if status != "ok":
                err_type = result.get("error_type", "UNKNOWN_ERROR")
                message = result.get("message", "Lỗi xảy ra trong quá trình chẩn đoán.")

                # STATE: MODEL UNAVAILABLE
                if err_type == "MODEL_NOT_READY":
                    st.markdown(
                        f"""
                        <div class="agri-card" style="border-left: 5px solid #FFA000; background-color: #FFFDE7;">
                            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;">
                                <span style="font-size: 1.6rem;">⚠️</span>
                                <h4 style="margin: 0; color: #E65100;">Mô hình chưa sẵn sàng (Model Unavailable)</h4>
                            </div>
                            <p style="color: #424242; font-size: 0.95rem; line-height: 1.5; margin-bottom: 0.75rem;">
                                {message}
                            </p>
                            <div style="font-size: 0.84rem; color: #546E7A; background-color: #FFFFFF; padding: 0.6rem 0.85rem; border-radius: 6px; border: 1px solid #FFE082;">
                                <strong>Chi tiết trạng thái kỹ thuật:</strong><br>
                                • Mô hình yêu cầu: <code>{selected_model_info['display_name']}</code><br>
                                • Tệp trọng số dự kiến: <code>artifacts/models/{selected_model_key}/{selected_model_key}.keras</code><br>
                                • Trạng thái: Đang chờ huấn luyện trên Kaggle/Colab GPU.<br>
                                <em>(Hệ thống tuân thủ nguyên tắc trung thực khoa học — tuyệt đối không tạo dự đoán giả)</em>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # STATE: PREDICTION FAILED
                else:
                    st.markdown(
                        f"""
                        <div class="agri-card" style="border-left: 5px solid #D32F2F; background-color: #FFEBEE;">
                            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;">
                                <span style="font-size: 1.6rem;">🚨</span>
                                <h4 style="margin: 0; color: #C62828;">Suy luận thất bại (Prediction Failed)</h4>
                            </div>
                            <p style="color: #424242; font-size: 0.95rem; line-height: 1.5; margin-bottom: 0.75rem;">
                                <strong>Thông báo lỗi:</strong> {message}
                            </p>
                            <div style="font-size: 0.84rem; color: #546E7A; background-color: #FFFFFF; padding: 0.6rem 0.85rem; border-radius: 6px; border: 1px solid #FFCDD2;">
                                <strong>Gợi ý xử lý:</strong><br>
                                • Kiểm tra môi trường có thư viện TensorFlow/Keras hay không.<br>
                                • Kiểm tra log hệ thống để biết thêm chi tiết.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            else:
                # STATE: SUCCESSFUL PREDICTION
                label = result.get("label", "Chưa xác định")
                confidence = result.get("confidence", 0.0)
                conf_pct = f"{confidence * 100:.2f}%" if confidence is not None else "N/A"
                top_k_list = result.get("top_k", [])

                clean_label = label.replace("___", " - ").replace("_", " ")
                is_healthy = "healthy" in label.lower()
                status_badge = "Cây khỏe mạnh" if is_healthy else "Phát hiện mầm bệnh"
                badge_type = "ready" if is_healthy else "error"
                border_color = "#2E7D32" if is_healthy else "#C62828"
                bg_color = "#F1F8E9" if is_healthy else "#FFF3E0"

                title_size = "1.85rem" if is_pres_mode else "1.5rem"
                conf_size = "2.0rem" if is_pres_mode else "1.4rem"

                # Distinguish prediction confidence (image-level) from dataset test accuracy
                metrics = get_model_metrics(selected_model_key)
                if metrics and metrics.get("accuracy") is not None:
                    test_acc_text = f"{metrics['accuracy'] * 100:.2f}% (Đã kiểm nghiệm)"
                else:
                    test_acc_text = "Chờ đánh giá trên tập Test"

                st.markdown(
                    f"""
                    <div class="agri-card" style="border-left: 6px solid {border_color}; background-color: {bg_color}; padding: 1.5rem;">
                        <span class="agri-badge agri-badge-{badge_type}" style="margin-bottom: 0.5rem;">{status_badge}</span>
                        <h2 style="color: #1B5E20; margin: 0.35rem 0 0.6rem 0; font-size: {title_size};">{clean_label}</h2>
                        <div style="display: flex; flex-direction: column; gap: 0.4rem; margin-top: 0.5rem;">
                            <div style="display: flex; align-items: baseline; gap: 0.75rem;">
                                <span style="font-size: 1.05rem; color: #558B2F;">Độ tin cậy (Top-1 Confidence trên ảnh này):</span>
                                <strong style="font-size: {conf_size}; color: #1B5E20;">{conf_pct}</strong>
                            </div>
                            <div style="font-size: 0.88rem; color: #546E7A;">
                                🎯 Độ chính xác kiểm nghiệm mô hình (Test Accuracy): <strong>{test_acc_text}</strong>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if confidence is not None:
                    st.progress(float(confidence), text=f"Xác suất phân lớp: {conf_pct}")

                # Top-K table / distribution
                if top_k_list:
                    st.markdown("#### 📊 Phân Bố Xác Suất Top-K Dự Đoán:")
                    for item in top_k_list:
                        item_label = item.get("label", "").replace("___", " - ").replace("_", " ")
                        item_conf = float(item.get("confidence", 0.0))
                        item_pct = f"{item_conf * 100:.1f}%"

                        c_name, c_bar = st.columns([3, 2])
                        with c_name:
                            st.write(f"• **{item_label}**")
                        with c_bar:
                            st.progress(item_conf, text=item_pct)

                # Advisory guide & Limitation warning
                render_callout(
                    "⚠️ Cảnh Báo Giới Hạn Dự Đoán",
                    "Điểm tin cậy (Confidence) là giá trị hàm Softmax tương đối giữa các lớp trong tập huấn luyện. "
                    "Kết quả chỉ có giá trị tham khảo sàng lọc bước đầu và KHÔNG THAY THẾ cho kết luận của chuyên gia bệnh học thực vật.",
                    level="warning",
                    icon="🌿",
                )
