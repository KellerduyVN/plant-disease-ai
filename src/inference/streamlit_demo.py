"""Responsive Vietnamese Streamlit demo for completed, validated model runs."""
from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageStat

from src.inference.artifacts import SUPPORTED_MODELS, validate_run_directory
from src.inference.input_validation import decode_uploaded_image
from src.inference import predictor
from src.inference.realtime import LatestFrameInferenceWorker


def discover_trained_runs(runs_root: Path):
    runs_root = Path(runs_root)
    found = []
    if not runs_root.is_dir():
        return found
    for run_dir in runs_root.iterdir():
        if not run_dir.is_dir():
            continue
        for model_name in sorted(SUPPORTED_MODELS):
            try:
                artifact = validate_run_directory(run_dir, expected_model=model_name,
                                                  allow_preliminary=True)
            except (OSError, ValueError):
                continue
            found.append({"path": run_dir, "model": model_name,
                          "metadata": artifact["metadata"], "metrics": artifact["metrics"],
                          "config": artifact["config"], "preliminary": artifact["preliminary"]})
    return sorted(found, key=lambda item: item["path"].stat().st_mtime, reverse=True)


def load_vietnamese_mapping(path, class_names):
    """Return a translation only when a JSON object exactly covers the checkpoint labels."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    if (not isinstance(payload, dict) or set(payload) != set(class_names)
            or any(not isinstance(value, str) or not value.strip() for value in payload.values())):
        return None
    return payload


def image_quality_warnings(image: Image.Image):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    warnings = []
    if min(rgb.size) < 224:
        warnings.append("Ảnh có độ phân giải thấp hơn kích thước đầu vào 224×224.")
    edges = rgb.convert("L").filter(ImageFilter.FIND_EDGES)
    if ImageStat.Stat(edges).var[0] < 18.0:
        warnings.append("Ảnh có thể bị mờ, thiếu chi tiết hoặc tương phản thấp.")
    return warnings


def predict_once(image, model_name, run_dir):
    started = time.perf_counter()
    result = predictor.predict(image, model_name, top_k=3, model_dir=run_dir)
    elapsed = time.perf_counter() - started
    return result, elapsed


def _display_prediction(st, result, translation, threshold):
    if not result or result.get("status") != "ok":
        if result:
            st.error(f"Không thể suy luận: {result.get('message', 'Lỗi không xác định')}")
        return
    top = result["top_k"]
    confidence = float(result["confidence"])
    margin = confidence - (float(top[1]["confidence"]) if len(top) > 1 else 0.0)
    if confidence < threshold or margin < 0.10:
        st.warning("Kết quả chưa rõ hoặc ảnh có thể nằm ngoài phạm vi dữ liệu. Không kết luận bệnh chỉ từ điểm softmax.")
    for warning in result.get("quality_warnings", []):
        st.warning(warning)
    st.markdown("#### Ba lớp dự đoán cao nhất")
    for rank, choice in enumerate(top, start=1):
        original = choice["label"]
        localized = translation.get(original) if translation else None
        title = f"{localized} ({original})" if localized and localized != original else original
        st.write(f"{rank}. **{title}** — confidence {float(choice['confidence']):.1%}")


def _responsive_style(st):
    st.markdown("""<style>
    .block-container {max-width: 1180px; padding-top: 1.2rem; padding-bottom: 2rem;}
    @media (max-width: 700px) {
      .block-container {padding-left: .8rem; padding-right: .8rem;}
      h1 {font-size: 1.65rem !important;}
      [data-testid="stMetricValue"] {font-size: 1.25rem;}
    }
    </style>""", unsafe_allow_html=True)


def _stop_worker(session_state, key="plant_disease_camera_worker"):
    worker = session_state.pop(key, None)
    if worker is not None:
        worker.close()
    session_state.pop("plant_disease_captured_preview", None)


def main():
    import streamlit as st

    st.set_page_config(page_title="Plant Disease AI · Demo", page_icon="🌿", layout="wide")
    _responsive_style(st)
    st.title("🌿 Nhận diện bệnh trên lá cây")
    st.caption("Demo học thuật trên PlantVillage · Kết quả chỉ mang tính tham khảo")
    st.warning("Softmax chưa được hiệu chuẩn và không xác nhận chẩn đoán. Ảnh ngoài miền dữ liệu có thể nhận điểm cao giả tạo.")

    runs_root = Path(os.environ.get("PLANT_DISEASE_RUNS_DIR", "artifacts/runs"))
    runs = discover_trained_runs(runs_root)
    if not runs:
        _stop_worker(st.session_state)
        st.error(f"Chưa có checkpoint huấn luyện hợp lệ trong `{runs_root}`. Hãy hoàn thành một run thật và kiểm tra metadata/checksum; demo không tạo model hoặc trọng số thay thế.")
        st.stop()

    available_models = sorted({item["model"] for item in runs})
    missing_models = sorted(SUPPORTED_MODELS - set(available_models))
    model = st.selectbox("Mô hình đã huấn luyện", available_models,
                         format_func=lambda value: "CNN" if value == "cnn" else "MobileNetV2")
    model_runs = [item for item in runs if item["model"] == model]
    run_labels = [f"{item['path'].name} · seed {item['metadata'].get('seed', '?')}" for item in model_runs]
    run_label = st.selectbox("Lần huấn luyện", run_labels)
    selection = model_runs[run_labels.index(run_label)]
    if missing_models:
        st.info("Chưa có checkpoint hợp lệ cho: " + ", ".join(missing_models) + ".")
    if selection["preliminary"]:
        st.warning("Checkpoint preliminary; contract vẫn REVIEW_REQUIRED. Validation đã dùng để chọn checkpoint, nên số liệu không phải đánh giá cuối cùng.")

    metadata = selection["metadata"]
    translation_path = Path(os.environ.get("PLANT_DISEASE_CLASS_NAMES_VI", "configs/class_names_vi.json"))
    translation = load_vietnamese_mapping(translation_path, metadata["class_names"])
    if translation is None:
        st.caption("Không có bảng dịch tiếng Việt hợp lệ cho đủ 38 lớp; tên lớp gốc được giữ để đối chiếu.")
    threshold = st.slider("Ngưỡng cảnh báo confidence (heuristic)", 0.30, 0.95, 0.60, 0.05)
    st.caption(f"Input 224×224 RGB · {metadata['preprocessing']} · fingerprint `{metadata.get('dataset_fingerprint', 'N/A')[:16]}…`")

    source = st.radio("Chọn nguồn ảnh", ("Tải ảnh lên", "Camera laptop / điện thoại"), horizontal=True)
    if source == "Tải ảnh lên":
        _stop_worker(st.session_state)
        upload = st.file_uploader("Chọn hoặc kéo thả JPG, PNG hoặc WebP", type=("jpg", "jpeg", "png", "webp"))
        if upload is None:
            st.info("Ảnh chỉ được giữ trong phiên hiện tại; ứng dụng không lưu ảnh vào đĩa.")
            return
        try:
            image = decode_uploaded_image(upload)
        except Exception as exc:
            st.error(f"Không đọc được ảnh: {exc}")
            return
        st.image(image, caption=f"Ảnh xem trước · {image.width}×{image.height}", width="stretch")
        for warning in image_quality_warnings(image):
            st.warning(warning)
        if st.button("Nhận diện ảnh", type="primary"):
            result, elapsed = predict_once(image, model, selection["path"])
            if result.get("status") != "ok":
                st.error(f"Không thể suy luận: {result.get('message')}")
                return
            _display_prediction(st, result, translation, threshold)
            c1, c2 = st.columns(2)
            c1.metric("Thời gian suy luận", f"{elapsed * 1000:.1f} ms")
            c2.metric("FPS suy luận hiệu dụng", f"{(1 / elapsed) if elapsed else 0:.2f}")
            st.caption("FPS = 1 / thời gian của lượt suy luận ảnh này; không phải FPS video liên tục.")
        return

    try:
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
    except ImportError:
        _stop_worker(st.session_state)
        st.error("Chưa có gói camera real-time. Cài `streamlit-webrtc` theo hướng dẫn trong docs/SPRINT_10_CAMERA_GUIDE.md; upload ảnh vẫn dùng được.")
        return

    facing_label = st.selectbox("Camera", ("Sau (ưu tiên điện thoại)", "Trước / webcam"))
    facing_mode = "environment" if facing_label.startswith("Sau") else "user"
    lens_key = "plant_disease_camera_worker"
    worker = st.session_state.get(lens_key)
    worker_model = getattr(worker, "model_key", None)
    if worker is not None and (worker.stopped or worker_model != (model, str(selection["path"]))):
        _stop_worker(st.session_state, lens_key)
        worker = None
    if worker is None:
        def infer_rgb(rgb):
            image = Image.fromarray(rgb)
            result = predictor.predict(image, model, top_k=3, model_dir=selection["path"])
            result["quality_warnings"] = image_quality_warnings(image)
            return result
        worker = LatestFrameInferenceWorker(infer_rgb, min_interval_seconds=0.4)
        worker.model_key = (model, str(selection["path"]))
        st.session_state[lens_key] = worker

    continuous = st.toggle("Nhận diện liên tục", value=False,
                           help="Tối đa 2.5 lần/giây; mỗi lần chỉ xử lý frame mới nhất, không xếp hàng frame cũ.")
    worker.set_continuous(continuous)

    def on_frame(frame):
        rgb = frame.to_ndarray(format="rgb24")
        worker.offer_frame(rgb)
        return frame

    stream_context = webrtc_streamer(
        key=f"plant-disease-camera-{facing_mode}",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": []},  # Direct LAN candidates only; no external STUN/TURN service.
        video_frame_callback=on_frame,
        on_video_ended=lambda: worker.close(timeout=0),
        media_stream_constraints={
            "video": {"facingMode": {"ideal": facing_mode}, "width": {"ideal": 640},
                      "height": {"ideal": 480}, "frameRate": {"ideal": 12, "max": 15}},
            "audio": False,
        },
        async_processing=True,
        translations={
            "start": "Bắt đầu camera", "stop": "Dừng camera",
            "select_device": "Chọn thiết bị", "select_camera": "Chọn camera",
            "device_ask_permission": "Cho phép trình duyệt truy cập camera để tiếp tục.",
            "device_not_available": "Không tìm thấy camera trên thiết bị này.",
            "device_access_denied": "Quyền camera bị từ chối. Hãy bật quyền trong cài đặt trình duyệt.",
            "turn_camera_on": "Bật camera", "turn_camera_off": "Tắt camera",
        },
    )
    if getattr(stream_context.state, "has_error", False):
        st.error("Không mở được camera. Kiểm tra quyền camera của trình duyệt, HTTPS khi truy cập từ điện thoại, và thiết bị camera đang hoạt động.")

    if st.button("Chụp ảnh và nhận diện", type="primary", disabled=worker.snapshot()["latest_frame"] is None):
        if not worker.request_latest():
            st.warning("Chưa nhận được frame camera. Hãy bấm Bắt đầu và cấp quyền camera trước.")
        else:
            latest = worker.snapshot()["latest_frame"]
            st.session_state["plant_disease_captured_preview"] = latest
    captured = st.session_state.get("plant_disease_captured_preview")
    if captured is not None:
        st.image(captured, caption="Ảnh vừa chụp · chỉ lưu trong phiên trình duyệt", width="stretch")
        for warning in image_quality_warnings(Image.fromarray(captured)):
            st.warning(warning)

    @st.fragment(run_every="500ms")
    def show_live_result():
        snapshot = worker.snapshot()
        if snapshot["busy"]:
            st.caption("Đang xử lý một frame; frame cũ được thay bằng frame mới nhất.")
        if snapshot["latest_result"] is not None:
            _display_prediction(st, snapshot["latest_result"], translation, threshold)
        c1, c2, c3 = st.columns(3)
        latency = snapshot["last_latency_ms"]
        c1.metric("Độ trễ suy luận", "—" if latency is None else f"{latency:.1f} ms")
        c2.metric("FPS đo được", f"{snapshot['effective_fps']:.2f}")
        c3.metric("Frame cũ đã bỏ qua", str(snapshot["replaced_frames"]))
        st.caption("FPS tính từ các inference hoàn thành gần đây, không phải tốc độ video camera.")

    show_live_result()
    st.caption("Dùng START/STOP trong khung camera để bật/tắt webcam. Khi dừng hoặc rời chế độ camera, luồng được đóng; ảnh không được ghi ra đĩa.")
    st.info("Nếu trình duyệt báo không có camera hoặc từ chối quyền, cho phép camera trong Site settings, kiểm tra camera hệ điều hành và tải lại trang.")


if __name__ == "__main__":
    main()
