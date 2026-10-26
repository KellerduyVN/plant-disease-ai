"""Application configuration and constants for Plant Disease Detection AI.

This module centralizes path configurations, UI theme settings, model
definitions, and operational limits. All paths are resolved relative to the
project root to maintain platform independence.
"""

from pathlib import Path

# Base Paths
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
MODELS_DIR = ARTIFACTS_DIR / "models"
RUNS_DIR = ARTIFACTS_DIR / "runs"

CONFIGS_DIR = PROJECT_ROOT / "configs"
CLASS_NAMES_FILE = CONFIGS_DIR / "class_names.json"
CONFIG_YAML_FILE = CONFIGS_DIR / "config.yaml"

DATASETS_DIR = PROJECT_ROOT / "datasets"
RAW_DATA_DIR = DATASETS_DIR / "raw"
PROCESSED_DATA_DIR = DATASETS_DIR / "processed"
EDA_DATA_DIR = PROCESSED_DATA_DIR / "eda"
SPLITS_DIR = DATASETS_DIR / "splits"
SPLITS_CLASS_NAMES_FILE = SPLITS_DIR / "class_names.json"
KAGGLE_DATA_DIR = PROJECT_ROOT / "dataset_kaggle"

ASSETS_DIR = APP_DIR / "assets"
STYLE_CSS_FILE = ASSETS_DIR / "style.css"

# Application Metadata
APP_NAME = "Plant Disease Detection AI"
APP_SUBTITLE = "Hệ thống nhận diện bệnh lá cây ứng dụng CNN & MobileNetV2"
TEAM_NAME = "Nhóm 11"
COURSE_NAME = "Xử lý ảnh và Thị giác máy tính"
APP_VERSION = "0.5.0-sprint05"

# Page Configuration for Streamlit
PAGE_CONFIG = {
    "page_title": f"{APP_NAME} | {TEAM_NAME}",
    "page_icon": "🌿",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}

# Image Processing Limits & Formats
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png", "webp"]
ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/webp"]
TARGET_INPUT_SHAPE = (224, 224, 3)

# Model Registry
AVAILABLE_MODELS = {
    "cnn": {
        "id": "cnn",
        "display_name": "CNN Baseline (Custom 3-Block)",
        "type": "Custom Deep CNN",
        "primary_subfolder_weights": "cnn/cnn.keras",
        "weights_file": "cnn_best.keras",
        "fallback_weights_file": "cnn_best.h5",
        "direct_weights_file": "cnn.keras",
        "preprocessing": "cnn_0_1",
        "description": "Kiến trúc mạng tích chập 3 khối Conv-BN-ReLU-MaxPool, huấn luyện từ đầu để trích xuất đặc trưng không gian cục bộ của vết bệnh.",
        "input_shape": "(224, 224, 3)",
        "expected_latency": "~45 ms",
    },
    "mobilenetv2": {
        "id": "mobilenetv2",
        "display_name": "MobileNetV2 (Transfer Learning)",
        "type": "Pretrained CNN with Inverted Residuals",
        "primary_subfolder_weights": "mobilenetv2/mobilenetv2.keras",
        "weights_file": "mobilenetv2_best.keras",
        "fallback_weights_file": "mobilenetv2_best.h5",
        "direct_weights_file": "mobilenetv2.keras",
        "preprocessing": "mobilenetv2_minus1_1",
        "description": "Kiến trúc Transfer Learning từ ImageNet với Inverted Residual Blocks và Linear Bottlenecks, tối ưu hóa cho thiết bị biên và suy luận nhanh.",
        "input_shape": "(224, 224, 3)",
        "expected_latency": "~20 ms",
    },
}

# Navigation Pages
PAGES = {
    "home": {
        "title": "Trang chủ",
        "icon": "🏠",
        "description": "Tổng quan dự án, giới thiệu mô hình và hướng dẫn sử dụng",
    },
    "detection": {
        "title": "Nhận diện bệnh",
        "icon": "🔬",
        "description": "Chẩn đoán bệnh lá cây qua ảnh tải lên hoặc camera",
    },
    "dataset": {
        "title": "Dữ liệu tổng quan",
        "icon": "📊",
        "description": "Khám phá tập dữ liệu, phân bố nhãn và hình ảnh mẫu",
    },
    "comparison": {
        "title": "So sánh mô hình",
        "icon": "⚖️",
        "description": "Đối chiếu hiệu năng giữa CNN Baseline và MobileNetV2",
    },
    "ai_explanation": {
        "title": "Giải thích AI",
        "icon": "💡",
        "description": "Nguyên lý CNN, MobileNetV2, tiền xử lý và thách thức thực địa",
    },
    "about": {
        "title": "Giới thiệu dự án",
        "icon": "ℹ️",
        "description": "Thông tin nhóm 11, công nghệ, giới hạn và khuyến cáo",
    },
}

# Photography Best Practice Guidelines
PHOTOGRAPHY_GUIDELINES = [
    {
        "title": "Chọn lá thuộc cây trồng mục tiêu",
        "description": "Đảm bảo lá thuộc danh mục loài cây mô hình đã được huấn luyện (Cà chua, Khoai tây, Ngô, Táo, Nho,...). Nhận diện trên cây chưa học sẽ dẫn đến chẩn đoán sai lệch.",
        "icon": "🎯",
        "type": "do",
    },
    {
        "title": "Ảnh rõ nét, đủ ánh sáng tự nhiên",
        "description": "Chụp vào ban ngày với ánh sáng tán xạ vừa đủ. Tránh chụp ngược sáng gắt gây cháy ảnh hoặc bóng râm quá tối che khuất sắc thái vết bệnh.",
        "icon": "☀️",
        "type": "do",
    },
    {
        "title": "Ưu tiên cận cảnh một phiến lá (60-80% khung hình)",
        "description": "Đặt phiến lá nghi nhiễm bệnh ở vị trí trung tâm, lấp đầy phần lớn khung hình để mạng nơ-ron tập trung trích xuất đặc trưng hình thái bệnh.",
        "icon": "🔍",
        "type": "do",
    },
    {
        "title": "Tránh nhiều lá chồng chéo & hậu cảnh rối",
        "description": "Không chụp chùm nhiều lá đan xen, cuống cành rườm rà hoặc nền đất cát nhiều sỏi đá có thể gây nhiễu đặc trưng không gian.",
        "icon": "🚫",
        "type": "dont",
    },
    {
        "title": "Chỉ mang tính chất tham khảo kỹ thuật",
        "description": "Kết quả phân tích từ AI là công cụ hỗ trợ sàng lọc sơ bộ. Tuyệt đối không thay thế cho xét nghiệm sinh học thực vật hay chỉ định từ kỹ sư nông nghiệp.",
        "icon": "⚠️",
        "type": "warning",
    },
]
