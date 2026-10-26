"""Image validation service for Plant Disease Detection AI.

Validates image files from uploads and camera input:
- Checks size constraints (max 10MB).
- Validates format (JPG, PNG, WebP) and integrity using PIL.
- Corrects orientation using EXIF transpose for phone photography.
- Extracts dimensions and metadata.
- Prepares safe RGB images for downstream inference.
"""

from io import BytesIO
from typing import Any, Dict, Optional, Tuple
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import ALLOWED_EXTENSIONS, MAX_IMAGE_SIZE_BYTES


class ImageValidationResult:
    """Encapsulates image validation results and parsed metadata."""

    def __init__(
        self,
        is_valid: bool,
        image: Optional[Image.Image] = None,
        error_message: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.is_valid = is_valid
        self.image = image
        self.error_message = error_message
        self.metadata = metadata or {}

    def __repr__(self) -> str:
        return f"<ImageValidationResult valid={self.is_valid} error={self.error_message}>"


def validate_image_file(file_obj: Any) -> ImageValidationResult:
    """Validate an uploaded image file or camera capture.

    Args:
        file_obj: Streamlit UploadedFile or file-like object with .read() and .name.

    Returns:
        ImageValidationResult containing valid status, PIL Image, metadata, or error message.
    """
    if file_obj is None:
        return ImageValidationResult(
            is_valid=False,
            error_message="Chưa có tệp ảnh nào được cung cấp. Vui lòng tải lên hoặc chụp ảnh.",
        )

    # 1. Read file bytes and verify size
    try:
        # Streamlit UploadedFile has .size or getvalue()
        if hasattr(file_obj, "size"):
            file_size = file_obj.size
            file_bytes = file_obj.getvalue()
        elif hasattr(file_obj, "getvalue"):
            file_bytes = file_obj.getvalue()
            file_size = len(file_bytes)
        else:
            file_bytes = file_obj.read()
            file_size = len(file_bytes)
    except Exception as exc:
        return ImageValidationResult(
            is_valid=False,
            error_message=f"Không thể đọc dữ liệu tệp tải lên: {str(exc)}",
        )

    if file_size == 0:
        return ImageValidationResult(
            is_valid=False,
            error_message="Tệp ảnh tải lên có kích thước 0 bytes (tệp rỗng).",
        )

    if file_size > MAX_IMAGE_SIZE_BYTES:
        size_mb = file_size / (1024 * 1024)
        max_mb = MAX_IMAGE_SIZE_BYTES / (1024 * 1024)
        return ImageValidationResult(
            is_valid=False,
            error_message=(
                f"Dung lượng tệp vượt quá giới hạn cho phép ({size_mb:.2f} MB > {max_mb:.0f} MB). "
                "Vui lòng nén hoặc chọn tệp ảnh nhỏ hơn để đảm bảo tốc độ xử lý."
            ),
        )

    # 2. Check extension / filename if available
    filename = getattr(file_obj, "name", "captured_image.png")
    ext = filename.split(".")[-1].lower() if "." in filename else ""
    if ext and ext not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(ALLOWED_EXTENSIONS).upper()
        return ImageValidationResult(
            is_valid=False,
            error_message=(
                f"Định dạng tệp '.{ext}' không được hỗ trợ. "
                f"Hệ thống chỉ chấp nhận các định dạng: {allowed_str}."
            ),
        )

    # 3. Verify image integrity with PIL
    try:
        # First open and verify integrity
        test_img = Image.open(BytesIO(file_bytes))
        test_img.verify()

        # Re-open for actual processing (verify closes/invalidates the stream)
        img = Image.open(BytesIO(file_bytes))
        img = ImageOps.exif_transpose(img)

        # Check raw image properties
        original_format = img.format or (ext.upper() if ext else "UNKNOWN")
        width, height = img.size
        original_mode = img.mode

        if width < 32 or height < 32:
            return ImageValidationResult(
                is_valid=False,
                error_message=(
                    f"Độ phân giải ảnh quá nhỏ ({width}x{height} px). "
                    "Ảnh đầu vào cần tối thiểu 32x32 px để có thể chẩn đoán bệnh."
                ),
            )

        # Convert to RGB mode (handles RGBA, Palette, Grayscale, etc.)
        if img.mode != "RGB":
            processed_img = img.convert("RGB")
        else:
            processed_img = img.copy()

        metadata = {
            "filename": filename,
            "file_size_bytes": file_size,
            "file_size_kb": round(file_size / 1024, 2),
            "width": width,
            "height": height,
            "resolution": f"{width} × {height} px",
            "format": original_format,
            "original_mode": original_mode,
            "mode": "RGB",
        }

        return ImageValidationResult(
            is_valid=True,
            image=processed_img,
            metadata=metadata,
        )

    except UnidentifiedImageError:
        return ImageValidationResult(
            is_valid=False,
            error_message=(
                "Tệp tin không phải là ảnh hợp lệ hoặc dữ liệu ảnh đã bị hỏng (corrupted). "
                "Vui lòng thử lại với tệp ảnh khác."
            ),
        )
    except Exception as exc:
        return ImageValidationResult(
            is_valid=False,
            error_message=f"Lỗi phân tích cú pháp tệp ảnh: {str(exc)}",
        )
