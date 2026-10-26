"""Validate and decode user supplied images without persisting their bytes."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
SUFFIX_FORMAT = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def decode_uploaded_image(upload, *, max_bytes=MAX_UPLOAD_BYTES):
    """Return an EXIF-corrected RGB PIL image or raise a readable ValueError.

    The upload is read into memory only; this helper never writes user data to disk.
    """
    name = getattr(upload, "name", "") or ""
    if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError("Unsupported image extension; use JPG, JPEG, PNG, or WebP.")
    try:
        payload = upload.getvalue() if hasattr(upload, "getvalue") else bytes(upload)
    except Exception as exc:
        raise ValueError("Could not read uploaded image bytes.") from exc
    if not payload:
        raise ValueError("Uploaded image is empty.")
    if len(payload) > max_bytes:
        raise ValueError(f"Image exceeds the {max_bytes // (1024 * 1024)} MiB upload limit.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(payload)) as probe:
                if probe.format not in ALLOWED_FORMATS or probe.format != SUFFIX_FORMAT[Path(name).suffix.lower()]:
                    raise ValueError("Image content must match its JPG, PNG, or WebP extension.")
                probe.verify()
            with Image.open(BytesIO(payload)) as image:
                if image.format not in ALLOWED_FORMATS or image.format != SUFFIX_FORMAT[Path(name).suffix.lower()]:
                    raise ValueError("Image content must match its JPG, PNG, or WebP extension.")
                image = ImageOps.exif_transpose(image)
                image.load()
                return image.convert("RGB").copy()
    except ValueError:
        raise
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("Image is corrupted, unsafe, or cannot be decoded.") from exc
