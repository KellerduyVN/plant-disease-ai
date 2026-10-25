"""Image preprocessing helpers for PlantVillage."""
from __future__ import annotations

from typing import Literal
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_SIZE = (224, 224)


def load_rgb_image(source, image_size=IMAGE_SIZE) -> np.ndarray:
    """Decode an image as RGB and resize; raises ValueError for invalid input."""
    try:
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = image.resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.uint8)
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise ValueError(f"Invalid or unreadable image: {source}") from exc


def preprocess_image(image: np.ndarray, mode: Literal["cnn", "mobilenetv2"] = "cnn") -> np.ndarray:
    """CNN maps uint8 RGB to [0,1]; MobileNetV2 maps to [-1,1]."""
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("Expected an HxWx3 RGB image")
    if mode == "cnn":
        return array / 255.0
    if mode == "mobilenetv2":
        return array / 127.5 - 1.0
    raise ValueError(f"Unknown preprocessing mode: {mode}")
