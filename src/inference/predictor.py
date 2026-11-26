"""Safe, metadata-driven inference adapter for exported Keras classifiers."""
from __future__ import annotations
import json
import re
import os
import sys
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image, ImageOps
from src.data.preprocessing import IMAGE_SIZE, load_rgb_image, preprocess_image

MODEL_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "models"
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
PREPROCESSING = {
    "cnn_0_1": "cnn",
    "mobilenetv2_minus1_1": "mobilenetv2",
    "mobilenetv2_embedded": "embedded_mobilenetv2",
}
SUPPORTED_MODELS = {"cnn", "mobilenetv2"}
_MODEL_CACHE: dict[str, Any] = {}


def _ensure_tensorflow_runtime() -> None:
    """Make the repository TensorFlow runtime visible to Streamlit child processes."""
    project_root = Path(__file__).resolve().parents[2]
    venv = project_root / ".venv"
    site_packages = venv / "Lib" / "site-packages"
    scripts = venv / "Scripts"
    if site_packages.is_dir() and str(site_packages) not in sys.path:
        sys.path.insert(0, str(site_packages))
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        for dll_dir in (scripts, Path(sys.base_prefix)):
            if dll_dir.is_dir():
                try:
                    os.add_dll_directory(str(dll_dir))
                except OSError:
                    pass


def _response(model_name, message, *, label=None, confidence=None, top_k=None):
    return {"status": "ok" if label is not None else "error", "label": label,
            "confidence": confidence, "top_k": top_k or [], "model_name": model_name,
            "message": message}


def _paths(model_name, model_dir=None):
    if not isinstance(model_name, str) or not MODEL_NAME_RE.fullmatch(model_name):
        raise ValueError("model_name must contain only letters, digits, '_' or '-'")
    root = Path(model_dir) if model_dir is not None else MODEL_ROOT / model_name
    return root / f"{model_name}.keras", root / "class_names.json"


def _load_metadata(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid or unreadable metadata: {path}") from exc
    # Accept either a raw class-name list or a structured model metadata object.
    if isinstance(payload, list):
        payload = {"class_names": payload}
    if not isinstance(payload, dict):
        raise ValueError("Metadata must be a class-name list or JSON object")
    names = payload.get("class_names")
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError("Metadata class_names must be a non-empty list of names")
    if len(set(names)) != len(names):
        raise ValueError("Metadata class_names contains duplicate labels")
    preprocessing = payload.get("preprocessing")
    if preprocessing not in PREPROCESSING:
        raise ValueError("Metadata preprocessing must be 'cnn_0_1' or 'mobilenetv2_minus1_1'")
    input_shape = payload.get("input_shape", [224, 224, 3])
    if list(input_shape) != [224, 224, 3]:
        raise ValueError("Metadata input_shape must be [224, 224, 3]")
    for field in ("model_version", "dataset_version"):
        if not isinstance(payload.get(field), str) or not payload[field].strip():
            raise ValueError(f"Metadata {field} must be a non-empty string")
    mapping = payload.get("class_to_index")
    expected = {name: i for i, name in enumerate(names)}
    if mapping is not None and mapping != expected:
        raise ValueError("class_to_index must match class_names order")
    payload["class_names"] = names
    payload["class_to_index"] = expected
    payload["input_shape"] = [224, 224, 3]
    return payload


def _load_model(path, cache_key):
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    try:
        _ensure_tensorflow_runtime()
        from tensorflow.keras.models import load_model
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is unavailable; cannot load .keras weights in this environment "
            f"(python={sys.executable}; cause={exc})"
        ) from exc
    model = load_model(path, compile=False)
    _MODEL_CACHE[cache_key] = model
    return model


def _to_rgb(image):
    if isinstance(image, Image.Image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        return np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)
    if isinstance(image, np.ndarray):
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError("Input array must have HxWx3 RGB shape")
        if array.dtype != np.uint8:
            if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
                raise ValueError("Input array must contain finite numeric pixel values")
            if array.min() < 0 or array.max() > 255:
                raise ValueError("Input array pixel values must be within [0,255]")
            array = array.astype(np.uint8)
        return np.asarray(Image.fromarray(array).resize((224,224), Image.Resampling.BILINEAR))
    return load_rgb_image(image, IMAGE_SIZE)


def predict(image, model_name, top_k=3, *, model_dir=None):
    """Return a contract-shaped prediction result; errors never fabricate a label."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        return _response(model_name, "top_k must be a positive integer")
    try:
        if model_name not in SUPPORTED_MODELS:
            return _response(model_name, "model_name must be 'cnn' or 'mobilenetv2'")
        model_path, metadata_path = _paths(model_name, model_dir)
        if not model_path.is_file():
            return _response(model_name, f"Model weights not found: {model_path}")
        if not metadata_path.is_file():
            return _response(model_name, f"Model metadata not found: {metadata_path}")
        metadata = _load_metadata(metadata_path)
        expected_preprocessing = {"cnn": {"cnn_0_1"},
                                  "mobilenetv2": {"mobilenetv2_minus1_1", "mobilenetv2_embedded"}}[model_name]
        if metadata["preprocessing"] not in expected_preprocessing:
            return _response(model_name, "Model preprocessing does not match the selected model")
        if metadata.get("model_name") not in (None, model_name):
            return _response(model_name, "Model metadata model_name does not match selected model")
        rgb = _to_rgb(image)
        if metadata["preprocessing"] == "mobilenetv2_embedded":
            tensor = rgb.astype(np.float32)[None, ...]
        else:
            tensor = preprocess_image(rgb, PREPROCESSING[metadata["preprocessing"]])[None, ...]
        model = _load_model(model_path, str(model_path.resolve()))
        model_input_shape = getattr(model, "input_shape", None)
        if model_input_shape is not None and list(model_input_shape[-3:]) != [224, 224, 3]:
            return _response(model_name, "Model input shape does not match metadata [224,224,3]")
        raw = model.predict(tensor, verbose=0)
        scores = np.asarray(raw)
        if scores.ndim == 2 and scores.shape[0] == 1:
            scores = scores[0]
        if scores.ndim != 1 or scores.shape[0] != len(metadata["class_names"]):
            return _response(model_name, "Model output dimension does not match metadata class_names")
        if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1):
            return _response(model_name, "Model output must contain finite probabilities in [0,1]")
        indices = np.argsort(scores)[::-1][:min(top_k, len(scores))]
        choices = [{"label": metadata["class_names"][int(i)], "confidence": float(scores[i])} for i in indices]
        return _response(model_name, "Prediction completed", label=choices[0]["label"], confidence=choices[0]["confidence"], top_k=choices)
    except (ValueError, OSError, RuntimeError) as exc:
        return _response(model_name, str(exc))
    except Exception as exc:
        # Backend errors are returned through the stable frontend contract.
        return _response(model_name, f"Inference failed: {exc}")
