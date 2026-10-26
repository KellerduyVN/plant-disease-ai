"""Decoupled Inference Adapter for Plant Disease Detection AI.

Acts as a robust bridge between the Streamlit UI and the ML pipeline
in src/inference/predictor.py (developed by Codex).

Key Principles:
- Resilient: Dynamically probes the ML predictor at runtime to prevent static import failures.
- Path Aware: Automatically detects models in either subfolders (e.g., artifacts/models/cnn/)
  or flat root (artifacts/models/).
- Contract Compliant: Adheres strictly to docs/ML_INTERFACE.md.
- Ethical AI: NEVER mocks or fabricates synthetic predictions when models are missing.
- Five Distinct States Supported:
  1. loading (handled in UI via spinner)
  2. model_unavailable (weights or metadata not yet loaded)
  3. input_invalid (corrupted/oversized image)
  4. prediction_failed (ML execution/TensorFlow runtime error)
  5. prediction_successful (model returned valid diagnosis)
"""

import hashlib
import importlib
import importlib.util
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from PIL import Image

from app.config import AVAILABLE_MODELS, CONFIGS_DIR, MODELS_DIR, RUNS_DIR

logger = logging.getLogger(__name__)

Tuple_Ready_Status = Tuple[bool, str, Dict[str, Any]]


def _compute_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class InferenceAdapter:
    """Manages model availability verification and dispatches inference calls."""

    def __init__(self) -> None:
        self.predictor_module: Optional[Any] = None
        self._probe_predictor_module()

    def _probe_predictor_module(self) -> bool:
        """Dynamically check if src.inference.predictor exists and is callable."""
        if self.predictor_module is not None and hasattr(self.predictor_module, "predict"):
            return True
        try:
            spec = importlib.util.find_spec("src.inference.predictor")
            if spec is not None:
                mod = importlib.import_module("src.inference.predictor")
                if hasattr(mod, "predict"):
                    self.predictor_module = mod
                    return True
        except Exception as exc:
            logger.debug("Codex predictor module not yet available or raised error: %s", exc)
        self.predictor_module = None
        return False

    def validate_model_metadata(
        self, meta_path: Optional[Path], model_key: str
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Validate that metadata file adheres strictly to docs/ML_INTERFACE.md contract.

        FAIL-CLOSED rules:
        - Metadata file must exist, be non-empty, and valid JSON dict.
        - class_names: Must be a list of EXACTLY 38 unique, non-empty string labels.
        - class_to_index: Must be present, a dict with exactly 38 entries matching class_names,
          and each class_names[i] MUST map to index i.
        - preprocessing: Must be explicitly declared and compatible:
          * 'cnn' -> 'cnn_0_1'
          * 'mobilenetv2' -> 'mobilenetv2_minus1_1'
        - input_shape: Must be [224, 224, 3].
        - model_name: If present, must match model_key.
        - inference_eligible: If present, must not be False.
        - release_status: If present, must not be 'REVIEW_REQUIRED'.

        Args:
            meta_path: Path to companion class_names.json.
            model_key: Expected model ('cnn' or 'mobilenetv2').

        Returns:
            Tuple of (is_valid: bool, error_message: str, parsed_payload: dict).
        """
        if meta_path is None or not meta_path.exists() or not meta_path.is_file():
            return False, f"Tệp metadata '{meta_path}' không tồn tại hoặc không phải là tệp.", {}

        try:
            content = meta_path.read_text(encoding="utf-8-sig").strip()
            if not content:
                return False, f"Tệp metadata '{meta_path.name}' rỗng (0 bytes).", {}
            payload = json.loads(content)
        except Exception as exc:
            return False, f"Tệp metadata '{meta_path.name}' bị hỏng (corrupted JSON): {exc}", {}

        if not isinstance(payload, dict):
            return False, "Metadata phải là đối tượng JSON (dictionary).", {}

        # 1. Validate class_names: exactly 38 unique non-empty strings
        names = payload.get("class_names")
        if not isinstance(names, list):
            return False, "Trường 'class_names' trong metadata phải là danh sách (list).", payload
        if len(names) != 38:
            return False, f"Số lượng nhãn phân lớp không đúng: Yêu cầu đúng 38 lớp nhưng tìm thấy {len(names)} lớp.", payload
        if any(not isinstance(n, str) or not n.strip() for n in names):
            return False, "Mỗi phần tử trong 'class_names' phải là chuỗi ký tự không rỗng.", payload
        if len(set(names)) != 38:
            return False, "Trường 'class_names' chứa tên lớp trùng lặp (không duy nhất).", payload

        # 2. Validate class_to_index mapping: must be present, complete, and exactly consistent
        mapping = payload.get("class_to_index")
        if not isinstance(mapping, dict):
            return False, "Trường 'class_to_index' bắt buộc phải có và là một dictionary mapping.", payload
        if len(mapping) != 38:
            return False, f"Ánh xạ 'class_to_index' không đầy đủ: có {len(mapping)}/38 lớp.", payload
        expected_map = {name: i for i, name in enumerate(names)}
        if mapping != expected_map:
            return False, "Ánh xạ 'class_to_index' không khớp với thứ tự chính xác của 'class_names'.", payload

        # 3. Validate preprocessing: must be explicitly declared and compatible
        expected_prep = {"cnn": "cnn_0_1", "mobilenetv2": "mobilenetv2_minus1_1"}.get(model_key)
        found_prep = payload.get("preprocessing")
        if not found_prep or not isinstance(found_prep, str):
            return False, f"Thiếu khai báo trường 'preprocessing' trong metadata cho mô hình '{model_key}'.", payload
        if found_prep != expected_prep:
            return False, (
                f"Tiền xử lý không tương thích: Mô hình '{model_key}' yêu cầu chuẩn hóa '{expected_prep}' "
                f"nhưng metadata khai báo '{found_prep}'."
            ), payload

        # 4. Validate input_shape: [224, 224, 3]
        shape = payload.get("input_shape")
        if shape is None or list(shape) != [224, 224, 3]:
            return False, f"Kích thước đầu vào '{shape}' không khớp với chuẩn [224, 224, 3].", payload

        # 5. Validate declared model_name
        declared_model = payload.get("model_name")
        if declared_model and declared_model != model_key:
            return False, (
                f"Xung đột định danh mô hình: Metadata ghi nhận model_name='{declared_model}' "
                f"nhưng đang kiểm tra cho '{model_key}'."
            ), payload

        # 6. Validate inference eligibility & release status (MUST be explicitly approved - no defaults)
        if "inference_eligible" not in payload:
            return False, "Metadata thiếu trường 'inference_eligible' (bắt buộc, không được mặc định ngầm).", payload
        if payload["inference_eligible"] is not True:
            return False, f"Mô hình không đủ điều kiện suy luận (inference_eligible={payload['inference_eligible']}).", payload

        if "release_status" not in payload:
            return False, "Metadata thiếu trường 'release_status' (bắt buộc, không được mặc định ngầm).", payload
        if payload["release_status"] not in ["READY", "APPROVED", "RELEASED"]:
            return False, (
                f"Mô hình chưa có trạng thái phát hành được phê duyệt tường minh: "
                f"release_status='{payload['release_status']}' (yêu cầu 'READY', 'APPROVED' hoặc 'RELEASED')."
            ), payload

        return True, "Metadata hợp lệ.", payload

    def resolve_model_paths(self, model_key: str) -> Tuple[Optional[Path], Optional[Path]]:
        """Resolve the location of model weights and companion metadata.

        Strictly enforces:
        1. Checkpoints must be standardized by the importer into:
           artifacts/models/<model_key>/<model_key>.keras
        2. Companion metadata must be in:
           artifacts/models/<model_key>/class_names.json
        3. Checkpoint SHA256 checksum must match import_metadata.json
        4. Metadata must pass fail-closed validation (38 classes, unique, exact mapping, declared preprocessing).
        5. Does NOT automatically load raw runs from artifacts/runs/ or unverified files.

        Returns:
            Tuple of (weights_path or None, metadata_path or None)
        """
        if model_key not in AVAILABLE_MODELS:
            return None, None

        standard_dir = MODELS_DIR / model_key
        checkpoint_path = standard_dir / f"{model_key}.keras"
        meta_path = standard_dir / "class_names.json"
        import_meta_path = standard_dir / "import_metadata.json"

        # Checkpoint and metadata must both exist at standardized locations
        if not (checkpoint_path.exists() and checkpoint_path.is_file() and checkpoint_path.stat().st_size > 0):
            return None, None
        if not (meta_path.exists() and meta_path.is_file() and meta_path.stat().st_size > 0):
            return None, None

        # Verify import_metadata.json and checksum
        if not (import_meta_path.exists() and import_meta_path.is_file() and import_meta_path.stat().st_size > 0):
            logger.warning("Checkpoint in %s has no import_metadata.json; refusing unverified model", standard_dir)
            return None, None

        try:
            import_info = json.loads(import_meta_path.read_text(encoding="utf-8-sig"))
            if not isinstance(import_info, dict):
                logger.warning("Invalid import_metadata.json in %s", standard_dir)
                return None, None
            if import_info.get("model_name") != model_key:
                logger.warning("Import metadata model mismatch: %s != %s", import_info.get("model_name"), model_key)
                return None, None

            # Explicit approval required - no defaults, reject UNKNOWN or missing
            if "inference_eligible" not in import_info or import_info["inference_eligible"] is not True:
                logger.warning("Model in %s is not explicitly inference_eligible=True (got %s)", standard_dir, import_info.get("inference_eligible"))
                return None, None
            if "release_status" not in import_info or import_info["release_status"] not in ["READY", "APPROVED", "RELEASED"]:
                logger.warning("Model in %s does not have an approved release_status (got %s)", standard_dir, import_info.get("release_status"))
                return None, None

            expected_sha = import_info.get("checkpoint_sha256")
            if not expected_sha:
                logger.warning("No checkpoint_sha256 in import_metadata.json for %s", model_key)
                return None, None

            actual_sha = _compute_sha256(checkpoint_path)
            if actual_sha != expected_sha:
                logger.warning("Checkpoint checksum mismatch for %s: expected %s, got %s", checkpoint_path, expected_sha, actual_sha)
                return None, None
        except Exception as exc:
            logger.warning("Failed to verify import_metadata.json for %s: %s", model_key, exc)
            return None, None

        # Fail-closed metadata validation
        is_valid_meta, msg, _ = self.validate_model_metadata(meta_path, model_key)
        if not is_valid_meta:
            logger.warning("Metadata validation failed for %s: %s", meta_path, msg)
            return None, None

        return checkpoint_path, meta_path

    def is_model_ready(self, model_key: str) -> Tuple_Ready_Status:
        """Check whether the model weights, metadata, and predictor are ready.

        Args:
            model_key: Either 'cnn' or 'mobilenetv2'.

        Returns:
            Tuple of (is_ready: bool, reason_message: str, details: dict)
        """
        if model_key not in AVAILABLE_MODELS:
            return (
                False,
                f"Mô hình '{model_key}' không tồn tại trong danh mục hệ thống.",
                {"valid_models": list(AVAILABLE_MODELS.keys())},
            )

        model_info = AVAILABLE_MODELS[model_key]
        weights_path, meta_path = self.resolve_model_paths(model_key)
        module_ready = self._probe_predictor_module()

        expected_weights_dir = MODELS_DIR / model_key
        expected_weights_file = expected_weights_dir / f"{model_key}.keras"
        expected_meta_file = expected_weights_dir / "class_names.json"

        # Case 1: Weights or metadata missing / unverified
        if weights_path is None or meta_path is None:
            return (
                False,
                (
                    f"Mô hình {model_info['display_name']} chưa sẵn sàng: "
                    f"Chưa có checkpoint chuẩn hóa đã qua importer và xác minh checksum tại '{expected_weights_file}'."
                ),
                {
                    "weights_exist": False,
                    "expected_weights": str(expected_weights_file),
                    "metadata_exist": False,
                    "expected_metadata": str(expected_meta_file),
                    "module_ready": module_ready,
                    "status": "NOT_READY",
                },
            )

        # Case 2: Predictor module missing
        if not module_ready:
            return (
                False,
                (
                    "Đã tìm thấy tệp trọng số chuẩn hóa và metadata, nhưng module suy luận "
                    "'src/inference/predictor.py' chưa khả dụng hoặc gặp lỗi khởi tạo."
                ),
                {
                    "weights_exist": True,
                    "weights_path": str(weights_path),
                    "metadata_exist": True,
                    "metadata_path": str(meta_path),
                    "metadata_valid": True,
                    "module_ready": False,
                    "status": "NOT_READY",
                },
            )

        # Success case: Checkpoint & metadata verified
        meta_valid, meta_msg, meta_details = self.validate_model_metadata(meta_path, model_key)
        return (
            True,
            f"Mô hình {model_info['display_name']} đã sẵn sàng suy luận.",
            {
                "weights_exist": True,
                "weights_path": str(weights_path),
                "metadata_exist": True,
                "metadata_path": str(meta_path),
                "metadata_valid": True,
                "class_count": len(meta_details.get("class_names", [])),
                "preprocessing": meta_details.get("preprocessing", model_info["preprocessing"]),
                "module_ready": True,
                "status": "READY",
            },
        )

    def predict(
        self,
        image: Image.Image,
        model_name: str,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Perform leaf disease inference following docs/ML_INTERFACE.md contract.

        Args:
            image: PIL Image object in RGB mode.
            model_name: Model identifier ('cnn' or 'mobilenetv2').
            top_k: Number of highest confidence predictions to return.

        Returns:
            Dict matching ML_INTERFACE.md specification.
        """
        # Validate model selection
        if model_name not in AVAILABLE_MODELS:
            return {
                "status": "error",
                "error_type": "INPUT_INVALID",
                "label": None,
                "confidence": None,
                "top_k": [],
                "model_name": model_name,
                "message": f"Mô hình '{model_name}' không hợp lệ.",
                "details": {"available_models": list(AVAILABLE_MODELS.keys())},
            }

        # Check readiness
        is_ready, reason, details = self.is_model_ready(model_name)
        if not is_ready:
            return {
                "status": "error",
                "error_type": "MODEL_NOT_READY",
                "label": None,
                "confidence": None,
                "top_k": [],
                "model_name": model_name,
                "message": reason,
                "details": details,
            }

        # Model is ready: execute dynamic prediction through Codex module
        try:
            weights_path, meta_path = self.resolve_model_paths(model_name)
            model_dir = str(weights_path.parent) if weights_path else None

            # Codex's predictor supports keyword arg model_dir
            raw_result = self.predictor_module.predict(
                image=image,
                model_name=model_name,
                top_k=top_k,
                model_dir=model_dir,
            )

            if not isinstance(raw_result, dict):
                return {
                    "status": "error",
                    "error_type": "PREDICTION_FAILED",
                    "label": None,
                    "confidence": None,
                    "top_k": [],
                    "model_name": model_name,
                    "message": "Kết quả từ predictor không đúng định dạng từ điển JSON-compatible.",
                    "details": {"returned_type": str(type(raw_result))},
                }

            # Normalize status
            status = raw_result.get("status", "error")
            if status != "ok":
                return {
                    "status": "error",
                    "error_type": "PREDICTION_FAILED",
                    "label": None,
                    "confidence": None,
                    "top_k": [],
                    "model_name": model_name,
                    "message": raw_result.get("message", "Lỗi xảy ra trong quá trình suy luận mô hình."),
                    "details": raw_result,
                }

            raw_top_k = raw_result.get("top_k", [])
            formatted_top_k: List[Dict[str, Any]] = []
            for item in raw_top_k[:top_k]:
                if isinstance(item, dict) and "label" in item and "confidence" in item:
                    formatted_top_k.append({
                        "label": str(item["label"]),
                        "confidence": float(item["confidence"]),
                    })

            return {
                "status": "ok",
                "label": raw_result.get("label"),
                "confidence": float(raw_result.get("confidence", 0.0)) if raw_result.get("confidence") is not None else None,
                "top_k": formatted_top_k,
                "model_name": model_name,
                "message": raw_result.get("message", "Chẩn đoán thành công."),
                "details": raw_result.get("details", {}),
            }

        except Exception as exc:
            logger.exception("Error during inference execution: %s", exc)
            return {
                "status": "error",
                "error_type": "PREDICTION_FAILED",
                "label": None,
                "confidence": None,
                "top_k": [],
                "model_name": model_name,
                "message": f"Ngoại lệ khi thực thi suy luận: {str(exc)}",
                "details": {"exception_class": exc.__class__.__name__},
            }


# Global singleton adapter instance for frontend usage
adapter = InferenceAdapter()
