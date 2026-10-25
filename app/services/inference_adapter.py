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

        Args:
            meta_path: Path to companion class_names.json.
            model_key: Expected model ('cnn' or 'mobilenetv2').

        Returns:
            Tuple of (is_valid: bool, error_message: str, parsed_payload: dict).
        """
        if meta_path is None or not meta_path.exists() or not meta_path.is_file():
            return False, f"Tệp metadata '{meta_path}' không tồn tại hoặc không phải là tệp.", {}

        try:
            content = meta_path.read_text(encoding="utf-8").strip()
            if not content:
                return False, f"Tệp metadata '{meta_path.name}' rỗng (0 bytes).", {}
            payload = json.loads(content)
        except Exception as exc:
            return False, f"Tệp metadata '{meta_path.name}' bị hỏng (corrupted JSON): {exc}", {}

        if isinstance(payload, list):
            payload = {"class_names": payload}
        if not isinstance(payload, dict):
            return False, "Metadata phải là đối tượng JSON hoặc danh sách nhãn.", {}

        names = payload.get("class_names")
        if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names):
            return False, "Trường 'class_names' trong metadata phải là danh sách chuỗi không rỗng.", {}
        if len(set(names)) != len(names):
            return False, "Trường 'class_names' trong metadata chứa nhãn trùng lặp.", {}

        expected_prep = AVAILABLE_MODELS.get(model_key, {}).get("preprocessing")
        found_prep = payload.get("preprocessing")
        if found_prep and expected_prep and found_prep != expected_prep:
            return False, (
                f"Tiền xử lý không tương thích: Mô hình '{model_key}' yêu cầu '{expected_prep}' "
                f"nhưng metadata khai báo '{found_prep}'."
            ), payload

        shape = payload.get("input_shape", [224, 224, 3])
        if list(shape) != [224, 224, 3]:
            return False, f"Kích thước đầu vào {shape} không khớp với chuẩn [224, 224, 3].", payload

        declared_model = payload.get("model_name")
        if declared_model and declared_model != model_key:
            return False, (
                f"Xung đột định danh mô hình: Metadata ghi nhận '{declared_model}' "
                f"nhưng đang kiểm tra cho '{model_key}'."
            ), payload

        mapping = payload.get("class_to_index")
        if mapping is not None and isinstance(mapping, dict):
            expected_map = {name: i for i, name in enumerate(names)}
            if mapping != expected_map:
                return False, "Ánh xạ 'class_to_index' không khớp với thứ tự 'class_names'.", payload

        return True, "Metadata hợp lệ.", payload

    def resolve_model_paths(self, model_key: str) -> Tuple[Optional[Path], Optional[Path]]:
        """Resolve the location of model weights and companion metadata.

        Searches in priority order:
        1. Canonical deployed models: artifacts/models/{model_key}/{model_key}.keras & class_names.json
        2. Direct models root: artifacts/models/{model_key}.keras or {model_key}_best.keras
        3. Training runs: latest valid run in artifacts/runs/ matching {model_key}*
        4. Companion metadata: class_names.json in model/run dir, artifacts/models/, or configs/

        Returns:
            Tuple of (weights_path or None, metadata_path or None)
        """
        if model_key not in AVAILABLE_MODELS:
            return None, None

        model_info = AVAILABLE_MODELS[model_key]

        # Weights candidates in priority order (deployed models)
        weights_candidates = [
            MODELS_DIR / model_key / f"{model_key}.keras",
            MODELS_DIR / model_key / model_info["weights_file"],
            MODELS_DIR / f"{model_key}.keras",
            MODELS_DIR / model_info["weights_file"],
            MODELS_DIR / model_info["fallback_weights_file"],
        ]

        found_weights: Optional[Path] = None
        for p in weights_candidates:
            if p.exists() and p.is_file() and p.stat().st_size > 0:
                found_weights = p
                break

        # Metadata candidates in priority order
        meta_candidates = [
            MODELS_DIR / model_key / "class_names.json",
            MODELS_DIR / "class_names.json",
            CONFIGS_DIR / "class_names.json",
        ]

        found_meta: Optional[Path] = None
        for m in meta_candidates:
            if m.exists() and m.is_file() and m.stat().st_size > 0:
                is_valid, _, _ = self.validate_model_metadata(m, model_key)
                if is_valid:
                    found_meta = m
                    break

        # If not found in canonical deployment directory or metadata invalid, check latest valid run in artifacts/runs/
        if (found_weights is None or found_meta is None) and RUNS_DIR.exists() and RUNS_DIR.is_dir():
            try:
                candidate_runs = []
                for entry in RUNS_DIR.iterdir():
                    if entry.is_dir() and (entry.name.startswith(model_key) or model_key in entry.name):
                        candidate_runs.append(entry)
                # Sort runs by modification time descending (newest run first)
                candidate_runs.sort(key=lambda d: d.stat().st_mtime, reverse=True)

                for run_dir in candidate_runs:
                    run_weights = run_dir / f"{model_key}.keras"
                    if not (run_weights.exists() and run_weights.is_file() and run_weights.stat().st_size > 0):
                        run_weights = run_dir / "best.keras"
                    run_meta = run_dir / "class_names.json"

                    if run_weights.exists() and run_weights.is_file() and run_weights.stat().st_size > 0:
                        # Verify metadata validity before accepting this candidate run
                        if run_meta.exists() and run_meta.is_file() and run_meta.stat().st_size > 0:
                            is_valid_meta, _, _ = self.validate_model_metadata(run_meta, model_key)
                            if is_valid_meta:
                                found_weights = run_weights
                                found_meta = run_meta
                                break
                            else:
                                logger.debug("Skipping run %s: invalid metadata", run_dir)
            except Exception as scan_err:
                logger.debug("Error scanning RUNS_DIR: %s", scan_err)

        return found_weights, found_meta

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

        # Case 1: Weights missing
        if weights_path is None:
            return (
                False,
                (
                    f"Mô hình {model_info['display_name']} chưa sẵn sàng: "
                    f"Chưa tìm thấy tệp trọng số tại '{expected_weights_file}' hoặc '{MODELS_DIR / model_info['weights_file']}'."
                ),
                {
                    "weights_exist": False,
                    "expected_weights": str(expected_weights_file),
                    "metadata_exist": meta_path is not None,
                    "module_ready": module_ready,
                },
            )

        # Case 2: Metadata missing
        if meta_path is None:
            return (
                False,
                (
                    f"Mô hình {model_info['display_name']} thiếu tệp metadata: "
                    f"Cần tệp 'class_names.json' tại '{expected_meta_file}' để ánh xạ nhãn dự đoán."
                ),
                {
                    "weights_exist": True,
                    "weights_path": str(weights_path),
                    "metadata_exist": False,
                    "expected_metadata": str(expected_meta_file),
                    "module_ready": module_ready,
                },
            )

        # Case 3: Metadata invalid or incompatible
        meta_valid, meta_msg, meta_details = self.validate_model_metadata(meta_path, model_key)
        if not meta_valid:
            return (
                False,
                f"Mô hình {model_info['display_name']} có metadata không hợp lệ: {meta_msg}",
                {
                    "weights_exist": True,
                    "weights_path": str(weights_path),
                    "metadata_exist": True,
                    "metadata_path": str(meta_path),
                    "metadata_valid": False,
                    "metadata_error": meta_msg,
                    "module_ready": module_ready,
                },
            )

        # Case 4: Predictor module missing
        if not module_ready:
            return (
                False,
                (
                    "Đã tìm thấy tệp trọng số và metadata, nhưng module suy luận "
                    "'src/inference/predictor.py' chưa khả dụng hoặc gặp lỗi khởi tạo."
                ),
                {
                    "weights_exist": True,
                    "weights_path": str(weights_path),
                    "metadata_exist": True,
                    "metadata_path": str(meta_path),
                    "metadata_valid": True,
                    "module_ready": False,
                },
            )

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
