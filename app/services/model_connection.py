"""Connect a model run to the dataset identity it was trained against."""

import json
from pathlib import Path

from app.config import PROJECT_ROOT
from src.inference.artifacts import validate_run_directory


RUNS_DIR = PROJECT_ROOT / "artifacts" / "runs"
DATASET_CONTRACT = PROJECT_ROOT / "artifacts" / "kaggle_bridge" / "sprint10_inputs" / "dataset_contract.json"
KAGGLE_PREVIEW_ROOT = PROJECT_ROOT / "artifacts" / "runs" / "kaggle_tomato_corn_preview"
SUBSET_CONTRACT = PROJECT_ROOT / "datasets" / "splits" / "tomato_corn_14" / "dataset_contract.json"


def connect_model_to_dataset(model_key: str) -> dict:
    """Validate model metadata against the matching staging dataset contract."""
    if model_key not in {"cnn", "mobilenetv2"}:
        return {"status": "error", "message": f"Unknown model: {model_key}"}

    preview_dir = KAGGLE_PREVIEW_ROOT / model_key
    preview_weights = preview_dir / f"{model_key}.keras"
    preview_metadata = preview_dir / "class_names.json"
    if preview_weights.is_file() and preview_metadata.is_file() and SUBSET_CONTRACT.is_file():
        try:
            metadata = json.loads(preview_metadata.read_text(encoding="utf-8"))
            contract = json.loads(SUBSET_CONTRACT.read_text(encoding="utf-8"))
            if (metadata.get("class_names") == contract.get("class_names")
                    and metadata.get("dataset_fingerprint") == contract.get("dataset_fingerprint")):
                return {
                    "status": "connected", "model_key": model_key,
                    "model_dir": str(preview_dir), "preliminary": True,
                    "class_count": len(metadata["class_names"]),
                    "dataset_version": metadata["dataset_version"],
                    "dataset_fingerprint": metadata["dataset_fingerprint"],
                    "manifest_hash": metadata["manifest_hash"],
                    "warning": "Preview inference only: Kaggle validation run is not release-eligible.",
                }
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    run_dir = RUNS_DIR / f"{model_key}-prelim-5ep"
    try:
        artifact = validate_run_directory(run_dir, expected_model=model_key, allow_preliminary=True)
        contract = json.loads(DATASET_CONTRACT.read_text(encoding="utf-8"))
        metadata = artifact["metadata"]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"status": "error", "message": str(exc)}

    for field in ("dataset_version", "dataset_fingerprint", "manifest_hash"):
        if metadata.get(field) != contract.get(field):
            return {"status": "error", "message": f"Dataset/model mismatch in {field}"}
    if metadata.get("class_names") != contract.get("class_names"):
        return {"status": "error", "message": "Dataset/model class mapping mismatch"}

    return {
        "status": "connected",
        "model_key": model_key,
        "model_dir": str(run_dir),
        "preliminary": True,
        "class_count": len(metadata["class_names"]),
        "dataset_version": metadata["dataset_version"],
        "dataset_fingerprint": metadata["dataset_fingerprint"],
        "manifest_hash": metadata["manifest_hash"],
        "warning": "Preview inference only: this run is REVIEW_REQUIRED and not release-eligible.",
    }
