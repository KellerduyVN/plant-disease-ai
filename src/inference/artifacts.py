"""Validate completed training-run artifacts before exposing them to inference."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

SUPPORTED_MODELS = {"cnn", "mobilenetv2"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_run_directory(run_dir, *, expected_model=None, allow_preliminary=False,
                           expected_classes=38):
    run_dir = Path(run_dir)
    required_files = ("config.json", "class_names.json", "history.csv", "SHA256SUMS.txt")
    missing = [name for name in required_files if not (run_dir / name).is_file()]
    if missing:
        raise ValueError(f"RUN_ARTIFACTS_MISSING: {', '.join(missing)}")
    try:
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8-sig"))
        metadata = json.loads((run_dir / "class_names.json").read_text(encoding="utf-8-sig"))
        with (run_dir / "history.csv").open("r", newline="", encoding="utf-8-sig") as stream:
            history = list(csv.DictReader(stream))
    except (OSError, json.JSONDecodeError, csv.Error) as exc:
        raise ValueError(f"RUN_ARTIFACTS_INVALID: {exc}") from exc
    model = metadata.get("model_name")
    if model not in SUPPORTED_MODELS or (expected_model and model != expected_model):
        raise ValueError("RUN_MODEL_MISMATCH")
    if config.get("model_name", model) != model:
        raise ValueError("RUN_MODEL_METADATA_MISMATCH")
    state = config.get("status")
    preliminary = config.get("experiment_mode") == "preliminary_experiment"
    if preliminary:
        if not allow_preliminary:
            raise ValueError("PRELIMINARY_RUN_REQUIRES_EXPLICIT_ALLOW")
        if state != "PRELIMINARY_COMPLETED" or metadata.get("release_status") != "REVIEW_REQUIRED":
            raise ValueError("PRELIMINARY_RUN_NOT_COMPLETED")
        if metadata.get("inference_eligible") is not False:
            raise ValueError("PRELIMINARY_METADATA_STATE_INVALID")
        metrics_path = run_dir / "preliminary_metrics.json"
        if not metrics_path.is_file():
            raise ValueError("PRELIMINARY_METRICS_MISSING")
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("PRELIMINARY_METRICS_INVALID") from exc
        if not isinstance(metrics, dict):
            raise ValueError("PRELIMINARY_METRICS_SCHEMA_INVALID")
        if metrics.get("evaluation_scope") != "train_validation_only":
            raise ValueError("PRELIMINARY_METRICS_SCOPE_INVALID")
    else:
        if state != "COMPLETED":
            raise ValueError("TRAINING_RUN_NOT_COMPLETED")
        release_status = metadata.get("release_status")
        if not isinstance(release_status, str) or release_status not in {"READY", "APPROVED", "RELEASED"}:
            if release_status is None:
                raise ValueError("RELEASE_STATUS_MISSING")
            raise ValueError("RELEASE_STATUS_INVALID")
        if type(metadata.get("inference_eligible")) is not bool:
            raise ValueError("INFERENCE_ELIGIBLE_MISSING_OR_INVALID")
        if metadata["inference_eligible"] is not True:
            raise ValueError("INFERENCE_NOT_ELIGIBLE")
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.is_file():
            raise ValueError("TRAINING_METRICS_MISSING")
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("TRAINING_METRICS_INVALID") from exc
        test_metrics = metrics.get("test") if isinstance(metrics, dict) else None
        test_classification = metrics.get("test_classification") if isinstance(metrics, dict) else None
        if (not isinstance(test_metrics, dict) or not isinstance(test_classification, dict) or not all(
                isinstance(test_metrics.get(key), (int, float)) for key in ("loss", "accuracy"))):
            raise ValueError("TRAINING_METRICS_SCHEMA_INVALID")
    names = metadata.get("class_names")
    if not isinstance(names, list) or len(names) != expected_classes or len(set(names)) != expected_classes:
        raise ValueError(f"CLASS_COUNT_MISMATCH: expected {expected_classes}")
    expected_mapping = {name: index for index, name in enumerate(names)}
    if metadata.get("class_to_index") != expected_mapping:
        raise ValueError("CLASS_MAPPING_MISMATCH")
    expected_preprocessing = {"cnn": "cnn_0_1", "mobilenetv2": "mobilenetv2_minus1_1"}[model]
    if metadata.get("preprocessing") != expected_preprocessing:
        raise ValueError("PREPROCESSING_METADATA_INVALID")
    if list(metadata.get("input_shape", [])) != [224, 224, 3]:
        raise ValueError("INPUT_SHAPE_METADATA_INVALID")
    if not history or not {"loss", "val_loss", "accuracy", "val_accuracy"}.issubset(history[0]):
        raise ValueError("TRAINING_HISTORY_INVALID")
    model_path = run_dir / f"{model}.keras"
    best_path = run_dir / "best_model.keras"
    if not model_path.is_file() or model_path.stat().st_size == 0 or not best_path.is_file() or best_path.stat().st_size == 0:
        raise ValueError("MODEL_CHECKPOINT_MISSING")
    checksum_lines = (run_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for checkpoint in (model_path, best_path):
        expected_line = f"{sha256_file(checkpoint)}  {checkpoint.name}"
        if expected_line not in checksum_lines:
            raise ValueError(f"MODEL_CHECKSUM_MISMATCH: {checkpoint.name}")
    return {"run_dir": run_dir, "model_name": model, "model_path": model_path,
            "metadata": metadata, "config": config, "metrics": metrics,
            "preliminary": preliminary, "history_rows": len(history)}
