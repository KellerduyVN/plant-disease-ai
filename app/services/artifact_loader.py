"""Artifact and metrics loader for Plant Disease Detection AI.

Safely discovers, parses, validates, and sanitizes experimental artifacts:
- Dataset summary JSON and class distribution CSV from EDA.
- Evaluation metrics JSON and comparison summaries.
- Evaluation figures (confusion matrices, training curves, EDA plots).
- System readiness states.

Strictly adheres to:
- Ethical AI: NEVER mocks or fabricates synthetic metrics.
- Resilience: Gracefully handles missing files, malformed schemas, corrupted
  files, and evolving data structures without crashing.
"""

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from app.config import (
    AVAILABLE_MODELS,
    CLASS_NAMES_FILE,
    CONFIGS_DIR,
    EDA_DATA_DIR,
    FIGURES_DIR,
    KAGGLE_DATA_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    RUNS_DIR,
    SPLITS_CLASS_NAMES_FILE,
    SPLITS_DIR,
)

logger = logging.getLogger(__name__)


def load_json_file(file_path: Path) -> Optional[Any]:
    """Safely load and parse a JSON file with integrity validation.

    Args:
        file_path: Path to the JSON file.

    Returns:
        Parsed JSON object or None if file is missing, empty, or corrupted.
    """
    if not file_path.exists():
        return None
    try:
        content = file_path.read_text(encoding="utf-8").strip()
        if not content:
            return None
        return json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        logger.warning("Failed to parse JSON file %s: %s", file_path, exc)
        return None


def get_class_names() -> Optional[List[str]]:
    """Load and validate class label mappings.

    Searches in:
    1. configs/class_names.json
    2. datasets/processed/eda/class_names.json
    3. artifacts/models/cnn/class_names.json
    4. artifacts/models/mobilenetv2/class_names.json

    Returns:
        List of non-empty class names, or None if not found/invalid.
    """
    candidate_paths = [
        SPLITS_CLASS_NAMES_FILE,
        KAGGLE_DATA_DIR / "dataset_summary.json",
        CLASS_NAMES_FILE,
        EDA_DATA_DIR / "class_names.json",
        MODELS_DIR / "cnn" / "class_names.json",
        MODELS_DIR / "mobilenetv2" / "class_names.json",
    ]

    for path in candidate_paths:
        data = load_json_file(path)
        if data is None:
            continue

        names: List[str] = []
        if isinstance(data, list):
            names = [str(item).strip() for item in data if str(item).strip()]
        elif isinstance(data, dict):
            if "class_names" in data and isinstance(data["class_names"], list):
                names = [str(x).strip() for x in data["class_names"] if str(x).strip()]
            elif "classes" in data and isinstance(data["classes"], list):
                names = [str(x).strip() for x in data["classes"] if str(x).strip()]
            else:
                # Could be numeric mapping {"0": "Tomato___healthy", ...}
                try:
                    sorted_keys = sorted(data.keys(), key=lambda k: int(k))
                    names = [str(data[k]).strip() for k in sorted_keys if str(data[k]).strip()]
                except ValueError:
                    names = [str(v).strip() for v in data.values() if str(v).strip()]

        if names and len(names) > 0:
            return names

    return None


def get_dataset_summary() -> Optional[Dict[str, Any]]:
    """Load and validate dataset summary from EDA outputs.

    Searches in:
    - datasets/processed/eda/dataset_summary.json
    - artifacts/metrics/dataset_summary.json
    - artifacts/metrics/eda_summary.json
    - artifacts/metrics/data_summary.json

    Returns:
        Sanitized dict with validated schema or None if unavailable/corrupt.
    """
    candidate_paths = [
        KAGGLE_DATA_DIR / "dataset_summary.json",
        EDA_DATA_DIR / "dataset_summary.json",
        METRICS_DIR / "dataset_summary.json",
        METRICS_DIR / "eda_summary.json",
        METRICS_DIR / "data_summary.json",
    ]

    raw_data: Optional[Dict[str, Any]] = None
    source_path: Optional[Path] = None

    for path in candidate_paths:
        data = load_json_file(path)
        if isinstance(data, dict):
            raw_data = data
            source_path = path
            break

    if raw_data is None:
        return None

    # Sanitize and validate schema
    sanitized: Dict[str, Any] = {
        "source_file": str(source_path),
        "total_images": None,
        "num_classes": None,
        "splits": {},
        "class_distribution": {},
        "corrupted_images": 0,
        "near_duplicate_groups": 0,
    }

    # Total images
    raw_total = raw_data.get("total_images") or raw_data.get("total") or raw_data.get("num_images")
    if raw_total is not None:
        try:
            val = int(raw_total)
            if val >= 0:
                sanitized["total_images"] = val
        except (ValueError, TypeError):
            pass

    # Number of classes
    raw_classes = raw_data.get("num_classes") or raw_data.get("classes_count") or raw_data.get("total_classes")
    if raw_classes is not None:
        try:
            val = int(raw_classes)
            if val >= 0:
                sanitized["num_classes"] = val
        except (ValueError, TypeError):
            pass

    # Splits breakdown
    raw_splits = raw_data.get("splits")
    if isinstance(raw_splits, dict):
        sanitized_splits = {}
        for k in ["train", "val", "validation", "test"]:
            if k in raw_splits:
                try:
                    std_key = "val" if k == "validation" else k
                    sanitized_splits[std_key] = int(raw_splits[k])
                except (ValueError, TypeError):
                    pass
        sanitized["splits"] = sanitized_splits

    # Class distribution dict
    raw_dist = raw_data.get("class_distribution") or raw_data.get("distribution") or raw_data.get("class_counts")
    if isinstance(raw_dist, dict):
        sanitized_dist = {}
        for k, v in raw_dist.items():
            try:
                sanitized_dist[str(k)] = int(v)
            except (ValueError, TypeError):
                pass
        sanitized["class_distribution"] = sanitized_dist
        if sanitized["num_classes"] is None and len(sanitized_dist) > 0:
            sanitized["num_classes"] = len(sanitized_dist)

    # Additional metadata if present
    if "corrupted_images" in raw_data:
        try:
            sanitized["corrupted_images"] = int(raw_data["corrupted_images"])
        except (ValueError, TypeError):
            pass

    if "near_duplicate_groups" in raw_data:
        try:
            sanitized["near_duplicate_groups"] = int(raw_data["near_duplicate_groups"])
        except (ValueError, TypeError):
            pass

    return sanitized


def get_class_distribution_csv() -> Optional[Dict[str, int]]:
    """Load class distribution data from CSV export.

    Searches in:
    - datasets/processed/eda/class_distribution.csv
    - artifacts/metrics/class_distribution.csv

    Returns:
        Dict mapping class_name -> sample_count, or None if unavailable/invalid.
    """
    candidate_paths = [
        KAGGLE_DATA_DIR / "class_distribution.csv",
        EDA_DATA_DIR / "class_distribution.csv",
        METRICS_DIR / "class_distribution.csv",
    ]

    for path in candidate_paths:
        if not path.exists() or path.stat().st_size == 0:
            continue
        try:
            content = path.read_text(encoding="utf-8").strip()
            if not content:
                continue

            lines = content.splitlines()
            if not lines:
                continue

            reader = csv.reader(lines)
            rows = list(reader)
            if not rows:
                continue

            # Determine column positions
            header = [c.strip().lower() for c in rows[0]]
            has_header = any(h in ["class", "class_name", "label", "count", "samples", "total"] for h in header)

            class_idx = 0
            count_idx = 1

            start_row = 0
            if has_header:
                start_row = 1
                for i, col in enumerate(header):
                    if col in ["class", "class_name", "label", "category"]:
                        class_idx = i
                    elif col in ["count", "samples", "num_samples", "images", "total", "num_images"]:
                        count_idx = i

            distribution: Dict[str, int] = {}
            for r in rows[start_row:]:
                if len(r) <= max(class_idx, count_idx):
                    continue
                cls_name = r[class_idx].strip()
                count_str = r[count_idx].strip()
                if not cls_name or not count_str:
                    continue
                try:
                    count_val = int(count_str)
                    if count_val >= 0:
                        distribution[cls_name] = count_val
                except ValueError:
                    continue

            if distribution:
                return distribution

        except Exception as exc:
            logger.warning("Error reading class_distribution.csv at %s: %s", path, exc)

    return None


def get_model_metrics(model_key: str) -> Optional[Dict[str, Any]]:
    """Load and validate evaluation metrics for a specific model.

    Searches in:
    - artifacts/metrics/{model_key}_metrics.json
    - artifacts/metrics/{model_key}/metrics.json
    - artifacts/metrics/{model_key}_evaluation.json

    Returns:
        Validated metrics dict with normalized numeric fields, or None.
    """
    candidate_paths = [
        METRICS_DIR / f"{model_key}_metrics.json",
        METRICS_DIR / model_key / "metrics.json",
        METRICS_DIR / f"{model_key}_evaluation.json",
    ]

    raw_data: Optional[Dict[str, Any]] = None
    for path in candidate_paths:
        data = load_json_file(path)
        if isinstance(data, dict):
            raw_data = data
            break

    # If metrics not found in METRICS_DIR, check latest run in RUNS_DIR
    if raw_data is None and RUNS_DIR.exists() and RUNS_DIR.is_dir():
        try:
            candidate_runs = []
            for entry in RUNS_DIR.iterdir():
                if entry.is_dir() and (entry.name.startswith(model_key) or model_key in entry.name):
                    candidate_runs.append(entry)
            candidate_runs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
            for run_dir in candidate_runs:
                run_metrics = run_dir / "metrics.json"
                if run_metrics.exists() and run_metrics.is_file():
                    data = load_json_file(run_metrics)
                    if isinstance(data, dict):
                        raw_data = data
                        break
        except Exception as scan_err:
            logger.debug("Error scanning RUNS_DIR for metrics: %s", scan_err)

    if raw_data is None:
        return None

    # Flatten nested "test" dictionary if emitted by src.training.train
    if "test" in raw_data and isinstance(raw_data["test"], dict):
        for k, v in raw_data["test"].items():
            if k not in raw_data:
                raw_data[k] = v

    # Sanitize metrics
    sanitized: Dict[str, Any] = {
        "model_key": model_key,
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1_score": None,
        "latency_ms": None,
        "model_size_mb": None,
        "test_loss": None,
    }

    numeric_keys = {
        "accuracy": ["accuracy", "test_accuracy", "test_acc", "val_accuracy", "val_acc"],
        "precision": ["precision", "macro_precision", "test_precision"],
        "recall": ["recall", "macro_recall", "test_recall"],
        "f1_score": ["f1_score", "f1", "macro_f1", "macro_f1_score", "test_f1"],
        "latency_ms": ["latency_ms", "inference_latency_ms", "latency", "avg_latency_ms"],
        "model_size_mb": ["model_size_mb", "size_mb", "file_size_mb"],
        "test_loss": ["test_loss", "loss", "val_loss"],
    }

    for target_key, aliases in numeric_keys.items():
        for alias in aliases:
            if alias in raw_data and raw_data[alias] is not None:
                try:
                    val = float(raw_data[alias])
                    sanitized[target_key] = val
                    break
                except (ValueError, TypeError):
                    pass

    return sanitized


def get_comparison_summary() -> Optional[Dict[str, Any]]:
    """Load comparison summary across models or synthesize from individual metrics.

    Returns:
        Comparison summary dict or None if metrics are not yet available.
    """
    comp_file = METRICS_DIR / "comparison.json"
    data = load_json_file(comp_file)
    if isinstance(data, dict):
        return data

    cnn_metrics = get_model_metrics("cnn")
    mob_metrics = get_model_metrics("mobilenetv2")

    if cnn_metrics or mob_metrics:
        return {
            "source": "live_artifacts",
            "models": {
                "cnn": cnn_metrics,
                "mobilenetv2": mob_metrics,
            },
        }

    return None


def list_evaluation_figures() -> List[Dict[str, Any]]:
    """Scan artifacts/figures and datasets/processed/eda for figures.

    Returns:
        List of dicts containing name, path, category, and file size in KB.
    """
    directories_to_scan = [FIGURES_DIR, EDA_DATA_DIR]
    valid_extensions = {".png", ".jpg", ".jpeg", ".svg"}
    figures: List[Dict[str, Any]] = []

    for d in directories_to_scan:
        if not d.exists():
            continue
        for file_path in sorted(d.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in valid_extensions:
                # Discard 0-byte corrupted image files
                try:
                    size_bytes = file_path.stat().st_size
                    if size_bytes == 0:
                        continue
                except OSError:
                    continue

                file_name = file_path.name
                name_lower = file_name.lower()

                # Categorize figure
                if "confusion" in name_lower or "cm" in name_lower:
                    category = "confusion_matrix"
                elif "loss" in name_lower or "acc" in name_lower or "curve" in name_lower or "history" in name_lower:
                    category = "training_curves"
                elif "dist" in name_lower or "class" in name_lower:
                    category = "class_distribution"
                elif "sample" in name_lower or "eda" in name_lower:
                    category = "eda_samples"
                else:
                    category = "general"

                figures.append({
                    "name": file_name,
                    "path": str(file_path),
                    "category": category,
                    "size_kb": round(size_bytes / 1024, 1),
                })

    return figures


def check_system_readiness() -> Dict[str, Any]:
    """Check the real-world operational readiness of the repository.

    Evaluates:
    - Model weights presence (checking subfolders and direct weights).
    - Model metadata presence.
    - Inference module status.
    - EDA and dataset artifacts.
    - Figures and metrics.

    Returns:
        Dict describing real status of models and datasets.
    """
    readiness: Dict[str, Any] = {}

    for model_key, model_info in AVAILABLE_MODELS.items():
        from app.services.inference_adapter import adapter
        found_weights, found_meta = adapter.resolve_model_paths(model_key)

        readiness[model_key] = {
            "ready": found_weights is not None and found_meta is not None,
            "weights_exist": found_weights is not None,
            "weights_path": str(found_weights) if found_weights else None,
            "metadata_exist": found_meta is not None,
            "metadata_path": str(found_meta) if found_meta else None,
            "metrics_available": get_model_metrics(model_key) is not None,
        }

    # Classes and dataset
    classes = get_class_names()
    dataset_summary = get_dataset_summary()
    class_dist = get_class_distribution_csv()
    figures = list_evaluation_figures()

    readiness["classes"] = {
        "ready": classes is not None and len(classes) > 0,
        "count": len(classes) if classes else 0,
        "labels": classes or [],
    }
    readiness["dataset_summary_ready"] = dataset_summary is not None or class_dist is not None
    readiness["figures_count"] = len(figures)
    readiness["any_model_ready"] = any(readiness[k]["ready"] for k in AVAILABLE_MODELS)

    # Dataset contract & manifest readiness
    manifest_file = SPLITS_DIR / "manifest.csv"
    contract_file = SPLITS_DIR / "dataset_contract.json"
    splits_class_names = SPLITS_DIR / "class_names.json"

    if manifest_file.exists() and contract_file.exists():
        contract_status = "MANIFEST_READY"
    elif splits_class_names.exists():
        contract_status = "MANIFEST_PENDING_DATASET"
    else:
        contract_status = "PENDING_CODEX_CONTRACT"

    readiness["dataset_contract_status"] = contract_status
    readiness["manifest_ready"] = manifest_file.exists()

    return readiness
