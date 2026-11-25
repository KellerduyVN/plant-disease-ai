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


def get_preliminary_comparison_csv() -> Optional[List[Dict[str, Any]]]:
    """Load preliminary model comparison records from artifacts/metrics/preliminary_model_comparison.csv.

    Returns:
        List of dicts or None if missing or empty.
    """
    csv_path = METRICS_DIR / "preliminary_model_comparison.csv"
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return None
    try:
        content = csv_path.read_text(encoding="utf-8").strip()
        if not content:
            return None
        reader = csv.DictReader(content.splitlines())
        rows = list(reader)
        return rows if rows else None
    except Exception as exc:
        logger.warning("Error reading preliminary_model_comparison.csv: %s", exc)
        return None


def get_model_metrics(model_key: str) -> Optional[Dict[str, Any]]:
    """Load and validate evaluation metrics for a specific model.

    Searches in:
    1. Official test metrics in artifacts/metrics/ and latest runs in artifacts/runs/
    2. Preliminary validation metrics in artifacts/runs/ (preliminary_metrics.json) or preliminary_model_comparison.csv

    Returns:
        Validated metrics dict with normalized numeric fields and evaluation_scope, or None.
    """
    candidate_paths = [
        METRICS_DIR / f"{model_key}_metrics.json",
        METRICS_DIR / model_key / "metrics.json",
        METRICS_DIR / f"{model_key}_evaluation.json",
    ]

    raw_data: Optional[Dict[str, Any]] = None
    is_preliminary = False

    for path in candidate_paths:
        data = load_json_file(path)
        if isinstance(data, dict):
            raw_data = data
            break

    # If official test metrics not found in METRICS_DIR, check latest run in RUNS_DIR
    if raw_data is None and RUNS_DIR.exists() and RUNS_DIR.is_dir():
        try:
            candidate_runs = []
            for entry in RUNS_DIR.iterdir():
                if entry.is_dir() and (entry.name.startswith(model_key) or model_key in entry.name):
                    candidate_runs.append(entry)
            candidate_runs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
            for run_dir in candidate_runs:
                # Check official test metrics first
                run_metrics = run_dir / "metrics.json"
                if run_metrics.exists() and run_metrics.is_file():
                    data = load_json_file(run_metrics)
                    if isinstance(data, dict):
                        raw_data = data
                        break
                # Check preliminary validation metrics next
                prelim_metrics = run_dir / "preliminary_metrics.json"
                if prelim_metrics.exists() and prelim_metrics.is_file():
                    data = load_json_file(prelim_metrics)
                    if isinstance(data, dict) and data.get("evaluation_scope") == "train_validation_only":
                        raw_data = data
                        is_preliminary = True
                        break
        except Exception as scan_err:
            logger.debug("Error scanning RUNS_DIR for metrics: %s", scan_err)

    # Check preliminary_model_comparison.csv if still None
    if raw_data is None:
        csv_rows = get_preliminary_comparison_csv()
        if csv_rows:
            for row in csv_rows:
                if row.get("model") == model_key and row.get("status") not in [None, "NOT_RUN", "N/A"]:
                    raw_data = row
                    is_preliminary = True
                    break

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
        "status": "MEASURED_VALIDATION_ONLY" if is_preliminary else "COMPLETED",
        "evaluation_scope": "train_validation_only" if is_preliminary else "official_test",
        "is_preliminary": is_preliminary,
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1_score": None,
        "latency_ms": None,
        "model_size_mb": None,
        "test_loss": None,
    }

    numeric_keys = {
        "accuracy": ["accuracy", "test_accuracy", "test_acc", "validation_accuracy", "val_accuracy", "val_acc"],
        "precision": ["precision", "macro_precision", "validation_macro_precision", "test_precision"],
        "recall": ["recall", "macro_recall", "validation_macro_recall", "test_recall"],
        "f1_score": ["f1_score", "f1", "macro_f1", "validation_macro_f1", "macro_f1_score", "test_f1"],
        "latency_ms": ["latency_ms", "inference_latency_ms", "latency", "avg_latency_ms"],
        "model_size_mb": ["model_size_mb", "size_mb", "file_size_mb", "checkpoint_size_bytes"],
        "test_loss": ["test_loss", "loss", "validation_loss", "val_loss"],
    }

    for target_key, aliases in numeric_keys.items():
        for alias in aliases:
            if alias in raw_data and raw_data[alias] not in [None, "N/A", "NOT_RUN", ""]:
                try:
                    val = float(raw_data[alias])
                    if target_key == "model_size_mb" and alias == "checkpoint_size_bytes":
                        val = round(val / (1024 * 1024), 2)
                    sanitized[target_key] = val
                    break
                except (ValueError, TypeError):
                    pass

    return sanitized


def get_model_evaluation_record(model_key: str) -> Dict[str, Any]:
    """Retrieve full evaluation record for UI display, guaranteeing explicit NOT_RUN representation.

    Returns dict with guaranteed fields:
    - model_key: str
    - status: 'OFFICIAL_TEST' | 'PRELIMINARY_VALIDATION_ONLY' | 'NOT_RUN'
    - evaluation_scope: 'official_test' | 'train_validation_only' | 'NOT_RUN'
    - is_preliminary: bool
    - accuracy: float | 'NOT_RUN'
    - test_loss: float | 'NOT_RUN'
    - precision: float | 'NOT_RUN'
    - recall: float | 'NOT_RUN'
    - f1_score: float | 'NOT_RUN'
    - latency_ms: float | 'NOT_RUN'
    - model_size_mb: float | 'NOT_RUN'
    """
    m = get_model_metrics(model_key)
    if m is not None:
        return m

    # Check preliminary_model_comparison.csv to get run metadata even if NOT_RUN
    csv_rows = get_preliminary_comparison_csv()
    status_val = "NOT_RUN"
    if csv_rows:
        for r in csv_rows:
            if r.get("model") == model_key:
                status_val = r.get("status", "NOT_RUN")
                break

    return {
        "model_key": model_key,
        "status": status_val,
        "evaluation_scope": "NOT_RUN",
        "is_preliminary": False,
        "accuracy": "NOT_RUN",
        "test_loss": "NOT_RUN",
        "precision": "NOT_RUN",
        "recall": "NOT_RUN",
        "f1_score": "NOT_RUN",
        "latency_ms": "NOT_RUN",
        "model_size_mb": "NOT_RUN",
        "epochs": "NOT_RUN",
    }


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

    csv_rows = get_preliminary_comparison_csv()
    if csv_rows:
        return {
            "source": "preliminary_csv",
            "rows": csv_rows,
        }

    return None


def _verify_figure_scope(run_dir: Optional[Path], file_name: str) -> Tuple[str, bool, str]:
    """Rigorously verify the evaluation scope of a figure artifact.

    DOES NOT infer official test scope solely from the file name.
    Only assigns OFFICIAL_TEST when verified by trusted companion metadata of the run.

    Returns:
        Tuple of (scope: str, is_preliminary: bool, tag_display: str)
        where scope is in ['OFFICIAL_TEST', 'PRELIMINARY_VALIDATION_ONLY', 'UNVERIFIED_SCOPE']
    """
    name_lower = file_name.lower()
    is_prelim_name = "val" in name_lower or "validation" in name_lower or "preliminary" in name_lower

    if run_dir is None or not run_dir.exists():
        # Standalone figure without verified run context -> UNVERIFIED_SCOPE
        return "UNVERIFIED_SCOPE", False, "Chưa xác minh phạm vi"

    config_file = run_dir / "config.json"
    metrics_file = run_dir / "metrics.json"
    prelim_metrics_file = run_dir / "preliminary_metrics.json"
    meta_file = run_dir / "class_names.json"

    config = load_json_file(config_file) if config_file.exists() else {}
    meta = load_json_file(meta_file) if meta_file.exists() else {}
    metrics = load_json_file(metrics_file) if metrics_file.exists() else {}

    # Check for preliminary indicators
    is_prelim_run = (
        prelim_metrics_file.exists()
        or (isinstance(config, dict) and config.get("experiment_mode") == "preliminary_experiment")
        or (isinstance(config, dict) and "PRELIMINARY" in str(config.get("status", "")))
        or (isinstance(meta, dict) and meta.get("release_status") == "REVIEW_REQUIRED")
        or (isinstance(meta, dict) and meta.get("inference_eligible") is False)
        or (isinstance(metrics, dict) and metrics.get("evaluation_scope") == "train_validation_only")
    )

    if is_prelim_run or is_prelim_name:
        return "PRELIMINARY_VALIDATION_ONLY", True, "Validation Sơ bộ"

    # Only assign OFFICIAL_TEST if run metadata, metrics, and contract explicitly confirm official test evaluation
    has_test_metrics = (
        isinstance(metrics, dict)
        and "test" in metrics
        and isinstance(metrics["test"], dict)
        and all(isinstance(metrics["test"].get(k), (int, float)) for k in ("loss", "accuracy"))
    )
    is_canonical_completed = (
        isinstance(config, dict)
        and config.get("status") == "COMPLETED"
        and config.get("experiment_mode") != "preliminary_experiment"
    )
    is_approved_metadata = (
        isinstance(meta, dict)
        and meta.get("release_status") in ["READY", "APPROVED", "RELEASED"]
        and meta.get("inference_eligible") is True
    )

    if has_test_metrics and is_canonical_completed and is_approved_metadata:
        return "OFFICIAL_TEST", False, "Test Chính thức"

    return "UNVERIFIED_SCOPE", False, "Chưa xác minh phạm vi"


def list_evaluation_figures() -> List[Dict[str, Any]]:
    """Scan artifacts/figures, datasets/processed/eda, and artifacts/runs/<run_id>/ for figures.

    Resilient discovery:
    - Scans canonical artifacts/figures/ and datasets/processed/eda/
    - Scans real training runs in artifacts/runs/<run_id>/ and artifacts/runs/<run_id>/figures/
    - Rigorously verifies evaluation scope via companion metadata (NEVER infers test scope from filename alone)
    - Strictly avoids synthetic or fake figures

    Returns:
        List of dicts containing name, path, category, file size in KB, and evaluation scope metadata.
    """
    valid_extensions = {".png", ".jpg", ".jpeg", ".svg"}
    figures: List[Dict[str, Any]] = []
    seen_paths = set()

    def _process_file(file_path: Path, run_dir: Optional[Path] = None, run_model: Optional[str] = None) -> None:
        resolved = str(file_path.resolve())
        if resolved in seen_paths:
            return
        try:
            size_bytes = file_path.stat().st_size
            if size_bytes == 0:
                return
        except OSError:
            return

        seen_paths.add(resolved)
        file_name = file_path.name
        name_lower = file_name.lower()
        from_run = run_dir.name if run_dir else None

        scope, is_prelim, tag = _verify_figure_scope(run_dir, file_name)

        # Determine categorization and title
        if "confusion" in name_lower or "cm" in name_lower:
            category = "confusion_matrix"
            prefix = f" [{run_model or from_run}]" if (run_model or from_run) else ""
            title = f"Ma trận nhầm lẫn{prefix} ({tag})"
        elif "loss" in name_lower or "acc" in name_lower or "curve" in name_lower or "history" in name_lower:
            category = "training_curves"
            prefix = f" [{run_model or from_run}]" if (run_model or from_run) else ""
            title = f"Đường cong huấn luyện{prefix} ({tag})"
        elif "dist" in name_lower or "class" in name_lower:
            category = "class_distribution"
            is_prelim = False
            scope = "eda"
            title = f"Phân bố lớp ({file_name})"
        elif "sample" in name_lower or "eda" in name_lower:
            category = "eda_samples"
            is_prelim = False
            scope = "eda"
            title = f"Ảnh mẫu dữ liệu ({file_name})"
        else:
            category = "general"
            title = file_name

        figures.append({
            "name": file_name,
            "path": resolved,
            "category": category,
            "size_kb": round(size_bytes / 1024, 1),
            "source": from_run or ("artifacts/figures" if FIGURES_DIR in file_path.parents else "datasets/eda"),
            "source_run": from_run,
            "is_preliminary": is_prelim,
            "evaluation_scope": scope,
            "tag_display": tag,
            "title": title,
        })

    # 1. Scan canonical directories (no run context -> UNVERIFIED_SCOPE)
    for d in [FIGURES_DIR, EDA_DATA_DIR]:
        if not d.exists() or not d.is_dir():
            continue
        for file_path in sorted(d.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in valid_extensions:
                _process_file(file_path, run_dir=None)

    # 2. Scan runs directories in artifacts/runs/<run_id>/
    if RUNS_DIR.exists() and RUNS_DIR.is_dir():
        for run_dir in sorted(RUNS_DIR.iterdir()):
            if not run_dir.is_dir():
                continue

            config = load_json_file(run_dir / "config.json") or {}
            run_model = config.get("model_name") if isinstance(config, dict) else None

            # Check direct files in run_dir
            for f in sorted(run_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in valid_extensions:
                    _process_file(f, run_dir=run_dir, run_model=run_model)

            # Check subfolder run_dir / "figures"
            run_figures_dir = run_dir / "figures"
            if run_figures_dir.exists() and run_figures_dir.is_dir():
                for f in sorted(run_figures_dir.iterdir()):
                    if f.is_file() and f.suffix.lower() in valid_extensions:
                        _process_file(f, run_dir=run_dir, run_model=run_model)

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
