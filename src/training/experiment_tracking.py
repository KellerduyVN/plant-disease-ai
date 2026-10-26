"""Small, local-only helpers for isolated training run artifacts."""
from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path


def make_run_id(model_name, now=None, unique=None):
    timestamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    suffix = unique or uuid.uuid4().hex[:8]
    return f"{model_name}-{timestamp}-{suffix}"


def require_plotting_dependency():
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Matplotlib is required to save real training plots; install the pinned project dependencies before training.") from exc


def reserve_run_dir(base_dir, run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("run_id may contain only letters, digits, dot, underscore, and hyphen")
    run_dir = (Path(base_dir) / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True,
                              text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def make_run_config(*, model_name, run_id, config, config_path, seed, batch_size, epochs,
                    device, gpu_details, tensorflow_version, validation):
    safe_config = {key: value for key, value in config.items()
                   if key not in {"dataset_root", "manifest", "output_dir"}}
    return {
        "model_name": model_name,
        "run_id": run_id,
        "model_config": safe_config,
        "optimizer": "Adam",
        "learning_rate": float(config["training"]["learning_rate"]),
        "batch_size": int(batch_size),
        "epochs_requested": int(epochs),
        "seed": int(seed),
        "device": device,
        "gpu_devices": gpu_details,
        "tensorflow_version": tensorflow_version,
        "python_version": __import__("platform").python_version(),
        "git_commit": _git_commit(),
        "config_file": Path(config_path).name,
        "dataset_version": f"pv-{validation['dataset_fingerprint'][:16]}",
        "dataset_fingerprint": validation["dataset_fingerprint"],
        "manifest_hash": validation["manifest_hash"],
        "class_names": validation["class_names"],
        "class_to_index": validation["class_to_index"],
        "checkpoint_selection": {"monitor": "val_accuracy", "mode": "max"},
    }


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def copy_resume_history(source_dir, run_dir):
    source_dir, run_dir = Path(source_dir), Path(run_dir)
    candidates = (source_dir / "history.csv", source_dir / "training_history.csv")
    source = next((path for path in candidates if path.is_file()), None)
    if source:
        shutil.copy2(source, run_dir / "history.csv")


def publish_compat_history(run_dir):
    """Preserve the existing UI artifact name while history.csv is canonical."""
    source = Path(run_dir) / "history.csv"
    if source.is_file():
        shutil.copy2(source, Path(run_dir) / "training_history.csv")


def fine_tune_candidate_is_better(base_validation, fine_validation):
    """Choose checkpoints using validation accuracy only; test metrics are excluded."""
    if "accuracy" not in base_validation or "accuracy" not in fine_validation:
        raise ValueError("Validation results must contain accuracy")
    return float(fine_validation["accuracy"]) > float(base_validation["accuracy"])


def write_training_curves(history_path, output_path):
    rows = list(csv.DictReader(Path(history_path).open("r", newline="", encoding="utf-8")))
    if not rows:
        raise ValueError("Cannot plot empty training history")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [int(row["epoch"]) + 1 for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, key, title in ((axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")):
        if not all(row.get(key) not in (None, "") and row.get(f"val_{key}") not in (None, "")
                   for row in rows):
            plt.close(figure)
            raise ValueError(f"History does not contain train/validation {key}")
        axis.plot(epochs, [float(row[key]) for row in rows], label="train")
        axis.plot(epochs, [float(row[f"val_{key}"]) for row in rows], label="validation")
        axis.set(title=title, xlabel="Epoch")
        axis.legend()
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def write_confusion_matrix(class_names, matrix, output_path):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.asarray(matrix, dtype=np.int64)
    if values.shape != (len(class_names), len(class_names)):
        raise ValueError("Confusion matrix shape does not match class_names")
    figure_size = max(10, min(24, len(class_names) * 0.48))
    figure, axis = plt.subplots(figsize=(figure_size, figure_size))
    image = axis.imshow(values, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(xticks=np.arange(len(class_names)), yticks=np.arange(len(class_names)),
             xticklabels=class_names, yticklabels=class_names,
             xlabel="Predicted label", ylabel="True label")
    plt.setp(axis.get_xticklabels(), rotation=90, ha="center", fontsize=7)
    plt.setp(axis.get_yticklabels(), fontsize=7)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
