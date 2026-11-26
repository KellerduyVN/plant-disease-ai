"""Compare CNN and MobileNetV2 on the deterministic Kaggle validation split."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = [
    "Corn/Cercospora_leaf_spot Gray_leaf_spot", "Corn/Common_rust_",
    "Corn/Northern_Leaf_Blight", "Corn/healthy", "Tomato/Bacterial_spot",
    "Tomato/Early_blight", "Tomato/Late_blight", "Tomato/Leaf_Mold",
    "Tomato/Septoria_leaf_spot", "Tomato/Spider_mites Two-spotted_spider_mite",
    "Tomato/Target_Spot", "Tomato/Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato/Tomato_mosaic_virus", "Tomato/healthy",
]


def validation_files(dataset_root: Path, val_split: float = 0.20) -> tuple[list[Path], np.ndarray]:
    paths: list[Path] = []
    labels: list[int] = []
    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = dataset_root.joinpath(*class_name.split("/"))
        files = sorted(p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS)
        cut = max(1, int(len(files) * (1 - val_split)))
        paths.extend(files[cut:])
        labels.extend([label] * len(files[cut:]))
    return paths, np.asarray(labels, dtype=np.int64)


def load_images(paths: list[Path], size: tuple[int, int] = (224, 224)) -> np.ndarray:
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB").resize(size), dtype=np.float32))
    return np.stack(images, axis=0)


def evaluate_model(model_path: Path, images: np.ndarray, labels: np.ndarray, name: str) -> dict:
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path, compile=False)
    started = time.perf_counter()
    probabilities = model.predict(images, batch_size=32, verbose=0)
    elapsed = time.perf_counter() - started
    predictions = probabilities.argmax(axis=1)
    report = classification_report(labels, predictions, labels=range(len(CLASS_NAMES)), target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    return {
        "model": name,
        "model_file": str(model_path),
        "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
        "sample_count": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(precision_score(labels, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(labels, predictions, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(labels, predictions, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        "inference_seconds": round(elapsed, 3),
        "inference_ms_per_image": round(elapsed * 1000 / len(labels), 3),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=range(len(CLASS_NAMES))).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/raw/tomato_corn"))
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/kaggle_bridge/kernel_output_v7/tomato_corn_14"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/evaluation/tomato_corn_14"))
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    paths, labels = validation_files(args.dataset_root)
    images = load_images(paths)
    results = [
        evaluate_model(args.artifact_root / "cnn_tomato_corn_14.keras", images, labels, "CNN"),
        evaluate_model(args.artifact_root / "mobilenetv2_tomato_corn_14.keras", images, labels, "MobileNetV2"),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "model_comparison.json").write_text(json.dumps({"scope": "preliminary_validation_only", "class_names": CLASS_NAMES, "results": results}, indent=2), encoding="utf-8")
    (args.output_dir / "model_comparison.csv").write_text(
        "model,accuracy,precision_macro,recall_macro,f1_macro,precision_weighted,recall_weighted,f1_weighted,model_size_mb,inference_ms_per_image\n"
        + "\n".join(",".join(str(item[key]) for key in ("model", "accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted", "recall_weighted", "f1_weighted", "model_size_mb", "inference_ms_per_image")) for item in results)
        + "\n", encoding="utf-8")
    for result in results:
        (args.output_dir / f"{result['model'].lower()}_classification_report.json").write_text(json.dumps(result["classification_report"], indent=2), encoding="utf-8")
        np.savetxt(args.output_dir / f"{result['model'].lower()}_confusion_matrix.csv", np.asarray(result["confusion_matrix"]), fmt="%d", delimiter=",")
    import matplotlib.pyplot as plt
    metric_names = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    x = np.arange(len(metric_names))
    width = 0.36
    fig, axis = plt.subplots(figsize=(10, 5.5))
    for index, result in enumerate(results):
        axis.bar(x + (index - 0.5) * width, [result[name] for name in metric_names], width, label=result["model"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Tomato/Corn 14-class preliminary validation comparison")
    axis.set_xticks(x, ["Accuracy", "Precision\n(macro)", "Recall\n(macro)", "F1\n(macro)"])
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "model_comparison_metrics.png", dpi=160)
    plt.close(fig)
    short_names = [name.split("/", 1)[1].replace("_", " ") for name in CLASS_NAMES]
    for result in results:
        matrix = np.asarray(result["confusion_matrix"])
        fig, axis = plt.subplots(figsize=(11, 9))
        image = axis.imshow(matrix, cmap="Greens")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        axis.set_title(f"{result['model']} confusion matrix")
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_xticks(range(len(short_names)), short_names, rotation=90, fontsize=7)
        axis.set_yticks(range(len(short_names)), short_names, fontsize=7)
        fig.tight_layout()
        fig.savefig(args.output_dir / f"{result['model'].lower()}_confusion_matrix.png", dpi=160)
        plt.close(fig)
    class_metric_names = ["f1-score", "precision", "recall"]
    x = np.arange(len(short_names))
    width = 0.34
    for metric in class_metric_names:
        fig, axis = plt.subplots(figsize=(13, 6))
        for index, result in enumerate(results):
            values = [result["classification_report"][name][metric] for name in CLASS_NAMES]
            axis.bar(x + (index - 0.5) * width, values, width, label=result["model"])
        axis.set_ylim(0, 1)
        axis.set_ylabel("Score")
        axis.set_title(f"Per-class {metric} comparison")
        axis.set_xticks(x, short_names, rotation=65, ha="right", fontsize=8)
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
        fig.tight_layout()
        fig.savefig(args.output_dir / f"per_class_{metric.replace('-', '_')}.png", dpi=160)
        plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 5))
    model_names = [result["model"] for result in results]
    axis.bar(model_names, [result["model_size_mb"] for result in results], color=["#6BAED6", "#238B45"])
    axis.set_ylabel("MB")
    axis.set_title("Model artifact size")
    for index, result in enumerate(results):
        axis.text(index, result["model_size_mb"], f"{result['model_size_mb']:.3f} MB", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(args.output_dir / "model_size_comparison.png", dpi=160)
    plt.close(fig)
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    fig, axis = plt.subplots(figsize=(13, 6))
    axis.bar(short_names, counts, color="#74C476")
    axis.set_title("Validation image distribution by class")
    axis.set_ylabel("Images")
    axis.tick_params(axis="x", rotation=65, labelsize=8)
    fig.tight_layout()
    fig.savefig(args.output_dir / "validation_class_distribution.png", dpi=160)
    plt.close(fig)
    print((args.output_dir / "model_comparison.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
