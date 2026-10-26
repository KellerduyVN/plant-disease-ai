"""Build a real-metrics-only comparison table from completed preliminary runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("cnn", "mobilenetv2")
FIELDS = ("model", "status", "run_id", "epochs", "train_samples", "validation_samples",
          "validation_loss", "validation_accuracy", "macro_precision", "macro_recall", "macro_f1",
          "parameter_count", "checkpoint_size_bytes", "training_seconds", "seed",
          "tensorflow_version", "gpu_devices", "dataset_fingerprint")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_run(run_dir: Path, expected_model: str):
    config_path = run_dir / "config.json"
    metadata_path = run_dir / "class_names.json"
    metrics_path = run_dir / "preliminary_metrics.json"
    checkpoint = run_dir / f"{expected_model}.keras"
    history = run_dir / "history.csv"
    sums = run_dir / "SHA256SUMS.txt"
    best_checkpoint = run_dir / "best_model.keras"
    if not all(p.is_file() for p in (config_path, metadata_path, metrics_path, checkpoint, best_checkpoint, history, sums)):
        return None
    if checkpoint.stat().st_size <= 0 or best_checkpoint.stat().st_size <= 0:
        return None
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
    if (config.get("status") != "PRELIMINARY_COMPLETED"
            or config.get("experiment_mode") != "preliminary_experiment"
            or config.get("smoke_scope")):
        return None
    if metadata.get("model_name") != expected_model or metadata.get("inference_eligible") is not False:
        return None
    if metrics.get("evaluation_scope") != "train_validation_only":
        return None
    if len(metadata.get("class_names", [])) != 38:
        return None
    expected_mapping = {name: index for index, name in enumerate(metadata["class_names"])}
    if metadata.get("class_to_index") != expected_mapping:
        return None
    checksum_lines = set(sums.read_text(encoding="utf-8").splitlines())
    expected_sums = {
        f"{_sha256(checkpoint)}  {checkpoint.name}",
        f"{_sha256(best_checkpoint)}  {best_checkpoint.name}",
    }
    if not expected_sums.issubset(checksum_lines):
        return None
    required = ("validation_loss", "validation_accuracy", "validation_macro_precision",
                "validation_macro_recall", "validation_macro_f1", "parameter_count",
                "checkpoint_size_bytes", "training_seconds", "train_samples_used",
                "validation_samples_used")
    if any(metrics.get(key) is None for key in required):
        return None
    return {
        "model": expected_model,
        "status": "MEASURED_VALIDATION_ONLY",
        "run_id": config.get("run_id", run_dir.name),
        "epochs": config.get("epochs_completed", "N/A"),
        "train_samples": metrics["train_samples_used"],
        "validation_samples": metrics["validation_samples_used"],
        "validation_loss": metrics["validation_loss"],
        "validation_accuracy": metrics["validation_accuracy"],
        "macro_precision": metrics["validation_macro_precision"],
        "macro_recall": metrics["validation_macro_recall"],
        "macro_f1": metrics["validation_macro_f1"],
        "parameter_count": metrics["parameter_count"],
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "training_seconds": metrics["training_seconds"],
        "seed": config.get("seed", "N/A"),
        "tensorflow_version": config.get("tensorflow_version", "N/A"),
        "gpu_devices": json.dumps(config.get("gpu_devices", []), ensure_ascii=False),
        "dataset_fingerprint": config.get("dataset_fingerprint", "N/A"),
        "_run_dir": str(run_dir),
        "_modified": run_dir.stat().st_mtime,
    }


def collect_comparison(runs_dir: Path):
    candidates = {model: [] for model in MODELS}
    if runs_dir.is_dir():
        for run_dir in runs_dir.iterdir():
            if not run_dir.is_dir():
                continue
            for model in MODELS:
                row = _read_run(run_dir, model)
                if row:
                    candidates[model].append(row)
    rows = []
    for model in MODELS:
        if candidates[model]:
            rows.append(max(candidates[model], key=lambda row: row["_modified"]))
        else:
            rows.append({field: (model if field == "model" else "NOT_RUN" if field == "status" else "N/A")
                         for field in FIELDS})
    return rows


def write_comparison(rows, csv_path: Path, markdown_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    visible = ("model", "status", "epochs", "train_samples", "validation_samples",
               "validation_loss", "validation_accuracy", "macro_precision", "macro_recall",
               "macro_f1", "parameter_count", "checkpoint_size_bytes", "training_seconds")
    lines = ["# Preliminary model comparison", "",
             "Validation-only metrics. Validation was used for checkpoint selection; these values are not final test metrics. `N/A` means no verified completed run artifact was found.", "",
             "| " + " | ".join(visible) + " |", "|" + "|".join(["---"] * len(visible)) + "|"]
    for row in rows:
        values = []
        for key in visible:
            value = row.get(key, "N/A")
            if isinstance(value, float):
                value = f"{value:.5f}"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    lines += ["", "Reproducibility metadata (seed, TensorFlow version, GPU and dataset fingerprint) is in the accompanying CSV.", ""]
    markdown_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "artifacts" / "runs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "metrics")
    args = parser.parse_args(argv)
    rows = collect_comparison(args.runs_dir)
    csv_path = args.output_dir / "preliminary_model_comparison.csv"
    md_path = args.output_dir / "preliminary_model_comparison.md"
    write_comparison(rows, csv_path, md_path)
    print(f"Comparison CSV: {csv_path}")
    print(f"Comparison Markdown: {md_path}")
    print(json.dumps([{key: row[key] for key in ("model", "status", "validation_accuracy", "macro_f1")}
                      for row in rows], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
