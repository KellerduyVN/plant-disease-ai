import csv
import hashlib
import json
from pathlib import Path

import pytest

from scripts.summarize_experiments import collect_comparison, write_comparison
from src.inference.artifacts import validate_run_directory
from src.inference.streamlit_demo import discover_trained_runs


def _write_run(run_dir: Path, model="cnn"):
    run_dir.mkdir(parents=True)
    names = [f"class_{index:02d}" for index in range(38)]
    model_file = run_dir / f"{model}.keras"
    model_file.write_bytes(b"trained-checkpoint-fixture")
    best_file = run_dir / "best_model.keras"
    best_file.write_bytes(b"best-trained-checkpoint-fixture")
    config = {"status": "PRELIMINARY_COMPLETED", "experiment_mode": "preliminary_experiment",
              "run_id": run_dir.name, "seed": 42, "epochs_completed": 5,
              "tensorflow_version": "2.20.0", "gpu_devices": ["NVIDIA T4"],
              "dataset_fingerprint": "f" * 64, "manifest_hash": "a" * 64,
              "device": "/GPU:0"}
    metadata = {"model_name": model, "class_names": names,
                "class_to_index": {name: index for index, name in enumerate(names)},
                "preprocessing": "cnn_0_1" if model == "cnn" else "mobilenetv2_minus1_1",
                "input_shape": [224, 224, 3], "model_version": f"{model}-fixture",
                "dataset_version": "pv-fixture", "inference_eligible": False,
                "release_status": "REVIEW_REQUIRED"}
    metrics = {"evaluation_scope": "train_validation_only", "validation_loss": 0.4,
               "validation_accuracy": 0.9, "validation_macro_precision": 0.89,
               "validation_macro_recall": 0.88, "validation_macro_f1": 0.885,
               "parameter_count": 12345, "checkpoint_size_bytes": model_file.stat().st_size,
               "training_seconds": 60.0, "train_samples_used": 100,
               "validation_samples_used": 20, "excluded_uncertain": {}}
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "class_names.json").write_text(json.dumps(metadata), encoding="utf-8")
    (run_dir / "preliminary_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "loss", "accuracy", "val_loss", "val_accuracy"])
        writer.writeheader()
        writer.writerow({"epoch": 0, "loss": .8, "accuracy": .7, "val_loss": .5, "val_accuracy": .9})
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    best_digest = hashlib.sha256(best_file.read_bytes()).hexdigest()
    (run_dir / "SHA256SUMS.txt").write_text(
        f"{digest}  {model_file.name}\n{best_digest}  {best_file.name}\n", encoding="utf-8")


def test_preliminary_run_requires_explicit_opt_in_and_valid_mapping(tmp_path):
    run = tmp_path / "cnn-run"
    _write_run(run)
    with pytest.raises(ValueError, match="EXPLICIT_ALLOW"):
        validate_run_directory(run)
    artifact = validate_run_directory(run, expected_model="cnn", allow_preliminary=True)
    assert artifact["preliminary"] is True
    assert len(artifact["metadata"]["class_names"]) == 38
    assert discover_trained_runs(tmp_path)[0]["model"] == "cnn"


def test_run_validator_rejects_checkpoint_checksum_and_mapping_mismatch(tmp_path):
    run = tmp_path / "cnn-run"
    _write_run(run)
    sums = run / "SHA256SUMS.txt"
    sums.write_text("0" * 64 + "  cnn.keras\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CHECKSUM_MISMATCH"):
        validate_run_directory(run, allow_preliminary=True)
    _write_run(tmp_path / "bad-map")
    metadata_path = tmp_path / "bad-map" / "class_names.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["class_to_index"]["class_00"] = 1
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="CLASS_MAPPING_MISMATCH"):
        validate_run_directory(tmp_path / "bad-map", allow_preliminary=True)


def test_run_validator_checks_best_checkpoint_and_model_preprocessing(tmp_path):
    run = tmp_path / "bad-best"
    _write_run(run)
    (run / "best_model.keras").write_bytes(b"changed best model")
    with pytest.raises(ValueError, match="CHECKSUM_MISMATCH: best_model.keras"):
        validate_run_directory(run, allow_preliminary=True)

    run2 = tmp_path / "bad-preprocessing"
    _write_run(run2)
    path = run2 / "class_names.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["preprocessing"] = "mobilenetv2_minus1_1"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="PREPROCESSING_METADATA_INVALID"):
        validate_run_directory(run2, allow_preliminary=True)


@pytest.mark.parametrize("contents,expected", [
    (None, "TRAINING_METRICS_MISSING"),
    ("", "TRAINING_METRICS_INVALID"),
    ("[]", "TRAINING_METRICS_SCHEMA_INVALID"),
    ('{"test": {"accuracy": 0.5}}', "TRAINING_METRICS_SCHEMA_INVALID"),
])
def test_run_validator_rejects_missing_empty_and_malformed_metrics(tmp_path, contents, expected):
    run = tmp_path / "run"
    _write_run(run)
    config_path = run / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(status="COMPLETED", experiment_mode="canonical")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    metadata_path = run / "class_names.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["release_status"] = "READY"
    metadata["inference_eligible"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    metrics = run / "metrics.json"
    metrics.write_text(json.dumps({"test": {"loss": 1.0, "accuracy": 0.5},
                                  "test_classification": {}}), encoding="utf-8")
    if contents is None:
        metrics.unlink()
    else:
        metrics.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=expected):
        validate_run_directory(run)


def test_missing_model_run_is_reported_as_not_run(tmp_path):
    assert discover_trained_runs(tmp_path / "no-runs") == []
    assert collect_comparison(tmp_path / "no-runs")[0]["status"] == "NOT_RUN"


def test_smoke_checkpoint_is_not_an_inference_or_comparison_run(tmp_path):
    run = tmp_path / "smoke-run"
    _write_run(run)
    config_path = run / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(status="SMOKE_COMPLETED", smoke_scope="one batch")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="PRELIMINARY_RUN_NOT_COMPLETED"):
        validate_run_directory(run, allow_preliminary=True)
    assert discover_trained_runs(tmp_path) == []
    assert collect_comparison(tmp_path)[0]["status"] == "NOT_RUN"


def test_comparison_emits_na_until_completed_real_artifacts_exist(tmp_path):
    rows = collect_comparison(tmp_path / "empty")
    assert [row["status"] for row in rows] == ["NOT_RUN", "NOT_RUN"]
    assert all(row["validation_accuracy"] == "N/A" for row in rows)
    csv_out, md_out = tmp_path / "out" / "comparison.csv", tmp_path / "out" / "comparison.md"
    write_comparison(rows, csv_out, md_out)
    assert "N/A" in csv_out.read_text(encoding="utf-8")
    assert "not final test metrics" in md_out.read_text(encoding="utf-8")


def test_comparison_uses_only_complete_non_smoke_runs(tmp_path):
    _write_run(tmp_path / "runs" / "cnn-run", "cnn")
    _write_run(tmp_path / "runs" / "mobile-run", "mobilenetv2")
    rows = collect_comparison(tmp_path / "runs")
    assert [row["status"] for row in rows] == ["MEASURED_VALIDATION_ONLY", "MEASURED_VALIDATION_ONLY"]
    assert all(row["validation_accuracy"] == .9 for row in rows)
    config_path = tmp_path / "runs" / "cnn-run" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["smoke_scope"] = "one batch"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    rows = collect_comparison(tmp_path / "runs")
    assert rows[0]["status"] == "NOT_RUN"


def test_comparison_rejects_best_checkpoint_checksum_mismatch(tmp_path):
    run = tmp_path / "runs" / "cnn-run"
    _write_run(run)
    best_checkpoint = run / "best_model.keras"
    best_checkpoint.write_bytes(b"tampered best checkpoint")

    rows = collect_comparison(tmp_path / "runs")

    assert rows[0]["status"] == "NOT_RUN"
