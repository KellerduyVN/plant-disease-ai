import hashlib
import json

import pytest

from scripts.import_model_artifact import import_run


def _write_completed_run(run_dir, model="cnn", *, preliminary=False):
    run_dir.mkdir(parents=True)
    names = [f"class_{index:02d}" for index in range(38)]
    model_file = run_dir / f"{model}.keras"
    best_file = run_dir / "best_model.keras"
    model_file.write_bytes(b"final checkpoint")
    best_file.write_bytes(b"validation-selected checkpoint")
    config = {"status": "COMPLETED", "experiment_mode": "canonical", "run_id": run_dir.name}
    metadata = {"model_name": model, "class_names": names,
                "class_to_index": {name: i for i, name in enumerate(names)},
                "preprocessing": "cnn_0_1" if model == "cnn" else "mobilenetv2_minus1_1",
                "input_shape": [224, 224, 3], "model_version": "fixture-1",
                "dataset_version": "fixture-dataset", "inference_eligible": True,
                "release_status": "READY"}
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "class_names.json").write_text(json.dumps(metadata), encoding="utf-8")
    (run_dir / "metrics.json").write_text(
        json.dumps({"test": {"accuracy": 0.1, "loss": 2.3}, "test_classification": {}}), encoding="utf-8")
    (run_dir / "history.csv").write_text("epoch,loss,val_loss,accuracy,val_accuracy\n0,1,1,.1,.1\n", encoding="utf-8")
    sums = []
    for path in (model_file, best_file):
        sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (run_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    if preliminary:
        config.update(status="PRELIMINARY_COMPLETED", experiment_mode="preliminary_experiment")
        metadata.update(inference_eligible=False, release_status="REVIEW_REQUIRED")
        (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (run_dir / "class_names.json").write_text(json.dumps(metadata), encoding="utf-8")
        (run_dir / "preliminary_metrics.json").write_text(
            json.dumps({"evaluation_scope": "train_validation_only"}), encoding="utf-8")


def test_import_copies_valid_best_checkpoint_and_mapping_without_overwrite(tmp_path):
    run = tmp_path / "run"
    _write_completed_run(run)
    dest = import_run(run, tmp_path / "models")
    assert (dest / "cnn.keras").read_bytes() == b"validation-selected checkpoint"
    imported = json.loads((dest / "class_names.json").read_text(encoding="utf-8"))
    assert len(imported["class_names"]) == 38
    assert imported["release_status"] == "READY"
    assert imported["inference_eligible"] is True
    info = json.loads((dest / "import_metadata.json").read_text(encoding="utf-8"))
    assert info["checkpoint_sha256"] == hashlib.sha256((dest / "cnn.keras").read_bytes()).hexdigest()
    assert info["release_status"] == imported["release_status"]
    assert info["inference_eligible"] is imported["inference_eligible"]
    with pytest.raises(FileExistsError, match="EXISTS"):
        import_run(run, tmp_path / "models")


def test_import_rejects_preliminary_and_modified_best_checkpoint(tmp_path):
    preliminary = tmp_path / "preliminary"
    _write_completed_run(preliminary, preliminary=True)
    with pytest.raises(ValueError, match="EXPLICIT_ALLOW"):
        import_run(preliminary, tmp_path / "models-preliminary")

    run = tmp_path / "bad"
    _write_completed_run(run)
    (run / "best_model.keras").write_bytes(b"modified")
    with pytest.raises(ValueError, match="CHECKSUM_MISMATCH: best_model.keras"):
        import_run(run, tmp_path / "models-bad")


@pytest.mark.parametrize("status", ["APPROVED", "RELEASED"])
def test_import_accepts_explicitly_released_statuses(tmp_path, status):
    run = tmp_path / f"run-{status.lower()}"
    _write_completed_run(run)
    metadata_path = run / "class_names.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["release_status"] = status
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    imported = import_run(run, tmp_path / "models")
    info = json.loads((imported / "import_metadata.json").read_text(encoding="utf-8"))
    assert info["release_status"] == status


@pytest.mark.parametrize("field,value,error", [
    ("release_status", None, "RELEASE_STATUS_MISSING"),
    ("release_status", "UNKNOWN", "RELEASE_STATUS_INVALID"),
    ("release_status", "REVIEW_REQUIRED", "RELEASE_STATUS_INVALID"),
    ("release_status", "READY ", "RELEASE_STATUS_INVALID"),
    ("inference_eligible", None, "INFERENCE_ELIGIBLE_MISSING_OR_INVALID"),
    ("inference_eligible", False, "INFERENCE_NOT_ELIGIBLE"),
    ("inference_eligible", "true", "INFERENCE_ELIGIBLE_MISSING_OR_INVALID"),
])
def test_import_fails_closed_before_creating_deployment_artifacts(tmp_path, field, value, error):
    run = tmp_path / "invalid-run"
    _write_completed_run(run)
    metadata_path = run / "class_names.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if value is None:
        metadata.pop(field, None)
    else:
        metadata[field] = value
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    models_dir = tmp_path / "deployment" / "models"
    with pytest.raises(ValueError, match=error):
        import_run(run, models_dir)
    assert not models_dir.exists()
