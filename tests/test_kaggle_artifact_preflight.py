"""Synthetic fixtures for Kaggle artifact preflight/reporting; no real dataset or metrics."""
import csv
import hashlib
import json
from pathlib import Path

from scripts.generate_progress_report import generate_report, render_markdown
from scripts.preflight_kaggle_bundle import preflight, sha256
from src.data.contract import validate_manifest


def _bundle(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    names = ["class_a", "class_b"]
    manifest = bundle / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "label", "class_index", "split", "sha256", "group_id"])
        writer.writeheader()
        index = 0
        for class_index, label in enumerate(names):
            for split in ("train", "validation", "test"):
                index += 1
                writer.writerow({"path": f"{label}/{split}.jpg", "label": label,
                                 "class_index": class_index, "split": split,
                                 "sha256": hashlib.sha256(f"fixture-{index}".encode()).hexdigest(),
                                 "group_id": f"group-{index}"})
    quarantine = {"summary": {"exact_conflicting_groups": 0, "near_candidate_pairs": 0,
                              "near_verified_pairs": 0, "near_rejected_pairs": 0,
                              "near_uncertain_pairs": 0, "quarantined_sample_count": 0,
                              "retained_sample_count": 6},
                  "quarantined_samples": [], "verified_near_pairs": []}
    deep_fingerprint = "d" * 64
    near = {"dataset_fingerprint": deep_fingerprint, "candidate_count": 0,
            "counts": {"candidates": 0, "verified": 0, "rejected": 0, "uncertain": 0},
            "verification": {}}
    (bundle / "quarantine_audit.json").write_text(json.dumps(quarantine), encoding="utf-8")
    (bundle / "near_duplicate_audit.json").write_text(json.dumps(near), encoding="utf-8")
    validation = validate_manifest(manifest, bundle, verify_files=False)
    split_class_counts = {split: {name: sum(row["label"] == name and row["split"] == split
                                                   for row in validation["rows"])
                                  for name in names if any(row["label"] == name and row["split"] == split
                                                           for row in validation["rows"])}
                          for split in ("train", "validation", "test")}
    contract = {"contract_version": "1.3", "dataset_version": f"pv-{validation['dataset_fingerprint'][:16]}",
                "dataset_fingerprint": validation["dataset_fingerprint"], "manifest_hash": validation["manifest_hash"],
                "class_names": names, "class_to_index": {n: i for i, n in enumerate(names)},
                "split_counts": validation["counts"], "manifest_sample_count": len(validation["rows"]),
                "split_class_counts": split_class_counts, "class_count": 2, "source_image_count": 6,
                "release_status": "REVIEW_REQUIRED",
                "integrity_scan": {"dataset_fingerprint": deep_fingerprint, "scanned_valid_images": 6,
                                   "corrupt_images": 0, "quarantined_images": 0,
                                   "near_duplicate_candidate_pairs": 0, "near_duplicate_verified_pairs": 0,
                                   "near_duplicate_rejected_pairs": 0, "near_duplicate_uncertain_pairs": 0},
                "quarantine_audit_sha256": sha256(bundle / "quarantine_audit.json"),
                "near_duplicate_audit_sha256": sha256(bundle / "near_duplicate_audit.json")}
    (bundle / "dataset_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    return bundle


def test_preflight_valid_bundle_integrity_does_not_approve_review_required(tmp_path):
    result = preflight(_bundle(tmp_path), expected_classes=2)
    assert result["status"] == "ORIGINAL_CONTRACT_MATCH"
    assert result["integrity"] == "ORIGINAL_CONTRACT_MATCH"
    assert result["training_readiness"] == "BLOCKED"
    assert result["contract_release_status"] == "REVIEW_REQUIRED"


def test_preflight_reports_missing_sidecar(tmp_path):
    bundle = _bundle(tmp_path)
    (bundle / "near_duplicate_audit.json").unlink()
    assert preflight(bundle, expected_classes=2)["status"] == "BUNDLE_MISSING_ARTIFACTS"


def test_preflight_rejects_sidecar_checksum_mismatch(tmp_path):
    bundle = _bundle(tmp_path)
    (bundle / "quarantine_audit.json").write_text('{"summary": {"changed": true}, "quarantined_samples": [], "verified_near_pairs": []}', encoding="utf-8")
    result = preflight(bundle, expected_classes=2)
    assert result["integrity"] == "MISMATCH"
    assert any("CONTRACT_CHECKSUM_MISMATCH" in error for error in result["errors"])


def test_preflight_detects_split_and_class_mapping_contract_mismatch(tmp_path):
    bundle = _bundle(tmp_path)
    manifest = bundle / "manifest.csv"
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    rows[0]["split"] = "test"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    contract_path = bundle / "dataset_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["class_to_index"] = {"class_a": 0}
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    result = preflight(bundle, expected_classes=2)
    assert result["integrity"] == "MISMATCH"
    assert "CONTRACT_MISMATCH: class_to_index" in result["errors"]
    assert "CONTRACT_MISMATCH: split_counts" in result["errors"]


def test_preflight_classifies_recreated_old_contract_mismatch(tmp_path):
    bundle = _bundle(tmp_path)
    (bundle / "near_duplicate_audit.json").write_text('{"counts": {}, "verification": {}, "dataset_fingerprint": "old"}', encoding="utf-8")
    result = preflight(bundle, expected_classes=2, recreated=True)
    assert result["status"] == "REGENERATED_CONTRACT_MISMATCH"


def test_preflight_distinguishes_deep_scan_fingerprint_from_retained_manifest_fingerprint(tmp_path):
    bundle = _bundle(tmp_path)
    result = preflight(bundle, expected_classes=2)
    assert result["status"] == "ORIGINAL_CONTRACT_MATCH"
    assert result["manifest"]["dataset_fingerprint"] != "d" * 64


def test_preflight_rejects_near_audit_deep_fingerprint_mismatch(tmp_path):
    bundle = _bundle(tmp_path)
    path = bundle / "near_duplicate_audit.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["dataset_fingerprint"] = "e" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")
    contract_path = bundle / "dataset_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["near_duplicate_audit_sha256"] = sha256(path)
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    result = preflight(bundle, expected_classes=2)
    assert any("near_duplicate_audit.json vs integrity_scan" in error for error in result["errors"])


def _write_preliminary_run(run):
    run.mkdir(parents=True)
    names = [f"class_{i:02}" for i in range(38)]
    model, best = run / "cnn.keras", run / "best_model.keras"
    model.write_bytes(b"synthetic-test-checkpoint")
    best.write_bytes(b"synthetic-test-best-checkpoint")
    (run / "config.json").write_text(json.dumps({"status": "PRELIMINARY_COMPLETED",
        "experiment_mode": "preliminary_experiment", "model_name": "cnn", "run_id": "fixture"}), encoding="utf-8")
    (run / "class_names.json").write_text(json.dumps({"model_name": "cnn", "class_names": names,
        "class_to_index": {name: i for i, name in enumerate(names)}, "preprocessing": "cnn_0_1",
        "input_shape": [224, 224, 3], "model_version": "synthetic", "dataset_version": "synthetic",
        "inference_eligible": False, "release_status": "REVIEW_REQUIRED"}), encoding="utf-8")
    (run / "preliminary_metrics.json").write_text(json.dumps({"evaluation_scope": "train_validation_only",
        "validation_accuracy": 0.73, "validation_loss": 0.9, "validation_macro_precision": 0.7,
        "validation_macro_recall": 0.71, "validation_macro_f1": 0.705, "training_seconds": 10}), encoding="utf-8")
    (run / "history.csv").write_text("epoch,loss,val_loss,accuracy,val_accuracy\n1,1,.9,.7,.73\n", encoding="utf-8")
    sums = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}" for path in (model, best)]
    (run / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")


def test_progress_report_keeps_preliminary_metrics_validation_only_and_missing_runs_not_run(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    _write_preliminary_run(runs / "cnn-run")
    data = generate_report(bundle_dir=tmp_path / "no-bundle", runs_dir=runs,
                           dataset_summary=tmp_path / "missing-summary.json")
    assert data["models"]["cnn"]["evaluation_scope"] == "train_validation_only"
    assert data["models"]["mobilenetv2"]["status"] == "NOT_RUN"
    report = render_markdown(data)
    assert "MEASURED_VALIDATION_ONLY" in report
    assert "Preliminary rows use train/validation only" in report
    assert "official_test" not in report.split("## Experiments", 1)[1].split("## Remaining", 1)[0]


def test_progress_report_does_not_accept_partial_run_without_checkpoint_or_metrics(tmp_path):
    runs = tmp_path / "runs"
    partial = runs / "cnn-partial"
    partial.mkdir(parents=True)
    (partial / "config.json").write_text('{"model_name": "cnn", "status": "COMPLETED"}', encoding="utf-8")
    data = generate_report(bundle_dir=tmp_path / "absent", runs_dir=runs,
                           dataset_summary=tmp_path / "absent-summary.json")
    assert data["models"]["cnn"]["status"] == "NOT_RUN"
    assert data["models"]["cnn"]["accuracy"] is None
