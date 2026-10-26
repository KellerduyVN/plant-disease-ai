import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

from src.data.contract import validate_manifest, write_dataset_contract
from scripts.validate_dataset import validate_dataset


def _tree(tmp_path, class_names):
    root = tmp_path / "color"
    for index, name in enumerate(class_names):
        folder = root / name
        folder.mkdir(parents=True)
        for sample in range(3):
            Image.new("RGB", (8, 8), (index % 256, (index * 3 + sample) % 256,
                                       (index * 7 + sample * 17) % 256)).save(folder / f"sample_{sample}.png")
    return root


def _write_mapping(path, names):
    path.write_text(json.dumps({"class_names": names,
                                "class_to_index": {name: i for i, name in enumerate(names)}}), encoding="utf-8")


def test_missing_dataset_reports_pending_without_split(tmp_path):
    result = validate_dataset(tmp_path / "missing" / "color", expected_classes=38,
                              manifest_path=tmp_path / "manifest.csv", contract_path=tmp_path / "contract.json",
                              class_names_path=tmp_path / "class_names.json", logger=None)
    assert result["status"] == "MANIFEST_PENDING_DATASET"
    assert any("DATASET_ROOT_MISSING" in item for item in result["errors"])


def test_color_tree_with_no_shared_manifest_stays_pending(tmp_path):
    names = [f"class_{i:02d}" for i in range(38)]
    root = _tree(tmp_path, names)
    class_file = tmp_path / "class_names.json"
    _write_mapping(class_file, names)
    result = validate_dataset(root, expected_classes=38, manifest_path=tmp_path / "manifest.csv",
                              contract_path=tmp_path / "contract.json", class_names_path=class_file, logger=None)
    assert result["class_count"] == 38
    assert result["status"] == "MANIFEST_PENDING_DATASET"


def test_valid_shared_manifest_and_contract_are_ready(tmp_path):
    names = [f"class_{i:02d}" for i in range(38)]
    root = _tree(tmp_path, names)
    out = tmp_path / "splits"
    out.mkdir()
    class_file = out / "class_names.json"
    _write_mapping(class_file, names)
    manifest = out / "manifest.csv"
    rows = []
    for index, name in enumerate(names):
        for sample, split in enumerate(("train", "validation", "test")):
            path = root / name / f"sample_{sample}.png"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append({"path": f"{name}/sample_{sample}.png", "label": name, "class_index": index,
                         "split": split, "sha256": digest, "group_id": f"group-{index}-{sample}"})
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "label", "class_index", "split", "sha256", "group_id"])
        writer.writeheader()
        writer.writerows(rows)
    validated = validate_manifest(manifest, root, verify_files=True)
    contract_path = write_dataset_contract(out, validated)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["release_status"] = "READY"  # explicit human-approval fixture
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    result = validate_dataset(root, expected_classes=38, manifest_path=manifest,
                              contract_path=out / "dataset_contract.json", class_names_path=class_file, logger=None)
    assert result["status"] == "READY"
    assert result["manifest_hash"] == validated["manifest_hash"]

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract.pop("release_status")
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    unapproved = validate_dataset(root, expected_classes=38, manifest_path=manifest,
                                  contract_path=contract_path, class_names_path=class_file, logger=None)
    assert unapproved["status"] == "NOT_READY"
    assert any("DATASET_RELEASE_PENDING" in item for item in unapproved["errors"])
    contract["release_status"] = "READY"
    contract_path.write_text(json.dumps(contract), encoding="utf-8")

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    audit_path = out / "quarantine_audit.json"
    audit_path.write_text('{"review":"pending"}', encoding="utf-8")
    contract["release_status"] = "REVIEW_REQUIRED"
    contract["quarantine_audit_sha256"] = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    pending = validate_dataset(root, expected_classes=38, manifest_path=manifest,
                               contract_path=contract_path, class_names_path=class_file, logger=None)
    assert pending["status"] == "NOT_READY"
    assert any("DATASET_RELEASE_PENDING" in item for item in pending["errors"])

    audit_path.write_text('{"review":"changed"}', encoding="utf-8")
    mismatched = validate_dataset(root, expected_classes=38, manifest_path=manifest,
                                  contract_path=contract_path, class_names_path=class_file, logger=None)
    assert mismatched["status"] == "NOT_READY"
    assert any("QUARANTINE_AUDIT_HASH_MISMATCH" in item for item in mismatched["errors"])


def test_rejects_class_names_order_that_differs_from_manifest(tmp_path):
    names = [f"class_{i:02d}" for i in range(38)]
    root = _tree(tmp_path, names)
    out = tmp_path / "splits"
    out.mkdir()
    class_file = out / "class_names.json"
    manifest = out / "manifest.csv"
    rows = []
    for index, name in enumerate(names):
        for sample, split in enumerate(("train", "validation", "test")):
            path = root / name / f"sample_{sample}.png"
            rows.append({"path": f"{name}/sample_{sample}.png", "label": name, "class_index": index,
                         "split": split, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "group_id": f"group-{index}-{sample}"})
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "label", "class_index", "split", "sha256", "group_id"])
        writer.writeheader()
        writer.writerows(rows)
    validated = validate_manifest(manifest, root, verify_files=True)
    write_dataset_contract(out, validated)
    _write_mapping(class_file, list(reversed(names)))
    result = validate_dataset(root, expected_classes=38, manifest_path=manifest,
                              contract_path=out / "dataset_contract.json", class_names_path=class_file, logger=None)
    assert result["status"] == "NOT_READY"
    assert any("shared_class_names.json" in error for error in result["errors"])


def test_near_duplicate_audit_digest_is_enforced(tmp_path):
    names = ["class_a"]
    root = _tree(tmp_path, names)
    out = tmp_path / "splits"
    out.mkdir()
    class_file = out / "class_names.json"
    _write_mapping(class_file, names)
    manifest = out / "manifest.csv"
    rows = []
    for sample, split in enumerate(("train", "validation", "test")):
        image = root / "class_a" / f"sample_{sample}.png"
        rows.append({"path": f"class_a/sample_{sample}.png", "label": "class_a", "class_index": 0,
                     "split": split, "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                     "group_id": f"g{sample}"})
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "label", "class_index", "split", "sha256", "group_id"])
        writer.writeheader(); writer.writerows(rows)
    validation = validate_manifest(manifest, root)
    contract_path = write_dataset_contract(out, validation)
    audit_path = out / "near_duplicate_audit.json"
    audit_path.write_text(json.dumps({"status": "reviewed"}), encoding="utf-8")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["release_status"] = "READY"
    contract["near_duplicate_audit_sha256"] = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    accepted = validate_dataset(root, expected_classes=1, manifest_path=manifest,
                                contract_path=contract_path, class_names_path=class_file, logger=None)
    assert accepted["status"] == "READY"
    audit_path.write_text(json.dumps({"status": "tampered"}), encoding="utf-8")
    rejected = validate_dataset(root, expected_classes=1, manifest_path=manifest,
                                contract_path=contract_path, class_names_path=class_file, logger=None)
    assert rejected["status"] == "NOT_READY"
    assert any("NEAR_DUPLICATE_AUDIT_HASH_MISMATCH" in error for error in rejected["errors"])
