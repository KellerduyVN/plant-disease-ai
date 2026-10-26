import csv
import hashlib
import json
from pathlib import Path

import pytest

from scripts.package_preliminary_artifacts import FILES, package_artifacts
from src.data.contract import dataset_fingerprint, manifest_fingerprint


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_inputs(root):
    root.mkdir()
    names = [f"class_{i:02d}" for i in range(38)]
    mapping = {name: i for i, name in enumerate(names)}
    rows = [{"path": f"{name}/leaf.jpg", "label": name, "class_index": str(index),
             "split": "train", "sha256": hashlib.sha256(name.encode()).hexdigest(),
             "group_id": f"group-{index}"} for name, index in mapping.items()]
    manifest = root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    quarantine = {
        "exact_conflicts": [], "near_pair_quarantine": [], "verified_near_pairs": [],
        "quarantined_samples": [], "near_duplicate_review": {},
        "summary": {
            "exact_conflicting_groups": 0, "near_candidate_pairs": 0,
            "near_verified_pairs": 0, "near_rejected_pairs": 0, "near_uncertain_pairs": 0,
            "near_verified_sha_edges": 0, "near_conflicting_label_pairs": 0,
            "near_cross_split_pairs_quarantined": 0, "quarantined_sample_count": 0,
            "retained_sample_count": len(rows),
        },
    }
    qpath = root / "quarantine_audit.json"
    qpath.write_text(json.dumps(quarantine), encoding="utf-8")
    near = {"dataset_fingerprint": dataset_fingerprint(rows), "status": "REVIEW_REQUIRED"}
    npath = root / "near_duplicate_audit.json"
    npath.write_text(json.dumps(near), encoding="utf-8")
    fingerprint = dataset_fingerprint(rows)
    uncertain = {"cache_status": "hit", "recomputed_from_cache": True,
                 "uncertain_pairs_complete": True, "source_samples_exhaustive": True,
                 "dataset_fingerprint": fingerprint, "status": "REVIEW_REQUIRED",
                 "counts": {"uncertain": 1580},
                 "samples": {"uncertain_same_label": [{}] * 1477,
                             "uncertain_cross_label": [{}] * 103}}
    uncertain_path = root / "all_uncertain.json"
    uncertain_path.write_text(json.dumps(uncertain), encoding="utf-8")
    contract = {
        "contract_version": "1.3", "release_status": "REVIEW_REQUIRED",
        "class_names": names, "class_to_index": mapping, "class_count": 38,
        "manifest_sample_count": len(rows), "manifest_hash": manifest_fingerprint(rows),
        "dataset_fingerprint": fingerprint,
        "split_counts": {"train": len(rows), "validation": 0, "test": 0},
        "integrity_scan": {"dataset_fingerprint": fingerprint},
        "quarantine_audit_sha256": _sha(qpath), "near_duplicate_audit_sha256": _sha(npath),
    }
    (root / "dataset_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    return uncertain_path, qpath


def test_package_contains_only_real_validated_preliminary_metadata(tmp_path):
    manifest_dir = tmp_path / "source"
    uncertain, _ = _write_inputs(manifest_dir)
    output = package_artifacts(manifest_dir, uncertain, tmp_path / "package")
    assert {path.name for path in output.iterdir()} == set(FILES) | {"all_uncertain.json"}


def test_package_refuses_missing_or_changed_quarantine_sidecar(tmp_path):
    manifest_dir = tmp_path / "source"
    uncertain, quarantine = _write_inputs(manifest_dir)
    quarantine.unlink()
    with pytest.raises(FileNotFoundError, match="quarantine_audit.json"):
        package_artifacts(manifest_dir, uncertain, tmp_path / "missing-output")
    assert not (tmp_path / "missing-output").exists()

    _, quarantine = _write_inputs(tmp_path / "other")
    quarantine.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="CHECKSUM_MISMATCH"):
        package_artifacts(tmp_path / "other", tmp_path / "other/all_uncertain.json", tmp_path / "changed-output")


def test_package_refuses_bad_schema_even_when_contract_digest_matches(tmp_path):
    manifest_dir = tmp_path / "source"
    uncertain, quarantine = _write_inputs(manifest_dir)
    quarantine.write_text(json.dumps({"summary": {}}), encoding="utf-8")
    contract_path = manifest_dir / "dataset_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["quarantine_audit_sha256"] = _sha(quarantine)
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    with pytest.raises(ValueError, match="SCHEMA_INVALID"):
        package_artifacts(manifest_dir, uncertain, tmp_path / "bad-schema-output")
    assert not (tmp_path / "bad-schema-output").exists()
