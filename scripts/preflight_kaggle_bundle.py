"""Read-only integrity and training-readiness check for a Kaggle manifest bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.contract import validate_manifest, validate_verified_near_pairs

REQUIRED = ("manifest.csv", "dataset_contract.json", "quarantine_audit.json", "near_duplicate_audit.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preflight(bundle_dir, *, dataset_root=None, expected_classes=38, verify_image_hashes=False,
              recreated=False):
    bundle = Path(bundle_dir).expanduser().resolve()
    result = {"status": "PREFLIGHT_FAILED", "bundle": str(bundle), "integrity": "NOT_CHECKED",
              "training_readiness": "BLOCKED", "recreated_bundle": bool(recreated),
              "files": {}, "errors": [], "warnings": []}
    missing = [name for name in REQUIRED if not (bundle / name).is_file()]
    if missing:
        result["status"] = "BUNDLE_MISSING_ARTIFACTS"
        result["errors"].append("Required artifacts missing: " + ", ".join(missing))
        return result
    for name in REQUIRED:
        path = bundle / name
        if path.stat().st_size == 0:
            result["errors"].append(f"EMPTY_FILE: {name}")
        else:
            result["files"][name] = {"size_bytes": path.stat().st_size, "sha256": sha256(path)}
    if result["errors"]:
        return result
    try:
        contract = json.loads((bundle / "dataset_contract.json").read_text(encoding="utf-8-sig"))
        quarantine = json.loads((bundle / "quarantine_audit.json").read_text(encoding="utf-8-sig"))
        near_audit = json.loads((bundle / "near_duplicate_audit.json").read_text(encoding="utf-8-sig"))
        if not isinstance(contract, dict) or not isinstance(quarantine, dict) or not isinstance(near_audit, dict):
            raise ValueError("contract and audit sidecars must be JSON objects")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        result["errors"].append(f"JSON_SCHEMA_INVALID: {exc}")
        return result
    if (not isinstance(quarantine.get("summary"), dict)
            or not isinstance(quarantine.get("quarantined_samples"), list)
            or not isinstance(quarantine.get("verified_near_pairs"), list)):
        result["errors"].append("QUARANTINE_AUDIT_SCHEMA_INVALID")
    if not isinstance(near_audit.get("counts"), dict) or not isinstance(near_audit.get("verification"), dict):
        result["errors"].append("NEAR_DUPLICATE_AUDIT_SCHEMA_INVALID")
    if result["errors"]:
        return result

    digest_expectations = {
        "quarantine_audit.json": contract.get("quarantine_audit_sha256"),
        "near_duplicate_audit.json": contract.get("near_duplicate_audit_sha256"),
    }
    mismatch = []
    for name, expected in digest_expectations.items():
        if not isinstance(expected, str) or len(expected) != 64:
            result["errors"].append(f"CONTRACT_DIGEST_MISSING_OR_INVALID: {name}")
        elif result["files"][name]["sha256"] != expected.lower():
            mismatch.append(name)
    image_root = Path(dataset_root).expanduser().resolve() if dataset_root else bundle
    try:
        validation = validate_manifest(bundle / "manifest.csv", image_root,
                                       verify_files=dataset_root is not None,
                                       verify_hashes=verify_image_hashes)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result["errors"].append(f"MANIFEST_INVALID: {exc}")
        return result
    result["manifest"] = {"sample_count": len(validation["rows"]),
                          "class_count": len(validation["class_names"]),
                          "class_names": validation["class_names"],
                          "class_to_index": validation["class_to_index"],
                          "split_counts": validation["counts"],
                          "manifest_hash": validation["manifest_hash"],
                          "dataset_fingerprint": validation["dataset_fingerprint"],
                          "file_sha256": result["files"]["manifest.csv"]["sha256"]}
    split_class_counts = {split: dict(Counter(row["label"] for row in validation["rows"]
                                               if row["split"] == split))
                          for split in ("train", "validation", "test")}
    result["manifest"]["split_class_counts"] = split_class_counts
    contract_checks = {
        "manifest_hash": validation["manifest_hash"],
        "dataset_fingerprint": validation["dataset_fingerprint"],
        "class_names": validation["class_names"],
        "class_to_index": validation["class_to_index"],
        "split_counts": validation["counts"],
        "manifest_sample_count": len(validation["rows"]),
        "class_count": expected_classes,
    }
    for key, actual in contract_checks.items():
        expected = contract.get(key)
        if key == "class_count":
            if len(validation["class_names"]) != expected:
                result["errors"].append(f"CLASS_COUNT_MISMATCH: expected {expected}, found {len(validation['class_names'])}")
        elif expected != actual:
            result["errors"].append(f"CONTRACT_MISMATCH: {key}")
    if len(validation["class_names"]) != expected_classes and not any(e.startswith("CLASS_COUNT_MISMATCH") for e in result["errors"]):
        result["errors"].append(f"CLASS_COUNT_MISMATCH: expected {expected_classes}, found {len(validation['class_names'])}")
    if contract.get("class_count") != len(validation["class_names"]):
        result["errors"].append("CONTRACT_MISMATCH: class_count")
    if contract.get("split_class_counts") != split_class_counts:
        result["errors"].append("CONTRACT_MISMATCH: split_class_counts")
    declared_manifest_sha = contract.get("manifest_sha256")
    if declared_manifest_sha and declared_manifest_sha.lower() != result["files"]["manifest.csv"]["sha256"]:
        result["errors"].append("CONTRACT_CHECKSUM_MISMATCH: manifest.csv")
    if any(validation["counts"].get(split, 0) == 0 for split in ("train", "validation", "test")):
        result["errors"].append("MANIFEST_SPLIT_EMPTY: train, validation, and test must all have samples")
    if contract.get("dataset_version") != f"pv-{validation['dataset_fingerprint'][:16]}":
        result["errors"].append("CONTRACT_MISMATCH: dataset_version")
    # The near audit describes the full DEEP-scan input (including later quarantined
    # samples), while the contract's top-level fingerprint describes retained rows.
    # Compare it to the separately recorded integrity-scan fingerprint.
    integrity_scan = contract.get("integrity_scan")
    if not isinstance(integrity_scan, dict):
        result["errors"].append("CONTRACT_INTEGRITY_SCAN_MISSING_OR_INVALID")
    else:
        deep_fingerprint = integrity_scan.get("dataset_fingerprint")
        if not isinstance(deep_fingerprint, str) or len(deep_fingerprint) != 64:
            result["errors"].append("CONTRACT_DEEP_FINGERPRINT_MISSING_OR_INVALID")
        elif near_audit.get("dataset_fingerprint") != deep_fingerprint:
            result["errors"].append("AUDIT_FINGERPRINT_MISMATCH: near_duplicate_audit.json vs integrity_scan")

        summary = quarantine.get("summary", {})
        near_counts = near_audit.get("counts", {})
        count_pairs = [
            ("scanned_valid_images", "source_image_count", contract.get("source_image_count")),
            ("quarantined_images", "quarantined_sample_count", summary.get("quarantined_sample_count")),
            ("near_duplicate_candidate_pairs", "near_candidate_pairs", summary.get("near_candidate_pairs")),
            ("near_duplicate_verified_pairs", "near_verified_pairs", summary.get("near_verified_pairs")),
            ("near_duplicate_rejected_pairs", "near_rejected_pairs", summary.get("near_rejected_pairs")),
            ("near_duplicate_uncertain_pairs", "near_uncertain_pairs", summary.get("near_uncertain_pairs")),
        ]
        for scan_key, summary_key, expected in count_pairs:
            scanned = integrity_scan.get(scan_key)
            if expected is not None and scanned != expected:
                result["errors"].append(f"AUDIT_COUNT_MISMATCH: integrity_scan.{scan_key} vs quarantine_audit.summary.{summary_key}")
        if integrity_scan.get("scanned_valid_images") != contract.get("source_image_count"):
            result["errors"].append("CONTRACT_COUNT_MISMATCH: scanned_valid_images vs source_image_count")
        if integrity_scan.get("corrupt_images") != 0:
            result["errors"].append("INTEGRITY_SCAN_CORRUPT_IMAGES_NONZERO")
        if summary.get("retained_sample_count") != len(validation["rows"]):
            result["errors"].append("AUDIT_COUNT_MISMATCH: retained_sample_count vs manifest")
        if summary.get("quarantined_sample_count") is not None:
            if summary["retained_sample_count"] + summary["quarantined_sample_count"] != contract.get("source_image_count"):
                result["errors"].append("AUDIT_COUNT_MISMATCH: retained plus quarantined vs source_image_count")
        for near_key, scan_key in (("candidates", "near_duplicate_candidate_pairs"),
                                   ("verified", "near_duplicate_verified_pairs"),
                                   ("rejected", "near_duplicate_rejected_pairs"),
                                   ("uncertain", "near_duplicate_uncertain_pairs")):
            if near_counts.get(near_key) != integrity_scan.get(scan_key):
                result["errors"].append(f"AUDIT_COUNT_MISMATCH: near_duplicate_audit.counts.{near_key} vs integrity_scan.{scan_key}")
        if near_audit.get("candidate_count") != near_counts.get("candidates"):
            result["errors"].append("AUDIT_COUNT_MISMATCH: candidate_count vs counts.candidates")
    if str(contract.get("contract_version", "0")) >= "1.3":
        try:
            validate_verified_near_pairs(validation, bundle / "quarantine_audit.json")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            result["errors"].append(f"VERIFIED_NEAR_DUPLICATE_SPLIT_INVALID: {exc}")
    result["contract_release_status"] = contract.get("release_status", "MISSING")
    if mismatch:
        result["errors"].append("CONTRACT_CHECKSUM_MISMATCH: " + ", ".join(mismatch))
    if result["errors"]:
        result["integrity"] = "MISMATCH"
        result["status"] = "REGENERATED_CONTRACT_MISMATCH" if recreated else "CONTRACT_MISMATCH_UNCLASSIFIED"
        return result
    result["integrity"] = "ORIGINAL_CONTRACT_MATCH"
    result["status"] = "ORIGINAL_CONTRACT_MATCH"
    if contract.get("release_status") != "READY":
        result["warnings"].append(f"TRAINING_BLOCKED_RELEASE_STATUS: {contract.get('release_status', 'MISSING')}")
    if dataset_root is None:
        result["warnings"].append("DATASET_ROOT_NOT_PROVIDED: image paths and file bytes were not verified")
    elif not verify_image_hashes:
        result["warnings"].append("IMAGE_HASHES_NOT_VERIFIED: training readiness requires --verify-image-hashes")
    if contract.get("release_status") == "READY" and dataset_root is not None and verify_image_hashes:
        result["training_readiness"] = "READY_FOR_TRAINING_CLI_PREFLIGHT"
    else:
        result["training_readiness"] = "BLOCKED"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Directory containing the four canonical bundle files")
    parser.add_argument("--dataset-root", type=Path, help="Mounted/local PlantVillage color root; enables path existence checks")
    parser.add_argument("--expected-classes", type=int, default=38)
    parser.add_argument("--verify-image-hashes", action="store_true", help="Recompute SHA-256 for every manifest image (slow)")
    parser.add_argument("--recreated", action="store_true", help="Classify a structurally valid but old-contract-mismatched bundle as regenerated")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = preflight(args.bundle, dataset_root=args.dataset_root, expected_classes=args.expected_classes,
                       verify_image_hashes=args.verify_image_hashes, recreated=args.recreated)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 2 if result["integrity"] != "ORIGINAL_CONTRACT_MATCH" else 0


if __name__ == "__main__":
    raise SystemExit(main())
