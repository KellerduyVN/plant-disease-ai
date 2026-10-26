"""Read-only dataset and shared-manifest readiness check for each training laptop."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.contract import validate_manifest, validate_verified_near_pairs
from src.data.eda_scan import fast_inventory


def validate_dataset(dataset_root, *, expected_classes=38, manifest_path=None,
                     contract_path=None, class_names_path=None, verify_hashes=False,
                     logger=print):
    root = Path(dataset_root).expanduser()
    manifest = Path(manifest_path) if manifest_path else ROOT / "datasets" / "splits" / "manifest.csv"
    contract = Path(contract_path) if contract_path else ROOT / "datasets" / "splits" / "dataset_contract.json"
    class_file = Path(class_names_path) if class_names_path else ROOT / "datasets" / "splits" / "class_names.json"
    result = {"status": None, "dataset_root": str(root.resolve()), "expected_classes": expected_classes,
              "manifest": str(manifest), "dataset_contract": str(contract), "errors": [], "warnings": []}
    shared_class_names = None
    shared_class_mapping = None
    if not root.is_dir():
        result["errors"].append(f"DATASET_ROOT_MISSING: {root}")
        if not manifest.is_file() and not contract.is_file():
            result["status"] = "MANIFEST_PENDING_DATASET"
            result["warnings"].append("Canonical manifest/contract are not present; do not split locally or start training.")
        else:
            result["status"] = "NOT_READY"
        return result
    if root.name.lower() != "color":
        result["errors"].append("DATASET_VARIANT_INVALID: dataset root must be the color/ branch.")
    inventory = fast_inventory(root, logger=logger)
    result["class_count"] = len(inventory.get("class_names", []))
    result["image_count"] = inventory.get("total_images", 0)
    result["class_names"] = inventory.get("class_names", [])
    if inventory.get("status") != "ok":
        result["errors"].append("DATASET_EMPTY: no supported image files found.")
    if result["class_count"] != expected_classes:
        result["errors"].append(f"CLASS_COUNT_MISMATCH: expected {expected_classes}, found {result['class_count']}.")
    if class_file.is_file():
        try:
            shared = json.loads(class_file.read_text(encoding="utf-8-sig"))
            names = shared.get("class_names") if isinstance(shared, dict) else None
            mapping = shared.get("class_to_index") if isinstance(shared, dict) else None
            expected_mapping = {name: index for index, name in enumerate(names or [])}
            shared_class_names = names
            shared_class_mapping = mapping
            if names != inventory.get("class_names"):
                # The inventory is alphabetic; the shared mapping defines the order.
                if set(names or []) != set(inventory.get("class_names", [])):
                    result["errors"].append("CLASS_MAPPING_MISMATCH: dataset folder names differ from class_names.json.")
            if mapping != expected_mapping:
                result["errors"].append("CLASS_MAPPING_INVALID: class_to_index does not match class_names order.")
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            result["errors"].append(f"CLASS_NAMES_INVALID: {exc}")
    else:
        result["warnings"].append("Shared class_names.json is missing; cannot compare the EDA label mapping.")

    manifest_exists, contract_exists = manifest.is_file(), contract.is_file()
    if not manifest_exists and not contract_exists:
        result["status"] = "MANIFEST_PENDING_DATASET"
        result["warnings"].append("Canonical manifest/contract are not present; do not split independently or start training.")
    elif manifest_exists != contract_exists:
        result["errors"].append("MANIFEST_CONTRACT_INCOMPLETE: manifest and dataset_contract.json must exist together.")
    else:
        try:
            validation = validate_manifest(manifest, root, verify_files=True, verify_hashes=verify_hashes,
                                           logger=logger)
            payload = json.loads(contract.read_text(encoding="utf-8-sig"))
            if str(payload.get("contract_version", "0")) >= "1.3":
                if not payload.get("quarantine_audit_sha256"):
                    result["errors"].append("QUARANTINE_AUDIT_HASH_MISSING: canonical contract lacks audit checksum.")
                if not payload.get("near_duplicate_audit_sha256"):
                    result["errors"].append("NEAR_DUPLICATE_AUDIT_HASH_MISSING: canonical contract lacks audit checksum.")
            audit_digest = payload.get("quarantine_audit_sha256")
            if audit_digest:
                audit_path = contract.parent / "quarantine_audit.json"
                if not audit_path.is_file():
                    result["errors"].append("QUARANTINE_AUDIT_MISSING: review artifact is absent.")
                else:
                    actual_audit_digest = hashlib.sha256(audit_path.read_bytes()).hexdigest()
                    if actual_audit_digest != audit_digest:
                        result["errors"].append("QUARANTINE_AUDIT_HASH_MISMATCH: review artifact checksum differs.")
            near_audit_digest = payload.get("near_duplicate_audit_sha256")
            if near_audit_digest:
                near_audit_path = contract.parent / "near_duplicate_audit.json"
                if not near_audit_path.is_file():
                    result["errors"].append("NEAR_DUPLICATE_AUDIT_MISSING: review artifact is absent.")
                else:
                    actual_near_audit_digest = hashlib.sha256(near_audit_path.read_bytes()).hexdigest()
                    if actual_near_audit_digest != near_audit_digest:
                        result["errors"].append("NEAR_DUPLICATE_AUDIT_HASH_MISMATCH: review artifact checksum differs.")
            if str(payload.get("contract_version", "0")) >= "1.3" and payload.get("quarantine_audit_sha256"):
                try:
                    validate_verified_near_pairs(validation, contract.parent / "quarantine_audit.json")
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    result["errors"].append(f"VERIFIED_NEAR_DUPLICATE_SPLIT_INVALID: {exc}")
            comparisons = {
                "manifest_hash": validation["manifest_hash"],
                "dataset_fingerprint": validation["dataset_fingerprint"],
                "class_names": validation["class_names"],
                "class_to_index": validation["class_to_index"],
                "split_counts": validation["counts"],
                "dataset_version": f"pv-{validation['dataset_fingerprint'][:16]}",
                "dataset_variant": "color",
            }
            mismatches = [key for key, expected in comparisons.items() if payload.get(key) != expected]
            if payload.get("release_status") != "READY":
                result["errors"].append(
                    "DATASET_RELEASE_PENDING: contract quarantine/warnings require review before training.")
            if shared_class_names is not None and shared_class_names != validation["class_names"]:
                mismatches.append("shared_class_names.json")
            if shared_class_mapping is not None and shared_class_mapping != validation["class_to_index"]:
                mismatches.append("shared_class_to_index")
            if mismatches:
                result["errors"].append("DATASET_CONTRACT_MISMATCH: " + ", ".join(mismatches))
            elif len(validation["class_names"]) != expected_classes:
                result["errors"].append(f"MANIFEST_CLASS_COUNT_MISMATCH: expected {expected_classes}, found {len(validation['class_names'])}.")
            elif any(validation["counts"].get(split, 0) == 0 for split in ("train", "validation", "test")):
                result["errors"].append("MANIFEST_SPLIT_EMPTY: train, validation, and test must all contain samples.")
            else:
                result["manifest_hash"] = validation["manifest_hash"]
                result["dataset_fingerprint"] = validation["dataset_fingerprint"]
                result["split_counts"] = validation["counts"]
                result["status"] = "READY"
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            result["errors"].append(f"MANIFEST_INVALID: {exc}")
    if result["errors"]:
        result["status"] = "NOT_READY"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=os.environ.get("PLANTVILLAGE_ROOT", "datasets/raw/color"))
    parser.add_argument("--manifest", default="datasets/splits/manifest.csv")
    parser.add_argument("--contract", default="datasets/splits/dataset_contract.json")
    parser.add_argument("--class-names", default="datasets/splits/class_names.json")
    parser.add_argument("--expected-classes", type=int, default=38)
    parser.add_argument("--verify-hashes", action="store_true",
                        help="Recompute SHA-256 of every image; thorough but can take several minutes.")
    parser.add_argument("--json", action="store_true", help="Print JSON only (no inventory progress logs).")
    args = parser.parse_args(argv)
    result = validate_dataset(args.dataset_root, expected_classes=args.expected_classes,
                              manifest_path=args.manifest, contract_path=args.contract,
                              class_names_path=args.class_names, verify_hashes=args.verify_hashes,
                              logger=None if args.json else print)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
