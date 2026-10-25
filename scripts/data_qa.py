"""Read-only PlantVillage data QA; never creates or modifies a split manifest."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.contract import validate_manifest
from src.data.eda_scan import deep_scan, fast_inventory
from src.data.manifest import load_eda_reference


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def run_data_qa(dataset_root, *, summary_path=None, distribution_path=None, manifest_path=None,
                contract_path=None, class_names_path=None, expected_classes=38,
                verify_hashes=False, deep=False, logger=print):
    root = Path(dataset_root).expanduser()
    summary = Path(summary_path) if summary_path else ROOT / "dataset_kaggle" / "dataset_summary.json"
    distribution = Path(distribution_path) if distribution_path else ROOT / "dataset_kaggle" / "class_distribution.csv"
    manifest = Path(manifest_path) if manifest_path else ROOT / "datasets" / "splits" / "manifest.csv"
    contract = Path(contract_path) if contract_path else ROOT / "datasets" / "splits" / "dataset_contract.json"
    class_file = Path(class_names_path) if class_names_path else ROOT / "datasets" / "splits" / "class_names.json"
    result = {"status": "PENDING", "source": "abdallahalidev/plantvillage-dataset",
              "expected_variant": "color", "expected_classes": expected_classes,
              "dataset_root": str(root.resolve()), "checks": {}, "errors": [], "warnings": []}
    try:
        reference = load_eda_reference(summary, distribution)
        result["eda_metadata"] = {"status": "PASS", "images": reference["total_images"],
                                   "classes": len(reference["class_names"]),
                                   "class_names": reference["class_names"]}
        if len(reference["class_names"]) != expected_classes:
            result["errors"].append(f"EDA metadata has {len(reference['class_names'])} classes; expected {expected_classes}.")
    except (OSError, ValueError, TypeError) as exc:
        reference = None
        result["errors"].append(f"EDA metadata invalid/unavailable: {exc}")
        result["eda_metadata"] = {"status": "FAIL"}

    if not root.is_dir():
        result["checks"]["dataset_root"] = "PENDING"
        result["warnings"].append("DATASET_ROOT_MISSING: dataset images are not present; no real-image QA was run.")
    else:
        result["checks"]["dataset_root"] = "PASS"
        if root.name.lower() != "color":
            result["errors"].append("Dataset root must be the selected color/ directory, not a parent of multiple variants.")
        inventory = fast_inventory(root, logger=logger)
        result["inventory"] = {"status": inventory["status"], "images": inventory["total_images"],
                                "classes": len(inventory["class_names"]),
                                "class_counts": inventory["class_counts"]}
        if inventory["status"] != "ok":
            result["errors"].append("Dataset contains no supported images.")
        class_count_ok = len(inventory["class_names"]) == expected_classes
        result["checks"]["class_count"] = "PASS" if class_count_ok else "FAIL"
        if not class_count_ok:
            result["errors"].append(f"Dataset inventory has {len(inventory['class_names'])} classes; expected {expected_classes}.")
        inventory_matches_eda = bool(reference and set(inventory["class_names"]) == set(reference["class_names"])
                                     and inventory["class_counts"] == reference["class_counts"])
        if reference and not inventory_matches_eda:
            result["errors"].append("Dataset FAST inventory differs from the verified EDA JSON/CSV.")
        result["checks"]["eda_inventory_match"] = "PASS" if inventory_matches_eda else "FAIL" if reference else "PENDING"
        if class_file.is_file():
            try:
                labels = _read_json(class_file)
                names = labels.get("class_names", [])
                mapping = labels.get("class_to_index", {})
                mapping_ok = True
                if reference and (names != reference["class_names"] or mapping != reference["class_to_index"]):
                    result["errors"].append("class_names.json differs from EDA class order/mapping.")
                    mapping_ok = False
                if set(names) != set(inventory["class_names"]):
                    result["errors"].append("class_names.json labels differ from observed dataset folders.")
                    mapping_ok = False
                if mapping != {name: index for index, name in enumerate(names)}:
                    result["errors"].append("class_names.json class_to_index is not contiguous in class_names order.")
                    mapping_ok = False
                result["checks"]["class_mapping"] = "PASS" if mapping_ok else "FAIL"
            except (OSError, ValueError, AttributeError, TypeError) as exc:
                result["errors"].append(f"class_names.json is invalid: {exc}")
                result["checks"]["class_mapping"] = "FAIL"
        else:
            result["checks"]["class_mapping"] = "PENDING"
            result["warnings"].append("Shared class_names.json is absent.")

        deep_result = None
        if deep:
            deep_result = deep_scan(inventory, logger=logger)
            result["integrity"] = {"valid_images": len(deep_result["records"]),
                                   "corrupt_images": len(deep_result["errors"]),
                                   "exact_duplicate_groups": len(deep_result["duplicates"]),
                                   "near_duplicate_groups": len(deep_result["near_duplicates"]),
                                   "elapsed_seconds": deep_result["total_elapsed_seconds"]}
            if deep_result["errors"]:
                result["errors"].append(f"Deep scan found {len(deep_result['errors'])} corrupt/unreadable images.")

    has_manifest, has_contract = manifest.is_file(), contract.is_file()
    if not has_manifest and not has_contract:
        result["checks"]["manifest_contract"] = "PENDING"
        result["warnings"].append("MANIFEST_PENDING_DATASET: canonical manifest and contract have not been published.")
    elif has_manifest != has_contract:
        result["checks"]["manifest_contract"] = "FAIL"
        result["errors"].append("Manifest and dataset_contract.json must be published together.")
    elif not root.is_dir():
        result["checks"]["manifest_contract"] = "PENDING"
        result["warnings"].append("Cannot resolve manifest image paths until the local dataset is available.")
    else:
        try:
            validated = validate_manifest(manifest, root, verify_files=True, verify_hashes=verify_hashes,
                                          logger=logger)
            contract_data = _read_json(contract)
            class_data = _read_json(class_file) if class_file.is_file() else {}
            expected = {"manifest_hash": validated["manifest_hash"],
                        "dataset_fingerprint": validated["dataset_fingerprint"],
                        "class_names": validated["class_names"],
                        "class_to_index": validated["class_to_index"],
                        "split_counts": validated["counts"],
                        "dataset_version": f"pv-{validated['dataset_fingerprint'][:16]}",
                        "dataset_variant": "color"}
            mismatches = [key for key, value in expected.items() if contract_data.get(key) != value]
            if class_data and (class_data.get("class_names") != validated["class_names"]
                               or class_data.get("class_to_index") != validated["class_to_index"]):
                mismatches.append("class_names.json mapping")
            if len(validated["class_names"]) != expected_classes:
                mismatches.append("expected class count")
            if mismatches:
                result["errors"].append("Manifest/contract mismatch: " + ", ".join(mismatches))
                result["checks"]["manifest_contract"] = "FAIL"
            else:
                per_split = {split: dict(Counter(row["label"] for row in validated["rows"]
                                                   if row["split"] == split))
                             for split in ("train", "validation", "test")}
                totals = validated["counts"]
                total = sum(totals.values())
                ratios = {split: (totals[split] / total if total else 0.0) for split in totals}
                result["manifest"] = {"path": str(manifest), "hash": validated["manifest_hash"],
                                       "dataset_fingerprint": validated["dataset_fingerprint"],
                                       "split_counts": totals, "split_ratios": ratios,
                                       "class_counts_by_split": per_split}
                result["checks"]["manifest_contract"] = "PASS"
                result["checks"]["known_manifest_leakage"] = "PASS"
                if any(totals.get(split, 0) == 0 for split in ("train", "validation", "test")):
                    result["errors"].append("At least one train/validation/test split is empty.")
                missing_classes = {split: sorted(set(validated["class_names"]) - set(per_split[split]))
                                   for split in per_split}
                result["manifest"]["classes_missing_by_split"] = missing_classes
                if any(missing_classes.values()):
                    result["warnings"].append("Some classes are absent from one or more splits; review split warnings before training.")
                if deep_result is not None:
                    path_split = {row["path"]: row["split"] for row in validated["rows"]}
                    cross_split = []
                    for group_type in ("duplicates", "near_duplicates"):
                        for paths in deep_result[group_type]:
                            rels = [Path(path).resolve().relative_to(root.resolve()).as_posix() for path in paths]
                            split_names = sorted({path_split[p] for p in rels if p in path_split})
                            if len(split_names) > 1:
                                cross_split.append({"type": group_type, "paths": rels, "splits": split_names})
                    result["integrity"]["cross_split_duplicate_groups"] = cross_split
                    if cross_split:
                        result["checks"]["known_manifest_leakage"] = "FAIL"
                        result["errors"].append(f"Deep scan found {len(cross_split)} exact/near duplicate groups across splits.")
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            result["checks"]["manifest_contract"] = "FAIL"
            result["errors"].append(f"Manifest validation failed: {exc}")

    if result["errors"]:
        result["status"] = "FAIL"
    elif not root.is_dir() or not has_manifest:
        result["status"] = "PENDING"
    else:
        result["status"] = "PASS"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=os.environ.get("PLANTVILLAGE_ROOT", "datasets/raw/color"))
    parser.add_argument("--summary", default="dataset_kaggle/dataset_summary.json")
    parser.add_argument("--distribution", default="dataset_kaggle/class_distribution.csv")
    parser.add_argument("--manifest", default="datasets/splits/manifest.csv")
    parser.add_argument("--contract", default="datasets/splits/dataset_contract.json")
    parser.add_argument("--class-names", default="datasets/splits/class_names.json")
    parser.add_argument("--expected-classes", type=int, default=38)
    parser.add_argument("--verify-hashes", action="store_true", help="Recompute each image SHA-256.")
    parser.add_argument("--deep", action="store_true", help="Decode/hash images and detect exact/near duplicates; can be slow.")
    parser.add_argument("--json", action="store_true", help="Only print final JSON (no progress messages).")
    args = parser.parse_args(argv)
    result = run_data_qa(args.dataset_root, summary_path=args.summary, distribution_path=args.distribution,
                         manifest_path=args.manifest, contract_path=args.contract,
                         class_names_path=args.class_names, expected_classes=args.expected_classes,
                         verify_hashes=args.verify_hashes, deep=args.deep,
                         logger=None if args.json else print)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 2 if result["status"] == "PENDING" else 1


if __name__ == "__main__":
    raise SystemExit(main())
