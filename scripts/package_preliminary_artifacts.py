"""Package only checksum-validated metadata required by preliminary Kaggle training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.contract import dataset_fingerprint, manifest_fingerprint


REQUIRED_AUDIT_KEYS = {
    "exact_conflicts", "near_pair_quarantine", "verified_near_pairs",
    "quarantined_samples", "summary", "near_duplicate_review",
}
REQUIRED_SUMMARY_KEYS = {
    "exact_conflicting_groups", "near_candidate_pairs", "near_verified_pairs",
    "near_rejected_pairs", "near_uncertain_pairs", "near_verified_sha_edges",
    "near_conflicting_label_pairs", "near_cross_split_pairs_quarantined",
    "quarantined_sample_count", "retained_sample_count",
}
FILES = ("manifest.csv", "dataset_contract.json", "quarantine_audit.json", "near_duplicate_audit.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"INVALID_JSON: {path}: {exc}") from exc


def validate_source_bundle(manifest_dir, uncertain_audit_path, *, expected_classes=38,
                           expected_uncertain=None, expected_same_label=None,
                           expected_cross_label=None):
    manifest_dir = Path(manifest_dir).resolve()
    uncertain_audit_path = Path(uncertain_audit_path).resolve()
    missing = [name for name in FILES if not (manifest_dir / name).is_file()]
    if missing:
        raise FileNotFoundError("CANONICAL_ARTIFACTS_MISSING: " + ", ".join(missing))
    if not uncertain_audit_path.is_file():
        raise FileNotFoundError(f"EXHAUSTIVE_UNCERTAIN_AUDIT_MISSING: {uncertain_audit_path}")

    contract = _read_json(manifest_dir / "dataset_contract.json")
    if contract.get("contract_version") != "1.3":
        raise ValueError("CONTRACT_VERSION_UNSUPPORTED: expected 1.3")
    if contract.get("release_status") != "REVIEW_REQUIRED":
        raise ValueError("RELEASE_GATE_CHANGED: preliminary package requires REVIEW_REQUIRED")
    with (manifest_dir / "manifest.csv").open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("MANIFEST_EMPTY")
    if manifest_fingerprint(rows) != contract.get("manifest_hash"):
        raise ValueError("MANIFEST_HASH_MISMATCH")
    if dataset_fingerprint(rows) != contract.get("dataset_fingerprint"):
        raise ValueError("DATASET_FINGERPRINT_MISMATCH")
    names = contract.get("class_names")
    mapping = contract.get("class_to_index")
    expected_mapping = {name: index for index, name in enumerate(names or [])}
    if len(expected_mapping) != expected_classes or mapping != expected_mapping:
        raise ValueError("CANONICAL_CLASS_MAPPING_INVALID")
    if len(rows) != int(contract.get("manifest_sample_count", -1)):
        raise ValueError("MANIFEST_ROW_COUNT_MISMATCH")
    manifest_mapping = {}
    for row in rows:
        try:
            class_index = int(row["class_index"])
        except (KeyError, ValueError) as exc:
            raise ValueError("MANIFEST_CLASS_INDEX_INVALID") from exc
        if row.get("label") not in expected_mapping or class_index != expected_mapping[row["label"]]:
            raise ValueError("MANIFEST_CLASS_MAPPING_MISMATCH")
        manifest_mapping[row["label"]] = class_index
    if manifest_mapping != expected_mapping:
        raise ValueError("MANIFEST_CLASS_SET_MISMATCH")
    split_counts = {split: sum(row.get("split") == split for row in rows)
                    for split in ("train", "validation", "test")}
    if contract.get("split_counts") != split_counts:
        raise ValueError("CONTRACT_SPLIT_COUNTS_MISMATCH")
    for field in ("quarantine_audit_sha256", "near_duplicate_audit_sha256"):
        expected = contract.get(field)
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"CONTRACT_DIGEST_MISSING_OR_INVALID: {field}")
        filename = "quarantine_audit.json" if field.startswith("quarantine") else "near_duplicate_audit.json"
        actual = sha256_file(manifest_dir / filename)
        if actual != expected:
            raise ValueError(f"CANONICAL_SIDECAR_CHECKSUM_MISMATCH: {filename}: expected {expected}, got {actual}")

    quarantine = _read_json(manifest_dir / "quarantine_audit.json")
    if not isinstance(quarantine, dict) or not REQUIRED_AUDIT_KEYS.issubset(quarantine):
        raise ValueError("QUARANTINE_AUDIT_SCHEMA_INVALID: required top-level keys are missing")
    summary = quarantine.get("summary")
    if not isinstance(summary, dict) or not REQUIRED_SUMMARY_KEYS.issubset(summary):
        raise ValueError("QUARANTINE_AUDIT_SCHEMA_INVALID: summary keys are missing")

    near_audit = _read_json(manifest_dir / "near_duplicate_audit.json")
    if not isinstance(near_audit, dict) or near_audit.get("dataset_fingerprint") != contract.get("integrity_scan", {}).get("dataset_fingerprint"):
        raise ValueError("NEAR_DUPLICATE_AUDIT_FINGERPRINT_MISMATCH")

    uncertain = _read_json(uncertain_audit_path)
    expected_fingerprint = contract.get("integrity_scan", {}).get("dataset_fingerprint")
    if (uncertain.get("cache_status") != "hit"
            or uncertain.get("recomputed_from_cache") is not True
            or uncertain.get("uncertain_pairs_complete") is not True
            or uncertain.get("source_samples_exhaustive") is not True
            or uncertain.get("dataset_fingerprint") != expected_fingerprint
            or uncertain.get("status") != "REVIEW_REQUIRED"):
        raise ValueError("EXHAUSTIVE_UNCERTAIN_AUDIT_INVALID")
    counts = uncertain.get("counts") or {}
    samples = uncertain.get("samples") or {}
    if expected_uncertain is not None and counts.get("uncertain") != expected_uncertain:
        raise ValueError("EXHAUSTIVE_UNCERTAIN_AUDIT_COUNTS_MISMATCH")
    if expected_same_label is not None and len(samples.get("uncertain_same_label", [])) != expected_same_label:
        raise ValueError("EXHAUSTIVE_UNCERTAIN_AUDIT_COUNTS_MISMATCH")
    if expected_cross_label is not None and len(samples.get("uncertain_cross_label", [])) != expected_cross_label:
        raise ValueError("EXHAUSTIVE_UNCERTAIN_AUDIT_COUNTS_MISMATCH")
    return {"manifest_dir": manifest_dir, "uncertain_audit_path": uncertain_audit_path,
            "contract": contract, "quarantine_sha256": contract["quarantine_audit_sha256"],
            "near_audit_sha256": contract["near_duplicate_audit_sha256"]}


def package_artifacts(manifest_dir, uncertain_audit_path, output_dir, **validation_options):
    validated = validate_source_bundle(manifest_dir, uncertain_audit_path, **validation_options)
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact bundle: {output_dir}")
    output_dir.mkdir(parents=True)
    for filename in FILES:
        shutil.copy2(validated["manifest_dir"] / filename, output_dir / filename)
    shutil.copy2(validated["uncertain_audit_path"], output_dir / "all_uncertain.json")
    print(f"Validated preliminary artifact bundle: {output_dir}")
    print(f"quarantine_audit.json SHA-256: {validated['quarantine_sha256']}")
    print(f"near_duplicate_audit.json SHA-256: {validated['near_audit_sha256']}")
    print("Included files: manifest.csv, dataset_contract.json, quarantine_audit.json, near_duplicate_audit.json, all_uncertain.json")
    return output_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True,
                        help="Directory containing manifest.csv, contract and both canonical audit sidecars")
    parser.add_argument("--uncertain-audit", type=Path, required=True,
                        help="Exhaustive cache-verified Sprint 08D all_uncertain.json")
    parser.add_argument("--output", type=Path, required=True,
                        help="New output directory; existing directories are never overwritten")
    parser.add_argument("--expected-classes", type=int, default=38)
    parser.add_argument("--expected-uncertain", type=int)
    parser.add_argument("--expected-same-label", type=int)
    parser.add_argument("--expected-cross-label", type=int)
    args = parser.parse_args(argv)
    package_artifacts(args.manifest_dir, args.uncertain_audit, args.output,
                      expected_classes=args.expected_classes,
                      expected_uncertain=args.expected_uncertain,
                      expected_same_label=args.expected_same_label,
                      expected_cross_label=args.expected_cross_label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
