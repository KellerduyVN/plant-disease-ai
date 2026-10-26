"""Portable shared dataset manifest and fingerprint contract."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath

REQUIRED_COLUMNS = {"path", "label", "class_index", "split", "sha256", "group_id"}
SPLITS = {"train", "validation", "test"}


def manifest_fingerprint(rows):
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item["path"]):
        line = "\t".join(str(row[key]) for key in
                         ("path", "label", "class_index", "split", "sha256", "group_id"))
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def dataset_fingerprint(rows):
    """Content-sensitive identity shared by machines; requires file SHA-256 values."""
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item["path"]):
        digest.update(row["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(row["label"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(row["sha256"].lower().encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def validate_manifest(manifest_path, dataset_root, *, verify_files=True, verify_hashes=False,
                      logger=None, progress_every=1000):
    manifest_path = Path(manifest_path)
    dataset_root = Path(dataset_root).resolve()
    with manifest_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest contains no samples")
    started = time.perf_counter()
    mapping = {}
    group_splits = {}
    hash_splits = {}
    path_splits = {}
    path_seen = set()
    group_labels = defaultdict(set)
    hash_labels = defaultdict(set)
    resolved_rows = []
    for line_number, row in enumerate(rows, start=2):
        relative = PurePosixPath(row["path"])
        if relative.is_absolute() or ".." in relative.parts or "\\" in row["path"]:
            raise ValueError(f"Manifest path must be portable and relative (line {line_number})")
        if row["split"] not in SPLITS:
            raise ValueError(f"Invalid split {row['split']!r} on line {line_number}")
        if row["path"] in path_splits and path_splits[row["path"]] != row["split"]:
            raise ValueError(f"Leakage: manifest path {row['path']!r} crosses dataset splits")
        if row["path"] in path_seen:
            raise ValueError(f"Manifest repeats sample path {row['path']!r}")
        path_seen.add(row["path"])
        path_splits[row["path"]] = row["split"]
        if not re.fullmatch(r"[0-9a-fA-F]{64}", row["sha256"]):
            raise ValueError(f"Invalid SHA-256 on line {line_number}")
        try:
            class_index = int(row["class_index"])
        except ValueError as exc:
            raise ValueError(f"Invalid class_index on line {line_number}") from exc
        if class_index < 0:
            raise ValueError(f"Invalid class_index on line {line_number}")
        if row["label"] in mapping and mapping[row["label"]] != class_index:
            raise ValueError(f"Class mapping changes for {row['label']!r}")
        mapping[row["label"]] = class_index
        group = row["group_id"]
        if not group:
            raise ValueError(f"Empty group_id on line {line_number}")
        if group in group_splits and group_splits[group] != row["split"]:
            raise ValueError(f"Leakage: group {group!r} crosses dataset splits")
        group_splits[group] = row["split"]
        group_labels[group].add(row["label"])
        sha = row["sha256"].lower()
        if sha in hash_splits and hash_splits[sha] != row["split"]:
            raise ValueError(f"Leakage: duplicate SHA-256 crosses dataset splits")
        hash_splits[sha] = row["split"]
        hash_labels[sha].add(row["label"])
        target = (dataset_root / Path(*relative.parts)).resolve()
        try:
            target.relative_to(dataset_root)
        except ValueError as exc:
            raise ValueError(f"Manifest path escapes dataset root on line {line_number}") from exc
        if verify_files and not target.is_file():
            raise FileNotFoundError(f"Manifest sample missing on line {line_number}: {target}")
        if verify_hashes:
            digest = hashlib.sha256()
            with target.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != sha:
                raise ValueError(f"Dataset content hash mismatch on line {line_number}: {row['path']}")
            if logger and progress_every and (line_number - 1) % progress_every == 0:
                logger(f"Dataset hash verification: {line_number-1:,}/{len(rows):,} files "
                       f"({time.perf_counter()-started:.1f}s)")
        row = dict(row)
        row["class_index"] = class_index
        row["resolved_path"] = str(target)
        resolved_rows.append(row)
    if any(len(labels) > 1 for labels in group_labels.values()):
        raise ValueError("A duplicate/near-duplicate group has conflicting labels; review and fix the shared manifest.")
    if any(len(labels) > 1 for labels in hash_labels.values()):
        raise ValueError("An exact duplicate SHA-256 has conflicting labels; review the source labels.")
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("Class indices must be contiguous from zero")
    ordered_names = [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]
    return {"rows": resolved_rows, "class_names": ordered_names,
            "class_to_index": mapping, "manifest_hash": manifest_fingerprint(rows),
            "dataset_fingerprint": dataset_fingerprint(rows),
            "counts": {split: sum(row["split"] == split for row in rows) for split in sorted(SPLITS)}}


def validate_verified_near_pairs(validation, audit_path):
    """Ensure every retained verified duplicate pair shares label, split, and group ID."""
    audit_path = Path(audit_path)
    payload = json.loads(audit_path.read_text(encoding="utf-8-sig"))
    pairs = payload.get("verified_near_pairs")
    if not isinstance(pairs, list):
        raise ValueError("Near-duplicate quarantine audit is missing verified_near_pairs")
    rows = {row["path"]: row for row in validation["rows"]}
    quarantined = {item.get("path") for item in payload.get("quarantined_samples", [])}
    for index, pair in enumerate(pairs):
        path_a, path_b = pair.get("path_a"), pair.get("path_b")
        relative_a, relative_b = PurePosixPath(path_a or ""), PurePosixPath(path_b or "")
        if (not path_a or not path_b or relative_a.is_absolute() or relative_b.is_absolute()
                or ".." in relative_a.parts or ".." in relative_b.parts
                or "\\" in path_a or "\\" in path_b):
            raise ValueError(f"Verified near-pair audit has invalid relative paths at entry {index}")
        row_a, row_b = rows.get(path_a), rows.get(path_b)
        if (row_a is None) != (row_b is None):
            raise ValueError(f"Verified near-duplicate pair has only one retained sample: {path_a}, {path_b}")
        if row_a is None:
            if path_a not in quarantined or path_b not in quarantined:
                raise ValueError(f"Omitted verified near-pair is not fully documented as quarantined: {path_a}, {path_b}")
            continue
        if row_a["split"] != row_b["split"]:
            raise ValueError(f"Leakage: verified near-duplicate pair crosses splits: {path_a}, {path_b}")
        if row_a["group_id"] != row_b["group_id"]:
            raise ValueError(f"Verified near-duplicate pair does not share group_id: {path_a}, {path_b}")
        if row_a["label"] != row_b["label"]:
            raise ValueError(f"Conflicting labels remain for verified near-duplicate pair: {path_a}, {path_b}")
    return len(pairs)


def write_dataset_contract(output_dir, validation, *, dataset_variant="color", seed=42,
                           ratios=(0.70, 0.15, 0.15)):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = {
        "contract_version": "1.0",
        "dataset_version": f"pv-{validation['dataset_fingerprint'][:16]}",
        "dataset_fingerprint": validation["dataset_fingerprint"],
        "manifest_hash": validation["manifest_hash"],
        "dataset_variant": dataset_variant,
        "class_names": validation["class_names"],
        "class_to_index": validation["class_to_index"],
        "split_counts": validation["counts"],
        "seed": seed,
        "target_ratios": list(ratios),
        # Contract creation is preparation only; release requires explicit human approval.
        "release_status": "REVIEW_REQUIRED",
    }
    path = output_dir / "dataset_contract.json"
    path.write_text(json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
