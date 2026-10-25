"""Build a portable, shared train/validation/test manifest from real images.

The EDA files validate the expected inventory only; they are never used to
invent image paths or records. A manifest is written only after a deep scan of
the selected image tree succeeds.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from .contract import validate_manifest, write_dataset_contract
from .eda_scan import deep_scan, fast_inventory

EXPECTED_SOURCE = "abdallahalidev/plantvillage-dataset"
RATIOS = (0.70, 0.15, 0.15)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_eda_reference(summary_path, distribution_path):
    """Read and cross-check EDA exports, preserving the JSON class order."""
    summary_path, distribution_path = Path(summary_path), Path(distribution_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    required = {"total_images", "class_names", "class_to_index", "class_counts", "scanned_version", "scan_mode"}
    missing = required - summary.keys()
    if missing:
        raise ValueError(f"EDA summary missing fields: {sorted(missing)}")
    names = summary["class_names"]
    if not isinstance(names, list) or not names or len(names) != len(set(names)):
        raise ValueError("EDA class_names must be a non-empty ordered list of unique names")
    expected_mapping = {name: index for index, name in enumerate(names)}
    if summary["class_to_index"] != expected_mapping:
        raise ValueError("EDA class_to_index does not match class_names order")
    with distribution_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not {"class_name", "image_count"}.issubset(reader.fieldnames):
            raise ValueError("EDA distribution CSV requires class_name,image_count columns")
        rows = list(reader)
    csv_names = [row["class_name"] for row in rows]
    try:
        csv_counts = {row["class_name"]: int(row["image_count"]) for row in rows}
    except (TypeError, ValueError) as exc:
        raise ValueError("EDA distribution image_count values must be integers") from exc
    if len(csv_counts) != len(rows) or csv_names != names:
        raise ValueError("EDA CSV class names/order/uniqueness do not match summary JSON")
    json_counts = summary["class_counts"]
    if json_counts != csv_counts:
        raise ValueError("EDA JSON class_counts do not match class_distribution.csv")
    if sum(csv_counts.values()) != int(summary["total_images"]):
        raise ValueError("EDA total_images does not match class counts")
    if summary["scanned_version"] != "color" or summary["scan_mode"].upper() != "FAST":
        raise ValueError("EDA reference must describe the FAST color inventory")
    return {"summary": summary, "class_names": names, "class_to_index": expected_mapping,
            "class_counts": csv_counts, "total_images": int(summary["total_images"]),
            "summary_sha256": _sha256(summary_path), "distribution_sha256": _sha256(distribution_path),
            "source": summary.get("dataset_source", EXPECTED_SOURCE)}


def _group_records(deep_result, root: Path, class_to_index, seed: int, ratios):
    records = deep_result["records"]
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    by_path = {str(Path(row["path"]).resolve()): i for i, row in enumerate(records)}
    for group in deep_result["near_duplicates"]:
        indexes = [by_path[str(Path(path).resolve())] for path in group if str(Path(path).resolve()) in by_path]
        for i in indexes[1:]:
            union(indexes[0], i)
    # SHA grouping is explicit even if an exact duplicate escaped perceptual grouping.
    by_sha = defaultdict(list)
    for i, row in enumerate(records):
        by_sha[row["sha256"]].append(i)
    for indexes in by_sha.values():
        for i in indexes[1:]:
            union(indexes[0], i)
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[find(i)].append(row)
    class_groups = defaultdict(list)
    for group in groups.values():
        labels = {row["label"] for row in group}
        if len(labels) != 1:
            raise ValueError(f"Duplicate/near-duplicate group has conflicting labels: {sorted(labels)}")
        class_groups[next(iter(labels))].append(group)

    rng = random.Random(seed)
    rows, warnings = [], []
    split_counts = {split: Counter() for split in ("train", "validation", "test")}
    for label in class_to_index:
        groups_for_class = class_groups.get(label, [])
        rng.shuffle(groups_for_class)
        # Assign whole groups by image-weighted deficit, preserving examples in each
        # split whenever there are at least three independent groups.
        targets = [sum(map(len, groups_for_class)) * ratio for ratio in ratios]
        counts = [0, 0, 0]
        order = sorted(groups_for_class, key=len, reverse=True)
        for group_index, group in enumerate(order):
            candidates = [0, 1, 2]
            if len(order) >= 3 and group_index < 3:
                candidates = [group_index]
            chosen = min(candidates, key=lambda i: ((counts[i] + len(group) - targets[i]) / max(targets[i], 1)) ** 2
                         + sum(((counts[j] - targets[j]) / max(targets[j], 1)) ** 2 for j in range(3) if j != i))
            counts[chosen] += len(group)
            for item in group:
                relative = Path(item["path"]).resolve().relative_to(root.resolve()).as_posix()
                rows.append({"path": relative, "label": label, "class_index": class_to_index[label],
                             "split": ("train", "validation", "test")[chosen],
                             "sha256": item["sha256"], "group_id": "grp-" + hashlib.sha256(
                                 "\n".join(sorted(Path(x["path"]).resolve().relative_to(root.resolve()).as_posix()
                                                  for x in group)).encode("utf-8")).hexdigest()[:16],
                             "width": item["size"][0], "height": item["size"][1]})
                split_counts[("train", "validation", "test")[chosen]][label] += 1
        if len(groups_for_class) < 3:
            warnings.append({"class_name": label, "independent_groups": len(groups_for_class),
                             "message": "Fewer than three independent groups; 70/15/15 cannot populate all splits without leakage."})
    for split, ratio in zip(("train", "validation", "test"), ratios):
        total = sum(split_counts[split].values())
        overall = len(records)
        if overall and abs(total / overall - ratio) > 0.03:
            warnings.append({"split": split, "target_ratio": ratio, "actual_ratio": total / overall,
                             "message": "Grouped assignment deviates from target because groups are indivisible."})
    return rows, split_counts, warnings


def build_shared_manifest(dataset_root, summary_path, distribution_path, output_dir, *, seed=42,
                          ratios=RATIOS, logger=print, replace_existing=False):
    """Deep-validate real dataset files and write portable shared metadata."""
    root, output = Path(dataset_root).resolve(), Path(output_dir)
    if len(ratios) != 3 or any(r < 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-8:
        raise ValueError("ratios must contain three nonnegative values summing to one")
    reference = load_eda_reference(summary_path, distribution_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    inventory = fast_inventory(root, logger=logger)
    if inventory["status"] != "ok":
        raise ValueError("Dataset inventory is empty")
    if set(inventory["class_names"]) != set(reference["class_names"]) or inventory["class_counts"] != reference["class_counts"]:
        raise ValueError("Real dataset inventory differs from FAST EDA summary; contract generation stopped")
    deep = deep_scan(inventory, logger=logger)
    if deep["errors"]:
        raise ValueError(f"Deep scan found {len(deep['errors'])} corrupt/unreadable images; no output written")
    if len(deep["records"]) != reference["total_images"]:
        raise ValueError("Deep scan usable-image count differs from EDA; no output written")
    rows, split_counts, warnings = _group_records(deep, root, reference["class_to_index"], seed, ratios)
    if not replace_existing:
        existing = [output / name for name in ("manifest.csv", "dataset_contract.json", "class_names.json", "split_warnings.json", "validation_summary.json")
                    if (output / name).exists()]
        if existing:
            raise FileExistsError("Refusing to overwrite existing shared metadata: " + ", ".join(map(str, existing)))
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.csv"
    columns = ["path", "label", "class_index", "split", "sha256", "group_id", "width", "height"]
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["path"]))
    validation = validate_manifest(manifest_path, root, verify_files=True, verify_hashes=False, logger=logger)
    contract_path = write_dataset_contract(output, validation, dataset_variant="color", seed=seed, ratios=ratios)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract.update({"contract_version": "1.1", "dataset_source": reference["source"],
                     "source_eda": {"summary_sha256": reference["summary_sha256"],
                                    "class_distribution_sha256": reference["distribution_sha256"]},
                     "source_image_count": reference["total_images"], "class_count": len(reference["class_names"]),
                     "split_class_counts": {split: dict(counts) for split, counts in split_counts.items()},
                     "integrity_scan": {"valid_images": len(deep["records"]), "corrupt_images": 0,
                                        "exact_duplicate_groups": len(deep["duplicates"]),
                                        "near_duplicate_groups": len(deep["near_duplicates"]),
                                        "average_hash_limit": "Heuristic only; cannot establish same-leaf identity."}})
    contract_path.write_text(json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "class_names.json").write_text(json.dumps({"class_names": reference["class_names"],
        "class_to_index": reference["class_to_index"]}, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "split_warnings.json").write_text(json.dumps({"warnings": warnings}, indent=2, ensure_ascii=False), encoding="utf-8")
    validation_summary = {
        "status": "DATASET_TREE_VALIDATED",
        "dataset_source": reference["source"],
        "dataset_variant": "color",
        "source_image_count": reference["total_images"],
        "valid_image_count": len(deep["records"]),
        "class_count": len(reference["class_names"]),
        "class_names": reference["class_names"],
        "class_to_index": reference["class_to_index"],
        "source_class_counts": reference["class_counts"],
        "split_class_counts": {split: dict(counts) for split, counts in split_counts.items()},
        "split_totals": {split: sum(counts.values()) for split, counts in split_counts.items()},
        "target_ratios": list(ratios),
        "seed": seed,
        "manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint": validation["dataset_fingerprint"],
        "dataset_version": contract["dataset_version"],
        "integrity_scan": contract["integrity_scan"],
        "warnings": warnings,
        "validation_notes": [
            "Every source image was decoded and hashed by the DEEP scan.",
            "Exact and average-hash groups were assigned wholly to one split.",
            "Average hash is heuristic and cannot establish same-leaf identity.",
        ],
    }
    (output / "validation_summary.json").write_text(
        json.dumps(validation_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"status": "READY", "manifest": str(manifest_path), "contract": str(contract_path),
            "validation_summary": str(output / "validation_summary.json"),
            "class_names": reference["class_names"], "class_counts": split_counts,
            "warnings": warnings, "integrity": contract["integrity_scan"]}

