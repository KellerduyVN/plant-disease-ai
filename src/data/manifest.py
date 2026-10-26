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
    """Split exact hashes; use only pixel-verified near pairs for safety decisions."""
    records = deep_result["records"]
    by_path = {str(Path(row["path"]).resolve()): row for row in records}
    by_sha = defaultdict(list)
    for record in records:
        if record["label"] not in class_to_index:
            raise ValueError(f"Dataset label is absent from canonical class mapping: {record['label']!r}")
        by_sha[record["sha256"]].append(record)
    sha_labels = {sha: {row["label"] for row in group} for sha, group in by_sha.items()}

    quarantined = defaultdict(set)
    audit = {"exact_conflicts": [], "near_pair_quarantine": [], "verified_near_pairs": [],
             "quarantined_samples": []}
    for sha, group in sorted(by_sha.items()):
        labels = sorted({row["label"] for row in group})
        if len(labels) > 1:
            quarantined[sha].add("exact_sha256_conflicting_labels")
            audit["exact_conflicts"].append({
                "sha256": sha, "labels": labels,
                "paths": sorted(Path(row["path"]).resolve().relative_to(root.resolve()).as_posix()
                                 for row in group),
                "action": "quarantined_all_records_without_relabeling",
            })

    near_edges = {}
    for pair in deep_result.get("near_duplicate_pairs", []):
        path_a, path_b = str(Path(pair["path_a"]).resolve()), str(Path(pair["path_b"]).resolve())
        if path_a not in by_path or path_b not in by_path:
            raise ValueError("Near-duplicate pair references a path absent from the deep-scan inventory")
        left, right = by_path[path_a], by_path[path_b]
        sha_a, sha_b = left["sha256"], right["sha256"]
        if sha_a == sha_b:
            continue
        key = tuple(sorted((sha_a, sha_b)))
        edge = near_edges.get(key)
        distance = int(pair["distance"])
        if edge is None or distance < edge["distance"]:
            ordered = (left, right) if sha_a == key[0] else (right, left)
            ordered_paths = (path_a, path_b) if sha_a == key[0] else (path_b, path_a)
            near_edges[key] = {"sha_a": key[0], "sha_b": key[1], "distance": distance,
                               "ssim": float(pair.get("ssim", 0.0)),
                               "mae_gray_0_255": float(pair.get("mae_gray_0_255", 255.0)),
                               "mae_rgb_0_255": float(pair.get("mae_rgb_0_255", 255.0)),
                               "path_a": Path(ordered_paths[0]).resolve().relative_to(root.resolve()).as_posix(),
                               "path_b": Path(ordered_paths[1]).resolve().relative_to(root.resolve()).as_posix(),
                               "label_a": ordered[0]["label"], "label_b": ordered[1]["label"]}

    cross_label_edges = []
    same_label_edges = []
    for edge in near_edges.values():
        labels_a, labels_b = sha_labels[edge["sha_a"]], sha_labels[edge["sha_b"]]
        if (len(labels_a) != 1 or len(labels_b) != 1 or labels_a != labels_b):
            quarantined[edge["sha_a"]].add("verified_duplicate_conflicting_labels")
            quarantined[edge["sha_b"]].add("verified_duplicate_conflicting_labels")
            cross_label_edges.append(edge)
        else:
            same_label_edges.append(edge)

    def assign(active_shas):
        class_groups = defaultdict(list)
        for sha in sorted(active_shas):
            group = by_sha[sha]
            class_groups[group[0]["label"]].append((sha, group))
        rng = random.Random(seed)
        split_by_sha = {}
        for label in class_to_index:
            groups_for_class = class_groups.get(label, [])
            rng.shuffle(groups_for_class)
            targets = [sum(len(group) for _, group in groups_for_class) * ratio for ratio in ratios]
            counts = [0, 0, 0]
            ordered = sorted(groups_for_class, key=lambda item: len(item[1]), reverse=True)
            for group_index, (sha, group) in enumerate(ordered):
                candidates = [0, 1, 2]
                if len(ordered) >= 3 and group_index < 3:
                    candidates = [group_index]
                chosen = min(candidates, key=lambda i:
                    ((counts[i] + len(group) - targets[i]) / max(targets[i], 1)) ** 2
                    + sum(((counts[j] - targets[j]) / max(targets[j], 1)) ** 2
                          for j in range(3) if j != i))
                counts[chosen] += len(group)
                split_by_sha[sha] = ("train", "validation", "test")[chosen]
        return split_by_sha

    active = {sha for sha in by_sha if not quarantined[sha]}
    # A direct same-label near edge may not cross splits. Remove both exact SHA groups
    # when the deterministic provisional assignment would separate that candidate.
    # Recompute after removals until no known near edge crosses a split.
    while True:
        split_by_sha = assign(active)
        crossing = [edge for edge in same_label_edges
                    if edge["sha_a"] in active and edge["sha_b"] in active
                    and split_by_sha[edge["sha_a"]] != split_by_sha[edge["sha_b"]]]
        if not crossing:
            break
        for edge in crossing:
            for sha in (edge["sha_a"], edge["sha_b"]):
                quarantined[sha].add("verified_duplicate_would_cross_splits")
                active.discard(sha)

    # If any endpoint in a connected verified-duplicate component is removed,
    # remove the linked verified records too so audit and manifest cannot disagree.
    changed = True
    while changed:
        changed = False
        for edge in near_edges.values():
            reasons = quarantined[edge["sha_a"]] | quarantined[edge["sha_b"]]
            if reasons:
                for sha in (edge["sha_a"], edge["sha_b"]):
                    if "verified_duplicate_component_quarantined" not in quarantined[sha]:
                        quarantined[sha].add("verified_duplicate_component_quarantined")
                        active.discard(sha)
                        changed = True

    rows = []
    split_counts = {split: Counter() for split in ("train", "validation", "test")}
    independent_groups = Counter()
    verified_parent = {sha: sha for sha in active}

    def find_verified(sha):
        while verified_parent[sha] != sha:
            verified_parent[sha] = verified_parent[verified_parent[sha]]
            sha = verified_parent[sha]
        return sha

    for edge in same_label_edges:
        if edge["sha_a"] in active and edge["sha_b"] in active:
            left_root, right_root = find_verified(edge["sha_a"]), find_verified(edge["sha_b"])
            if left_root != right_root:
                verified_parent[right_root] = left_root
    verified_component_paths = defaultdict(list)
    for sha in active:
        representative = find_verified(sha)
        verified_component_paths[representative].extend(
            Path(item["path"]).resolve().relative_to(root.resolve()).as_posix()
            for item in by_sha[sha])
    verified_group_ids = {
        representative: "grp-" + hashlib.sha256("\n".join(sorted(paths)).encode("utf-8")).hexdigest()[:16]
        for representative, paths in verified_component_paths.items()
    }
    counted_verified_groups = set()
    for sha in sorted(active):
        group = by_sha[sha]
        label = group[0]["label"]
        split = split_by_sha[sha]
        representative = find_verified(sha)
        if representative not in counted_verified_groups:
            independent_groups[label] += 1
            counted_verified_groups.add(representative)
        group_id = verified_group_ids[representative]
        for item in group:
            relative = Path(item["path"]).resolve().relative_to(root.resolve()).as_posix()
            rows.append({"path": relative, "label": label, "class_index": class_to_index[label],
                         "split": split, "sha256": sha, "group_id": group_id,
                         "width": item["size"][0], "height": item["size"][1]})
            split_counts[split][label] += 1

    warnings = []
    for label in class_to_index:
        if independent_groups[label] < 3:
            warnings.append({"class_name": label, "independent_groups": independent_groups[label],
                             "message": "Fewer than three independent exact-SHA groups remain; 70/15/15 cannot populate all splits safely."})
    remaining_count = len(rows)
    for split, ratio in zip(("train", "validation", "test"), ratios):
        total = sum(split_counts[split].values())
        if remaining_count and abs(total / remaining_count - ratio) > 0.03:
            warnings.append({"split": split, "target_ratio": ratio, "actual_ratio": total / remaining_count,
                             "message": "Quarantine and indivisible exact groups cause deviation from the target ratio."})

    for edge in near_edges.values():
        reasons = quarantined[edge["sha_a"]] | quarantined[edge["sha_b"]]
        if reasons:
            audit["near_pair_quarantine"].append({**edge,
                "action": "quarantined_verified_duplicate_component_without_relabeling",
                "reason": sorted(reasons)})
    for edge in near_edges.values():
        audit["verified_near_pairs"].append({**edge,
            "verification": "grayscale_thumbnail_ssim_and_mae",
            "action": "same_split_or_quarantined_if_conflicting_or_cross_split"})
    for sha, reasons in sorted(quarantined.items()):
        if not reasons:
            continue
        for item in by_sha[sha]:
            audit["quarantined_samples"].append({
                "path": Path(item["path"]).resolve().relative_to(root.resolve()).as_posix(),
                "label": item["label"], "sha256": sha, "reasons": sorted(reasons),
            })
    audit["summary"] = {
        "exact_conflicting_groups": len(audit["exact_conflicts"]),
        "near_candidate_pairs": int(deep_result.get("near_duplicate_candidate_count", 0)),
        "near_verified_pairs": int(deep_result.get("near_verification_counts", {}).get("verified", len(near_edges))),
        "near_rejected_pairs": int(deep_result.get("near_verification_counts", {}).get("rejected", 0)),
        "near_uncertain_pairs": int(deep_result.get("near_verification_counts", {}).get("uncertain", 0)),
        "near_verified_sha_edges": len(near_edges),
        "near_conflicting_label_pairs": len(cross_label_edges),
        "near_cross_split_pairs_quarantined": sum(
            "verified_duplicate_would_cross_splits" in edge.get("reason", [])
            for edge in audit["near_pair_quarantine"]),
        "quarantined_sample_count": len(audit["quarantined_samples"]),
        "retained_sample_count": len(rows),
    }
    def portable_sample(pair):
        return {**pair,
                "path_a": Path(pair["path_a"]).resolve().relative_to(root.resolve()).as_posix(),
                "path_b": Path(pair["path_b"]).resolve().relative_to(root.resolve()).as_posix()}
    audit["near_duplicate_review"] = {
        "verification": deep_result.get("near_verification", {}),
        "counts": deep_result.get("near_verification_counts", {}),
        "uncertain_sample": [portable_sample(pair) for pair in deep_result.get("near_uncertain_pair_samples", [])],
        "uncertain_samples_by_label": {
            key: [portable_sample(pair) for pair in pairs]
            for key, pairs in deep_result.get("near_uncertain_pair_samples_by_label", {}).items()},
        "rejected_sample": [portable_sample(pair) for pair in deep_result.get("near_rejected_pair_samples", [])],
        "samples_are_not_exhaustive": True,
    }
    return rows, split_counts, warnings, audit


def build_shared_manifest(dataset_root, summary_path, distribution_path, output_dir, *, seed=42,
                          ratios=RATIOS, logger=print, replace_existing=False,
                          deep_cache_path=None, reuse_deep_cache=False,
                          verify_deep_cache_hashes=False, deep_cache_source_id=None):
    """Deep-validate real dataset files and write portable shared metadata."""
    root, output = Path(dataset_root).resolve(), Path(output_dir)
    if len(ratios) != 3 or any(r < 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-8:
        raise ValueError("ratios must contain three nonnegative values summing to one")
    reference = load_eda_reference(summary_path, distribution_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    generated_names = ("manifest.csv", "dataset_contract.json", "class_names.json", "split_warnings.json",
                       "validation_summary.json", "quarantine_audit.json", "near_duplicate_audit.json")
    existing = [output / name for name in generated_names if (output / name).exists()]
    if existing and not replace_existing:
        raise FileExistsError("Refusing to overwrite existing shared metadata: " + ", ".join(map(str, existing)))
    inventory = fast_inventory(root, logger=logger)
    if inventory["status"] != "ok":
        raise ValueError("Dataset inventory is empty")
    if set(inventory["class_names"]) != set(reference["class_names"]) or inventory["class_counts"] != reference["class_counts"]:
        raise ValueError("Real dataset inventory differs from FAST EDA summary; contract generation stopped")
    deep = deep_scan(inventory, logger=logger, cache_path=deep_cache_path,
                     reuse_cache=reuse_deep_cache,
                     verify_cache_hashes=verify_deep_cache_hashes,
                     cache_source_id=deep_cache_source_id)
    if deep["errors"]:
        raise ValueError(f"Deep scan found {len(deep['errors'])} corrupt/unreadable images; no output written")
    if len(deep["records"]) != reference["total_images"]:
        raise ValueError("Deep scan usable-image count differs from EDA; no output written")
    rows, split_counts, warnings, quarantine_audit = _group_records(
        deep, root, reference["class_to_index"], seed, ratios)
    quarantined_count = quarantine_audit["summary"]["quarantined_sample_count"]
    if quarantined_count:
        warnings.append({"category": "duplicate_quarantine", "sample_count": quarantined_count,
                         "message": "Review quarantine_audit.json before any training or canonical release."})
    uncertain_count = int(deep.get("near_verification_counts", {}).get("uncertain", 0))
    if uncertain_count:
        warnings.append({"category": "near_duplicate_uncertain", "pair_count": uncertain_count,
                         "message": "Pixel verifier could not confidently accept/reject all hash candidates; review deterministic samples before release."})
    if logger:
        logger("Duplicate policy summary: "
               f"exact_conflicting_groups={quarantine_audit['summary']['exact_conflicting_groups']:,}, "
               f"near_candidate_pairs={quarantine_audit['summary']['near_candidate_pairs']:,}, "
               f"near_conflicting_label_pairs={quarantine_audit['summary']['near_conflicting_label_pairs']:,}, "
               f"near_cross_split_pairs_quarantined={quarantine_audit['summary']['near_cross_split_pairs_quarantined']:,}, "
               f"quarantined_samples={quarantined_count:,}, retained_samples={len(rows):,}.")
    retained_classes = {row["label"] for row in rows}
    missing_classes = sorted(set(reference["class_names"]) - retained_classes)
    if missing_classes:
        quarantine_audit["blocked_reason"] = "Quarantine policy removed all samples from one or more classes."
        output.mkdir(parents=True, exist_ok=True)
        audit_path = output / "quarantine_audit.json"
        audit_path.write_text(json.dumps(quarantine_audit, indent=2, ensure_ascii=False), encoding="utf-8")
        raise ValueError("Quarantine leaves no trainable sample for classes: " + ", ".join(missing_classes)
                         + f". Audit trail: {audit_path}")
    if not rows:
        raise ValueError("No eligible records remain after duplicate quarantine; no manifest written.")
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
    # A generator must never self-approve a canonical release; a human must review evidence.
    release_status = "REVIEW_REQUIRED"
    audit_path = output / "quarantine_audit.json"
    audit_path.write_text(json.dumps(quarantine_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    contract.update({"contract_version": "1.3", "dataset_source": reference["source"],
                     "source_eda": {"summary_sha256": reference["summary_sha256"],
                                    "class_distribution_sha256": reference["distribution_sha256"]},
                     "source_image_count": reference["total_images"], "class_count": len(reference["class_names"]),
                     "manifest_sample_count": len(rows), "release_status": release_status,
                     "quarantine_audit_sha256": _sha256(audit_path),
                     "split_class_counts": {split: dict(counts) for split, counts in split_counts.items()},
                     "integrity_scan": {"scanned_valid_images": len(deep["records"]), "corrupt_images": 0,
                                        "exact_duplicate_groups": len(deep["duplicates"]),
                                        "near_duplicate_candidate_pairs": deep["near_duplicate_candidate_count"],
                                        "near_duplicate_verified_pairs": deep["near_verification_counts"].get("verified", 0),
                                        "near_duplicate_rejected_pairs": deep["near_verification_counts"].get("rejected", 0),
                                        "near_duplicate_uncertain_pairs": deep["near_verification_counts"].get("uncertain", 0),
                                        "quarantined_images": quarantine_audit["summary"]["quarantined_sample_count"],
                                        "near_candidate_policy": "aHash only proposes candidates; grayscale pixel similarity verifies; only verified pairs affect quarantine/split; uncertain candidates block release",
                                        "near_verification": deep["near_verification"],
                                        "average_hash_limit": "64-bit grayscale candidate heuristic; cannot establish same-leaf identity.",
                                        "deep_cache_status": deep["cache_status"],
                                        "dataset_fingerprint": deep["dataset_fingerprint"]}})
    contract_path.write_text(json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "class_names.json").write_text(json.dumps({"class_names": reference["class_names"],
        "class_to_index": reference["class_to_index"]}, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "split_warnings.json").write_text(json.dumps({"warnings": warnings}, indent=2, ensure_ascii=False), encoding="utf-8")
    validation_summary = {
        "status": release_status,
        "dataset_source": reference["source"],
        "dataset_variant": "color",
        "source_image_count": reference["total_images"],
        "valid_image_count": len(deep["records"]),
        "manifest_sample_count": len(rows),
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
        "quarantine_summary": quarantine_audit["summary"],
        "quarantine_audit_sha256": contract["quarantine_audit_sha256"],
        "deep_scan_cache_status": deep["cache_status"],
        "warnings": warnings,
        "validation_notes": [
            "Every source image was decoded and hashed by the DEEP scan.",
            "Exact SHA-256 groups were kept in one split; cross-label exact groups were quarantined.",
            "aHash candidates were independently verified before any split/quarantine decision.",
            "Only pixel-verified conflicts or verified pairs that would cross splits were quarantined.",
            "Uncertain verifier results are sampled and keep the contract REVIEW_REQUIRED.",
            "Average hash and whole-image SSIM/MAE cannot establish same-leaf identity.",
        ],
    }
    (output / "validation_summary.json").write_text(
        json.dumps(validation_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    def portable_pair(pair):
        return {**pair,
                "path_a": Path(pair["path_a"]).resolve().relative_to(root.resolve()).as_posix(),
                "path_b": Path(pair["path_b"]).resolve().relative_to(root.resolve()).as_posix()}
    near_audit = {
        "status": "REVIEW_REQUIRED",
        "dataset_fingerprint": deep["dataset_fingerprint"],
        "candidate_count": deep["near_duplicate_candidate_count"],
        "counts": deep["near_verification_counts"],
        "verification": deep["near_verification"],
        "verified_pair_count": len(deep["near_duplicate_pairs"]),
        "verified_pair_sample": [portable_pair(pair) for pair in deep["near_duplicate_pairs"][:500]],
        "uncertain_pair_sample": quarantine_audit["near_duplicate_review"]["uncertain_sample"],
        "uncertain_same_label_pair_sample": quarantine_audit["near_duplicate_review"][
            "uncertain_samples_by_label"].get("same_label", []),
        "uncertain_cross_label_pair_sample": quarantine_audit["near_duplicate_review"][
            "uncertain_samples_by_label"].get("cross_label", []),
        "uncertain_pairs_complete": False,
        "rejected_pair_sample": quarantine_audit["near_duplicate_review"]["rejected_sample"],
        "samples_are_not_exhaustive": True,
        "release_note": "This report is evidence for human review; generator never marks the contract READY.",
    }
    (output / "near_duplicate_audit.json").write_text(
        json.dumps(near_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    near_audit_digest = _sha256(output / "near_duplicate_audit.json")
    contract["near_duplicate_audit_sha256"] = near_audit_digest
    contract_path.write_text(json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8")
    validation_summary["near_duplicate_audit_sha256"] = near_audit_digest
    (output / "validation_summary.json").write_text(
        json.dumps(validation_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"status": release_status, "manifest": str(manifest_path), "contract": str(contract_path),
            "validation_summary": str(output / "validation_summary.json"),
            "quarantine_audit": str(audit_path), "near_duplicate_audit": str(output / "near_duplicate_audit.json"),
            "class_names": reference["class_names"], "class_counts": split_counts,
            "warnings": warnings, "integrity": contract["integrity_scan"]}

