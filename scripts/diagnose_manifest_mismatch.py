#!/usr/bin/env python3
"""Diagnose mismatch between dataset files on disk and manifest.csv (TD-001).

Read-only. Does not modify any file.

Usage:
    python scripts/diagnose_manifest_mismatch.py ^
        --dataset-root "C:/path/to/PlantVillage/color" ^
        --manifest artifacts/kaggle_bridge/sprint10_inputs/manifest.csv ^
        --quick

    python scripts/diagnose_manifest_mismatch.py ^
        --dataset-root "C:/path/to/PlantVillage/color" ^
        --manifest artifacts/kaggle_bridge/sprint10_inputs/manifest.csv ^
        --hash-cache artifacts/visual_qa/hash_cache.json ^
        --json-out artifacts/visual_qa/mismatch_report.json ^
        --md-out artifacts/visual_qa/mismatch_report.md

Exit codes:
    0 = dataset and manifest fully aligned
    1 = mismatch detected
    2 = fatal error (cannot scan dataset or read manifest)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
CACHE_VERSION = 1


def normalize_path(p: str) -> str:
    """Cross-platform normalization: forward slash, strip, lowercase.

    Case-insensitive matching is safe on Windows (repo verified on Win11).
    On case-sensitive FS this may over-match; document before running on Linux.
    """
    return p.replace("\\", "/").strip("/").lower()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def load_hash_cache(cache_path: Path | None) -> dict[str, dict[str, Any]]:
    if cache_path is None or not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if data.get("version") != CACHE_VERSION:
            return {}
        return data.get("entries", {})
    except Exception:
        return {}


def save_hash_cache(cache_path: Path | None, entries: dict[str, dict[str, Any]], root: str) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": CACHE_VERSION, "root": root, "entries": entries}
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def scan_dataset(root: Path, do_hash: bool, cache: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return {normalized_rel_path: {rel_path, abs_path, size, mtime, sha256?}}"""
    index: dict[str, dict[str, Any]] = {}
    count = 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in IMAGE_EXTS:
                continue
            abs_path = Path(dirpath) / fn
            rel_path = abs_path.relative_to(root).as_posix()
            key = normalize_path(rel_path)
            try:
                st = abs_path.stat()
            except OSError:
                continue
            entry = {
                "rel_path": rel_path,
                "abs_path": str(abs_path),
                "size": st.st_size,
                "mtime": st.st_mtime,
                "sha256": None,
            }
            if do_hash:
                cached = cache.get(key)
                if (
                    cached
                    and cached.get("size") == st.st_size
                    and cached.get("mtime") == st.st_mtime
                    and cached.get("sha256")
                ):
                    entry["sha256"] = cached["sha256"]
                else:
                    try:
                        entry["sha256"] = sha256_file(abs_path)
                        cache[key] = {
                            "sha256": entry["sha256"],
                            "size": st.st_size,
                            "mtime": st.st_mtime,
                        }
                    except OSError as exc:
                        print(f"  ! cannot hash {abs_path}: {exc}", file=sys.stderr)
            index[key] = entry
            count += 1
            if do_hash and count % 1000 == 0:
                print(f"\r  Scanned {count} images...", end="", flush=True)
    if do_hash and count >= 1000:
        print()
    return index


def load_manifest(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if "path" not in fields:
            raise SystemExit(f"FATAL: manifest missing 'path' column. Got: {fields}")
        return list(reader)


def find_suffix_len(manifest_path: str, dataset_keys: set[str]) -> int | None:
    parts = normalize_path(manifest_path).split("/")
    for i in range(len(parts)):
        suffix = "/".join(parts[i:])
        if suffix in dataset_keys:
            return len(parts) - i
    return None


def auto_detect_prefix_len(
    manifest_paths: list[str], dataset_keys: set[str], sample: int = 500
) -> int | None:
    lengths: Counter[int] = Counter()
    for p in manifest_paths[:sample]:
        n = find_suffix_len(p, dataset_keys)
        if n is not None:
            lengths[n] += 1
    if not lengths:
        return None
    return lengths.most_common(1)[0][0]


def apply_prefix(manifest_path: str, prefix_len: int | None) -> str:
    parts = normalize_path(manifest_path).split("/")
    if prefix_len is None or prefix_len >= len(parts):
        return "/".join(parts)
    return "/".join(parts[-prefix_len:])


def compare(
    manifest_rows: list[dict[str, str]],
    dataset_index: dict[str, dict[str, Any]],
    prefix_len: int | None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "extra_in_dataset": [],
        "missing_from_dataset": [],
        "hash_mismatch": [],
        "rename_candidates": [],
        "dataset_duplicate_hashes": [],
        "split_distribution": {},
        "class_distribution": {},
        "matched": 0,
    }

    normalized_rows = []
    for row in manifest_rows:
        normalized_rows.append({**row, "_norm": apply_prefix(row["path"], prefix_len)})
    manifest_keys = {r["_norm"] for r in normalized_rows}
    norm_to_row = {r["_norm"]: r for r in normalized_rows}
    dataset_keys = set(dataset_index.keys())

    # 1. Extras / missing / hash mismatches
    for k in dataset_keys - manifest_keys:
        report["extra_in_dataset"].append(dataset_index[k]["rel_path"])

    for k in manifest_keys - dataset_keys:
        report["missing_from_dataset"].append(norm_to_row[k]["path"])

    for row in normalized_rows:
        k = row["_norm"]
        if k in dataset_index:
            report["matched"] += 1
            manifest_hash = (row.get("sha256") or "").lower().strip()
            disk_hash = dataset_index[k].get("sha256")
            if manifest_hash and disk_hash and manifest_hash != disk_hash.lower():
                report["hash_mismatch"].append(
                    {
                        "path": row["path"],
                        "manifest_sha256": manifest_hash,
                        "disk_sha256": disk_hash,
                    }
                )

    # 2. Rename candidates (hash matches, path differs)
    if any(d["sha256"] for d in dataset_index.values()):
        manifest_by_hash: dict[str, list[str]] = defaultdict(list)
        for row in normalized_rows:
            h = (row.get("sha256") or "").lower().strip()
            if h:
                manifest_by_hash[h].append(row["path"])
        dataset_by_hash: dict[str, list[str]] = defaultdict(list)
        for entry in dataset_index.values():
            h = entry.get("sha256")
            if h:
                dataset_by_hash[h.lower()].append(entry["rel_path"])

        for h, mp in manifest_by_hash.items():
            if h not in dataset_by_hash:
                continue
            dp = dataset_by_hash[h]
            if set(normalize_path(p) for p in mp) != set(normalize_path(p) for p in dp):
                report["rename_candidates"].append(
                    {"sha256": h, "manifest_paths": mp, "disk_paths": dp}
                )

    # 3. Duplicate content within dataset
    hash_counts = Counter(d["sha256"] for d in dataset_index.values() if d["sha256"])
    for h, c in hash_counts.items():
        if c > 1:
            report["dataset_duplicate_hashes"].append(
                {
                    "sha256": h,
                    "count": c,
                    "paths": [d["rel_path"] for d in dataset_index.values() if d["sha256"] == h],
                }
            )

    # 4. Distribution sanity
    report["split_distribution"] = dict(Counter(r.get("split", "?") for r in manifest_rows))
    report["class_distribution"] = dict(Counter(r.get("label", "?") for r in manifest_rows))

    return report


def print_report(report: dict[str, Any], dataset_count: int, manifest_count: int,
                 prefix_len: int | None, do_hash: bool) -> None:
    print()
    print("=" * 72)
    print("DATASET / MANIFEST MISMATCH DIAGNOSTIC")
    print("=" * 72)
    print(f"  Dataset images on disk : {dataset_count}")
    print(f"  Manifest rows          : {manifest_count}")
    print(f"  Matched (path exact)   : {report['matched']}")
    if prefix_len is not None:
        print(f"  Prefix strip (auto)    : last {prefix_len} path components")
    else:
        print("  Prefix strip (auto)    : none")
    print(f"  Hashing enabled        : {do_hash}")
    print()
    print(f"  Extra in dataset       : {len(report['extra_in_dataset'])}")
    print(f"  Missing from dataset   : {len(report['missing_from_dataset'])}")
    print(f"  Hash mismatches        : {len(report['hash_mismatch'])}")
    print(f"  Rename candidates      : {len(report['rename_candidates'])}")
    print(f"  Duplicate hashes       : {len(report['dataset_duplicate_hashes'])}")
    print("=" * 72)
    print()

    if report["extra_in_dataset"]:
        print(f"❌ {len(report['extra_in_dataset'])} FILE(S) ON DISK NOT IN MANIFEST:")
        for p in sorted(report["extra_in_dataset"]):
            print(f"   + {p}")
        print()

    if report["missing_from_dataset"]:
        print(f"❌ {len(report['missing_from_dataset'])} ROW(S) IN MANIFEST NOT ON DISK:")
        for p in sorted(report["missing_from_dataset"]):
            print(f"   - {p}")
        print()

    if report["hash_mismatch"]:
        print(f"⚠️  {len(report['hash_mismatch'])} HASH MISMATCH(ES):")
        for item in report["hash_mismatch"]:
            print(f"   path: {item['path']}")
            print(f"     manifest: {item['manifest_sha256']}")
            print(f"     disk    : {item['disk_sha256']}")
        print()

    if report["rename_candidates"]:
        print(f"⚠️  {len(report['rename_candidates'])} RENAME CANDIDATE(S):")
        for item in report["rename_candidates"]:
            print(f"   sha256: {item['sha256'][:16]}...")
            print(f"     in manifest: {item['manifest_paths']}")
            print(f"     on disk    : {item['disk_paths']}")
        print()

    if report["dataset_duplicate_hashes"]:
        print(f"ℹ️  {len(report['dataset_duplicate_hashes'])} DUPLICATE HASH(ES) WITHIN DATASET:")
        for item in report["dataset_duplicate_hashes"][:10]:
            print(f"   {item['sha256'][:16]}... x{item['count']}: {item['paths']}")
        if len(report["dataset_duplicate_hashes"]) > 10:
            print(f"   ... and {len(report['dataset_duplicate_hashes']) - 10} more (see JSON)")
        print()

    total = (
        len(report["extra_in_dataset"])
        + len(report["missing_from_dataset"])
        + len(report["hash_mismatch"])
        + len(report["rename_candidates"])
    )
    if total == 0:
        print("✅ DATASET AND MANIFEST FULLY ALIGNED. Nothing to fix.")
    else:
        print(f"🚦 {total} ISSUE(S) FOUND. Next steps:")
        if report["extra_in_dataset"]:
            print("   → Decide: add to manifest (rebuild) OR quarantine these files")
        if report["missing_from_dataset"]:
            print("   → Restore missing files OR remove rows from manifest")
        if report["hash_mismatch"]:
            print("   → Investigate hash mismatches (corrupt file? wrong sha?)")
        if report["rename_candidates"]:
            print("   → Confirm renames are legit, then update manifest paths")
    print()


def write_json(path: Path, report: dict[str, Any], meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"meta": meta, "report": report}, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"  JSON report → {path}")


def write_md(path: Path, report: dict[str, Any], meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Dataset / Manifest Mismatch Report",
        "",
        f"- Dataset root: `{meta['dataset_root']}`",
        f"- Manifest: `{meta['manifest']}`",
        f"- Images on disk: **{meta['dataset_count']}**",
        f"- Manifest rows: **{meta['manifest_count']}**",
        f"- Matched (path exact): **{report['matched']}**",
        f"- Hashing enabled: **{meta['do_hash']}**",
        f"- Generated: {meta['timestamp']}",
        "",
        "## Summary",
        "",
        "| Category | Count |",
        "|---|---:|",
        f"| Extra in dataset | {len(report['extra_in_dataset'])} |",
        f"| Missing from dataset | {len(report['missing_from_dataset'])} |",
        f"| Hash mismatches | {len(report['hash_mismatch'])} |",
        f"| Rename candidates | {len(report['rename_candidates'])} |",
        f"| Duplicate hashes | {len(report['dataset_duplicate_hashes'])} |",
        "",
    ]

    if report["extra_in_dataset"]:
        lines.append("## Extra in dataset (on disk, not in manifest)")
        lines.append("")
        for p in sorted(report["extra_in_dataset"]):
            lines.append(f"- `{p}`")
        lines.append("")

    if report["missing_from_dataset"]:
        lines.append("## Missing from dataset (in manifest, not on disk)")
        lines.append("")
        for p in sorted(report["missing_from_dataset"]):
            lines.append(f"- `{p}`")
        lines.append("")

    if report["hash_mismatch"]:
        lines.append("## Hash mismatches")
        lines.append("")
        lines.append("| Path | Manifest SHA256 | Disk SHA256 |")
        lines.append("|---|---|---|")
        for item in report["hash_mismatch"]:
            lines.append(
                f"| `{item['path']}` | `{item['manifest_sha256']}` | `{item['disk_sha256']}` |"
            )
        lines.append("")

    if report["rename_candidates"]:
        lines.append("## Rename candidates")
        lines.append("")
        for item in report["rename_candidates"]:
            lines.append(f"### `{item['sha256'][:16]}...`")
            lines.append(f"- In manifest: `{item['manifest_paths']}`")
            lines.append(f"- On disk: `{item['disk_paths']}`")
            lines.append("")

    if report["dataset_duplicate_hashes"]:
        lines.append("## Duplicate hashes within dataset")
        lines.append("")
        lines.append("| SHA256 | Count | Paths |")
        lines.append("|---|---:|---|")
        for item in report["dataset_duplicate_hashes"]:
            lines.append(f"| `{item['sha256'][:16]}...` | {item['count']} | `{item['paths']}` |")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Markdown report → {path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset-root", required=True, type=Path, help="Path to color/ folder")
    ap.add_argument("--manifest", required=True, type=Path, help="Path to manifest.csv")
    ap.add_argument("--quick", action="store_true", help="Path-only compare (skip SHA256)")
    ap.add_argument("--hash-cache", type=Path, default=None, help="SHA256 cache file")
    ap.add_argument("--json-out", type=Path, default=None, help="Write JSON report")
    ap.add_argument("--md-out", type=Path, default=None, help="Write Markdown report")
    ap.add_argument("--no-fail", action="store_true", help="Exit 0 even on mismatch")
    args = ap.parse_args(argv)

    root = args.dataset_root.resolve()
    if not root.is_dir():
        print(f"FATAL: dataset root not found: {root}", file=sys.stderr)
        return 2
    if not args.manifest.is_file():
        print(f"FATAL: manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    do_hash = not args.quick
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    print(f"Scanning dataset: {root}")
    cache = load_hash_cache(args.hash_cache) if do_hash else {}
    dataset_index = scan_dataset(root, do_hash, cache)
    if do_hash:
        active_cache = {k: v for k, v in cache.items() if k in dataset_index}
        save_hash_cache(args.hash_cache, active_cache, str(root))
    print(f"  → {len(dataset_index)} images indexed")

    print(f"Loading manifest: {args.manifest}")
    manifest_rows = load_manifest(args.manifest)
    print(f"  → {len(manifest_rows)} rows loaded")

    print("Auto-detecting path prefix...")
    prefix_len = auto_detect_prefix_len(
        [r["path"] for r in manifest_rows], set(dataset_index.keys())
    )
    if prefix_len is not None:
        print(f"  → stripping to last {prefix_len} components")
    else:
        print("  → no prefix strip applied")

    report = compare(manifest_rows, dataset_index, prefix_len)

    meta = {
        "timestamp": timestamp,
        "dataset_root": str(root),
        "manifest": str(args.manifest.resolve()),
        "dataset_count": len(dataset_index),
        "manifest_count": len(manifest_rows),
        "do_hash": do_hash,
        "prefix_len": prefix_len,
    }

    print_report(report, len(dataset_index), len(manifest_rows), prefix_len, do_hash)

    if args.json_out:
        write_json(args.json_out, report, meta)
    if args.md_out:
        write_md(args.md_out, report, meta)

    has_mismatch = bool(
        report["extra_in_dataset"]
        or report["missing_from_dataset"]
        or report["hash_mismatch"]
        or report["rename_candidates"]
    )
    if has_mismatch and not args.no_fail:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())