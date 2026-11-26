"""Fast directory inventory and optional deep integrity/leakage scan."""
from __future__ import annotations

import hashlib
import base64
import json
import os
import re
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VERSION_DIRS = {"color", "grayscale", "segmented"}
DEEP_SCAN_CACHE_SCHEMA_VERSION = 3
DEEP_SCAN_ALGORITHM_VERSION = 3
NEAR_DUPLICATE_ALGORITHM_VERSION = 4
NEAR_VERIFICATION_ALGORITHM_VERSION = 2
VERIFY_THUMBNAIL_SIZE = (32, 32)
VERIFY_COLOR_SIZE = (8, 8)
VERIFY_SSIM_THRESHOLD = 0.985
VERIFY_MAE_THRESHOLD = 4.0
VERIFY_COLOR_MAE_THRESHOLD = 8.0
UNCERTAIN_SSIM_FLOOR = 0.90
UNCERTAIN_MAE_CEILING = 15.0
UNCERTAIN_COLOR_MAE_CEILING = 32.0
NEAR_AUDIT_SAMPLE_LIMIT = 500


def _log(callback: Callable[[str], None] | None, message: str) -> None:
    if callback:
        callback(message)


def _has_class_image_structure(path):
    """Check only direct class directories and image filename extensions."""
    if not path.is_dir():
        return False
    class_dirs = 0
    try:
        with os.scandir(path) as classes:
            for class_entry in classes:
                if not class_entry.is_dir(follow_symlinks=False):
                    continue
                try:
                    with os.scandir(class_entry.path) as files:
                        for file_entry in files:
                            if Path(file_entry.name).suffix.lower() in IMAGE_EXTENSIONS and file_entry.is_file(follow_symlinks=False):
                                class_dirs += 1
                                break
                except OSError:
                    continue
    except OSError:
        return False
    return class_dirs > 0


def _label_from_relative(relative):
    """Return a stable label for direct class trees and crop/class trees."""
    parts = Path(relative).parts
    if len(parts) < 2:
        return None
    if len(parts) >= 3:
        return f"{parts[-3]}___{parts[-2]}"
    return parts[-2]


def _color_branches(base, *, max_depth=6):
    """Find directories named color using bounded directory-only traversal."""
    base = Path(base)
    found = []
    stack = [(base, 0)]
    while stack:
        directory, depth = stack.pop()
        if depth >= max_depth:
            continue
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    child = Path(entry.path)
                    if entry.name.lower() == "color":
                        if _has_class_image_structure(child):
                            found.append(child)
                    elif entry.name.lower() not in {"grayscale", "segmented"}:
                        stack.append((child, depth + 1))
        except OSError:
            continue
    return found


def _versions_for(color_path):
    parent = color_path.parent
    try:
        with os.scandir(parent) as entries:
            return sorted(entry.name.lower() for entry in entries
                          if entry.name.lower() in VERSION_DIRS and entry.is_dir(follow_symlinks=False))
    except OSError:
        return ["color"]


def discover_color_root(explicit=None, kaggle_input="/kaggle/input", logger=print, local_root=None):
    """Find a verified PlantVillage color branch without scanning image trees.

    An explicit/environment override is authoritative: invalid values fail with
    checked paths, rather than silently switching to a different dataset.
    Kaggle discovery walks directories only, bounded to plausible PlantVillage
    mounts and a small nesting depth; it never inventories or hashes images.
    """
    started = time.perf_counter()
    env_root = os.environ.get("PLANTVILLAGE_ROOT")
    raw_override = explicit if explicit is not None else env_root
    if raw_override:
        requested = Path(raw_override).expanduser()
        checked = [requested]
        candidates = []
        if requested.name.lower() == "color":
            candidates = [requested] if _has_class_image_structure(requested) else []
        elif requested.is_dir():
            candidates = _color_branches(requested)
            if requested.name.lower() in VERSION_DIRS and requested.name.lower() != "color":
                candidates = []
        _log(logger, f"PLANTVILLAGE_ROOT override checked: {requested}")
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"PLANTVILLAGE_ROOT must resolve to exactly one valid PlantVillage color branch; "
                f"found {len(candidates)}. Checked: {', '.join(map(str, checked))}. "
                "Set it to the dataset directory or its color directory."
            )
        selected = candidates[0].resolve()
        versions = _versions_for(selected)
    else:
        input_root = Path(kaggle_input)
        checked = []
        candidates = []
        ordered_kaggle_match = False
        if input_root.is_dir():
            # Kaggle's attached-dataset layout (observed in the user's runtime)
            # is /kaggle/input/datasets/<owner>/<dataset>/color. Prefer the
            # direct color tree; use the nested renamed folder only if direct
            # color does not have class directories containing image files.
            dataset_root = (input_root / "datasets" / "abdallahalidev"
                            / "plantvillage-dataset")
            preferred = dataset_root / "color"
            nested_fallback = dataset_root / "plantvillage dataset" / "color"
            checked.extend([preferred, nested_fallback])
            if _has_class_image_structure(preferred):
                candidates = [preferred]
                ordered_kaggle_match = True
            elif _has_class_image_structure(nested_fallback):
                candidates = [nested_fallback]
                ordered_kaggle_match = True

        if not candidates and input_root.is_dir():
            try:
                with os.scandir(input_root) as mounts:
                    for mount in mounts:
                        if not mount.is_dir(follow_symlinks=False):
                            continue
                        normalized = mount.name.lower().replace("_", "-")
                        if "plantvillage" not in normalized:
                            continue
                        mount_path = Path(mount.path)
                        checked.append(mount_path)
                        if mount.name.lower() == "color" and _has_class_image_structure(mount_path):
                            candidates.append(mount_path)
                        else:
                            candidates.extend(_color_branches(mount_path))
            except OSError:
                pass
        # The explicitly ordered direct/fallback roots above are mutually
        # exclusive; preserve ambiguity errors for other legacy mount layouts.
        unique = ([candidates[0].resolve()] if ordered_kaggle_match else
                  sorted({path.resolve() for path in candidates}))
        if len(unique) > 1:
            raise RuntimeError("Multiple valid color branches found under PlantVillage mounts; set PLANTVILLAGE_ROOT: "
                               + ", ".join(map(str, unique)))
        if unique:
            selected = unique[0]
        else:
            if input_root.is_dir() and not checked:
                with os.scandir(input_root) as mounts:
                    checked.extend(str(Path(entry.path)) for entry in mounts
                                   if entry.is_dir(follow_symlinks=False))
            known_mount = any(path.is_dir() for path in (
                input_root / "datasets" / "abdallahalidev" / "plantvillage-dataset",
                input_root / "datasets" / "abdallahalidev" / "plantvillage-dataset" / "plantvillage dataset",
            ))
            named_mount = any("plantvillage" in Path(path).name.lower().replace("_", "-")
                              for path in checked)
            if input_root.is_dir() and not known_mount and not named_mount:
                raise RuntimeError(
                    "DATASET_NOT_ATTACHED: no PlantVillage dataset mount was found under "
                    f"{input_root}. Detected input directories: {checked or 'none'}. "
                    "Attach abdallahalidev/plantvillage-dataset in the Kaggle notebook Input panel, "
                    "or set PLANTVILLAGE_ROOT to the verified dataset/color directory."
                )
            if input_root.is_dir():
                raise FileNotFoundError(
                    "DATASET_LAYOUT_NOT_RECOGNIZED: a PlantVillage-named mount exists, but no valid "
                    f"color/class/image branch was found. Checked mounts: {checked}. "
                    "Review the diagnostic cell and set PLANTVILLAGE_ROOT to the verified color branch."
                )
            fallback = Path(local_root) if local_root else Path.cwd() / "datasets" / "raw"
            checked.append(fallback)
            branches = []
            if fallback.name.lower() == "color" and _has_class_image_structure(fallback):
                branches = [fallback]
            elif fallback.is_dir():
                branches = _color_branches(fallback)
            if len(branches) == 1:
                selected = branches[0].resolve()
            else:
                raise FileNotFoundError("No valid PlantVillage color branch found. Checked: "
                                        + ", ".join(map(str, checked))
                                        + ". Attach the Kaggle dataset or set PLANTVILLAGE_ROOT.")
        versions = _versions_for(selected)

    _log(logger, f"Dataset root selected: {selected} (discovery {time.perf_counter()-started:.2f}s)")
    if versions:
        _log(logger, f"Image versions present: {versions}; scanning only: color")
    return selected, versions


def fast_inventory(root, logger=print, progress_every=5000):
    """Count supported files by immediate class folder without decoding or hashing."""
    root = Path(root)
    if not root.is_dir():
        return {"status": "missing", "root": str(root), "class_counts": {}, "class_names": [],
                "sample_paths": {}, "total_images": 0, "elapsed_seconds": 0.0}
    started = time.perf_counter()
    stack = [root]
    counts = Counter()
    samples = {}
    visited = 0
    image_count = 0
    _log(logger, "FAST scan started: filename/extension inventory only; no image decode or hashing.")
    while stack:
        directory = stack.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    visited += 1
                    suffix = Path(entry.name).suffix.lower()
                    if suffix in IMAGE_EXTENSIONS:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        relative = Path(entry.path).relative_to(root)
                        if len(relative.parts) < 2:
                            continue
                        label = _label_from_relative(relative)
                        if label is None:
                            continue
                        counts[label] += 1
                        image_count += 1
                        samples.setdefault(label, entry.path)
                        if progress_every and image_count % progress_every == 0:
                            _log(logger, f"FAST progress: {image_count:,} image files; {visited:,} entries; "
                                         f"{time.perf_counter()-started:.1f}s")
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
        except OSError as exc:
            _log(logger, f"FAST scan warning for {directory}: {exc}")
    elapsed = time.perf_counter() - started
    names = sorted(counts)
    _log(logger, f"FAST scan complete: {image_count:,} files, {len(names)} observed classes, {elapsed:.2f}s.")
    return {"status": "ok" if image_count else "empty", "root": str(root),
            "class_counts": dict(sorted(counts.items())), "class_names": names,
            "class_to_index": {name: i for i, name in enumerate(names)},
            "sample_paths": samples, "total_images": image_count,
            "entries_visited": visited, "elapsed_seconds": elapsed}


def _average_hash(path):
    with Image.open(path) as image:
        gray = image.convert("L").resize((8, 8), Image.Resampling.BILINEAR)
        pixels = gray.get_flattened_data()
    mean = sum(pixels) / len(pixels)
    value = 0
    for pixel in pixels:
        value = (value << 1) | int(pixel >= mean)
    return value


def _verification_thumbnail(image):
    gray = image.convert("L").resize(VERIFY_THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
    return base64.b64encode(gray.tobytes()).decode("ascii")


def _verification_color_thumbnail(image):
    rgb = image.convert("RGB").resize(VERIFY_COLOR_SIZE, Image.Resampling.LANCZOS)
    return base64.b64encode(rgb.tobytes()).decode("ascii")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _records_fingerprint(records):
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda item: item["path"]):
        digest.update(record["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(record["label"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(record["sha256"].lower().encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _source_stat_fingerprint(paths, root):
    digest = hashlib.sha256()
    for path, label in sorted(paths, key=lambda item: Path(item[0]).resolve()
                              .relative_to(root.resolve()).as_posix()):
        relative = Path(path).resolve().relative_to(root.resolve()).as_posix()
        stat = Path(path).stat()
        line = f"{relative}\0{label}\0{stat.st_size}\0{stat.st_mtime_ns}\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def _records_stat_fingerprint(records, root):
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda item: item["path"]):
        relative = Path(record["path"]).resolve().relative_to(root.resolve()).as_posix()
        line = f"{relative}\0{record['label']}\0{record['stat_size']}\0{record['stat_mtime_ns']}\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def _cache_digest(payload):
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_deep_cache(cache_path, paths, root, max_hamming, logger, cache_source_id=None,
                     verify_hashes=False, fallback_allowed=True):
    """Verify cache integrity and stat fingerprint; optionally recompute all image SHA-256."""
    cache_path = Path(cache_path)
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        checksum = payload.pop("cache_sha256", None)
        if checksum != _cache_digest(payload):
            raise ValueError("cache payload checksum mismatch")
        if payload.get("cache_schema_version") != DEEP_SCAN_CACHE_SCHEMA_VERSION:
            raise ValueError("cache schema version changed")
        if payload.get("deep_scan_algorithm_version") != DEEP_SCAN_ALGORITHM_VERSION:
            raise ValueError("deep scan algorithm version changed")
        if payload.get("near_duplicate_algorithm_version") != NEAR_DUPLICATE_ALGORITHM_VERSION:
            raise ValueError("near duplicate algorithm version changed")
        if payload.get("near_verification_algorithm_version") != NEAR_VERIFICATION_ALGORITHM_VERSION:
            raise ValueError("near duplicate verification algorithm version changed")
        if payload.get("max_hamming") != max_hamming:
            raise ValueError("near duplicate threshold changed")
        if payload.get("dataset_root") != str(root.resolve()):
            raise ValueError("dataset root differs from cache; caches are bound to the original mount path")
        if payload.get("cache_source_id") != cache_source_id:
            raise ValueError("dataset source/version identifier differs from cache")
        cached = payload.get("records")
        if not isinstance(cached, list):
            raise ValueError("cache records are missing")
        if payload.get("record_count") != len(cached):
            raise ValueError("cache record count is inconsistent")
        cached_by_path = {}
        for item in cached:
            if not isinstance(item, dict):
                raise ValueError("cache record has an invalid shape")
            relative = item.get("path")
            if (not isinstance(relative, str) or relative in cached_by_path
                    or not isinstance(item.get("label"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", "")))
                    or not isinstance(item.get("phash"), int)
                    or not 0 <= item["phash"] < 2**64
                    or not isinstance(item.get("verification_thumbnail"), str)
                    or len(item["verification_thumbnail"]) != 4 * ((VERIFY_THUMBNAIL_SIZE[0] * VERIFY_THUMBNAIL_SIZE[1] + 2) // 3)
                    or not isinstance(item.get("verification_color_thumbnail"), str)
                    or len(item["verification_color_thumbnail"]) != 4 * ((VERIFY_COLOR_SIZE[0] * VERIFY_COLOR_SIZE[1] * 3 + 2) // 3)
                    or not isinstance(item.get("size"), list) or len(item["size"]) != 2
                    or any(not isinstance(v, int) or v <= 0 for v in item["size"])
                    or not isinstance(item.get("stat_size"), int)
                    or not isinstance(item.get("stat_mtime_ns"), int)):
                raise ValueError("cache record fields are invalid")
            cached_by_path[relative] = item
        expected = {}
        for path, label in paths:
            relative = Path(path).resolve().relative_to(root.resolve()).as_posix()
            if relative in expected:
                raise ValueError("source inventory contains duplicate relative paths")
            expected[relative] = label
        if set(cached_by_path) != set(expected):
            raise ValueError("source inventory paths differ from cache")
        if any(cached_by_path[relative]["label"] != label for relative, label in expected.items()):
            raise ValueError("source class labels differ from cache")

        current_stat_fingerprint = _source_stat_fingerprint(paths, root)
        if current_stat_fingerprint != payload.get("source_stat_fingerprint"):
            raise ValueError("source path/label/size/mtime inventory differs from cache")

        records = []
        started = time.perf_counter()
        for index, (relative, label) in enumerate(sorted(expected.items()), 1):
            item = cached_by_path[relative]
            path = root / Path(*Path(relative).parts)
            current_stat = path.stat()
            if current_stat.st_size != item["stat_size"] or current_stat.st_mtime_ns != item["stat_mtime_ns"]:
                raise ValueError(f"source image stat changed: {relative}")
            current_sha = item["sha256"]
            if verify_hashes:
                current_sha = _sha256_file(path)
                if current_sha != item["sha256"]:
                    raise ValueError(f"source image SHA-256 changed: {relative}")
            records.append({"path": str(path), "label": label, "sha256": current_sha,
                            "phash": item["phash"], "verification_thumbnail": item["verification_thumbnail"],
                            "verification_color_thumbnail": item["verification_color_thumbnail"],
                            "size": item["size"],
                            "stat_size": current_stat.st_size, "stat_mtime_ns": current_stat.st_mtime_ns})
            if index % 5000 == 0:
                _log(logger, f"DEEP cache integrity progress: {index:,}/{len(expected):,}; "
                             f"{time.perf_counter()-started:.1f}s")
        if _records_fingerprint([dict(row, path=Path(row["path"]).resolve()
                                      .relative_to(root.resolve()).as_posix()) for row in records]) != payload.get("dataset_fingerprint"):
            raise ValueError("dataset fingerprint differs from cache")
        verification = "full SHA-256" if verify_hashes else "mount/inventory/stat fingerprint"
        _log(logger, f"DEEP cache validated: {verification} checked for {len(records):,} images; "
                     f"no image decode/hash performed during cache reuse in {time.perf_counter()-started:.2f}s.")
        return records
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        if fallback_allowed:
            _log(logger, f"DEEP cache miss: {exc}; a fresh decode and scan may be needed.")
        else:
            _log(logger, f"DEEP cache miss: {exc}; strict cache-hit mode forbids decode/hash fallback.")
        return None


def _write_deep_cache(cache_path, records, root, max_hamming, logger, cache_source_id=None):
    """Atomically save verified per-image results; never cache unreadable inputs."""
    if not cache_path:
        return
    cache_path = Path(cache_path)
    portable_records = []
    for row in records:
        portable_records.append({
            "path": Path(row["path"]).resolve().relative_to(root.resolve()).as_posix(),
            "label": row["label"], "sha256": row["sha256"],
            "phash": row["phash"], "verification_thumbnail": row["verification_thumbnail"],
            "verification_color_thumbnail": row["verification_color_thumbnail"],
            "size": row["size"],
            "stat_size": row["stat_size"], "stat_mtime_ns": row["stat_mtime_ns"],
        })
    portable_records.sort(key=lambda item: item["path"])
    payload = {
        "cache_schema_version": DEEP_SCAN_CACHE_SCHEMA_VERSION,
        "deep_scan_algorithm_version": DEEP_SCAN_ALGORITHM_VERSION,
        "near_duplicate_algorithm_version": NEAR_DUPLICATE_ALGORITHM_VERSION,
        "near_verification_algorithm_version": NEAR_VERIFICATION_ALGORITHM_VERSION,
        "max_hamming": max_hamming,
        "dataset_root": str(root.resolve()),
        "cache_source_id": cache_source_id,
        "source_stat_fingerprint": _records_stat_fingerprint(records, root),
        "dataset_fingerprint": _records_fingerprint(portable_records),
        "record_count": len(portable_records),
        "records": portable_records,
    }
    payload["cache_sha256"] = _cache_digest(payload)
    temporary = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=cache_path.parent,
                                         prefix=cache_path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, cache_path)
        _log(logger, f"DEEP cache saved: {cache_path} ({len(records):,} records).")
    except OSError as exc:
        _log(logger, f"DEEP cache write warning: {exc}")
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _iter_near_duplicate_candidates(records, max_hamming=5):
    """Yield aHash candidate pairs; a candidate is not evidence of duplication.

    Six bands guarantee that a pair at Hamming distance <= 5 shares at least one
    complete band: five changed bits can affect at most five of six bands. This
    deliberately favors candidate recall; the independent pixel verifier follows.
    """
    buckets = defaultdict(list)
    if not 0 <= max_hamming <= 5:
        raise ValueError("The six-band candidate index supports max_hamming from 0 through 5")
    bands = ((0, 11), (11, 11), (22, 11), (33, 11), (44, 10), (54, 10))
    for index, record in enumerate(records):
        value = record["phash"]
        candidates = set()
        for band, (shift, width) in enumerate(bands):
            key = (band, (value >> shift) & ((1 << width) - 1))
            candidates.update(buckets[key])
            buckets[key].append(index)
        for other in sorted(candidates):
            if record["sha256"] == records[other]["sha256"]:
                continue
            distance = (value ^ records[other]["phash"]).bit_count()
            if distance <= max_hamming:
                yield {"left": other, "right": index, "distance": distance}


def _near_duplicate_pairs(records, max_hamming=5):
    """Compatibility helper returning the first-stage candidate list for small tests."""
    return list(_iter_near_duplicate_candidates(records, max_hamming=max_hamming))


def _ssim_batch(left, right):
    import numpy as np

    x = left.astype(np.float32)
    y = right.astype(np.float32)
    mean_x, mean_y = x.mean(axis=(1, 2)), y.mean(axis=(1, 2))
    centered_x = x - mean_x[:, None, None]
    centered_y = y - mean_y[:, None, None]
    var_x = np.mean(centered_x * centered_x, axis=(1, 2))
    var_y = np.mean(centered_y * centered_y, axis=(1, 2))
    cov = np.mean(centered_x * centered_y, axis=(1, 2))
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    numerator = (2 * mean_x * mean_y + c1) * (2 * cov + c2)
    denominator = (mean_x * mean_x + mean_y * mean_y + c1) * (var_x + var_y + c2)
    return numerator / np.maximum(denominator, 1e-12)


def _verify_near_duplicate_candidates(records, max_hamming=5, *, batch_size=2048,
                                      logger=print, progress_every=250000,
                                      collect_all_uncertain=False):
    """Verify aHash candidates using aligned grayscale SSIM/MAE under D4 transforms.

    High-confidence matches require both SSIM >= 0.985 and MAE <= 4/255. Clear
    non-matches are rejected; the intermediate band is reported as uncertain and
    blocks release until reviewed. This is a whole-image verifier, not leaf identity.
    """
    import numpy as np

    if not records:
        return {"verified_pairs": [], "uncertain_pair_samples": [],
                "uncertain_pair_samples_by_label": {"same_label": [], "cross_label": []},
                "uncertain_pairs_all": [], "rejected_pair_samples": [],
                "counts": {"candidates": 0, "verified": 0, "uncertain": 0, "rejected": 0,
                           "verified_same_label": 0, "verified_cross_label": 0,
                           "uncertain_same_label": 0, "uncertain_cross_label": 0,
                           "rejected_same_label": 0, "rejected_cross_label": 0},
                "verification": {"algorithm_version": NEAR_VERIFICATION_ALGORITHM_VERSION,
                                 "thumbnail": f"grayscale {VERIFY_THUMBNAIL_SIZE[0]}x{VERIFY_THUMBNAIL_SIZE[1]}",
                                 "verified_rule": {"ssim_min": VERIFY_SSIM_THRESHOLD,
                                                   "grayscale_mae_max": VERIFY_MAE_THRESHOLD,
                                                   "rgb_thumbnail_mae_max": VERIFY_COLOR_MAE_THRESHOLD},
                                 "uncertain_rule": {"ssim_min": UNCERTAIN_SSIM_FLOOR,
                                                    "grayscale_mae_max": UNCERTAIN_MAE_CEILING,
                                                    "rgb_thumbnail_mae_max": UNCERTAIN_COLOR_MAE_CEILING}}}
    features = np.stack([
        np.frombuffer(base64.b64decode(row["verification_thumbnail"], validate=True), dtype=np.uint8)
        .reshape(VERIFY_THUMBNAIL_SIZE[1], VERIFY_THUMBNAIL_SIZE[0]) for row in records
    ])
    color_features = np.stack([
        np.frombuffer(base64.b64decode(row["verification_color_thumbnail"], validate=True), dtype=np.uint8)
        .reshape(VERIFY_COLOR_SIZE[1], VERIFY_COLOR_SIZE[0], 3) for row in records
    ])
    verified, uncertain_by_label, uncertain_all, rejected = [], {"same_label": [], "cross_label": []}, [], []
    counts = Counter()
    batch = []

    def flush(items):
        if not items:
            return
        left = features[[pair["left"] for pair in items]]
        right = features[[pair["right"] for pair in items]]
        left_color = color_features[[pair["left"] for pair in items]]
        right_color = color_features[[pair["right"] for pair in items]]
        verified_mask = np.zeros(len(items), dtype=bool)
        uncertain_mask = np.zeros(len(items), dtype=bool)
        best_ssim = np.full(len(items), -1.0, dtype=np.float32)
        best_mae = np.full(len(items), np.inf, dtype=np.float32)
        best_color_mae = np.full(len(items), np.inf, dtype=np.float32)
        for rotation in range(4):
            oriented = np.rot90(right, rotation, axes=(1, 2))
            color_oriented = np.rot90(right_color, rotation, axes=(1, 2))
            for flip in (False, True):
                transformed = np.flip(oriented, axis=2) if flip else oriented
                color_transformed = np.flip(color_oriented, axis=2) if flip else color_oriented
                similarity = _ssim_batch(left, transformed)
                mae = np.mean(np.abs(left.astype(np.int16) - transformed.astype(np.int16)), axis=(1, 2))
                color_mae = np.mean(np.abs(left_color.astype(np.int16) - color_transformed.astype(np.int16)),
                                    axis=(1, 2, 3))
                matched = ((similarity >= VERIFY_SSIM_THRESHOLD) & (mae <= VERIFY_MAE_THRESHOLD)
                           & (color_mae <= VERIFY_COLOR_MAE_THRESHOLD))
                plausible = ((similarity >= UNCERTAIN_SSIM_FLOOR) & (mae <= UNCERTAIN_MAE_CEILING)
                             & (color_mae <= UNCERTAIN_COLOR_MAE_CEILING))
                verified_mask |= matched
                uncertain_mask |= plausible & ~matched
                better = similarity > best_ssim
                best_ssim[better] = similarity[better]
                best_mae[better] = mae[better]
                best_color_mae[better] = color_mae[better]
        for index, pair in enumerate(items):
            entry = {**pair, "ssim": round(float(best_ssim[index]), 6),
                     "mae_gray_0_255": round(float(best_mae[index]), 4),
                     "mae_rgb_0_255": round(float(best_color_mae[index]), 4)}
            label_key = "same_label" if records[pair["left"]]["label"] == records[pair["right"]]["label"] else "cross_label"
            if verified_mask[index]:
                counts["verified"] += 1
                counts[f"verified_{label_key}"] += 1
                verified.append(entry)
            elif uncertain_mask[index]:
                counts["uncertain"] += 1
                counts[f"uncertain_{label_key}"] += 1
                if collect_all_uncertain:
                    uncertain_all.append(entry)
                if collect_all_uncertain or len(uncertain_by_label[label_key]) < NEAR_AUDIT_SAMPLE_LIMIT:
                    uncertain_by_label[label_key].append(entry)
            else:
                counts["rejected"] += 1
                counts[f"rejected_{label_key}"] += 1
                if len(rejected) < NEAR_AUDIT_SAMPLE_LIMIT:
                    rejected.append(entry)

    for pair in _iter_near_duplicate_candidates(records, max_hamming=max_hamming):
        counts["candidates"] += 1
        batch.append(pair)
        if len(batch) >= batch_size:
            flush(batch)
            batch.clear()
        if progress_every and counts["candidates"] % progress_every == 0:
            _log(logger, f"Near duplicate verification: {counts['candidates']:,} candidates; "
                         f"verified={counts['verified']:,}, uncertain={counts['uncertain']:,}, "
                         f"rejected={counts['rejected']:,}.")
    flush(batch)
    for key in ("candidates", "verified", "uncertain", "rejected",
                "verified_same_label", "verified_cross_label",
                "uncertain_same_label", "uncertain_cross_label",
                "rejected_same_label", "rejected_cross_label"):
        counts.setdefault(key, 0)
    uncertain_samples = (uncertain_by_label["same_label"][:NEAR_AUDIT_SAMPLE_LIMIT // 2]
                         + uncertain_by_label["cross_label"][:NEAR_AUDIT_SAMPLE_LIMIT // 2])
    return {"verified_pairs": verified, "uncertain_pair_samples": uncertain_samples,
            "uncertain_pair_samples_by_label": uncertain_by_label,
            "uncertain_pairs_all": uncertain_all if collect_all_uncertain else None,
            "rejected_pair_samples": rejected,
            "counts": dict(counts), "verification": {
                "algorithm_version": NEAR_VERIFICATION_ALGORITHM_VERSION,
                "thumbnail": {"grayscale": f"{VERIFY_THUMBNAIL_SIZE[0]}x{VERIFY_THUMBNAIL_SIZE[1]}",
                              "rgb": f"{VERIFY_COLOR_SIZE[0]}x{VERIFY_COLOR_SIZE[1]}"},
                "transforms": ["rot90", "rot180", "rot270", "horizontal_flip_each"],
                "verified_rule": {"ssim_min": VERIFY_SSIM_THRESHOLD,
                                  "grayscale_mae_max": VERIFY_MAE_THRESHOLD,
                                  "rgb_thumbnail_mae_max": VERIFY_COLOR_MAE_THRESHOLD},
                "uncertain_rule": {"ssim_min": UNCERTAIN_SSIM_FLOOR,
                                   "grayscale_mae_max": UNCERTAIN_MAE_CEILING,
                                   "rgb_thumbnail_mae_max": UNCERTAIN_COLOR_MAE_CEILING},
                "uncertain_sample_limit": NEAR_AUDIT_SAMPLE_LIMIT,
            }}


def deep_scan(inventory, logger=print, progress_every=1000, max_hamming=5,
              cache_path=None, reuse_cache=False, verify_cache_hashes=False,
              cache_source_id=None, require_cache_hit=False, collect_all_uncertain=False):
    """Decode/hash images, then report direct perceptual candidate pairs (no chaining)."""
    if not 0 <= max_hamming <= 5:
        raise ValueError("The six-band candidate index supports max_hamming from 0 through 5")
    enumeration_started = time.perf_counter()
    _log(logger, "DEEP file enumeration started.")
    paths = []
    root = Path(inventory["root"])
    stack = [root]
    entries_seen = 0
    while stack:
        directory = stack.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    entries_seen += 1
                    if Path(entry.name).suffix.lower() in IMAGE_EXTENSIONS:
                        if entry.is_file(follow_symlinks=False):
                            relative = Path(entry.path).relative_to(root)
                            if len(relative.parts) >= 2:
                                label = _label_from_relative(relative)
                                if label is not None:
                                    paths.append((entry.path, label))
                    elif entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    if progress_every and entries_seen % (progress_every * 5) == 0:
                        _log(logger, f"DEEP enumeration progress: {entries_seen:,} entries; "
                                     f"{len(paths):,} image candidates; "
                                     f"{time.perf_counter()-enumeration_started:.1f}s")
        except OSError as exc:
            _log(logger, f"DEEP scan warning for {directory}: {exc}")

    paths.sort(key=lambda item: Path(item[0]).resolve().relative_to(root.resolve()).as_posix())
    enumeration_elapsed = time.perf_counter() - enumeration_started
    _log(logger, f"DEEP file enumeration complete: {len(paths):,} candidates, "
                 f"{enumeration_elapsed:.2f}s.")
    started = time.perf_counter()
    _log(logger, f"DEEP integrity scan started for {len(paths):,} images: decode, SHA-256, average hash.")
    records = (_load_deep_cache(cache_path, paths, root, max_hamming, logger,
                                cache_source_id=cache_source_id,
                                verify_hashes=verify_cache_hashes,
                                fallback_allowed=not require_cache_hit)
               if reuse_cache and cache_path else None)
    if require_cache_hit and records is None:
        raise RuntimeError("COMPATIBLE_DEEP_CACHE_REQUIRED: cache was absent, invalid, or incompatible; "
                           "no image decode/hash scan was started.")
    errors = []
    cache_hit = records is not None
    if records is None:
        records = []
        exact = defaultdict(list)
        for index, (path, label) in enumerate(paths, 1):
            try:
                stat_before = Path(path).stat()
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    size = list(image.size)
                    verification_thumbnail = _verification_thumbnail(image)
                    verification_color_thumbnail = _verification_color_thumbnail(image)
                sha = _sha256_file(path)
                phash = _average_hash(path)
                stat = Path(path).stat()
                if (stat.st_size, stat.st_mtime_ns) != (stat_before.st_size, stat_before.st_mtime_ns):
                    raise OSError(f"Image changed during deep scan: {path}")
                record = {"path": path, "label": label, "sha256": sha, "phash": phash,
                          "verification_thumbnail": verification_thumbnail,
                          "verification_color_thumbnail": verification_color_thumbnail, "size": size,
                          "stat_size": stat.st_size, "stat_mtime_ns": stat.st_mtime_ns}
                records.append(record)
                exact[sha].append(path)
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                errors.append({"path": path, "error": str(exc)})
            if progress_every and index % progress_every == 0:
                _log(logger, f"DEEP progress: {index:,}/{len(paths):,}; errors={len(errors)}; "
                             f"{time.perf_counter()-started:.1f}s")
        if not errors:
            _write_deep_cache(cache_path, records, root, max_hamming, logger,
                              cache_source_id=cache_source_id)
    else:
        exact = defaultdict(list)
        for record in records:
            exact[record["sha256"]].append(record["path"])

    near_result = _verify_near_duplicate_candidates(records, max_hamming=max_hamming, logger=logger,
                                                    collect_all_uncertain=collect_all_uncertain)
    near_pairs = []
    for pair in near_result["verified_pairs"]:
        near_pairs.append({"path_a": records[pair["left"]]["path"],
                           "path_b": records[pair["right"]]["path"],
                           "label_a": records[pair["left"]]["label"],
                           "label_b": records[pair["right"]]["label"],
                           "distance": pair["distance"], "ssim": pair["ssim"],
                           "mae_gray_0_255": pair["mae_gray_0_255"],
                           "mae_rgb_0_255": pair["mae_rgb_0_255"]})
    uncertain_pairs = []
    for pair in near_result["uncertain_pair_samples"]:
        uncertain_pairs.append({"path_a": records[pair["left"]]["path"],
                                "path_b": records[pair["right"]]["path"],
                                "label_a": records[pair["left"]]["label"],
                                "label_b": records[pair["right"]]["label"],
                                "distance": pair["distance"], "ssim": pair["ssim"],
                                "mae_gray_0_255": pair["mae_gray_0_255"],
                                "mae_rgb_0_255": pair["mae_rgb_0_255"]})
    uncertain_pairs_by_label = {"same_label": [], "cross_label": []}
    for category, pairs in near_result["uncertain_pair_samples_by_label"].items():
        uncertain_pairs_by_label[category] = [{
            "path_a": records[pair["left"]]["path"], "path_b": records[pair["right"]]["path"],
            "label_a": records[pair["left"]]["label"], "label_b": records[pair["right"]]["label"],
            "distance": pair["distance"], "ssim": pair["ssim"],
            "mae_gray_0_255": pair["mae_gray_0_255"], "mae_rgb_0_255": pair["mae_rgb_0_255"],
        } for pair in pairs]
    uncertain_pairs_all = None
    if near_result["uncertain_pairs_all"] is not None:
        uncertain_pairs_all = []
        for pair in near_result["uncertain_pairs_all"]:
            uncertain_pairs_all.append({
                "path_a": records[pair["left"]]["path"], "path_b": records[pair["right"]]["path"],
                "label_a": records[pair["left"]]["label"], "label_b": records[pair["right"]]["label"],
                "distance": pair["distance"], "ssim": pair["ssim"],
                "mae_gray_0_255": pair["mae_gray_0_255"], "mae_rgb_0_255": pair["mae_rgb_0_255"],
            })
    rejected_pairs = []
    for pair in near_result["rejected_pair_samples"]:
        rejected_pairs.append({"path_a": records[pair["left"]]["path"],
                               "path_b": records[pair["right"]]["path"],
                               "label_a": records[pair["left"]]["label"],
                               "label_b": records[pair["right"]]["label"],
                               "distance": pair["distance"], "ssim": pair["ssim"],
                               "mae_gray_0_255": pair["mae_gray_0_255"],
                               "mae_rgb_0_255": pair["mae_rgb_0_255"]})
    elapsed = time.perf_counter() - started
    _log(logger, f"DEEP scan complete: valid={len(records):,}, errors={len(errors):,}, "
                 f"exact_groups={sum(len(v)>1 for v in exact.values()):,}, "
                 f"near_candidates={near_result['counts'].get('candidates', 0):,}, "
                 f"verified={len(near_pairs):,}, uncertain={near_result['counts'].get('uncertain', 0):,}, "
                 f"rejected={near_result['counts'].get('rejected', 0):,}, "
                 f"cache={'hit' if cache_hit else 'miss'}, {elapsed:.2f}s.")
    return {"records": records, "errors": errors,
            "duplicates": [paths for paths in exact.values() if len(paths) > 1],
            "near_duplicates": [[pair["path_a"], pair["path_b"]] for pair in near_pairs],
            "near_duplicate_pairs": near_pairs,
            "near_duplicate_candidate_count": near_result["counts"].get("candidates", 0),
            "near_verification_counts": near_result["counts"],
            "near_uncertain_pair_samples": uncertain_pairs,
            "near_uncertain_pair_samples_by_label": uncertain_pairs_by_label,
            "near_uncertain_pairs_all": uncertain_pairs_all,
            "near_rejected_pair_samples": rejected_pairs,
            "near_verification": near_result["verification"],
            "cache_status": "hit" if cache_hit else "miss",
            "dataset_fingerprint": _records_fingerprint([
                dict(record, path=Path(record["path"]).resolve().relative_to(root.resolve()).as_posix())
                for record in records]),
            "enumeration_elapsed_seconds": enumeration_elapsed,
            "elapsed_seconds": elapsed, "total_elapsed_seconds": enumeration_elapsed + elapsed}
