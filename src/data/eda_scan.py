"""Fast directory inventory and optional deep integrity/leakage scan."""
from __future__ import annotations

import hashlib
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VERSION_DIRS = {"color", "grayscale", "segmented"}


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
                        label = relative.parts[-2]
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


def deep_scan(inventory, logger=print, progress_every=1000, max_hamming=5):
    """Decode, hash, and perceptually group files; intended as an explicit slow pass."""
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
                                paths.append((entry.path, relative.parts[-2]))
                    elif entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    if progress_every and entries_seen % (progress_every * 5) == 0:
                        _log(logger, f"DEEP enumeration progress: {entries_seen:,} entries; "
                                     f"{len(paths):,} image candidates; "
                                     f"{time.perf_counter()-enumeration_started:.1f}s")
        except OSError as exc:
            _log(logger, f"DEEP scan warning for {directory}: {exc}")

    enumeration_elapsed = time.perf_counter() - enumeration_started
    _log(logger, f"DEEP file enumeration complete: {len(paths):,} candidates, "
                 f"{enumeration_elapsed:.2f}s.")
    started = time.perf_counter()
    _log(logger, f"DEEP integrity scan started for {len(paths):,} images: decode, SHA-256, average hash.")
    records = []
    errors = []
    exact = defaultdict(list)
    for index, (path, label) in enumerate(paths, 1):
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                size = list(image.size)
            digest = hashlib.sha256()
            with open(path, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            sha = digest.hexdigest()
            phash = _average_hash(path)
            record = {"path": path, "label": label, "sha256": sha, "phash": phash, "size": size}
            records.append(record)
            exact[sha].append(path)
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            errors.append({"path": path, "error": str(exc)})
        if progress_every and index % progress_every == 0:
            _log(logger, f"DEEP progress: {index:,}/{len(paths):,}; errors={len(errors)}; "
                         f"{time.perf_counter()-started:.1f}s")

    parent = list(range(len(records)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    buckets = defaultdict(list)
    for index, record in enumerate(records):
        value = record["phash"]
        candidates = set()
        for band in range(4):
            key = (band, (value >> (band * 16)) & 0xFFFF)
            candidates.update(buckets[key])
            buckets[key].append(index)
        for other in candidates:
            if (value ^ records[other]["phash"]).bit_count() <= max_hamming:
                union(index, other)
    grouped = defaultdict(list)
    for index, record in enumerate(records):
        grouped[find(index)].append(record)
    near = [[record["path"] for record in group] for group in grouped.values() if len(group) > 1]
    elapsed = time.perf_counter() - started
    _log(logger, f"DEEP scan complete: valid={len(records):,}, errors={len(errors):,}, "
                 f"exact_groups={sum(len(v)>1 for v in exact.values()):,}, "
                 f"near_groups={len(near):,}, {elapsed:.2f}s.")
    return {"records": records, "errors": errors,
            "duplicates": [paths for paths in exact.values() if len(paths) > 1],
            "near_duplicates": near, "enumeration_elapsed_seconds": enumeration_elapsed,
            "elapsed_seconds": elapsed, "total_elapsed_seconds": enumeration_elapsed + elapsed}
