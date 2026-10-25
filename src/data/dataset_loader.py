"""PlantVillage directory scanning, integrity checks, and leakage-aware splits."""
from __future__ import annotations
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
import random
import os
from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def resolve_dataset_root(explicit=None):
    """Resolve explicit path, env override, then common Kaggle/Colab/Windows locations."""
    candidates = [explicit, os.environ.get("PLANTVILLAGE_ROOT"),
                  "/kaggle/input/plantvillage", "/content/PlantVillage",
                  str(Path.cwd() / "datasets" / "raw")]
    for candidate in candidates:
        if candidate and Path(candidate).expanduser().exists():
            return Path(candidate).expanduser().resolve()
    return Path(explicit or os.environ.get("PLANTVILLAGE_ROOT") or candidates[-1]).expanduser()


def label_mapping(class_names):
    """Stable, explicit class-to-index mapping shared by every data split/inference."""
    names = sorted(set(class_names))
    return {name: index for index, name in enumerate(names)}


def _average_hash(path):
    """Dependency-free 64-bit grayscale average hash for near-duplicate candidates."""
    with Image.open(path) as image:
        gray = image.convert("L").resize((8, 8), Image.Resampling.BILINEAR)
        pixels = gray.get_flattened_data()
    mean = sum(pixels) / len(pixels)
    value = 0
    for pixel in pixels:
        value = (value << 1) | int(pixel >= mean)
    return value


def _near_duplicate_groups(records, max_distance=5):
    """Cluster perceptually similar images; exact copies are included in grouping."""
    hashes=[]
    for record in records:
        try:
            hashes.append(_average_hash(record["path"]))
        except (OSError, ValueError, UnidentifiedImageError):
            hashes.append(None)
    parent=list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra != rb: parent[rb]=ra
    buckets=defaultdict(list)
    for i,value in enumerate(hashes):
        if value is None: continue
        # Candidate generation by four 16-bit bands; compare candidates across bands.
        candidates=set()
        for band in range(4):
            key=(band,(value >> (band*16)) & 0xffff)
            candidates.update(buckets[key])
            buckets[key].append(i)
        for j in candidates:
            if (value ^ hashes[j]).bit_count() <= max_distance:
                union(i,j)
    grouped=defaultdict(list)
    for i,record in enumerate(records): grouped[find(i)].append(record)
    return [items for items in grouped.values() if len(items)>1]


def scan_dataset(root):
    root = Path(root)
    if not root.exists():
        return {"status":"missing", "root":str(root), "message":f"Dataset not found: {root}", "records":[], "class_names":[], "class_counts":{}, "errors":[], "duplicates":[], "sizes":[]}
    records=[]; errors=[]; hashes=defaultdict(list); sizes=[]
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
        label=path.parent.name
        try:
            with Image.open(path) as im:
                im.verify()
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as im:
                size=list(im.size)
            sizes.append(size); hashes[digest].append(str(path))
            records.append({"path":str(path),"label":label,"sha256":digest,"size":size})
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            errors.append({"path":str(path),"error":str(exc)})
    classes=sorted({r["label"] for r in records}); counts=dict(sorted(Counter(r["label"] for r in records).items()))
    dup=[paths for paths in hashes.values() if len(paths)>1]
    near=_near_duplicate_groups(records)
    return {"status":"ok" if records else "empty", "root":str(root), "message":"" if records else f"No valid images found under {root}", "records":records, "class_names":classes, "class_to_index":label_mapping(classes), "class_counts":counts, "errors":errors, "duplicates":dup, "near_duplicates":[[r["path"] for r in group] for group in near], "sizes":sizes}


def split_records(records, ratios=(0.70,0.15,0.15), seed=42, group_key="group_id"):
    """Class-stratified group split; perceptual groups are computed when absent."""
    if len(ratios)!=3 or any(r<0 for r in ratios) or abs(sum(ratios)-1)>1e-8:
        raise ValueError("ratios must be three nonnegative values summing to 1")
    groups=defaultdict(list)
    if records and not any(record.get(group_key) for record in records):
        near=_near_duplicate_groups(records)
        group_ids={id(r): f"near-{i}" for i,items in enumerate(near) for r in items}
    else:
        group_ids={}
    for record in records:
        # Merge exact/perceptual duplicates regardless of class label so a copy
        # with a mislabeled folder cannot leak into another split.
        key=group_ids.get(id(record)) or record.get("sha256") or record.get(group_key) or record["path"]
        groups[key].append(record)
    by_label=defaultdict(list)
    for items in groups.values():
        labels={item["label"] for item in items}
        label="|".join(sorted(labels))
        by_label[label].append(items)
    rng=random.Random(seed); output={"train":[],"validation":[],"test":[]}
    for label,items in sorted(by_label.items()):
        rng.shuffle(items); n=len(items); a=round(n*ratios[0]); b=round(n*(ratios[0]+ratios[1]))
        for split_name, group in zip(("train","validation","test"),(items[:a],items[a:b],items[b:])):
            for item_group in group: output[split_name].extend(item_group)
    return output
