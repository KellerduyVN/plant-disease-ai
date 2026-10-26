import csv
import json
import random
from pathlib import Path

import pytest
from PIL import Image

from src.data.manifest import build_shared_manifest, load_eda_reference


def _fixture(tmp_path, classes=("z_class", "a_class", "m_class"), per_class=4):
    root = tmp_path / "color"
    rng = random.Random(123)
    counts = {}
    for class_index, name in enumerate(classes):
        directory = root / name
        directory.mkdir(parents=True)
        for index in range(per_class):
            pixels = [((rng.randrange(256), rng.randrange(256), rng.randrange(256))) for _ in range(24 * 24)]
            Image.new("RGB", (24, 24)).putdata(pixels)
            image = Image.new("RGB", (24, 24))
            image.putdata(pixels)
            image.save(directory / f"{index}.png")
        counts[name] = per_class
    summary = tmp_path / "dataset_summary.json"
    distribution = tmp_path / "class_distribution.csv"
    summary.write_text(json.dumps({"root": "/kaggle/example/color", "total_images": sum(counts.values()),
        "class_names": list(classes), "class_to_index": {name: i for i, name in enumerate(classes)},
        "class_counts": counts, "scanned_version": "color", "scan_mode": "FAST"}), encoding="utf-8")
    with distribution.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class_name", "image_count"])
        writer.writerows(counts.items())
    return root, summary, distribution


def test_eda_json_csv_consistency_and_order(tmp_path):
    _, summary, distribution = _fixture(tmp_path)
    result = load_eda_reference(summary, distribution)
    assert result["class_names"] == ["z_class", "a_class", "m_class"]
    assert result["class_to_index"] == {"z_class": 0, "a_class": 1, "m_class": 2}


def test_eda_disagreement_stops_contract(tmp_path):
    _, summary, distribution = _fixture(tmp_path)
    distribution.write_text("class_name,image_count\nz_class,5\na_class,4\nm_class,4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="do not match"):
        load_eda_reference(summary, distribution)


def test_manifest_generation_portable_mapping_and_duplicate_grouping(tmp_path):
    root, summary, distribution = _fixture(tmp_path)
    duplicate = root / "z_class" / "duplicate.png"
    duplicate.write_bytes((root / "z_class" / "0.png").read_bytes())
    # Update EDA counts to reflect the real test fixture inventory.
    data = json.loads(summary.read_text(encoding="utf-8"))
    data["total_images"] += 1
    data["class_counts"]["z_class"] += 1
    summary.write_text(json.dumps(data), encoding="utf-8")
    rows = list(csv.reader(distribution.open(encoding="utf-8")))
    rows[1][1] = "5"
    with distribution.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(rows)
    out = tmp_path / "out"
    result = build_shared_manifest(root, summary, distribution, out, logger=None)
    with (out / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    assert result["status"] == "REVIEW_REQUIRED"
    assert all(not Path(row["path"]).is_absolute() and "\\" not in row["path"] for row in manifest)
    assert [(row["label"], int(row["class_index"])) for row in manifest if row["label"] == "z_class"]
    duplicate_rows = [row for row in manifest if row["path"].startswith("z_class/")
                      and (row["path"].endswith("0.png") or row["path"].endswith("duplicate.png"))]
    assert len({row["split"] for row in duplicate_rows}) == 1
    class_contract = json.loads((out / "class_names.json").read_text(encoding="utf-8"))
    assert class_contract["class_names"] == ["z_class", "a_class", "m_class"]
    summary = json.loads((out / "validation_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == result["status"]
    assert summary["manifest_sample_count"] == len(manifest)
    assert sum(summary["split_totals"].values()) == len(manifest)
    assert summary["manifest_sha256"]
    assert (out / "quarantine_audit.json").is_file()
    assert (out / "near_duplicate_audit.json").is_file()
    contract = json.loads((out / "dataset_contract.json").read_text(encoding="utf-8"))
    assert contract["release_status"] == "REVIEW_REQUIRED"


def test_corrupt_image_prevents_outputs(tmp_path):
    root, summary, distribution = _fixture(tmp_path, classes=("only",), per_class=3)
    (root / "only" / "bad.png").write_bytes(b"not an image")
    data = json.loads(summary.read_text(encoding="utf-8"))
    data["total_images"] += 1
    data["class_counts"]["only"] += 1
    summary.write_text(json.dumps(data), encoding="utf-8")
    distribution.write_text("class_name,image_count\nonly,4\n", encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="corrupt/unreadable"):
        build_shared_manifest(root, summary, distribution, out, logger=None)
    assert not (out / "manifest.csv").exists()


def test_small_class_warns_when_independent_groups_cannot_fill_splits(tmp_path):
    root, summary, distribution = _fixture(tmp_path, classes=("only",), per_class=2)
    out = tmp_path / "out"
    result = build_shared_manifest(root, summary, distribution, out, logger=None)
    assert any("Fewer than three" in item["message"] for item in result["warnings"])
    assert len({row["split"] for row in csv.DictReader((out / "manifest.csv").open(encoding="utf-8"))}) < 3
