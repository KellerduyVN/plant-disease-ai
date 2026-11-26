"""Create EDA metadata for a nested Tomato/Corn dataset tree."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.eda_scan import fast_inventory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    inventory = fast_inventory(args.dataset_root, logger=print)
    if inventory["status"] != "ok":
        raise SystemExit("Dataset is missing or empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = inventory["class_names"]
    summary = {
        "dataset_source": "local/tomato_corn",
        "root": str(args.dataset_root.resolve()),
        "total_images": inventory["total_images"],
        "class_names": names,
        "class_to_index": {name: index for index, name in enumerate(names)},
        "class_counts": inventory["class_counts"],
        "scanned_version": "color",
        "scan_mode": "FAST",
        "available_versions": [],
    }
    (args.output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "class_distribution.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class_name", "image_count"])
        writer.writerows((name, inventory["class_counts"][name]) for name in names)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
