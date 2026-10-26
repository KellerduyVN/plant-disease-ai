"""Stage only the code and EDA references needed by the Kaggle manifest notebook."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from shutil import copy2


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "scripts/build_dataset_manifest.py",
    "scripts/audit_near_duplicates.py",
    "scripts/summarize_experiments.py",
    "src/__init__.py",
    "src/data/__init__.py",
    "src/data/contract.py",
    "src/data/eda_scan.py",
    "src/data/manifest.py",
    "src/data/preprocessing.py",
    "src/models/__init__.py",
    "src/models/cnn.py",
    "src/models/mobilenetv2.py",
    "src/training/__init__.py",
    "src/training/experiment_tracking.py",
    "src/training/train.py",
    "configs/train_cnn.yaml",
    "configs/train_mobilenetv2.yaml",
    "dataset_kaggle/dataset_summary.json",
    "dataset_kaggle/class_distribution.csv",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/kaggle_bridge/manifest_source",
                        help="New output directory for the small source-only Kaggle dataset package")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing package directory: {output}")
    missing = [relative for relative in SOURCE_FILES if not (ROOT / relative).is_file()]
    if missing:
        raise FileNotFoundError("Required source files missing: " + ", ".join(missing))

    files = {}
    for relative in SOURCE_FILES:
        source = ROOT / relative
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, destination)
        files[relative.replace("\\", "/")] = {"sha256": sha256(destination), "size_bytes": destination.stat().st_size}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                                text=True, capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    payload = {"package_schema_version": 2, "source_commit": commit,
               "dataset_images_included": False, "files": files}
    (output / "source_package_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Source package ready: {output}")
    print(f"Files copied: {len(files)}; PlantVillage images included: no")
    print("Upload this directory as a private Kaggle dataset, then set PLANT_DISEASE_PROJECT_ROOT "
          "to the mounted directory containing scripts/ and src/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
