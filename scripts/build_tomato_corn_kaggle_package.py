"""Build a private, GPU-ready Kaggle package for the 14-class Corn/Tomato subset."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "datasets" / "splits" / "tomato_corn_14"
DATASET_ROOT = ROOT / "datasets" / "raw" / "tomato_corn"
OUTPUT_ROOT = ROOT / "artifacts" / "kaggle_bridge" / "tomato_corn_14"

SOURCE_FILES = [
    "src/__init__.py", "src/data/__init__.py", "src/data/contract.py", "src/data/eda_scan.py",
    "src/data/manifest.py", "src/data/preprocessing.py", "src/data/dataset_loader.py",
    "src/models/__init__.py", "src/models/cnn.py", "src/models/mobilenetv2.py",
    "src/training/__init__.py", "src/training/train.py", "src/training/experiment_tracking.py",
    "scripts/audit_near_duplicates.py", "scripts/preflight_kaggle_bundle.py",
    "scripts/package_preliminary_artifacts.py", "configs/train_cnn.yaml", "configs/train_mobilenetv2.yaml",
    "notebooks/06_kaggle_tomato_corn_14_gpu_training.ipynb",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def notebook_source() -> str:
    return r'''from pathlib import Path
import subprocess, sys

PROJECT = next((p / "project" for p in Path("/kaggle/input").rglob("package_manifest.json")), None)
if PROJECT is None:
    package_zips = list(Path("/kaggle/input").rglob("tomato_corn_14_gpu_package.zip"))
    if len(package_zips) == 1:
        extracted = Path("/kaggle/working/tomato_corn_14/package")
        extracted.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(package_zips[0]) as archive:
            archive.extractall(extracted)
        PROJECT = extracted / "project"
if PROJECT is None:
    raise FileNotFoundError("Cannot find project package mount containing package_manifest.json")
PROJECT = PROJECT.resolve()
sys.path.insert(0, str(PROJECT))

dataset_candidates = []
for p in Path("/kaggle/input").rglob("tomato_corn"):
    if (p / "Corn").is_dir() and (p / "Tomato").is_dir():
        dataset_candidates.append(p.resolve())
if not dataset_candidates:
    for p in Path("/kaggle/input").rglob("Corn"):
        if p.is_dir() and (p.parent / "Tomato").is_dir():
            dataset_candidates.append(p.parent.resolve())
if len(set(dataset_candidates)) != 1:
    raise RuntimeError(f"Expected exactly one Corn/Tomato dataset mount, found: {dataset_candidates}")
DATASET = dataset_candidates[0]
BUNDLE = PROJECT / "bundle"
print("Project:", PROJECT)
print("Dataset:", DATASET)

import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__, "GPUs:", gpus)
if not gpus:
    raise RuntimeError("GPU_NOT_VISIBLE_TO_TENSORFLOW: enable Kaggle GPU accelerator")

subprocess.run([sys.executable, str(PROJECT / "scripts" / "preflight_kaggle_bundle.py"),
                "--bundle", str(BUNDLE), "--dataset-root", str(DATASET),
                "--expected-classes", "14"], check=True)

audit = BUNDLE / "all_uncertain.json"
runs = Path("/kaggle/working/tomato_corn_14/runs")
runs.mkdir(parents=True, exist_ok=True)
for model, config, batch in (("cnn", "train_cnn.yaml", "32"), ("mobilenetv2", "train_mobilenetv2.yaml", "16")):
    run_id = f"{model}-tomato-corn-5ep"
    command = [sys.executable, "-u", "-m", "src.training.train", "--model", model,
               "--config", str(PROJECT / "configs" / config), "--dataset-root", str(DATASET),
               "--manifest", str(BUNDLE / "manifest.csv"), "--output-dir", str(runs),
               "--run-id", run_id, "--seed", "42", "--device", "gpu",
               "--preliminary-experiment", "--uncertain-audit", str(audit),
               "--epochs", "5", "--batch-size", batch, "--allow-weight-download"]
    print("Running:", " ".join(command))
    subprocess.run(command, cwd=PROJECT, check=True)
print("Training complete. Download /kaggle/working/tomato_corn_14/runs")
'''


def build(output: Path) -> Path:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing package: {output}")
    contract_path = MANIFEST_DIR / "dataset_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("release_status") != "REVIEW_REQUIRED":
        raise ValueError("Expected REVIEW_REQUIRED contract for preliminary Kaggle training")
    if contract.get("class_count") != 14 or len(contract.get("class_names", [])) != 14:
        raise ValueError("Expected the 14-class Corn/Tomato contract")
    required = [MANIFEST_DIR / name for name in
                ("manifest.csv", "dataset_contract.json", "quarantine_audit.json",
                 "near_duplicate_audit.json")]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing subset artifact(s): " + ", ".join(missing))
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset root missing: {DATASET_ROOT}")

    stage = output.parent / (output.stem + "_stage")
    if stage.exists():
        raise FileExistsError(f"Refusing to overwrite staging directory: {stage}")
    (stage / "project" / "bundle").mkdir(parents=True)
    for relative in SOURCE_FILES:
        target = stage / "project" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    for path in required:
        shutil.copy2(path, stage / "project" / "bundle" / path.name)
    uncertain_source = MANIFEST_DIR / "all_uncertain.json"
    if not uncertain_source.is_file():
        uncertain_source = MANIFEST_DIR / "near_duplicate_audit.json"
    audit = json.loads(uncertain_source.read_text(encoding="utf-8"))
    if audit.get("all_uncertain_included") is not True or audit.get("uncertain_pairs_complete") is not True:
        raise ValueError("SUBSET_UNCERTAIN_AUDIT_NOT_EXHAUSTIVE")
    shutil.copy2(uncertain_source, stage / "project" / "bundle" / "all_uncertain.json")
    runner = stage / "project" / "kaggle_train_tomato_corn.py"
    runner.write_text(notebook_source(), encoding="utf-8")
    manifest = {}
    for path in (stage / "project").rglob("*"):
        if path.is_file():
            manifest[str(path.relative_to(stage / "project")).replace("\\", "/")] = {
                "size_bytes": path.stat().st_size, "sha256": sha256(path)
            }
    (stage / "project" / "package_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in (stage / "project").rglob("*"):
            if path.is_file():
                archive.write(path, "project/" + str(path.relative_to(stage / "project")).replace("\\", "/"))
    shutil.rmtree(stage)
    print(f"Package: {output}")
    print(f"Bytes: {output.stat().st_size}")
    print(f"SHA256: {sha256(output)}")
    print(f"Classes: {contract['class_count']}; manifest: {contract['manifest_sample_count']}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "tomato_corn_14_gpu_package_v5.zip")
    args = parser.parse_args(argv)
    build(args.output)


if __name__ == "__main__":
    main()

