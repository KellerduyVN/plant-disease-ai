"""Generate the Kaggle notebook for 14-class Corn/Tomato GPU training."""
from __future__ import annotations
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "06_kaggle_tomato_corn_14_gpu_training.ipynb"

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}
def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)}

def build():
    cells = [
        md("""# Plant Disease AI — Corn/Tomato 14-class GPU training

This notebook trains preliminary CNN and MobileNetV2 models on the private Kaggle Corn/Tomato dataset.

The contract remains REVIEW_REQUIRED, so results are exploratory and are not production accuracy.
"""),
        md("""## Kaggle setup

Attach:
1. The private image dataset phamvandong/plant-disease-ai-tomato-corn-14.
2. The project package dataset containing tomato_corn_14_gpu_package_v2.zip.

Set Notebook Accelerator to GPU, then run all cells.
"""),
        code("""from pathlib import Path
import json, subprocess, sys, zipfile
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working/tomato_corn_14")
WORK.mkdir(parents=True, exist_ok=True)

PACKAGE_ROOT = WORK / "package"
direct_projects = [p.parent for p in INPUT.rglob("package_manifest.json")
                   if p.parent.name == "project"]
package_zips = [p for p in INPUT.rglob("*.zip") if "package" in p.name.lower()]
if len(direct_projects) == 1:
    PROJECT = direct_projects[0]
elif len(package_zips) == 1:
    PACKAGE_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(package_zips[0]) as archive:
        archive.extractall(PACKAGE_ROOT)
    PROJECT = PACKAGE_ROOT / "project"
else:
    mounts = [str(p) for p in INPUT.iterdir()]
    raise RuntimeError("Project package is not attached. Attach "
                       "phamvandong/plant-disease-ai-tomato-corn-14-package. "
                       f"Found ZIPs={package_zips}; mounts={mounts}")

sys.path.insert(0, str(PROJECT))

candidates = []
for p in INPUT.rglob("tomato_corn"):
    if (p / "Corn").is_dir() and (p / "Tomato").is_dir():
        candidates.append(p.resolve())
if not candidates:
    for p in INPUT.rglob("Corn"):
        if p.is_dir() and (p.parent / "Tomato").is_dir():
            candidates.append(p.parent.resolve())
if len(set(candidates)) != 1:
    raise RuntimeError(f"Expected exactly one image dataset mount, found: {candidates}")
DATASET_ROOT = candidates[0]
BUNDLE = PROJECT / "bundle"
MANIFEST = BUNDLE / "manifest.csv"
CONTRACT = BUNDLE / "dataset_contract.json"
AUDIT = BUNDLE / "all_uncertain.json"
RUNS = WORK / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
print("Project:", PROJECT)
print("Dataset:", DATASET_ROOT)
print("Contract:", CONTRACT)
print("Runs:", RUNS)
"""),
        code("""import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__)
print("GPU devices:", gpus)
if not gpus:
    raise RuntimeError("GPU_NOT_VISIBLE: enable Kaggle GPU Accelerator before Run All")
"""),
        code("""contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
print("Contract status:", contract["release_status"])
print("Dataset version:", contract["dataset_version"])
print("Class count:", contract["class_count"])
for i, name in enumerate(contract["class_names"]):
    print(i, name)
if contract["class_count"] != 14:
    raise RuntimeError("Expected the Corn/Tomato 14-class contract")
if contract["release_status"] != "REVIEW_REQUIRED":
    raise RuntimeError("This notebook is for preliminary training only")
"""),
        code("""subprocess.run([
    sys.executable, str(PROJECT / "scripts" / "preflight_kaggle_bundle.py"),
    "--bundle", str(BUNDLE), "--dataset-root", str(DATASET_ROOT),
    "--expected-classes", "14",
], check=True)
print("Preflight passed.")
"""),
        md("""## Smoke tests

One short smoke test runs for each model. A failure stops the notebook.
"""),
        code("""def train(model, config, run_id, epochs, batch_size, smoke=False):
    command = [
        sys.executable, "-u", "-m", "src.training.train",
        "--model", model, "--config", str(PROJECT / "configs" / config),
        "--dataset-root", str(DATASET_ROOT), "--manifest", str(MANIFEST),
        "--output-dir", str(RUNS), "--run-id", run_id, "--seed", "42",
        "--device", "gpu", "--preliminary-experiment",
        "--uncertain-audit", str(AUDIT), "--epochs", str(epochs),
        "--batch-size", str(batch_size), "--allow-weight-download",
    ]
    if smoke:
        command.append("--preliminary-smoke")
    print("Running:", " ".join(command))
    subprocess.run(command, cwd=PROJECT, check=True)

train("cnn", "train_cnn.yaml", "cnn-tomato-corn-smoke", 1, 32, smoke=True)
train("mobilenetv2", "train_mobilenetv2.yaml", "mobilenetv2-tomato-corn-smoke", 1, 16, smoke=True)
print("Both smoke tests passed.")
"""),
        md("""## Preliminary training

The next cell trains both models for five epochs. Outputs are saved under /kaggle/working/tomato_corn_14/runs.
"""),
        code("""train("cnn", "train_cnn.yaml", "cnn-tomato-corn-5ep", 5, 32)
train("mobilenetv2", "train_mobilenetv2.yaml", "mobilenetv2-tomato-corn-5ep", 5, 16)
print("Training completed.")
"""),
        code("""for run in sorted(RUNS.iterdir()):
    metrics = run / "preliminary_metrics.json"
    if metrics.is_file():
        payload = json.loads(metrics.read_text(encoding="utf-8"))
        print(run.name, json.dumps(payload, indent=2, ensure_ascii=False))
print("Download directory:", RUNS)
"""),
    ]
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUTPUT)
    print("cells=", len(cells))

if __name__ == "__main__":
    build()

