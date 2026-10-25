"""Read-only diagnostics for a local Plant Disease AI training machine."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def command_output(command, timeout=8):
    executable = shutil.which(command[0])
    if not executable:
        return None
    try:
        result = subprocess.run([executable, *command[1:]], capture_output=True,
                                text=True, timeout=timeout, check=False)
        if result.returncode:
            return None
        return (result.stdout or result.stderr).strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def module_version(module, package=None):
    if importlib.util.find_spec(module) is None:
        return None
    try:
        return importlib.metadata.version(package or module)
    except importlib.metadata.PackageNotFoundError:
        return "installed; version unavailable"


def environment_report():
    versions = {
        "tensorflow": module_version("tensorflow"),
        "numpy": module_version("numpy"),
        "Pillow": module_version("PIL", "Pillow"),
        "PyYAML": module_version("yaml", "PyYAML"),
    }
    gpu_info = command_output([
        "nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader",
    ])
    git_root = command_output(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"])
    branch = command_output(["git", "-C", str(ROOT), "branch", "--show-current"]) if git_root else None
    remotes = command_output(["git", "-C", str(ROOT), "remote", "-v"]) if git_root else None
    dataset_root = Path(os.environ.get("PLANTVILLAGE_ROOT", ROOT / "datasets" / "raw" / "color"))
    tensorflow_gpu = None
    if versions["tensorflow"]:
        try:
            import tensorflow as tf
            tensorflow_gpu = [device.name for device in tf.config.list_physical_devices("GPU")]
            versions["tensorflow"] = tf.__version__
        except Exception as exc:  # Report runtime errors without changing the environment.
            tensorflow_gpu = f"unavailable: {type(exc).__name__}"
    return {
        "workspace": str(ROOT),
        "operating_system": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "tensorflow_gpu_devices": tensorflow_gpu,
        "nvidia_smi": gpu_info,
        "packages": versions,
        "kaggle_cli": command_output(["kaggle", "--version"]),
        "github_cli": command_output(["gh", "--version"]),
        "git_root": git_root,
        "git_branch": branch,
        "git_remotes": remotes,
        "dataset_root": str(dataset_root),
        "dataset_root_exists": dataset_root.is_dir(),
        "shared_manifest_exists": (ROOT / "datasets" / "splits" / "manifest.csv").is_file(),
        "dataset_contract_exists": (ROOT / "datasets" / "splits" / "dataset_contract.json").is_file(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args(argv)
    report = environment_report()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        for key, value in report.items():
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
