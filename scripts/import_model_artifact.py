"""Validate and safely import a completed training checkpoint for inference."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.artifacts import validate_run_directory


def import_run(run_dir, models_dir):
    """Import the validation-selected checkpoint; refuse partial runs/overwrite."""
    artifact = validate_run_directory(run_dir, allow_preliminary=False)
    model = artifact["model_name"]
    destination = Path(models_dir).resolve() / model
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"MODEL_IMPORT_DESTINATION_EXISTS: {destination}")
    with tempfile.TemporaryDirectory(prefix=f".{model}-import-", dir=destination.parent) as temp:
        staging = Path(temp) / model
        staging.mkdir()
        shutil.copy2(artifact["run_dir"] / "best_model.keras", staging / f"{model}.keras")
        shutil.copy2(artifact["run_dir"] / "class_names.json", staging / "class_names.json")
        import_info = {
            "source_run": artifact["run_dir"].name,
            "model_name": model,
            "checkpoint_source": "best_model.keras",
            "checkpoint_sha256": _sha256(staging / f"{model}.keras"),
            "preliminary": False,
            "release_status": artifact["metadata"]["release_status"],
            "inference_eligible": artifact["metadata"]["inference_eligible"],
        }
        (staging / "import_metadata.json").write_text(
            json.dumps(import_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        staging.rename(destination)
    return destination


def _sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "artifacts" / "models")
    args = parser.parse_args(argv)
    try:
        destination = import_run(args.run_dir, args.models_dir)
    except (OSError, ValueError) as exc:
        print(f"IMPORT_FAILED: {exc}", file=sys.stderr)
        return 2
    print(f"Imported validated best checkpoint to: {destination}")
    print("The copied metadata remains authoritative; import does not change release status.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
