import json
import zipfile
from pathlib import Path
import json
import pytest

from scripts.build_sprint10_kaggle_package import discover_package_mounts


ROOT = Path(__file__).resolve().parents[1]


def test_sprint10_kaggle_notebook_code_cells_compile_and_keep_training_opt_in():
    notebook = json.loads((ROOT / "notebooks/05_kaggle_preliminary_training.ipynb").read_text(encoding="utf-8"))
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code
    for index, source in enumerate(code):
        compile(source, f"sprint10-cell-{index}", "exec")
    all_code = "\n".join(code)
    assert "RUN_PRELIMINARY_TRAINING = False" in all_code
    assert "--verify-cache-hashes" in all_code
    assert "--preliminary-experiment" in all_code
    assert "--preliminary-smoke" in all_code
    assert "REVIEW_REQUIRED" in all_code
    assert "--test" not in all_code


def test_sprint10_package_has_required_sources_metadata_and_no_images():
    package = ROOT / "artifacts/kaggle_bridge/sprint10_preliminary_training_package.zip"
    if not package.is_file():
        pytest.skip("Generated Kaggle package is local-only and has not been built in this checkout")
    with zipfile.ZipFile(package) as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
    required = {
        "project/src/training/train.py",
        "project/src/models/cnn.py",
        "project/src/models/mobilenetv2.py",
        "project/scripts/audit_near_duplicates.py",
        "project/scripts/preflight_kaggle_bundle.py",
        "project/scripts/build_dataset_manifest.py",
        "project/scripts/validate_dataset.py",
        "project/configs/train_cnn.yaml",
        "project/configs/train_mobilenetv2.yaml",
        "project/dataset_kaggle/plant_disease_canonical_rebuild.zip",
        "project/dataset_kaggle/plantvillage_deep_scan_cache_rebuild.json",
        "project/package_manifest.json",
    }
    assert required <= names
    assert not any(name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) for name in names)


def _make_extracted_mount(root: Path):
    files = (
        "src/training/train.py", "configs/train_cnn.yaml", "configs/train_mobilenetv2.yaml",
        "scripts/audit_near_duplicates.py", "scripts/preflight_kaggle_bundle.py",
        "dataset_kaggle/plantvillage_deep_scan_cache_rebuild.json",
    )
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    (root / "package_manifest.json").write_text(json.dumps({"fixture": {"sha256": "fixture"}}), encoding="utf-8")


def test_discover_package_accepts_kaggle_extracted_tree(tmp_path):
    mount = tmp_path / "kaggle" / "input" / "datasets" / "arbitrary-owner" / "sprint-package" / "project"
    _make_extracted_mount(mount)
    assert discover_package_mounts(tmp_path / "kaggle" / "input") == [("extracted", mount.resolve())]


def test_discover_package_accepts_unextracted_zip(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    archive_path = root / "sprint10_preliminary_training_package.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("project/package_manifest.json", "{}")
        archive.writestr("project/src/training/train.py", "fixture")
    assert discover_package_mounts(root) == [("zip", archive_path.resolve())]


def test_discover_package_fails_closed_for_missing_or_ambiguous_mounts(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    assert discover_package_mounts(root) == []
    extracted = root / "dataset" / "project"
    _make_extracted_mount(extracted)
    archive_path = root / "dataset" / "sprint10_preliminary_training_package.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("project/package_manifest.json", "{}")
        archive.writestr("project/src/training/train.py", "fixture")
    assert len(discover_package_mounts(root)) == 2
