import ast
import json
from pathlib import Path
import zipfile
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
    assert "def valid_extracted_package(root):" in all_code
    assert "PACKAGE_KIND,PACKAGE_PATH=package_mounts[0]" in all_code
    assert "expected exactly one valid ZIP or extracted package root" in all_code
    assert "RUN_PRELIMINARY_TRAINING = False" in all_code
    assert "AUDIT_SOURCE=audit_candidates[0].resolve()" in all_code
    assert "--recompute-from-cache" not in all_code
    assert "verify_hashes=False" in all_code
    assert "AUDIT_SHA256='f17dce330b28e40329643326d71f6a42827de4d438503337b478711e28bd69c8'" in all_code
    assert "--preliminary-experiment" in all_code
    assert "--preliminary-smoke" in all_code
    assert "weights='imagenet'" in all_code
    assert "contextlib.redirect_stdout(io.StringIO())" in all_code
    assert "REVIEW_REQUIRED" in all_code
    assert "--test" not in all_code


def test_pinned_preliminary_audit_has_exhaustive_canonical_uncertain_pairs():
    path = ROOT / "artifacts/kaggle_bridge/sprint10_inputs/all_uncertain.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["dataset_fingerprint"] == "c5d8cdd2890da9149961ac15f77a1d30f821f818f53b59f2cc949a5ebf37aac2"
    assert payload["cache_status"] == "hit"
    assert payload["recomputed_from_cache"] is True
    assert payload["uncertain_pairs_complete"] is True
    assert payload["source_samples_exhaustive"] is True
    assert payload["included_records_by_category"]["uncertain_same_label"] == 1477
    assert payload["included_records_by_category"]["uncertain_cross_label"] == 103


def test_kaggle_color_root_is_selected_by_deep_cache_binding(tmp_path):
    notebook = json.loads((ROOT / "notebooks/05_kaggle_preliminary_training.ipynb").read_text(encoding="utf-8"))
    cell = next("".join(item["source"]) for item in notebook["cells"]
                if item["cell_type"] == "code" and "def _select_color_root" in "".join(item["source"]))
    tree = ast.parse(cell)
    function = next(item for item in tree.body if isinstance(item, ast.FunctionDef)
                    and item.name == "_select_color_root")
    namespace = {"Path": Path, "RuntimeError": RuntimeError}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "kaggle-color-root", "exec"), namespace)

    direct = tmp_path / "plantvillage" / "color"
    nested = tmp_path / "plantvillage" / "plantvillage dataset" / "color"
    for root in (direct, nested):
        for index in range(38):
            (root / f"class_{index:02d}").mkdir(parents=True)

    selected, valid = namespace["_select_color_root"]([direct, nested], direct)
    assert selected == direct.resolve()
    assert set(valid) == {direct.resolve(), nested.resolve()}
    with pytest.raises(RuntimeError, match=r"matching valid roots=\[\]"):
        namespace["_select_color_root"]([direct, nested], tmp_path / "missing" / "color")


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
    package_manifest = {
        name: {"size_bytes": (root / name).stat().st_size, "sha256": "a" * 64}
        for name in files
    }
    package_manifest["dataset_kaggle/plant_disease_canonical_rebuild.zip"] = {
        "size_bytes": 1, "sha256": "a" * 64
    }
    (root / "package_manifest.json").write_text(json.dumps(package_manifest), encoding="utf-8")


def _write_package_zip(path: Path):
    required = (
        "src/training/train.py", "configs/train_cnn.yaml", "configs/train_mobilenetv2.yaml",
        "scripts/audit_near_duplicates.py", "scripts/preflight_kaggle_bundle.py",
        "dataset_kaggle/plantvillage_deep_scan_cache_rebuild.json",
        "dataset_kaggle/plant_disease_canonical_rebuild.zip",
    )
    payloads = {name: b"fixture" for name in required}
    package_manifest = {
        name: {"size_bytes": len(data), "sha256": "a" * 64}
        for name, data in payloads.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("project/package_manifest.json", json.dumps(package_manifest))
        for name, data in payloads.items():
            archive.writestr(f"project/{name}", data)


def test_discover_package_accepts_kaggle_extracted_tree(tmp_path):
    mount = tmp_path / "kaggle" / "input" / "datasets" / "arbitrary-owner" / "sprint-package" / "project"
    _make_extracted_mount(mount)
    assert discover_package_mounts(tmp_path / "kaggle" / "input") == [("extracted", mount.resolve())]


def test_discover_package_accepts_unextracted_zip(tmp_path):
    root = tmp_path / "input"
    archive_path = root / "dataset" / "sprint10_preliminary_training_package_mountfix_v2.zip"
    _write_package_zip(archive_path)
    assert discover_package_mounts(root) == [("zip", archive_path.resolve())]


def test_discover_package_fails_closed_for_missing_or_ambiguous_mounts(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    assert discover_package_mounts(root) == []
    extracted = root / "dataset" / "project"
    _make_extracted_mount(extracted)
    archive_path = root / "dataset" / "sprint10_preliminary_training_package_mountfix_v2.zip"
    _write_package_zip(archive_path)
    assert len(discover_package_mounts(root)) == 2


def test_discover_package_rejects_manifest_without_required_package_entries(tmp_path):
    root = tmp_path / "input"
    extracted = root / "arbitrary-owner" / "package" / "project"
    _make_extracted_mount(extracted)
    (extracted / "package_manifest.json").write_text(
        json.dumps({"unrelated.txt": {"size_bytes": 1, "sha256": "abc"}}), encoding="utf-8"
    )
    assert discover_package_mounts(root) == []


def test_discover_package_rejects_malformed_manifest_metadata(tmp_path):
    root = tmp_path / "input"
    extracted = root / "arbitrary-owner" / "package" / "project"
    _make_extracted_mount(extracted)
    manifest = json.loads((extracted / "package_manifest.json").read_text(encoding="utf-8"))
    manifest["src/training/train.py"]["sha256"] = "not-a-sha256"
    (extracted / "package_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert discover_package_mounts(root) == []
