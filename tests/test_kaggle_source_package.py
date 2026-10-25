import hashlib
import json

from scripts.package_manifest_source import SOURCE_FILES, main


def test_source_package_contains_required_code_and_no_plantvillage_images(tmp_path):
    output = tmp_path / "kaggle-source"
    assert main(["--output", str(output)]) == 0
    manifest = json.loads((output / "source_package_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_images_included"] is False
    assert set(manifest["files"]) == set(SOURCE_FILES)
    for relative in SOURCE_FILES:
        packaged = output / relative
        assert packaged.is_file()
        assert hashlib.sha256(packaged.read_bytes()).hexdigest() == manifest["files"][relative]["sha256"]
    assert not list(output.rglob("*.jpg"))
    assert not list(output.rglob("*.png"))
