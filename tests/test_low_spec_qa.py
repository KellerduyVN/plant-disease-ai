import io
import json
import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from app.services.image_validator import validate_image_file
from app.services.inference_adapter import InferenceAdapter
from scripts.benchmark_inference import run_benchmark
from scripts.data_qa import run_data_qa
from src.data.contract import validate_manifest, write_dataset_contract


class Upload(io.BytesIO):
    def __init__(self, payload, name="leaf.png"):
        super().__init__(payload)
        self.name = name


def _image_bytes(mode="RGB", size=(64, 48), *, exif_orientation=None, fmt="PNG"):
    image = Image.new(mode, size, color=(20, 120, 30) if mode == "RGB" else 120)
    output = io.BytesIO()
    kwargs = {}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
        kwargs["exif"] = exif
    image.save(output, format=fmt, **kwargs)
    return output.getvalue()


def test_image_upload_accepts_valid_rgb_and_rejects_corrupt_data():
    accepted = validate_image_file(Upload(_image_bytes()))
    assert accepted.is_valid
    assert accepted.image.mode == "RGB"
    rejected = validate_image_file(Upload(b"not an image"))
    assert not rejected.is_valid
    assert rejected.error_message


def test_image_upload_applies_exif_orientation_and_rgb_conversion():
    result = validate_image_file(Upload(_image_bytes("RGB", (64, 48), exif_orientation=6, fmt="JPEG"), "leaf.jpg"))
    assert result.is_valid
    assert (result.metadata["width"], result.metadata["height"]) == (48, 64)
    assert result.image.mode == "RGB"


def test_missing_model_is_reported_as_not_ready_without_prediction():
    adapter = InferenceAdapter()
    with patch.object(adapter, "resolve_model_paths", return_value=(None, None)):
        result = adapter.predict(Image.new("RGB", (32, 32)), "cnn")
    assert result["status"] == "error"
    assert result["error_type"] == "MODEL_NOT_READY"
    assert result["label"] is None
    assert result["top_k"] == []


def test_invalid_model_metadata_is_rejected(tmp_path):
    metadata = tmp_path / "class_names.json"
    metadata.write_text(json.dumps({"class_names": ["healthy"] , "preprocessing": "wrong",
                                    "input_shape": [224, 224, 3]}), encoding="utf-8")
    ok, message, _ = InferenceAdapter().validate_model_metadata(metadata, "cnn")
    assert not ok
    assert "Tiền xử lý" in message


def test_top1_topk_adapter_contract_uses_returned_real_interface_values():
    adapter = InferenceAdapter()
    labels = [f"class_{i}" for i in range(38)]
    choices = [{"label": labels[i], "confidence": 1.0 - i / 50} for i in range(5)]
    adapter.predictor_module = SimpleNamespace(predict=lambda **_: {"status": "ok", "label": choices[0]["label"],
        "confidence": choices[0]["confidence"], "top_k": choices, "model_name": "cnn", "message": "ok"})
    with patch.object(adapter, "is_model_ready", return_value=(True, "ready", {})), \
            patch.object(adapter, "resolve_model_paths", return_value=(Path("model.keras"), Path("class_names.json"))):
        result = adapter.predict(Image.new("RGB", (32, 32)), "cnn", top_k=3)
    assert result["status"] == "ok"
    assert result["label"] == choices[0]["label"]
    assert result["confidence"] == choices[0]["confidence"]
    assert result["top_k"] == choices[:3]


def test_low_spec_benchmark_is_pending_without_real_weights(tmp_path):
    result = run_benchmark("cnn", tmp_path, tmp_path / "leaf.jpg")
    assert result["status"] == "PENDING"
    assert "weights" in result["reason"]


def test_data_qa_is_pending_without_dataset_and_does_not_write_manifest(tmp_path):
    root = tmp_path / "color"
    summary = Path("dataset_kaggle/dataset_summary.json")
    distribution = Path("dataset_kaggle/class_distribution.csv")
    manifest = tmp_path / "manifest.csv"
    contract = tmp_path / "dataset_contract.json"
    result = run_data_qa(root, summary_path=summary, distribution_path=distribution,
                         manifest_path=manifest, contract_path=contract, logger=None)
    assert result["status"] == "PENDING"
    assert result["eda_metadata"]["classes"] == 38
    assert not manifest.exists()
    assert not contract.exists()


def test_data_qa_accepts_valid_synthetic_fixture_manifest(tmp_path):
    names = [f"Class_{i:02d}" for i in range(38)]
    root = tmp_path / "color"
    counts = {}
    mapping = {name: i for i, name in enumerate(names)}
    rows = []
    for class_index, name in enumerate(names):
        class_dir = root / name
        class_dir.mkdir(parents=True)
        counts[name] = 3
        for index, split in enumerate(("train", "validation", "test")):
            path = class_dir / f"{index}.png"
            Image.new("RGB", (32, 32), (class_index, index, (class_index + index) % 255)).save(path)
            rows.append({"path": f"{name}/{index}.png", "label": name, "class_index": class_index,
                         "split": split, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "group_id": f"g-{class_index}-{index}"})
    summary_path = tmp_path / "dataset_summary.json"
    summary_path.write_text(json.dumps({"root": "fixture", "total_images": sum(counts.values()),
        "class_names": names, "class_to_index": mapping, "class_counts": counts,
        "scanned_version": "color", "scan_mode": "FAST"}), encoding="utf-8")
    distribution_path = tmp_path / "class_distribution.csv"
    with distribution_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class_name", "image_count"])
        writer.writerows(counts.items())
    output = tmp_path / "splits"
    output.mkdir()
    manifest = output / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "label", "class_index", "split", "sha256", "group_id"])
        writer.writeheader()
        writer.writerows(rows)
    validation = validate_manifest(manifest, root, verify_files=True)
    write_dataset_contract(output, validation)
    (output / "class_names.json").write_text(json.dumps({"class_names": names, "class_to_index": mapping}), encoding="utf-8")
    result = run_data_qa(root, summary_path=summary_path, distribution_path=distribution_path,
                         manifest_path=manifest, contract_path=output / "dataset_contract.json",
                         class_names_path=output / "class_names.json", logger=None)
    assert result["status"] == "PASS"
    assert result["manifest"]["split_counts"] == {"test": 38, "train": 38, "validation": 38}


def test_frontend_uses_vietnamese_labels_for_upload_model_and_topk():
    source = Path("app/pages/detection.py").read_text(encoding="utf-8")
    for text in ("Tải tệp ảnh lên", "Chụp từ Camera", "Mô hình chưa sẵn sàng",
                 "Bắt đầu phân tích lá cây", "Top-1 Confidence", "Top-K Dự Đoán"):
        assert text in source


def test_streamlit_app_starts_when_streamlit_is_installed():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    app_test = AppTest.from_file("app/main.py").run(timeout=30)
    assert not app_test.exception
