import contextlib
import hashlib
import io
import unittest
import tempfile
import csv
import json
from pathlib import Path

from PIL import Image

from src.training import train


class TrainingCliTests(unittest.TestCase):
    def test_resume_is_disabled_until_exact_state_is_supported(self):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            result = train.main(["--model", "cnn", "--resume", "best_model.keras"])
        self.assertEqual(result, 2)
        self.assertIn("EXACT_RESUME_UNAVAILABLE", errors.getvalue())

    def _write_resume_fixture(self, root):
        checkpoint = root / "mobilenetv2.keras"
        checkpoint.write_bytes(b"checkpoint bytes")
        validation = {
            "class_names": ["Apple___healthy", "Apple___scab"],
            "class_to_index": {"Apple___healthy": 0, "Apple___scab": 1},
            "dataset_fingerprint": "f" * 64,
            "manifest_hash": "a" * 64,
        }
        config = {"preprocessing": "mobilenetv2", "input_shape": [224, 224, 3]}
        metadata = {
            "model_name": "mobilenetv2",
            "class_names": validation["class_names"],
            "class_to_index": validation["class_to_index"],
            "preprocessing": config["preprocessing"],
            "input_shape": config["input_shape"],
            "dataset_fingerprint": validation["dataset_fingerprint"],
            "manifest_hash": validation["manifest_hash"],
            "run_id": "source-run",
            "release_status": "REVIEW_REQUIRED",
            "inference_eligible": False,
            "experiment_mode": "preliminary_experiment",
        }
        (root / "class_names.json").write_text(json.dumps(metadata), encoding="utf-8")
        (root / "SHA256SUMS.txt").write_text(
            f"{train._sha256_file(checkpoint)}  {checkpoint.name}\n", encoding="utf-8")
        return checkpoint, config, validation, metadata

    def test_resume_accepts_matching_preliminary_checkpoint_and_records_finetune_requirement(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, config, validation, _ = self._write_resume_fixture(Path(tmp))

            result = train._validate_resume_checkpoint(
                checkpoint, "mobilenetv2", config, validation)

            self.assertEqual(result["source_run_id"], "source-run")
            self.assertTrue(result["resume_requires_finetune"])
            self.assertEqual(result["checkpoint_sha256"], train._sha256_file(checkpoint))

    def test_resume_rejects_manifest_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, config, validation, metadata = self._write_resume_fixture(Path(tmp))
            metadata["manifest_hash"] = "b" * 64
            (checkpoint.parent / "class_names.json").write_text(
                json.dumps(metadata), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "RESUME_COMPATIBILITY_MISMATCH: manifest_hash"):
                train._validate_resume_checkpoint(checkpoint, "mobilenetv2", config, validation)

    def test_resume_rejects_checkpoint_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, config, validation, _ = self._write_resume_fixture(Path(tmp))
            (checkpoint.parent / "SHA256SUMS.txt").write_text(
                f"{'0' * 64}  {checkpoint.name}\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "RESUME_CHECKSUM_MISMATCH"):
                train._validate_resume_checkpoint(checkpoint, "mobilenetv2", config, validation)

    def test_training_resize_shape_drops_channel_dimension(self):
        self.assertEqual(train._resize_dimensions([224, 224, 3]), (224, 224))

    def test_preliminary_training_verifies_only_train_and_validation_rows(self):
        rows = [
            {"split": "train", "path": "train.png"},
            {"split": "validation", "path": "validation.png"},
            {"split": "test", "path": "test.png"},
        ]
        selected = train._preliminary_training_rows(rows)
        self.assertEqual([row["split"] for row in selected], ["train", "validation"])

    def test_preliminary_smoke_hashes_only_its_train_and_validation_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for split in ("train", "validation", "test"):
                for index in range(2):
                    path = root / f"{split}-{index}.bin"
                    content = f"{split}-{index}".encode()
                    path.write_bytes(content)
                    rows.append({
                        "split": split,
                        "path": path.name,
                        "resolved_path": path,
                        "sha256": hashlib.sha256(content).hexdigest(),
                    })

            selected = train._verified_smoke_rows(rows, batch_size=1)

            self.assertEqual([row["split"] for row in selected], ["train", "validation"])
            self.assertEqual(len(selected), 2)

    def test_preliminary_smoke_rejects_changed_selected_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.bin"
            path.write_bytes(b"changed")
            rows = [
                {"split": "train", "path": "train.bin", "resolved_path": path,
                 "sha256": "0" * 64},
                {"split": "validation", "path": "validation.bin", "resolved_path": path,
                 "sha256": train._sha256_file(path)},
            ]
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                train._verified_smoke_rows(rows, batch_size=1)

    def test_dataset_factory_keeps_train_validation_and_test_rows_separate(self):
        import numpy as np

        created = []

        class FakeDataset:
            def __init__(self, values):
                self.values = values
                self.was_shuffled = False

            def shuffle(self, *args, **kwargs):
                self.was_shuffled = True
                return self

            def map(self, *args, **kwargs): return self
            def batch(self, *args, **kwargs): return self
            def prefetch(self, *args, **kwargs): return self

        class FakeDatasetFactory:
            @staticmethod
            def from_tensor_slices(values):
                dataset = FakeDataset(values)
                created.append(dataset)
                return dataset

        class FakeTF:
            class data:
                AUTOTUNE = -1
                Dataset = FakeDatasetFactory

        rows = [
            {"split": "train", "resolved_path": "train.png", "class_index": 0},
            {"split": "validation", "resolved_path": "validation.png", "class_index": 0},
            {"split": "test", "resolved_path": "test.png", "class_index": 0},
        ]
        train_ds, val_ds, test_ds = train._datasets(
            FakeTF, rows, 1, {"preprocessing": "cnn_0_1", "input_shape": [224, 224, 3]}, 42, 2)
        split_paths = [set(dataset.values[0].tolist()) for dataset in created]
        self.assertEqual(split_paths, [{"train.png"}, {"validation.png"}, {"test.png"}])
        self.assertTrue(created[0].was_shuffled)
        self.assertFalse(created[1].was_shuffled)
        self.assertFalse(created[2].was_shuffled)
        self.assertIsNotNone(test_ds)

        created.clear()
        train_ds, val_ds, test_ds = train._datasets(
            FakeTF, rows, 1, {"preprocessing": "cnn_0_1", "input_shape": [224, 224, 3]},
            42, 2, include_test=False)
        self.assertIsNone(test_ds)
        self.assertEqual(len(created), 2)

    def test_classification_metrics_include_macro_per_class_and_confusion_matrix(self):
        result = train._classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], ["a", "b"])
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0.8) / 2)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual([row["class_name"] for row in result["per_class"]], ["a", "b"])

    def test_dual_configs_are_distinct_and_valid(self):
        cnn, _ = train.load_config("cnn")
        mobile, _ = train.load_config("mobilenetv2")
        self.assertEqual(cnn["preprocessing"], "cnn_0_1")
        self.assertEqual(mobile["preprocessing"], "mobilenetv2_minus1_1")
        self.assertNotEqual(cnn["training"]["batch_size"], mobile["training"]["batch_size"])
        self.assertEqual(mobile["weights"], "imagenet")

    def test_dry_run_without_real_manifest_does_not_train(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = train.main(["--model", "cnn", "--dry-run"])
        self.assertEqual(status, 0)
        self.assertIn("No real shared manifest/dataset found", output.getvalue())
        self.assertNotIn("Completed run", output.getvalue())

    def test_config_rejects_wrong_preprocessing(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "bad.yaml"
            config.write_text("model: cnn\nseed: 1\ninput_shape: [224, 224, 3]\npreprocessing: mobilenetv2_minus1_1\ntraining:\n  batch_size: 2\n  epochs: 1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "preprocessing"):
                train.load_config("cnn", config)

    def test_preliminary_filter_requires_exhaustive_cache_audit_and_excludes_all_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "color"
            rows = []
            for label_index, label in enumerate(("class_a", "class_b")):
                folder = root / label
                folder.mkdir(parents=True)
                for split in ("train", "train", "train", "validation", "validation", "test"):
                    name = f"{split}_{len(rows)}.png"
                    path = folder / name
                    Image.new("RGB", (8, 8), (label_index * 100, len(rows), 10)).save(path)
                    rows.append({"path": f"{label}/{name}", "label": label,
                                 "class_index": label_index, "split": split,
                                 "resolved_path": str(path), "sha256": "0" * 64,
                                 "group_id": f"group-{len(rows)}"})
            contract_path = Path(tmp) / "dataset_contract.json"
            contract_path.write_text(json.dumps({"integrity_scan": {
                "dataset_fingerprint": "source-fingerprint"}}), encoding="utf-8")
            same_pair = {"path_a": "class_a/train_0.png", "label_a": "class_a",
                         "path_b": "class_a/train_1.png", "label_b": "class_a"}
            cross_pair = {"path_a": "class_a/validation_3.png", "label_a": "class_a",
                          "path_b": "class_b/test_11.png", "label_b": "class_b"}
            audit = Path(tmp) / "audit.json"
            audit.write_text(json.dumps({
                "status": "REVIEW_REQUIRED", "recomputed_from_cache": True, "cache_status": "hit",
                "uncertain_pairs_complete": True, "source_samples_exhaustive": True,
                "dataset_fingerprint": "source-fingerprint",
                "counts": {"uncertain": 2},
                "samples": {"uncertain_same_label": [same_pair],
                            "uncertain_cross_label": [cross_pair],
                            "uncertain_unstratified": []},
                "cache_source_id": None}), encoding="utf-8")
            validation = {"rows": rows, "class_names": ["class_a", "class_b"]}
            filtered, summary = train._filter_preliminary_uncertain(
                validation, contract_path, root, audit)
            filtered_paths = {row["path"] for row in filtered}
            self.assertNotIn("class_a/train_0.png", filtered_paths)
            self.assertNotIn("class_a/train_1.png", filtered_paths)
            self.assertNotIn("class_a/validation_3.png", filtered_paths)
            self.assertNotIn("class_b/test_11.png", filtered_paths)
            self.assertEqual(summary["uncertain_pairs_total"], 2)
            self.assertEqual(summary["excluded_unique_images"], 4)

    def test_preliminary_filter_fails_closed_for_incomplete_or_wrong_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "class_a").mkdir()
            contract = root / "dataset_contract.json"
            contract.write_text(json.dumps({"integrity_scan": {"dataset_fingerprint": "expected"}}),
                                encoding="utf-8")
            base = {"status": "REVIEW_REQUIRED", "recomputed_from_cache": True, "cache_status": "hit",
                    "uncertain_pairs_complete": False, "source_samples_exhaustive": False,
                    "dataset_fingerprint": "expected",
                    "counts": {"uncertain": 0}, "samples": {}}
            audit = root / "audit.json"
            validation = {"rows": [], "class_names": []}
            audit.write_text(json.dumps(base), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "PRELIMINARY_AUDIT_INCOMPLETE"):
                train._filter_preliminary_uncertain(validation, contract, root, audit)
            base["uncertain_pairs_complete"] = True
            base["source_samples_exhaustive"] = True
            base["dataset_fingerprint"] = "wrong"
            audit.write_text(json.dumps(base), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "FINGERPRINT_MISMATCH"):
                train._filter_preliminary_uncertain(validation, contract, root, audit)


if __name__ == "__main__":
    unittest.main()
