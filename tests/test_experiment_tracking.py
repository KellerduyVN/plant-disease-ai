import csv
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src.training import experiment_tracking as tracking


class ExperimentTrackingTests(unittest.TestCase):
    def test_run_id_contains_model_time_and_unique_suffix(self):
        stamp = datetime(2026, 10, 26, tzinfo=timezone.utc)
        self.assertEqual(tracking.make_run_id("cnn", stamp, "abc12345"),
                         "cnn-20261026T000000Z-abc12345")

    def test_run_directory_is_exclusive_and_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = tracking.reserve_run_dir(tmp, "cnn-run-one")
            self.assertTrue(first.is_dir())
            with self.assertRaises(FileExistsError):
                tracking.reserve_run_dir(tmp, "cnn-run-one")
            with self.assertRaises(ValueError):
                tracking.reserve_run_dir(tmp, "../overwrite")
            self.assertTrue(first.is_dir())

    def test_config_records_reproducibility_and_omits_machine_paths(self):
        config = {"model": "cnn", "seed": 42, "dataset_root": "C:/private/data",
                  "manifest": "C:/private/manifest.csv", "output_dir": "C:/private/output",
                  "training": {"learning_rate": 0.001, "batch_size": 8, "epochs": 3}}
        validation = {"dataset_fingerprint": "a" * 64, "manifest_hash": "b" * 64,
                      "class_names": ["healthy", "sick"], "class_to_index": {"healthy": 0, "sick": 1}}
        value = tracking.make_run_config(model_name="cnn", run_id="cnn-r1", config=config,
            config_path="configs/train_cnn.yaml", seed=42, batch_size=8, epochs=3,
            device="/CPU:0", gpu_details=[], tensorflow_version="test-version", validation=validation)
        self.assertEqual(value["manifest_hash"], "b" * 64)
        self.assertEqual(value["dataset_version"], "pv-" + "a" * 16)
        self.assertEqual(value["checkpoint_selection"], {"monitor": "val_accuracy", "mode": "max"})
        serialized = json.dumps(value)
        self.assertNotIn("C:/private", serialized)

    def test_config_and_epoch_log_survive_interrupted_run_without_fake_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = tracking.reserve_run_dir(tmp, "mobilenetv2-interrupted")
            tracking.write_json(run_dir / "config.json", {"status": "RUNNING"})
            with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["epoch", "loss", "accuracy", "val_loss", "val_accuracy"])
                writer.writeheader()
                writer.writerow({"epoch": 0, "loss": 1.1, "accuracy": 0.2, "val_loss": 1.0, "val_accuracy": 0.3})
            self.assertTrue((run_dir / "config.json").is_file())
            self.assertTrue((run_dir / "history.csv").is_file())
            self.assertFalse((run_dir / "metrics.json").exists())
            self.assertFalse((run_dir / "training_curves.png").exists())
            self.assertFalse((run_dir / "confusion_matrix.png").exists())
            with self.assertRaises(FileExistsError):
                tracking.reserve_run_dir(tmp, "mobilenetv2-interrupted")

    def test_checkpoint_comparison_uses_validation_accuracy(self):
        self.assertTrue(tracking.fine_tune_candidate_is_better(
            {"accuracy": 0.8, "loss": 0.7}, {"accuracy": 0.81, "loss": 0.9}))
        self.assertFalse(tracking.fine_tune_candidate_is_better(
            {"accuracy": 0.8}, {"accuracy": 0.79}))
        with self.assertRaises(ValueError):
            tracking.fine_tune_candidate_is_better({"test_accuracy": 0.9}, {"accuracy": 0.9})

    def test_resume_history_is_carried_forward_and_compat_name_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "old"
            target = Path(tmp) / "new"
            source.mkdir(); target.mkdir()
            (source / "history.csv").write_text("epoch,loss\n0,1.0\n", encoding="utf-8")
            tracking.copy_resume_history(source, target)
            tracking.publish_compat_history(target)
            self.assertEqual((target / "history.csv").read_text(encoding="utf-8"),
                             (target / "training_history.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
