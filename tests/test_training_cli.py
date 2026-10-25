import contextlib
import io
import unittest
import tempfile
from pathlib import Path

from src.training import train


class TrainingCliTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
