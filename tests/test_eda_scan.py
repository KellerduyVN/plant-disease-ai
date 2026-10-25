import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.data import eda_scan


class EdaScanTests(unittest.TestCase):
    def _dataset(self, root):
        for variant in ("color", "grayscale", "segmented"):
            (root / variant / "Apple___healthy").mkdir(parents=True)
        Image.new("RGB", (20, 12), (30, 150, 40)).save(root / "color" / "Apple___healthy" / "one.jpg")
        Image.new("RGB", (20, 12), (30, 150, 40)).save(root / "color" / "Apple___healthy" / "duplicate.jpg")
        (root / "color" / "Apple___healthy" / "notes.txt").write_text("not an image")
        (root / "color" / "Apple___healthy" / "broken.jpg").write_text("broken")
        Image.new("L", (20, 12), 100).save(root / "grayscale" / "Apple___healthy" / "other.png")
        return root

    def _kaggle_real_layout(self, base, direct_files=1, fallback_files=2, direct_valid=True):
        dataset = Path(base) / "datasets" / "abdallahalidev" / "plantvillage-dataset"
        direct = dataset / "color"
        fallback = dataset / "plantvillage dataset" / "color"
        if direct_valid:
            for index in range(38):
                class_dir = direct / f"Class_{index:02d}"
                class_dir.mkdir(parents=True)
                for image_index in range(direct_files):
                    (class_dir / f"image_{image_index}.jpg").touch()
        for index in range(38):
            class_dir = fallback / f"Class_{index:02d}"
            class_dir.mkdir(parents=True)
            for image_index in range(fallback_files):
                (class_dir / f"image_{image_index}.jpg").touch()
        return direct, fallback

    def test_discovery_selects_color_and_reports_other_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._dataset(Path(tmp) / "plantvillage-dataset")
            selected, versions = eda_scan.discover_color_root(root, logger=None)
            self.assertEqual(selected, (root / "color").resolve())
            self.assertEqual(versions, ["color", "grayscale", "segmented"])

    def test_discovers_nested_kaggle_mount_by_plantvillage_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            mount = Path(tmp) / "plantvillage-dataset" / "PlantVillage" / "nested"
            root = self._dataset(mount)
            selected, versions = eda_scan.discover_color_root(kaggle_input=tmp, logger=None)
            self.assertEqual(selected, (root / "color").resolve())
            self.assertEqual(versions, ["color", "grayscale", "segmented"])

    def test_real_kaggle_layout_prefers_direct_color_and_fast_scan_does_not_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            kaggle_input = Path(tmp) / "kaggle" / "input"
            direct, fallback = self._kaggle_real_layout(kaggle_input, direct_files=1, fallback_files=2)
            selected, _ = eda_scan.discover_color_root(kaggle_input=kaggle_input, logger=None)
            inventory = eda_scan.fast_inventory(selected, logger=None)
            self.assertEqual(selected, direct.resolve())
            self.assertTrue(fallback.is_dir())
            self.assertEqual(len(inventory["class_names"]), 38)
            self.assertEqual(inventory["total_images"], 38)

    def test_real_kaggle_layout_falls_back_only_when_direct_color_is_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            kaggle_input = Path(tmp) / "kaggle" / "input"
            direct, fallback = self._kaggle_real_layout(
                kaggle_input, direct_files=1, fallback_files=3, direct_valid=False)
            (direct / "Empty_class").mkdir(parents=True)
            selected, _ = eda_scan.discover_color_root(kaggle_input=kaggle_input, logger=None)
            inventory = eda_scan.fast_inventory(selected, logger=None)
            self.assertEqual(selected, fallback.resolve())
            self.assertEqual(len(inventory["class_names"]), 38)
            self.assertEqual(inventory["total_images"], 38 * 3)

    def test_override_can_be_color_branch_or_dataset_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._dataset(Path(tmp) / "plantvillage-dataset")
            self.assertEqual(eda_scan.discover_color_root(root, logger=None)[0], (root / "color").resolve())
            self.assertEqual(eda_scan.discover_color_root(root / "color", logger=None)[0], (root / "color").resolve())

    def test_invalid_override_fails_instead_of_falling_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "PLANTVILLAGE_ROOT"):
                eda_scan.discover_color_root(Path(tmp) / "missing", logger=None)

    def test_unrelated_color_directory_is_not_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            unrelated = Path(tmp) / "other-dataset" / "color" / "ClassA"
            unrelated.mkdir(parents=True)
            Image.new("RGB", (4, 4), "red").save(unrelated / "image.png")
            with self.assertRaisesRegex(RuntimeError, "DATASET_NOT_ATTACHED"):
                eda_scan.discover_color_root(kaggle_input=tmp, local_root=Path(tmp) / "missing", logger=None)

    def test_kaggle_missing_mount_has_specific_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "DATASET_NOT_ATTACHED"):
                eda_scan.discover_color_root(kaggle_input=tmp, local_root=Path(tmp) / "missing", logger=None)

    def test_attached_mount_without_color_has_layout_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "plantvillage-dataset" / "unexpected").mkdir(parents=True)
            with self.assertRaisesRegex(FileNotFoundError, "DATASET_LAYOUT_NOT_RECOGNIZED"):
                eda_scan.discover_color_root(kaggle_input=tmp, logger=None)

    def test_fast_scan_counts_extensions_without_decoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._dataset(Path(tmp) / "plantvillage-dataset") / "color"
            logs = []
            with patch.object(eda_scan.Image, "open", side_effect=AssertionError("FAST must not decode")):
                result = eda_scan.fast_inventory(root, logger=logs.append, progress_every=1)
            self.assertEqual(result["total_images"], 3)
            self.assertEqual(result["class_counts"], {"Apple___healthy": 3})
            self.assertTrue(result["elapsed_seconds"] >= 0)
            self.assertTrue(any("FAST progress" in line for line in logs))
            self.assertTrue(any("FAST scan complete" in line for line in logs))

    def test_deep_scan_reports_corrupt_and_exact_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._dataset(Path(tmp) / "plantvillage-dataset") / "color"
            inventory = eda_scan.fast_inventory(root, logger=None)
            deep = eda_scan.deep_scan(inventory, logger=None, progress_every=1)
            self.assertEqual(len(deep["errors"]), 1)
            self.assertEqual(len(deep["duplicates"]), 1)
            self.assertTrue(deep["near_duplicates"])


if __name__ == "__main__":
    unittest.main()
