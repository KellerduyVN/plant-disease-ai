import tempfile
import unittest
import os
import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.data import eda_scan


class EdaScanTests(unittest.TestCase):
    def test_fast_inventory_names_nested_crop_class_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tomato_corn"
            (root / "Corn" / "healthy").mkdir(parents=True)
            (root / "Tomato" / "Early_blight").mkdir(parents=True)
            Image.new("RGB", (20, 12), (30, 150, 40)).save(root / "Corn" / "healthy" / "one.jpg")
            Image.new("RGB", (20, 12), (150, 30, 40)).save(root / "Tomato" / "Early_blight" / "one.jpg")

            inventory = eda_scan.fast_inventory(root, logger=None)

            self.assertEqual(inventory["class_names"], ["Corn___healthy", "Tomato___Early_blight"])
            self.assertEqual(inventory["total_images"], 2)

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
            self.assertEqual(deep["near_duplicates"], [])
            self.assertEqual(deep["near_duplicate_pairs"], [])

    def test_deep_cache_is_reused_only_after_source_hash_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "color"
            folder = root / "class_a"
            folder.mkdir(parents=True)
            image_path = folder / "one.bmp"
            Image.new("RGB", (16, 16), "red").save(image_path)
            cache = Path(tmp) / "deep-cache.json"
            inventory = eda_scan.fast_inventory(root, logger=None)
            cache_source_id = "test/plantvillage@v1"
            first = eda_scan.deep_scan(inventory, logger=None, cache_path=cache,
                                       cache_source_id=cache_source_id)
            self.assertEqual(first["cache_status"], "miss")
            self.assertTrue(cache.is_file())
            cache_payload = json.loads(cache.read_text(encoding="utf-8"))
            self.assertEqual(cache_payload["cache_schema_version"], eda_scan.DEEP_SCAN_CACHE_SCHEMA_VERSION)
            self.assertIn("verification_thumbnail", cache_payload["records"][0])
            self.assertIn("verification_color_thumbnail", cache_payload["records"][0])

            old_payload = dict(cache_payload)
            old_payload["cache_schema_version"] = 1
            old_payload.pop("cache_sha256")
            old_payload["cache_sha256"] = eda_scan._cache_digest(old_payload)
            cache.write_text(json.dumps(old_payload), encoding="utf-8")
            rebuilt_old = eda_scan.deep_scan(inventory, logger=None, cache_path=cache, reuse_cache=True,
                                             cache_source_id=cache_source_id)
            self.assertEqual(rebuilt_old["cache_status"], "miss")

            with patch.object(eda_scan.Image, "open", side_effect=AssertionError("cache hit must not decode")), \
                    patch.object(eda_scan, "_sha256_file", side_effect=AssertionError("cache hit must not hash")):
                second = eda_scan.deep_scan(inventory, logger=None, cache_path=cache, reuse_cache=True,
                                            cache_source_id=cache_source_id)
            self.assertEqual(second["cache_status"], "hit")
            self.assertEqual(first["dataset_fingerprint"], second["dataset_fingerprint"])

            Image.new("RGB", (16, 16), "blue").save(image_path)
            third = eda_scan.deep_scan(inventory, logger=None, cache_path=cache, reuse_cache=True,
                                       cache_source_id=cache_source_id)
            self.assertEqual(third["cache_status"], "miss")
            self.assertNotEqual(second["dataset_fingerprint"], third["dataset_fingerprint"])

            stat_before = image_path.stat()
            Image.new("RGB", (16, 16), "green").save(image_path)
            self.assertEqual(image_path.stat().st_size, stat_before.st_size)
            os.utime(image_path, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))
            stat_only = eda_scan.deep_scan(inventory, logger=None, cache_path=cache, reuse_cache=True,
                                           cache_source_id=cache_source_id)
            self.assertEqual(stat_only["cache_status"], "hit")
            strict = eda_scan.deep_scan(inventory, logger=None, cache_path=cache, reuse_cache=True,
                                        verify_cache_hashes=True, cache_source_id=cache_source_id)
            self.assertEqual(strict["cache_status"], "miss")

    def test_deep_cache_rejects_corrupt_payload_and_algorithm_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "color"
            folder = root / "class_a"
            folder.mkdir(parents=True)
            Image.new("RGB", (16, 16), "red").save(folder / "one.png")
            cache = Path(tmp) / "deep-cache.json"
            inventory = eda_scan.fast_inventory(root, logger=None)
            cache_source_id = "test/plantvillage@v1"
            eda_scan.deep_scan(inventory, logger=None, cache_path=cache,
                               cache_source_id=cache_source_id)

            payload = json.loads(cache.read_text(encoding="utf-8"))
            payload["near_duplicate_algorithm_version"] += 1
            payload.pop("cache_sha256")
            payload["cache_sha256"] = eda_scan._cache_digest(payload)
            cache.write_text(json.dumps(payload), encoding="utf-8")
            rebuilt = eda_scan.deep_scan(inventory, logger=None, cache_path=cache, reuse_cache=True,
                                         cache_source_id=cache_source_id)
            self.assertEqual(rebuilt["cache_status"], "miss")

            payload = json.loads(cache.read_text(encoding="utf-8"))
            payload["near_verification_algorithm_version"] += 1
            payload.pop("cache_sha256")
            payload["cache_sha256"] = eda_scan._cache_digest(payload)
            cache.write_text(json.dumps(payload), encoding="utf-8")
            rebuilt = eda_scan.deep_scan(inventory, logger=None, cache_path=cache, reuse_cache=True,
                                         cache_source_id=cache_source_id)
            self.assertEqual(rebuilt["cache_status"], "miss")

            cache.write_text("{invalid", encoding="utf-8")
            rebuilt = eda_scan.deep_scan(inventory, logger=None, cache_path=cache, reuse_cache=True,
                                         cache_source_id=cache_source_id)
            self.assertEqual(rebuilt["cache_status"], "miss")

            rebuilt = eda_scan.deep_scan(inventory, logger=None, cache_path=cache, reuse_cache=True,
                                         cache_source_id="test/plantvillage@v2")
            self.assertEqual(rebuilt["cache_status"], "miss")


if __name__ == "__main__":
    unittest.main()
