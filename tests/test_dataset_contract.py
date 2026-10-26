import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.data.contract import validate_manifest, validate_verified_near_pairs, write_dataset_contract
from src.training.train import _read_verified_manifest


FIELDS = ["path", "label", "class_index", "split", "sha256", "group_id"]


class DatasetContractTests(unittest.TestCase):
    def _write(self, folder, rows):
        manifest = folder / "manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return manifest

    def test_manifest_portable_mapping_and_fingerprints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "color"
            for index, label in enumerate(("a", "b", "c"), start=1):
                (root / label).mkdir(parents=True)
                Image.new("RGB", (4, 4), (index * 40, 0, 0)).save(root / label / "x.png")
            checksums = {
                label: hashlib.sha256((root / label / "x.png").read_bytes()).hexdigest()
                for label in ("a", "b", "c")
            }
            rows = [
                {"path": "a/x.png", "label": "a", "class_index": 0, "split": "train",
                 "sha256": checksums["a"], "group_id": "ga"},
                {"path": "b/x.png", "label": "b", "class_index": 1, "split": "validation",
                 "sha256": checksums["b"], "group_id": "gb"},
                {"path": "c/x.png", "label": "c", "class_index": 2, "split": "test",
                 "sha256": checksums["c"], "group_id": "gc"},
            ]
            manifest = self._write(Path(tmp), rows)
            validation = validate_manifest(manifest, root, verify_hashes=True)
            self.assertEqual(validation["class_to_index"], {"a": 0, "b": 1, "c": 2})
            self.assertEqual(validation["counts"], {"test": 1, "train": 1, "validation": 1})
            self.assertEqual(len(validation["dataset_fingerprint"]), 64)
            contract_path = write_dataset_contract(Path(tmp), validation, seed=42)
            with self.assertRaisesRegex(ValueError, "not explicitly released"):
                _read_verified_manifest(manifest, root)
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            contract["release_status"] = "READY"  # explicit human-approval fixture
            contract_path.write_text(json.dumps(contract), encoding="utf-8")
            self.assertEqual(_read_verified_manifest(manifest, root)["class_names"], ["a", "b", "c"])
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            contract["manifest_hash"] = "wrong"
            contract_path.write_text(json.dumps(contract), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest_hash"):
                _read_verified_manifest(manifest, root)

    def test_hash_mismatch_detects_changed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "a.png"
            sample.write_bytes(b"original")
            original_hash = hashlib.sha256(sample.read_bytes()).hexdigest()
            row = {"path": "a.png", "label": "a", "class_index": 0, "split": "train",
                   "sha256": original_hash, "group_id": "g"}
            manifest = self._write(root, [row])
            sample.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "content hash mismatch"):
                validate_manifest(manifest, root, verify_hashes=True)

    def test_group_or_hash_cross_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {"path": "a.png", "label": "a", "class_index": 0, "split": "train",
                 "sha256": "a" * 64, "group_id": "same"},
                {"path": "b.png", "label": "a", "class_index": 0, "split": "test",
                 "sha256": "b" * 64, "group_id": "same"},
            ]
            with self.assertRaisesRegex(ValueError, "group"):
                validate_manifest(self._write(root, rows), root, verify_files=False)

    def test_nonportable_paths_and_noncontiguous_mapping_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unsafe = [{"path": "../outside.png", "label": "a", "class_index": 0,
                       "split": "train", "sha256": "a" * 64, "group_id": "g"}]
            with self.assertRaisesRegex(ValueError, "relative"):
                validate_manifest(self._write(root, unsafe), root, verify_files=False)
            invalid = [{"path": "a.png", "label": "a", "class_index": 2,
                        "split": "train", "sha256": "a" * 64, "group_id": "g"}]
            with self.assertRaisesRegex(ValueError, "contiguous"):
                validate_manifest(self._write(root, invalid), root, verify_files=False)

    def test_conflicting_labels_in_duplicate_group_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {"path": "a.png", "label": "healthy", "class_index": 0, "split": "train",
                 "sha256": "a" * 64, "group_id": "same-image"},
                {"path": "b.png", "label": "diseased", "class_index": 1, "split": "train",
                 "sha256": "b" * 64, "group_id": "same-image"},
            ]
            with self.assertRaisesRegex(ValueError, "conflicting labels"):
                validate_manifest(self._write(root, rows), root, verify_files=False)

    def test_review_required_contract_cannot_start_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "color"
            rows = []
            for index, split in enumerate(("train", "validation", "test")):
                label_dir = root / "class_a"
                label_dir.mkdir(parents=True, exist_ok=True)
                image = label_dir / f"{index}.png"
                Image.new("RGB", (4, 4), (index * 50, 0, 0)).save(image)
                rows.append({"path": f"class_a/{index}.png", "label": "class_a", "class_index": 0,
                             "split": split, "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                             "group_id": f"g{index}"})
            manifest = self._write(Path(tmp), rows)
            validation = validate_manifest(manifest, root, verify_files=True)
            contract_path = write_dataset_contract(Path(tmp), validation)
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            contract["release_status"] = "REVIEW_REQUIRED"
            contract_path.write_text(json.dumps(contract), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not explicitly released"):
                _read_verified_manifest(manifest, root)
            # Preliminary mode may inspect this manifest through an explicit
            # opt-in, while the default canonical training gate still refuses it.
            self.assertEqual(_read_verified_manifest(
                manifest, root, allow_review_required=True)["class_names"], ["class_a"])

    def test_verified_near_pair_audit_requires_same_group_and_split(self):
        validation = {"rows": [
            {"path": "class/a.png", "label": "class", "split": "train", "group_id": "verified-g"},
            {"path": "class/b.png", "label": "class", "split": "train", "group_id": "verified-g"},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp) / "quarantine_audit.json"
            pair = {"path_a": "class/a.png", "path_b": "class/b.png"}
            audit.write_text(json.dumps({"verified_near_pairs": [pair], "quarantined_samples": []}), encoding="utf-8")
            self.assertEqual(validate_verified_near_pairs(validation, audit), 1)
            validation["rows"][1]["split"] = "test"
            with self.assertRaisesRegex(ValueError, "crosses splits"):
                validate_verified_near_pairs(validation, audit)

    def test_verified_pair_omission_requires_both_paths_in_quarantine_audit(self):
        validation = {"rows": [{"path": "a.png", "label": "a", "split": "train", "group_id": "g"}]}
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp) / "quarantine_audit.json"
            audit.write_text(json.dumps({"verified_near_pairs": [
                {"path_a": "a.png", "path_b": "b.png"}], "quarantined_samples": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "only one retained"):
                validate_verified_near_pairs(validation, audit)


if __name__ == "__main__":
    unittest.main()
