import unittest
import numpy as np
from PIL import Image, ImageDraw
from tempfile import TemporaryDirectory
from pathlib import Path
from src.data.preprocessing import load_rgb_image, preprocess_image
from src.data.dataset_loader import scan_dataset, split_records, label_mapping, resolve_dataset_root

class DataTests(unittest.TestCase):
    def test_rgb_resize_and_normalization(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"x.png"; Image.new("L",(20,10),255).save(p)
            x=load_rgb_image(p); self.assertEqual(x.shape,(224,224,3))
            self.assertTrue(np.allclose(preprocess_image(x),1))
            self.assertTrue(np.allclose(preprocess_image(x,"mobilenetv2"),1))

    def test_bad_image_is_reported_by_scan(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"class_a"/"bad.jpg"; p.parent.mkdir(); p.write_text("bad")
            result=scan_dataset(d)
            self.assertEqual(len(result["errors"]),1); self.assertEqual(result["records"],[])
            with self.assertRaises(ValueError): load_rgb_image(p)

    def test_missing_and_empty_dataset_are_distinct(self):
        with TemporaryDirectory() as d:
            self.assertEqual(scan_dataset(Path(d)/"missing")["status"],"missing")
            self.assertEqual(scan_dataset(d)["status"],"empty")

    def test_duplicate_and_near_duplicate_grouping(self):
        with TemporaryDirectory() as d:
            root=Path(d); (root/"a").mkdir(); (root/"b").mkdir()
            image=Image.new("RGB",(64,64),"white"); ImageDraw.Draw(image).rectangle((8,8,28,28),fill="green")
            image.save(root/"a"/"one.png"); image.save(root/"b"/"copy.png")
            near=Image.new("RGB",(64,64),"white"); ImageDraw.Draw(near).rectangle((9,8,29,28),fill="green"); near.save(root/"b"/"near.png")
            result=scan_dataset(root); self.assertEqual(len(result["duplicates"]),1); self.assertTrue(result["near_duplicates"])
            splits=split_records(result["records"],seed=3)
            locations={r["path"]:name for name,rows in splits.items() for r in rows}
            duplicate_paths=result["duplicates"][0]
            self.assertEqual(len({locations[path] for path in duplicate_paths}),1)
            self.assertTrue(all(len(pair)==2 for pair in result["near_duplicates"]))

    def test_tiny_class_is_never_dropped_and_mapping_is_stable(self):
        rows=[{"path":str(i),"label":"rare","sha256":str(i)} for i in range(2)]
        splits=split_records(rows,seed=9)
        self.assertEqual(sum(map(len,splits.values())),2)
        self.assertEqual(label_mapping(["z","a","z"]),{"a":0,"z":1})

    def test_split_is_deterministic_and_groups_exact_duplicates(self):
        rows=[{"path":str(i),"label":"a","sha256":str(i//2)} for i in range(20)]
        a=split_records(rows,seed=7); b=split_records(rows,seed=7); self.assertEqual(a,b)
        for digest in set(r["sha256"] for r in rows):
            places={name for name,rs in a.items() for r in rs if r["sha256"]==digest}
            self.assertEqual(len(places),1)

if __name__=="__main__": unittest.main()
