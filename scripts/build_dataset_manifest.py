"""CLI for generating the canonical shared PlantVillage manifest."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.eda_scan import discover_color_root
from src.data.manifest import build_shared_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", help="Verified color directory; otherwise discover via PLANTVILLAGE_ROOT/Kaggle/local")
    parser.add_argument("--summary", default="dataset_kaggle/dataset_summary.json")
    parser.add_argument("--distribution", default="dataset_kaggle/class_distribution.csv")
    parser.add_argument("--output-dir", default="datasets/splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replace-existing", action="store_true", help="Allow replacing canonical outputs after explicit review")
    args = parser.parse_args(argv)
    root = args.dataset_root
    if root is None:
        root, _ = discover_color_root(logger=print, local_root="datasets/raw")
    result = build_shared_manifest(root, args.summary, args.distribution, args.output_dir,
                                   seed=args.seed, logger=print, replace_existing=args.replace_existing)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
