"""CLI for generating the canonical shared PlantVillage manifest."""
from __future__ import annotations

import argparse
import json
import os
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
    parser.add_argument("--deep-cache", help="Optional JSON cache path for per-image SHA-256/average-hash scan results")
    parser.add_argument("--cache-source-id", default=os.environ.get("PLANTVILLAGE_DATASET_VERSION_ID"),
                        help="Stable dataset/version identifier bound into the cache; recommended form owner/dataset@version")
    parser.add_argument("--reuse-deep-cache", action="store_true",
                        help="Reuse cache after validating schema, algorithm versions, mount path, complete inventory, stat fingerprint and cache integrity")
    parser.add_argument("--verify-deep-cache-hashes", action="store_true",
                        help="With --reuse-deep-cache, re-read and recompute every source image SHA-256 (strict mode; slower)")
    parser.add_argument("--replace-existing", action="store_true", help="Allow replacing canonical outputs after explicit review")
    args = parser.parse_args(argv)
    if args.reuse_deep_cache and not args.deep_cache:
        parser.error("--reuse-deep-cache requires --deep-cache")
    if args.reuse_deep_cache and not args.cache_source_id:
        parser.error("--reuse-deep-cache requires --cache-source-id or PLANTVILLAGE_DATASET_VERSION_ID")
    if args.verify_deep_cache_hashes and not args.reuse_deep_cache:
        parser.error("--verify-deep-cache-hashes requires --reuse-deep-cache")
    root = args.dataset_root
    if root is None:
        root, _ = discover_color_root(logger=print, local_root="datasets/raw")
    result = build_shared_manifest(root, args.summary, args.distribution, args.output_dir,
                                   seed=args.seed, logger=print, replace_existing=args.replace_existing,
                                   deep_cache_path=args.deep_cache, reuse_deep_cache=args.reuse_deep_cache,
                                   verify_deep_cache_hashes=args.verify_deep_cache_hashes,
                                   deep_cache_source_id=args.cache_source_id)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
