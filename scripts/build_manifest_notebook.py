"""Regenerate the Kaggle notebook that runs the canonical manifest generator."""
from __future__ import annotations

import json
from pathlib import Path


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(True)}


cells = [
    markdown("""# Canonical PlantVillage manifest — deep validation

This notebook calls the shared generator in src/data/manifest.py and does not implement another split pipeline. FAST inventory checks filenames and classes. DEEP scan decodes images, verifies SHA-256, creates aHash candidates, then verifies candidates with SSIM/MAE over grayscale and RGB thumbnails.

64-bit aHash with Hamming distance <= 5 proposes candidates only. Similar aHash values do not establish that two images are duplicates and never directly trigger quarantine or split constraints. Only pixel-verified pairs affect leakage policy. Uncertain pairs are sampled for review and keep the contract REVIEW_REQUIRED. Exact SHA-256 remains conclusive byte identity; labels are never silently changed.

The generator always writes REVIEW_REQUIRED for human review. It does not relabel or delete source images and never uses test data to select a checkpoint.

The new deep-scan cache includes verifier thumbnails and is bound to schema, algorithm, dataset version, and fingerprints. Older caches are rejected because they lack the descriptors. Set PLANTVILLAGE_VERIFY_CACHE_SHA256=1 for strict source SHA verification.

Set PLANTVILLAGE_DATASET_VERSION_ID to the exact attached version, such as abdallahalidev/plantvillage-dataset@<version>.
"""),
    code("""import os
import sys
import json
import shutil
import subprocess
from pathlib import Path

# Set PLANT_DISEASE_PROJECT_ROOT tá»›i thÆ° má»¥c package source Ä‘Ã£ attach.
PROJECT_ROOT = Path(os.environ.get(
    'PLANT_DISEASE_PROJECT_ROOT', '/kaggle/input/plant-disease-ai-source'
)).expanduser()
if not (PROJECT_ROOT / 'scripts' / 'build_dataset_manifest.py').is_file():
    raise FileNotFoundError(
        f'PROJECT_SOURCE_NOT_FOUND: {PROJECT_ROOT}. Attach the generated source dataset, '
        'then set PLANT_DISEASE_PROJECT_ROOT to its mounted directory.'
    )
sys.path.insert(0, str(PROJECT_ROOT))
print('Project source:', PROJECT_ROOT)
print('Dataset mount entries:', sorted(p.name for p in Path('/kaggle/input').iterdir())
      if Path('/kaggle/input').is_dir() else 'not available')
"""),
    code("""from src.data.eda_scan import discover_color_root

DATASET_ROOT, versions = discover_color_root(logger=print)
if DATASET_ROOT.name.lower() != 'color':
    raise ValueError(f'Expected selected color/ branch, got: {DATASET_ROOT}')
print('Selected PlantVillage branch:', DATASET_ROOT)
print('Other variants ignored:', versions)
"""),
    markdown("""## Review before release

Download the manifest, dataset contract, class mapping, split warnings, quarantine audit, near_duplicate_audit.json, and deep-scan cache. Run scripts/audit_near_duplicates.py to inspect counts and obtain deterministic verified/uncertain/rejected samples. Review sampled image pairs in the Kaggle-mounted dataset; the full image dataset does not need to be downloaded to a laptop.

The generator always leaves the contract REVIEW_REQUIRED. Review exact conflicts, verified near pairs, uncertain samples, split counts, class mapping, fingerprints, and checksums before a separate human release decision. Unit tests do not prove duplicate/leakage behavior on the real dataset. SSIM/MAE compares whole-image similarity; it does not identify leaf identity and can miss crops, perspective, or lighting changes.
"""),
    code("""OUTPUT_DIR = Path('/kaggle/working/canonical_manifest_run_03')
CACHE_PATH = Path('/kaggle/working/plantvillage_deep_scan_cache.json')
CACHE_SOURCE_ID = os.environ.get('PLANTVILLAGE_DATASET_VERSION_ID')
if not CACHE_SOURCE_ID:
    raise RuntimeError('CACHE_SOURCE_ID_REQUIRED: set PLANTVILLAGE_DATASET_VERSION_ID to the attached Kaggle dataset/version.')
attached_cache = os.environ.get('PLANTVILLAGE_DEEP_CACHE')
if attached_cache:
    source_cache = Path(attached_cache).expanduser()
    if source_cache.is_file() and source_cache.resolve() != CACHE_PATH.resolve():
        shutil.copy2(source_cache, CACHE_PATH)

SUMMARY = PROJECT_ROOT / 'dataset_kaggle' / 'dataset_summary.json'
DISTRIBUTION = PROJECT_ROOT / 'dataset_kaggle' / 'class_distribution.csv'
if not SUMMARY.is_file() or not DISTRIBUTION.is_file():
    raise FileNotFoundError('EDA_REFERENCE_MISSING: source package must include dataset_summary.json '
                            'and class_distribution.csv.')
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(f'OUTPUT_NOT_EMPTY: preserve it and set a new output directory: {OUTPUT_DIR}')

command = [sys.executable, str(PROJECT_ROOT / 'scripts' / 'build_dataset_manifest.py'),
           '--dataset-root', str(DATASET_ROOT), '--summary', str(SUMMARY),
           '--distribution', str(DISTRIBUTION), '--output-dir', str(OUTPUT_DIR),
           '--seed', '42', '--deep-cache', str(CACHE_PATH),
           '--cache-source-id', CACHE_SOURCE_ID]
if CACHE_PATH.is_file():
    command.append('--reuse-deep-cache')
    if os.environ.get('PLANTVILLAGE_VERIFY_CACHE_SHA256', '').lower() in {'1', 'true', 'yes'}:
        command.append('--verify-deep-cache-hashes')
print('Deep scan cache:', CACHE_PATH, '(reuse requested)' if '--reuse-deep-cache' in command else '(new cache)')
print('Run command:', ' '.join(command))
subprocess.run(command, cwd=PROJECT_ROOT, check=True)
"""),
    code("""required = [OUTPUT_DIR / name for name in (
    'manifest.csv', 'dataset_contract.json', 'class_names.json', 'split_warnings.json',
    'quarantine_audit.json', 'near_duplicate_audit.json', 'validation_summary.json')]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise RuntimeError(f'OUTPUT_INCOMPLETE: {missing}')
validation_summary = json.loads((OUTPUT_DIR / 'validation_summary.json').read_text(encoding='utf-8'))
contract = json.loads((OUTPUT_DIR / 'dataset_contract.json').read_text(encoding='utf-8'))
print(json.dumps({
    'release_status': contract.get('release_status'),
    'source_image_count': validation_summary['source_image_count'],
    'manifest_sample_count': validation_summary['manifest_sample_count'],
    'class_count': validation_summary['class_count'],
    'split_totals': validation_summary['split_totals'],
    'quarantine_summary': validation_summary['quarantine_summary'],
    'near_duplicate_review_counts': json.loads((OUTPUT_DIR/'near_duplicate_audit.json').read_text(encoding='utf-8'))['counts'],
    'cache_status': validation_summary['deep_scan_cache_status'],
    'dataset_fingerprint': contract['dataset_fingerprint'],
    'manifest_sha256': contract['manifest_hash'],
    'output_dir': str(OUTPUT_DIR),
}, ensure_ascii=False, indent=2))
print('Kaggle outputs include:', [path.name for path in required], CACHE_PATH.name)
"""),
    markdown("""## Kiá»ƒm tra trÆ°á»›c khi phÃ¡t hÃ nh

Táº£i cáº£ output manifest vÃ  cache. Review toÃ n bá»™ `quarantine_audit.json`, `split_warnings.json`, class counts, manifest checksum vÃ  dataset fingerprint. `REVIEW_REQUIRED` nghÄ©a lÃ  chÆ°a Ä‘Æ°á»£c train; chá»‰ Ä‘á»•i tráº¡ng thÃ¡i sau khi ngÆ°á»i quáº£n lÃ½ dá»¯ liá»‡u review vÃ  duyá»‡t chÃ­nh sÃ¡ch. KhÃ´ng tuyÃªn bá»‘ manifest VERIFIED chá»‰ tá»« unit tests. Average hash cÃ³ thá»ƒ va cháº¡m, bá» sÃ³t crop/rotation/Ã¡nh sÃ¡ng khÃ¡c nhau vÃ  khÃ´ng xÃ¡c Ä‘á»‹nh Ä‘Æ°á»£c danh tÃ­nh cÃ¹ng má»™t lÃ¡ khi khÃ´ng cÃ³ source/leaf ID.
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
output = Path(__file__).resolve().parents[1] / "notebooks" / "03_canonical_manifest.ipynb"
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {output}")
