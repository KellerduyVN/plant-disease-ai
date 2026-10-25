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
    markdown("""# Canonical manifest PlantVillage — deep validation

Notebook gọi cùng generator và cùng chính sách trong `src/data/manifest.py`; không có thuật toán chia tập song song. FAST EDA chỉ kiểm tra số lớp/số file. Deep scan đọc ảnh, xác minh SHA-256, tính average hash và tạo danh sách near-pair trực tiếp. Near-pair không bị nối thành connected component bắc cầu.

Ảnh SHA-256 trùng cùng nhãn được giữ cùng split. Exact duplicate khác nhãn và near-pair khác nhãn bị cách ly, không đổi nhãn hoặc xóa ảnh gốc. Near-pair cùng nhãn nhưng nếu có nguy cơ rơi vào split khác thì cả hai nhóm SHA liên quan bị cách ly. Tất cả cách ly được ghi trong `quarantine_audit.json`; nếu có cách ly hoặc cảnh báo phân bố, contract mang `REVIEW_REQUIRED` và training validator sẽ chặn.

Cache mặc định chỉ tái sử dụng khi schema/version/threshold/inventory, mount root, payload checksum và fingerprint size/mtime khớp. Với PlantVillage mount read-only trên Kaggle, chế độ này tránh decode/hash lại ảnh. Nếu input có thể chỉnh sửa, đặt `PLANTVILLAGE_VERIFY_CACHE_SHA256=1` để rehash mọi file trước khi tái sử dụng.

Đặt `PLANTVILLAGE_DATASET_VERSION_ID` theo đúng dataset version đang attach, ví dụ `abdallahalidev/plantvillage-dataset@<version>`. Cache bị từ chối khi ID/version khác.
"""),
    code("""import os
import sys
import json
import shutil
import subprocess
from pathlib import Path

# Set PLANT_DISEASE_PROJECT_ROOT tới thư mục package source đã attach.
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
    markdown("""## Cấu hình output và cache deep scan

Lần đầu chạy, notebook tạo cache riêng ở `/kaggle/working/plantvillage_deep_scan_cache.json`. Cache được ghi sau khi deep scan hoàn tất, trước khi tạo split. Nếu lần chạy dừng sau scan, giữ/tải file cache này để dùng lần sau. Với kernel mới, có thể attach cache như Kaggle input và đặt `PLANTVILLAGE_DEEP_CACHE` tới file đó; notebook copy cache sang `/kaggle/working` rồi kiểm tra schema, fingerprint, version và SHA từng ảnh.

Mỗi lần chạy dùng thư mục output mới, rỗng. Nếu lần trước ghi `quarantine_audit.json` nhưng chưa có manifest, giữ lại để review và đổi `OUTPUT_DIR` sang tên mới; không xóa audit cũ.
"""),
    code("""OUTPUT_DIR = Path('/kaggle/working/canonical_manifest_run_02')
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
    'quarantine_audit.json', 'validation_summary.json')]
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
    'cache_status': validation_summary['deep_scan_cache_status'],
    'dataset_fingerprint': contract['dataset_fingerprint'],
    'manifest_sha256': contract['manifest_hash'],
    'output_dir': str(OUTPUT_DIR),
}, ensure_ascii=False, indent=2))
print('Kaggle outputs include:', [path.name for path in required], CACHE_PATH.name)
"""),
    markdown("""## Kiểm tra trước khi phát hành

Tải cả output manifest và cache. Review toàn bộ `quarantine_audit.json`, `split_warnings.json`, class counts, manifest checksum và dataset fingerprint. `REVIEW_REQUIRED` nghĩa là chưa được train; chỉ đổi trạng thái sau khi người quản lý dữ liệu review và duyệt chính sách. Không tuyên bố manifest VERIFIED chỉ từ unit tests. Average hash có thể va chạm, bỏ sót crop/rotation/ánh sáng khác nhau và không xác định được danh tính cùng một lá khi không có source/leaf ID.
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
