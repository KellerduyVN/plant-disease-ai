"""Build the Kaggle notebook that runs the canonical manifest generator."""
from __future__ import annotations

import json
from pathlib import Path


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(True)}


cells = [
    markdown("""# Tạo canonical manifest PlantVillage (DEEP validation)

Notebook này dùng đúng generator `src.data.manifest.build_shared_manifest` của repository. FAST EDA trước đó chỉ là đối chiếu inventory; cell sinh manifest sẽ decode và SHA-256 từng ảnh, dò exact/near duplicate bằng average hash, gán nguyên nhóm vào cùng split, rồi xác minh manifest/contract.

Chỉ chạy sau khi đã attach dataset `abdallahalidev/plantvillage-dataset` và source code repository vào Kaggle. Không chạy training. Kết quả chỉ được gọi là đã xác minh sau khi notebook chạy hết không lỗi trên dataset mount thật.

Average hash là heuristic: có thể bỏ sót crop/rotation/thay đổi ánh sáng và không thể chứng minh hai ảnh là cùng một lá. Dataset không cung cấp leaf/source ID để phân nhóm chắc chắn.
"""),
    code("""import os
import sys
import json
import subprocess
from pathlib import Path

# Nếu repository source được attach ở đường dẫn khác, sửa biến này hoặc đặt
# PLANT_DISEASE_PROJECT_ROOT trong Kaggle Notebook Settings.
PROJECT_ROOT = Path(os.environ.get(
    'PLANT_DISEASE_PROJECT_ROOT', '/kaggle/input/plant-disease-ai'
)).expanduser()
if not (PROJECT_ROOT / 'scripts' / 'build_dataset_manifest.py').is_file():
    raise FileNotFoundError(
        f'PROJECT_SOURCE_NOT_FOUND: {PROJECT_ROOT}. Attach repository source as a Kaggle input '
        'or clone it into /kaggle/working/plant-disease-ai, then set PROJECT_ROOT.'
    )
sys.path.insert(0, str(PROJECT_ROOT))
print('Project source:', PROJECT_ROOT)
print('Dataset root override:', os.environ.get('PLANTVILLAGE_ROOT', '<auto-discover>'))
print('Kaggle input mounts:', sorted(p.name for p in Path('/kaggle/input').iterdir())
      if Path('/kaggle/input').is_dir() else 'not available')
"""),
    code("""from src.data.eda_scan import discover_color_root

DATASET_ROOT, versions = discover_color_root(logger=print)
if DATASET_ROOT.name.lower() != 'color':
    raise ValueError(f'Expected selected color/ branch, got: {DATASET_ROOT}')
print('Selected dataset root:', DATASET_ROOT)
print('Sibling image variants (not included):', versions)
"""),
    markdown("""## Deep scan và tạo metadata

Cell kế tiếp kiểm tra lại inventory với hai file FAST EDA nguồn, giải mã toàn bộ ảnh, tính SHA-256 và average hash. Nếu số ảnh/lớp khác EDA, có ảnh lỗi, nhãn duplicate xung đột hoặc metadata đã tồn tại trong thư mục output thì generator dừng; không tự ghi đè. Thời gian có thể đáng kể do đọc toàn bộ khoảng 54 nghìn ảnh.
"""),
    code("""OUTPUT_DIR = Path('/kaggle/working/canonical_manifest')
SUMMARY = PROJECT_ROOT / 'dataset_kaggle' / 'dataset_summary.json'
DISTRIBUTION = PROJECT_ROOT / 'dataset_kaggle' / 'class_distribution.csv'
if not SUMMARY.is_file() or not DISTRIBUTION.is_file():
    raise FileNotFoundError('EDA_REFERENCE_MISSING: expected dataset_kaggle/dataset_summary.json '
                            'and class_distribution.csv in project source.')
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(f'OUTPUT_NOT_EMPTY: download/review or clear this runtime output explicitly: {OUTPUT_DIR}')

command = [sys.executable, str(PROJECT_ROOT / 'scripts' / 'build_dataset_manifest.py'),
           '--dataset-root', str(DATASET_ROOT), '--summary', str(SUMMARY),
           '--distribution', str(DISTRIBUTION), '--output-dir', str(OUTPUT_DIR), '--seed', '42']
print('Running canonical generator:', ' '.join(command))
subprocess.run(command, cwd=PROJECT_ROOT, check=True)
"""),
    code("""summary_path = OUTPUT_DIR / 'validation_summary.json'
contract_path = OUTPUT_DIR / 'dataset_contract.json'
manifest_path = OUTPUT_DIR / 'manifest.csv'
required = [manifest_path, contract_path, OUTPUT_DIR / 'class_names.json',
            OUTPUT_DIR / 'split_warnings.json', summary_path]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise RuntimeError(f'OUTPUT_INCOMPLETE: {missing}')
validation_summary = json.loads(summary_path.read_text(encoding='utf-8'))
contract = json.loads(contract_path.read_text(encoding='utf-8'))
print(json.dumps({
    'status': validation_summary['status'],
    'source': validation_summary['dataset_source'],
    'image_count': validation_summary['valid_image_count'],
    'class_count': validation_summary['class_count'],
    'split_totals': validation_summary['split_totals'],
    'manifest_sha256': validation_summary['manifest_sha256'],
    'dataset_version': contract['dataset_version'],
    'warnings': validation_summary['warnings'],
    'output_dir': str(OUTPUT_DIR),
}, ensure_ascii=False, indent=2))
print('Download these files from Kaggle Output:', [path.name for path in required])
"""),
    markdown("""## Sau khi chạy

Tải `manifest.csv`, `dataset_contract.json`, `class_names.json`, `split_warnings.json` và `validation_summary.json` từ `/kaggle/working/canonical_manifest/`. Trước khi phát hành, review mọi warning và xác minh checksum. Nếu cell Deep scan không hoàn thành hoặc có cảnh báo cần xử lý, trạng thái canonical vẫn là `MANIFEST_PENDING_DATASET`; không publish như VERIFIED.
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
