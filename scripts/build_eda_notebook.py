"""Regenerate the self-contained Kaggle EDA notebook from src.data.eda_scan."""
import json
from pathlib import Path


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(True)}


scanner = (Path(__file__).resolve().parents[1] / "src" / "data" / "eda_scan.py").read_text(encoding="utf-8")
setup = """import csv, json, os, time
from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

OUTPUT_DIR = Path('/kaggle/working/datasets/processed/eda') if Path('/kaggle/working').exists() else Path('datasets/processed/eda')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EDA_MODE = 'FAST'  # FAST mặc định; chọn DEEP riêng trước kiểm tra leakage
"""
diagnostic = r'''import os
from pathlib import Path

INPUT_ROOT = Path('/kaggle/input')
print('=== Kaggle dataset mount diagnostic (directory names only) ===')
print('PLANTVILLAGE_ROOT:', os.environ.get('PLANTVILLAGE_ROOT', '<unset>'))
if not INPUT_ROOT.is_dir():
    print('/kaggle/input is not available in this runtime.')
else:
    mounts = sorted((p for p in INPUT_ROOT.iterdir() if p.is_dir()), key=lambda p: p.name.lower())
    print('Directories under /kaggle/input:', [p.name for p in mounts] or '<none>')
    for mount in mounts:
        try:
            first_level = sorted((p.name for p in mount.iterdir() if p.is_dir()), key=str.lower)
        except OSError as exc:
            print(f'{mount}: unable to inspect directory names: {exc}')
            continue
        print(f'{mount} immediate directories:', first_level[:40],
              '...' if len(first_level) > 40 else '')
        if ('plantvillage' in mount.name.lower().replace('_', '-')
                or mount.name.lower() == 'datasets'):
            stack = [(mount, 0)]
            shown = 0
            while stack and shown < 100:
                directory, depth = stack.pop()
                if depth >= 5:
                    continue
                try:
                    children = sorted((p for p in directory.iterdir() if p.is_dir()),
                                      key=lambda p: p.name.lower())
                except OSError:
                    continue
                if any(child.name.lower() == 'color' for child in children):
                    print(f'Nested directory candidate under {directory}:',
                          [child.name for child in children[:40]])
                shown += len(children)
                stack.extend((child, depth + 1) for child in children)
                if shown >= 100:
                    print('Nested directory listing capped at 100 directories.')
                    break
print('This diagnostic checks directory names only; it does not decode or hash images.')
'''
run = """
run_started = time.perf_counter()
DATASET_ROOT, DATASET_VERSIONS = discover_color_root(logger=print)
inventory = fast_inventory(DATASET_ROOT, logger=print)
if inventory['status'] != 'ok':
    raise FileNotFoundError('Không thấy ảnh được hỗ trợ. Hãy gắn dataset Kaggle và kiểm tra DATASET_ROOT.')
result = {'root': inventory['root'], 'total_images': inventory['total_images'],
          'class_names': inventory['class_names'], 'class_to_index': inventory['class_to_index'],
          'class_counts': inventory['class_counts'], 'available_versions': DATASET_VERSIONS,
          'scanned_version': DATASET_ROOT.name, 'scan_mode': EDA_MODE,
          'fast_elapsed_seconds': inventory['elapsed_seconds']}
print(f\"Tổng ảnh: {result['total_images']:,}; số lớp quan sát được: {len(result['class_names'])}; root: {result['root']}\")
print('Nhãn và ánh xạ ổn định:', result['class_to_index'])
summary_path = OUTPUT_DIR / 'dataset_summary.json'
summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
with (OUTPUT_DIR / 'class_distribution.csv').open('w', newline='', encoding='utf-8-sig') as stream:
    writer = csv.writer(stream); writer.writerow(['class_name', 'image_count']); writer.writerows(result['class_counts'].items())
print('Đã lưu FAST summary và phân bố nhãn:', OUTPUT_DIR)
"""
cells = [
    markdown("""# PlantVillage — Phân tích dữ liệu (EDA)

Notebook ưu tiên quét nhanh thư mục ảnh màu (color) đã gắn từ Kaggle. FAST chỉ duyệt tên file và phần mở rộng để đếm ảnh/lớp; không giải mã hoặc hash toàn bộ ảnh. Deep EDA là bước tùy chọn riêng để kiểm tra ảnh lỗi và rò rỉ dữ liệu. Không trộn color, grayscale và segmented thành các mẫu riêng."""),
    code(diagnostic),
    code(scanner + "\n" + setup + run),
    markdown("""## Phân bố nhãn

Biểu đồ dùng số đếm từ FAST inventory, không giải mã ảnh."""),
    code("""plot_started = time.perf_counter()
counts = result['class_counts']
plt.figure(figsize=(max(12, len(counts) * 0.35), 6))
plt.bar(counts.keys(), counts.values()); plt.xticks(rotation=90); plt.ylabel('Số ảnh'); plt.title('Phân bố ảnh theo lớp'); plt.tight_layout(); plt.show()
values = sorted(counts.values()); median = values[len(values)//2]
imbalanced = [name for name, count in counts.items() if count < 0.5*median or count > 2*median]
print('Lớp lệch theo ngưỡng <0.5x hoặc >2x median:', imbalanced or 'không có theo ngưỡng này')
print(f\"Giai đoạn biểu đồ/mất cân bằng: {time.perf_counter()-plot_started:.2f}s\")
"""),
    markdown("""## Ảnh mẫu (một ảnh mỗi lớp)

FAST chỉ giải mã ảnh mẫu để minh họa; không quét pixel của toàn bộ dataset."""),
    code("""sample_started = time.perf_counter()
fig, axes = plt.subplots(len(result['class_names']), 1, figsize=(6, max(3, 2.4*len(result['class_names']))))
if len(result['class_names']) == 1: axes = [axes]
for axis, label in zip(axes, result['class_names']):
    with Image.open(inventory['sample_paths'][label]) as image:
        axis.imshow(ImageOps.exif_transpose(image).convert('RGB'))
    axis.set_title(label); axis.axis('off')
plt.tight_layout(); plt.show()
print(f\"Giai đoạn ảnh mẫu ({len(result['class_names'])} ảnh): {time.perf_counter()-sample_started:.2f}s\")
"""),
    markdown("""## Deep EDA — chạy riêng khi cần

Mặc định không chạy. Trước split/train, đổi DEEP_EDA thành True rồi chạy cell này. Deep EDA giải mã mọi ảnh, đọc kích thước, tính SHA-256 và average hash; thời gian phụ thuộc số ảnh và filesystem."""),
    code("""DEEP_EDA = False  # Chỉ bật True khi chủ động rà soát integrity/leakage
if DEEP_EDA:
    deep = deep_scan(inventory, logger=print)
    deep_summary = {'valid_images': len(deep['records']), 'corrupt_images': deep['errors'],
                    'exact_duplicate_groups': deep['duplicates'],
                    'near_duplicate_candidate_pairs': deep['near_duplicate_candidate_count'],
                    'near_verification_counts': deep['near_verification_counts'],
                    'verified_duplicate_pair_sample': deep['near_duplicate_pairs'][:500],
                    'uncertain_pair_sample': deep['near_uncertain_pair_samples'],
                    'image_size_counts': dict(Counter(f\"{r['size'][0]}x{r['size'][1]}\" for r in deep['records'])),
                    'elapsed_seconds': deep['elapsed_seconds'], 'hamming_threshold': 5}
    (OUTPUT_DIR/'deep_eda.json').write_text(json.dumps(deep_summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Đã lưu Deep EDA:', OUTPUT_DIR/'deep_eda.json')
else:
    print('Đã bỏ qua Deep EDA: không giải mã/hash toàn bộ ảnh.')
print(f\"Tổng thời gian notebook EDA: {time.perf_counter()-run_started:.2f}s\")
"""),
]
notebook = {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "cells": cells}
target = Path(__file__).resolve().parents[1] / "notebooks" / "01_dataset_eda.ipynb"
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Updated {target}")


prep = [
    markdown("""# PlantVillage — chuẩn bị dữ liệu cho huấn luyện

Notebook này **không tự chia tập và không sinh manifest/contract**. Hai máy huấn luyện phải dùng cùng một manifest canonical đã deep-scan, kiểm tra duplicate, quarantine và duyệt. Không chạy code chia dữ liệu cũ hoặc tự tạo manifest trên từng máy.

## Quy trình canonical

1. Chạy `notebooks/03_canonical_manifest.ipynb` trên dataset PlantVillage thật đã attach ở Kaggle.
2. Dùng `scripts/package_manifest_source.py` để tạo source dataset nhỏ; không upload ảnh PlantVillage hay credentials trong source package.
3. Review `quarantine_audit.json`, split warnings, class mapping, dataset fingerprint và checksum. Nếu contract là `REVIEW_REQUIRED`, chưa train.
4. Sau khi người quản lý phát hành contract/manifest đã duyệt, đặt `PLANTVILLAGE_ROOT` tới `color/` và chạy `python scripts/validate_dataset.py --json` trên máy train.
5. Chỉ khi validator báo `READY`, chạy CNN/MobileNetV2 dry-run theo hướng dẫn tương ứng. Training đọc chính manifest chung; không thực hiện split trong notebook này.

FAST EDA và source instructions không phải kiểm chứng manifest trên dataset thật. Average hash là heuristic, không xác định chắc chắn cùng một lá.
"""),
]
prep_notebook = {"nbformat": 4, "nbformat_minor": 5,
                 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                 "cells": prep}
prep_target = Path(__file__).resolve().parents[1] / "notebooks" / "02_preprocessing.ipynb"
prep_target.write_text(json.dumps(prep_notebook, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Updated {prep_target}")
