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
                    'exact_duplicate_groups': deep['duplicates'], 'near_duplicate_groups': deep['near_duplicates'],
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
    markdown("""# PlantVillage — Tiền xử lý và manifest dùng chung

Notebook chỉ chọn nhánh color, kiểm tra toàn bộ ảnh ở chế độ DEEP trước khi tạo manifest. Manifest dùng đường dẫn tương đối, mapping lớp cố định và cùng một seed để hai máy dùng chung chính xác split. Đây là bước nặng hơn FAST EDA; không chạy training trong notebook này."""),
    code(scanner + """
import csv, json, hashlib, random, time
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageOps

OUTPUT_DIR = Path('/kaggle/working/datasets/processed/eda') if Path('/kaggle/working').exists() else Path('datasets/processed/eda')
SPLIT_DIR = OUTPUT_DIR.parent.parent / 'splits'
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
DATASET_ROOT, DATASET_VERSIONS = discover_color_root(logger=print)
inventory = fast_inventory(DATASET_ROOT, logger=print)
if inventory['status'] != 'ok':
    raise FileNotFoundError('No image files found under the selected color branch.')
deep = deep_scan(inventory, logger=print)
records = deep['records']
if not records:
    raise ValueError('Deep scan found no decodable images.')
class_names = sorted({row['label'] for row in records})
class_to_index = {name: index for index, name in enumerate(class_names)}
print('Valid:', len(records), '| corrupt:', len(deep['errors']), '| classes:', len(class_names))
print('Mapping:', class_to_index)
"""),
    markdown("""## Ảnh mẫu và chuẩn đầu vào

Ảnh được decode thành RGB và resize 224×224. CNN dùng [0,1], MobileNetV2 dùng [-1,1]. Augmentation chỉ thực hiện trên train trong CLI training."""),
    code("""sample = records[0]
with Image.open(sample['path']) as image:
    rgb = ImageOps.exif_transpose(image).convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
print('Sample:', sample['label'], '| shape:', (224, 224, 3), '| original size:', sample['size'])
"""),
    markdown("""## Chia nhóm 70/15/15

Duplicate SHA-256 và các nhóm average-hash được đặt cùng split. Tỷ lệ mục tiêu không đổi; lớp thiếu group sẽ được cảnh báo."""),
    code("""SEED = 42
RATIOS = (0.70, 0.15, 0.15)
relative = {row['path']: Path(row['path']).resolve().relative_to(Path(DATASET_ROOT).resolve()).as_posix() for row in records}
group_for_path = {}
for paths in deep['near_duplicates']:
    stable = hashlib.sha256('\\n'.join(sorted(relative[path] for path in paths)).encode('utf-8')).hexdigest()[:16]
    for path in paths:
        group_for_path[path] = 'near_' + stable
groups = defaultdict(list)
for row in records:
    group_id = group_for_path.get(row['path'], row['sha256'])
    groups[group_id].append(row)
conflicting_groups = {group_id: sorted({row['label'] for row in rows})
                      for group_id, rows in groups.items()
                      if len({row['label'] for row in rows}) > 1}
if conflicting_groups:
    raise ValueError('Duplicate/near-duplicate groups have conflicting class labels. Review deep_eda.json and resolve labels/groups before creating a shared manifest: ' + str(list(conflicting_groups.items())[:20]))
by_labelset = defaultdict(list)
for group_id, rows in groups.items():
    by_labelset[tuple(sorted({row['label'] for row in rows}))].append((group_id, rows))
rng = random.Random(SEED)
splits = {'train': [], 'validation': [], 'test': []}
for labelset, group_items in sorted(by_labelset.items()):
    group_items.sort(key=lambda item: item[0])
    rng.shuffle(group_items)
    n = len(group_items)
    cut_train = round(n * RATIOS[0])
    cut_validation = round(n * (RATIOS[0] + RATIOS[1]))
    buckets = (group_items[:cut_train], group_items[cut_train:cut_validation], group_items[cut_validation:])
    for split_name, bucket in zip(splits, buckets):
        for group_id, group_rows in bucket:
            splits[split_name].extend((row, group_id) for row in group_rows)

warnings = []
for label in class_names:
    counts = {split: sum(row['label'] == label for row, _ in items) for split, items in splits.items()}
    groups_for_class = {group_id for group_id, rows in groups.items() if any(row['label'] == label for row in rows)}
    print(label, 'independent groups=', len(groups_for_class), 'samples=', counts)
    if len(groups_for_class) < 3 or any(counts[split] == 0 for split in splits):
        warnings.append({'class_name': label, 'group_count': len(groups_for_class), 'split_counts': counts,
                         'warning': 'Too few independent groups to populate every split at target ratios; ratios were not changed.'})
if warnings:
    print('WARNING: review split_warnings.json; collect more groups or get instructor approval for evaluation policy.')
"""),
    markdown("""## Xuất relative manifest và dataset contract"""),
    code("""manifest_path = SPLIT_DIR / 'manifest.csv'
manifest_fields = ['path', 'label', 'class_index', 'split', 'sha256', 'group_id', 'width', 'height']
with manifest_path.open('w', newline='', encoding='utf-8-sig') as stream:
    writer = csv.DictWriter(stream, fieldnames=manifest_fields)
    writer.writeheader()
    for split, items in splits.items():
        for row, group_id in items:
            writer.writerow({'path': relative[row['path']], 'label': row['label'],
                             'class_index': class_to_index[row['label']], 'split': split,
                             'sha256': row['sha256'], 'group_id': group_id,
                             'width': row['size'][0], 'height': row['size'][1]})

split_of_hash = {}
split_of_sha = {}
for split, items in splits.items():
    for row, group_id in items:
        if group_id in split_of_hash and split_of_hash[group_id] != split:
            raise AssertionError('Leakage detected: group crosses splits')
        split_of_hash[group_id] = split
        if row['sha256'] in split_of_sha and split_of_sha[row['sha256']] != split:
            raise AssertionError('Leakage detected: exact SHA-256 crosses splits')
        split_of_sha[row['sha256']] = split
canonical_manifest = []
for split, items in splits.items():
    for row, group_id in items:
        canonical_manifest.append({'path': relative[row['path']], 'label': row['label'],
                                   'class_index': class_to_index[row['label']], 'split': split,
                                   'sha256': row['sha256'].lower(), 'group_id': group_id})
manifest_digest = hashlib.sha256()
for item in sorted(canonical_manifest, key=lambda value: value['path']):
    line = '\\t'.join(str(item[key]) for key in ('path', 'label', 'class_index', 'split', 'sha256', 'group_id'))
    manifest_digest.update(line.encode('utf-8')); manifest_digest.update(b'\\n')
manifest_hash = manifest_digest.hexdigest()
dataset_hash = hashlib.sha256()
for row in sorted(records, key=lambda item: relative[item['path']]):
    dataset_hash.update((relative[row['path']] + '\\0' + row['label'] + '\\0' + row['sha256'] + '\\n').encode('utf-8'))
fingerprint = dataset_hash.hexdigest()
contract = {'contract_version': '1.0', 'dataset_variant': 'color',
            'dataset_version': 'pv-' + fingerprint[:16], 'dataset_fingerprint': fingerprint,
            'manifest_hash': manifest_hash, 'manifest_path': 'manifest.csv',
            'class_names': class_names, 'class_to_index': class_to_index,
            'seed': SEED, 'target_ratios': list(RATIOS),
            'split_counts': {name: len(items) for name, items in splits.items()},
            'available_versions': DATASET_VERSIONS}
(SPLIT_DIR / 'dataset_contract.json').write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding='utf-8')
(SPLIT_DIR / 'class_names.json').write_text(json.dumps({'class_names': class_names, 'class_to_index': class_to_index}, ensure_ascii=False, indent=2), encoding='utf-8')
(SPLIT_DIR / 'split_warnings.json').write_text(json.dumps(warnings, ensure_ascii=False, indent=2), encoding='utf-8')
(OUTPUT_DIR / 'deep_eda.json').write_text(json.dumps({'valid': len(records), 'errors': deep['errors'],
    'duplicates': deep['duplicates'], 'near_duplicates': deep['near_duplicates'],
    'elapsed_seconds': deep['total_elapsed_seconds']}, ensure_ascii=False, indent=2), encoding='utf-8')
print('Shared manifest:', manifest_path, '| SHA-256:', manifest_hash)
print('Dataset version:', contract['dataset_version'], '| fingerprint:', fingerprint)
print('Copy manifest.csv, dataset_contract.json and class_names.json to the same relative locations on both machines.')
"""),
]
prep_notebook = {"nbformat": 4, "nbformat_minor": 5,
                 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                 "cells": prep}
prep_target = Path(__file__).resolve().parents[1] / "notebooks" / "02_preprocessing.ipynb"
prep_target.write_text(json.dumps(prep_notebook, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Updated {prep_target}")
