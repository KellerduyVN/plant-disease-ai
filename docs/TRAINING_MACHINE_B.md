# Machine B — MobileNetV2 Transfer Learning

Machine B là laptop cộng tác viên, GPU dự kiến RTX 4050 Laptop 6 GB nhưng chưa xác minh. Không giả định máy đã cài WSL2, driver tương thích hay GPU được TensorFlow nhìn thấy.

## Setup

Clone/cấp quyền và tạo venv theo `docs/COLLABORATOR_SETUP.md`. Windows native hỗ trợ frontend/training CPU; dùng WSL2/Linux cho TensorFlow GPU. Kiểm tra trước:

```bash
nvidia-smi
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
python scripts/check_environment.py --json
```

Nếu WSL2 hoặc TensorFlow GPU chưa sẵn sàng, không khai báo GPU-ready; dùng CPU nếu phù hợp hoặc dừng để được hỗ trợ.

## Dataset và dry-run

Đặt `PLANTVILLAGE_ROOT` tới đúng `color/` trên máy B. Chỉ nhận canonical manifest do quản lý dataset phát hành. Không tạo lại split hoặc đổi class order.

```bash
python scripts/validate_dataset.py --dataset-root "$PLANTVILLAGE_ROOT"
python -m src.training.train --model mobilenetv2 --config configs/train_mobilenetv2.yaml --dataset-root "$PLANTVILLAGE_ROOT" --manifest datasets/splits/manifest.csv --dry-run
```

PowerShell:

```powershell
$env:PLANTVILLAGE_ROOT = 'D:\data\plantvillage-dataset\color'
python scripts/validate_dataset.py --dataset-root $env:PLANTVILLAGE_ROOT
python -m src.training.train --model mobilenetv2 --config configs/train_mobilenetv2.yaml --dataset-root $env:PLANTVILLAGE_ROOT --manifest datasets/splits/manifest.csv --dry-run
```

Config hiện đặt seed 42, input 224×224×3, preprocessing `mobilenetv2_minus1_1`, batch size 16, 8 epoch transfer learning và tối đa 5 epoch fine-tuning. Batch 16 là giá trị cấu hình, chưa benchmark trên RTX 4050 6 GB; có thể bắt đầu bằng `--batch-size 8`, sau đó đánh giá memory trước khi tăng. Dry-run không tải weights, không khởi tạo TensorFlow model và không kiểm tra GPU memory.

MobileNetV2 config khai báo ImageNet weights. Training dừng nếu weights chưa có cache, trừ khi người vận hành chủ động duyệt `--allow-weight-download`; không tải tự động trong bước readiness. Chỉ sau khi manifest validator báo `READY`, dry-run đạt, GPU được TensorFlow nhận diện và việc tải weights được duyệt, mới chạy:

```bash
python -m src.training.train --model mobilenetv2 --config configs/train_mobilenetv2.yaml --dataset-root "$PLANTVILLAGE_ROOT" --manifest datasets/splits/manifest.csv --device gpu --batch-size 8
```

Không commit weights, checkpoint hoặc `artifacts/runs/`. Mỗi run lưu cục bộ, không đồng bộ model bằng Git.
