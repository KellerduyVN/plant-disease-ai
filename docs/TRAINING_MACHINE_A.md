# Machine A — CNN Baseline

Machine A là laptop chính, cấu hình dự kiến NVIDIA RTX 4060 Laptop GPU 8 GB. Thông số này là dự kiến; chưa có xác nhận TensorFlow/GPU runtime trên máy. Pipeline huấn luyện độc lập, không phải distributed training.

## Chuẩn bị và kiểm tra

Trên Windows native, venv có thể dùng TensorFlow CPU. Với GPU, chạy lệnh từ WSL2 theo `docs/COLLABORATOR_SETUP.md` và xác nhận TensorFlow liệt kê thiết bị GPU:

```bash
nvidia-smi
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
python scripts/check_environment.py --json
```

Đặt `PLANTVILLAGE_ROOT` tới thư mục `color/`. Không đặt root vào folder dataset cha có nhiều biến thể.

## Data readiness và dry-run

Không tạo split trên Machine A. Chờ canonical metadata được cấp, sau đó:

```bash
python scripts/validate_dataset.py --dataset-root "$PLANTVILLAGE_ROOT"
python -m src.training.train --model cnn --config configs/train_cnn.yaml --dataset-root "$PLANTVILLAGE_ROOT" --manifest datasets/splits/manifest.csv --dry-run
```

PowerShell native tương đương:

```powershell
$env:PLANTVILLAGE_ROOT = 'D:\data\plantvillage-dataset\color'
python scripts/validate_dataset.py --dataset-root $env:PLANTVILLAGE_ROOT
python -m src.training.train --model cnn --config configs/train_cnn.yaml --dataset-root $env:PLANTVILLAGE_ROOT --manifest datasets/splits/manifest.csv --dry-run
```

CNN config hiện đặt seed 42, input 224×224×3, preprocessing `cnn_0_1`, batch size 32, tối đa 30 epoch. Batch size 32 là cấu hình hiện có, chưa được benchmark trên RTX 4060 của máy này. Có thể bắt đầu thận trọng bằng `--batch-size 16`; nếu GPU memory ổn định mới thử 32. `--dry-run` xác minh cấu hình/manifest, không cấp phát model trên GPU và không xác nhận VRAM.

Khi mọi check đạt và được duyệt, bỏ `--dry-run`; chỉ rõ device sau khi TensorFlow xác nhận GPU:

```bash
python -m src.training.train --model cnn --config configs/train_cnn.yaml --dataset-root "$PLANTVILLAGE_ROOT" --manifest datasets/splits/manifest.csv --device gpu --batch-size 16
```

Không commit `artifacts/runs/` hoặc `.keras` weights. Kết quả được lưu cục bộ theo run id.
