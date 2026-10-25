# Machine A — CNN Baseline

Hướng dẫn này dành cho máy chính Windows 64-bit, cấu hình dự kiến Core i9-14900HX, RTX 4060 Laptop 8 GB VRAM, RAM 16 GB. Chỉ GPU và WSL runtime được ghi là đã xác minh nếu lệnh kiểm tra bên dưới xác nhận trực tiếp. TensorFlow GPU hiện dùng trong WSL2/Linux; TensorFlow Windows native chỉ dùng CPU sau TensorFlow 2.10. [TensorFlow install guide](https://www.tensorflow.org/install/pip)

## 1. Xác minh Windows và WSL2

Chạy PowerShell:

```powershell
nvidia-smi
wsl --status
wsl --list --verbose
py --list-paths
git --version
```

Trong WSL Ubuntu:

```bash
python3 --version
nvidia-smi -L
```

Không cài/cập nhật driver, CUDA, WSL hoặc distro trong bước kiểm tra. Windows `nvidia-smi` chỉ xác nhận driver nhìn thấy GPU. `nvidia-smi` bên trong WSL cần thấy GPU trước khi kiểm tra TensorFlow.

## 2. Clone nhánh CNN

Chủ dự án tạo/push nhánh `train/cnn` từ `origin/main`. Cộng tác viên checkout:

```powershell
git clone https://github.com/KellerduyVN/plant-disease-ai.git
cd plant-disease-ai
git fetch origin
git switch --track origin/train/cnn
```

Nếu đã clone trước đó:

```powershell
git fetch origin
git switch train/cnn
git pull --ff-only origin train/cnn
```

Để có I/O tốt hơn khi dùng WSL, clone repo trong filesystem Linux (`~/plant-disease-ai`) thay vì chạy training trực tiếp từ `/mnt/c/...`. Không checkout hoặc commit branch cộng tác viên khác.

## 3. Windows Python cho test và CPU

Python 3.12 là phiên bản chung của repository. Windows Python có thể chạy unit tests, Streamlit và TensorFlow CPU; không coi đây là GPU training:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

TensorFlow GPU rỗng trên Windows native là bình thường với TensorFlow hiện đại. Chạy GPU từ WSL2 ở phần tiếp theo.

## 4. Môi trường TensorFlow GPU trong WSL2

Ubuntu trên Machine A hiện là Python 3.14, chưa có TensorFlow; profile `requirements-wsl-gpu.txt` pin TensorFlow 2.21.0. TensorFlow 2.21 hỗ trợ Python 3.10–3.13, vì vậy không dùng Python 3.14 cho profile này. Dùng Python 3.12 trong virtual environment riêng. TensorFlow hướng dẫn cài GPU qua `tensorflow[and-cuda]` trên WSL2/Linux; không cài CUDA/cuDNN riêng vào WSL theo các lệnh rời. [TensorFlow pip install guide](https://www.tensorflow.org/install/pip)

Nếu `uv` chưa có, cài công cụ user-local sau khi review installer và cho phép network theo chính sách máy:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Mở shell WSL mới, sau đó từ checkout trong Linux filesystem:

```bash
cd ~/plant-disease-ai
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements-wsl-gpu.txt
python scripts/check_environment.py --json
nvidia-smi -L
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

TensorFlow GPU chỉ READY khi lệnh cuối liệt kê GPU trong đúng venv. Cách `uv` quản lý Python cụ thể được mô tả trong [uv documentation](https://docs.astral.sh/uv/guides/install-python/).

## 5. Chẩn đoán khi TensorFlow không thấy GPU

- `nvidia-smi` lỗi ngay trong WSL: dừng; kiểm tra Windows driver/WSL GPU setup với quản trị viên. Không cài Linux NVIDIA display driver hoặc CUDA toolkit tùy tiện trong WSL.
- `nvidia-smi` thấy RTX 4060 nhưng danh sách TensorFlow rỗng: kiểm tra `which python`, `python --version`, `python -m pip show tensorflow`, và xác nhận đang ở Python 3.12 venv vừa cài `requirements-wsl-gpu.txt`.
- Python hiện `3.14`: tạo lại venv bằng `uv venv --python 3.12 .venv` sau khi xác nhận `.venv` có thể thay thế; không cài TensorFlow 2.21 vào interpreter này.
- Import lỗi thư viện CUDA: chạy `python -m pip check`, xác nhận cài extra `tensorflow[and-cuda]`, ghi nguyên lỗi và kiểm tra hướng dẫn TensorFlow tương ứng. Không thêm CUDA/cuDNN thủ công trước khi xác định đúng dependency.
- Nếu GPU setup chưa đạt, chạy tests/CPU dry-run; không dùng `--device gpu`.

## 6. Dataset gate và CNN config

Đặt `PLANTVILLAGE_ROOT` tới đúng thư mục `color/`; không gộp `grayscale/` hoặc `segmented/`. Không tự tạo split trên máy A. Hiện canonical `manifest.csv` và `dataset_contract.json` chưa được xác minh/phát hành; phải chờ trạng thái `MANIFEST_PENDING_DATASET` được gỡ.

Sau khi người quản lý phát hành canonical metadata cho cả hai máy:

```bash
export PLANTVILLAGE_ROOT=/path/to/PlantVillage/color
python scripts/validate_dataset.py --dataset-root "$PLANTVILLAGE_ROOT" --json
```

Chỉ tiếp tục nếu validator báo `READY`. Sau đó chạy dry-run:

```bash
python -m src.training.train --model cnn --config configs/train_cnn.yaml \
  --dataset-root "$PLANTVILLAGE_ROOT" --manifest datasets/splits/manifest.csv \
  --device gpu --batch-size 16 --dry-run
```

PowerShell tương đương:

```powershell
$env:PLANTVILLAGE_ROOT = 'D:\data\plantvillage-dataset\color'
python scripts/validate_dataset.py --dataset-root $env:PLANTVILLAGE_ROOT --json
python -m src.training.train --model cnn --config configs/train_cnn.yaml --dataset-root $env:PLANTVILLAGE_ROOT --manifest datasets/splits/manifest.csv --device gpu --batch-size 16 --dry-run
```

Config CNN dùng seed 42, input RGB `[224,224,3]`, preprocessing `cnn_0_1`, 30 epochs, batch size mặc định 32, learning rate 0.001 và early stopping patience 6. Model lấy class order/count từ manifest đã xác minh; augmentation chỉ áp dụng cho train. Batch size 16 là mức khởi đầu thận trọng cần đo trên máy thật, không phải cam kết vừa VRAM 8 GB. Nếu OOM, hạ xuống 8 rồi 4 sau khi dừng run; không thay manifest.

`--dry-run` không load model lên GPU, không đo VRAM và không training. `--smoke-test` chỉ thực hiện một bước optimizer trên dữ liệu tổng hợp khi TensorFlow có sẵn; kết quả này không phải training PlantVillage hay metric thực nghiệm.

## 7. Training, artifacts và resume (chỉ sau phê duyệt)

Chỉ bắt đầu sau khi dataset contract/manifest canonical được xác minh, GPU được TensorFlow nhận diện, dry-run thành công và thời lượng/tải ImageNet weights được duyệt riêng. Lệnh mẫu cho bước sau:

```bash
python -m src.training.train --model cnn --config configs/train_cnn.yaml \
  --dataset-root "$PLANTVILLAGE_ROOT" --manifest datasets/splits/manifest.csv \
  --device gpu --batch-size 16
```

Mỗi run ghi vào `artifacts/runs/<run_id>/`: `best.keras`, final `cnn.keras`, `training_history.csv`, `class_names.json` (metadata), `metrics.json`, và SHA256 file. Progress được in ra terminal. Không commit artifacts, weights/checkpoints hoặc logs.

CLI có `--resume <checkpoint.keras>`; nó load checkpoint và lấy epoch tiếp theo từ `training_history.csv` cạnh checkpoint. Hiện resume không tự đối chiếu metadata/checkpoint với dataset version, manifest hash, class mapping và cấu hình đang chạy. Vì vậy chỉ resume thủ công từ checkpoint cùng run/model/dataset/config đã kiểm tra; không dùng checkpoint không rõ nguồn. Giữ nguyên toàn bộ thư mục run cũ để có checkpoint và history đi cùng nhau.
