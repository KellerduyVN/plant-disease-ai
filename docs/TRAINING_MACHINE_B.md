# Machine B — MobileNetV2 Transfer Learning

## Phạm vi và phần cứng

Machine B là laptop cộng tác viên, GPU dự kiến NVIDIA RTX 4050 Laptop 6 GB. Đây mới là cấu hình dự kiến, chưa xác minh trên laptop thật. Không xem tên card hoặc kết quả `nvidia-smi` là bằng chứng TensorFlow đã nhận GPU.

Pipeline độc lập với Machine A, không phải distributed training. Machine B chỉ huấn luyện MobileNetV2 và phải dùng cùng canonical `manifest.csv`, `dataset_contract.json`, `class_names.json` với Machine A.

## 1. Clone và checkout branch

Chủ repo cần mời tài khoản GitHub cộng tác viên vào private repository trước. Trên laptop B:

```powershell
git clone https://github.com/KellerduyVN/plant-disease-ai.git
cd plant-disease-ai
git fetch origin
git switch --track origin/train/mobilenetv2
git status --short --branch
```

Nếu đã clone repository và local branch đã tồn tại:

```powershell
git switch train/mobilenetv2
git pull --ff-only origin train/mobilenetv2
```

## 2. Kiểm tra phần cứng trước khi cài môi trường

Trong PowerShell:

```powershell
nvidia-smi
wsl --status
wsl --list --verbose
python --version
```

`nvidia-smi` giúp xem GPU/driver/VRAM trên Windows. Lệnh WSL xác nhận distro có được cài và đang chạy phiên bản 2 hay không. Nếu chưa có WSL2, có thể làm Data QA, Streamlit và training CPU trên Windows; không bắt buộc cài WSL2 chỉ để clone hoặc test.

Windows native chỉ dùng TensorFlow CPU với TensorFlow hiện đại. TensorFlow GPU cần WSL2/Linux; tài liệu TensorFlow ghi GPU native-Windows chỉ được hỗ trợ tới TensorFlow 2.10, còn WSL2 GPU dùng `tensorflow[and-cuda]`. Kiểm tra [TensorFlow install guide](https://www.tensorflow.org/install/pip) trước khi cài theo phiên bản hiện hành.

## 3. Cài WSL2 Ubuntu nếu máy chưa có (chỉ khi được phép)

Cài WSL có thể bật Windows components và cần quyền Administrator/restart. Nếu laptop do trường/công ty quản lý, hỏi IT trước; không tự thay driver hoặc hệ thống.

Từ PowerShell có quyền phù hợp, kiểm tra danh sách distro rồi chọn Ubuntu khả dụng:

```powershell
wsl --list --online
wsl --install -d Ubuntu
```

Khởi động lại nếu Windows yêu cầu, mở Ubuntu lần đầu và tạo Linux user. Xác nhận distro dùng WSL2:

```powershell
wsl --list --verbose
```

Cột `VERSION` của distro cần là `2`. Microsoft hướng dẫn thêm tại [Install WSL](https://learn.microsoft.com/windows/wsl/install) và [WSL development environment](https://learn.microsoft.com/windows/wsl/setup/environment).

Để GPU hoạt động trong WSL, host Windows cần NVIDIA driver hỗ trợ CUDA on WSL; driver không được cài bên trong Ubuntu theo kiểu CUDA toolkit desktop. Tham khảo driver yêu cầu trong TensorFlow guide và hướng dẫn NVIDIA WSL tương ứng. Nếu `nvidia-smi` trong Ubuntu không thấy GPU, dừng ở CPU hoặc nhờ IT hỗ trợ. Chưa có kết quả kiểm tra laptop B nên trạng thái GPU hiện là **UNVERIFIED**.

## 4. Python environment / dependencies

### QA và frontend nhẹ trên Windows

Không cần TensorFlow hay WSL2 để chạy các bài unit test image/adapter, Data QA và frontend khi chưa benchmark model:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install streamlit==1.66.1 numpy==1.26.4 Pillow==12.3.0 PyYAML==6.0.3 matplotlib==3.10.8 pytest==9.1.1
python -m pytest -q
python -m streamlit run app/main.py
```

TensorFlow CPU native-Windows có thể được cài nếu cần inference CPU, nhưng không bật GPU. Không cài package GPU/DirectML ngoài hướng dẫn dự án trong bước readiness.

### WSL2 Ubuntu cho TensorFlow GPU

Tạo venv trong Linux filesystem hoặc clone riêng trong WSL để I/O dataset không bị chậm qua `/mnt/c`:

```bash
git clone https://github.com/KellerduyVN/plant-disease-ai.git ~/plant-disease-ai
cd ~/plant-disease-ai
git fetch origin
git switch --track origin/train/mobilenetv2
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-wsl-gpu.txt
```

Profile dự án ghim TensorFlow 2.21 và cài `tensorflow[and-cuda]`. Không tự cài CUDA/cuDNN toolkit riêng hoặc thay driver nếu chưa có lý do kỹ thuật và phê duyệt.

Kiểm tra thiết bị trong đúng venv WSL:

```bash
nvidia-smi
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
python scripts/check_environment.py --json
```

GPU chỉ **READY** nếu TensorFlow liệt kê ít nhất một GPU trong WSL. Nếu danh sách trống, không truyền `--device gpu`; có thể dùng CPU nếu người phụ trách chấp thuận thời gian chạy.

## 5. Canonical dataset — chờ manifest chính thức

Nguồn là Kaggle `abdallahalidev/plantvillage-dataset`, chỉ dùng nhánh `color/` với 38 lớp. Không trộn `grayscale/` hay `segmented/`. Không tải dataset vào Git.

Trạng thái workspace baseline hiện tại: `datasets/splits/class_names.json` có mapping lớp theo EDA, nhưng dataset ảnh local, `manifest.csv` và `dataset_contract.json` chưa có (**MANIFEST_PENDING_DATASET**). Vì vậy chưa được train. Không tự tạo manifest hoặc tự split dataset trên laptop B.

Khi dataset custodian đã deep-scan dữ liệu và phát hành cùng metadata canonical cho hai máy, đặt root bằng biến môi trường (ví dụ dưới đây chỉ là đường dẫn mẫu) rồi QA:

```powershell
$env:PLANTVILLAGE_ROOT = 'D:\data\plantvillage-dataset\color'
python scripts/validate_dataset.py --dataset-root $env:PLANTVILLAGE_ROOT
```

Trong WSL, đặt Linux path tương ứng:

```bash
export PLANTVILLAGE_ROOT="$HOME/data/plantvillage-dataset/color"
python scripts/validate_dataset.py --dataset-root "$PLANTVILLAGE_ROOT"
```

Chỉ tiếp tục khi validator báo `READY`, không còn split warning chưa được duyệt, class order khớp và manifest hash/dataset fingerprint trùng với Machine A. `--verify-hashes` có thể đọc/hash toàn bộ ảnh và mất thời gian. Dùng quy trình deep QA do dataset custodian chỉ định để rà ảnh hỏng và near-duplicate trước khi manifest được phát hành.

## 6. Cấu hình MobileNetV2 và dry-run

Cấu hình hiện có (`configs/train_mobilenetv2.yaml`):

- input `[224, 224, 3]`, RGB.
- preprocessing `mobilenetv2_minus1_1` (`[-1,1]`).
- lớp output được lấy từ `class_names` trong manifest; dự kiến 38 lớp.
- seed 42, batch mặc định 16, 8 epoch transfer learning, tối đa 5 epoch fine-tuning.
- ImageNet weights được yêu cầu nhưng CLI không tự tải nếu chưa có cache; `--allow-weight-download` cần được duyệt rõ.

Kiểm tra config/manifest, không chạy model:

PowerShell:

```powershell
python -m src.training.train --model mobilenetv2 --config configs/train_mobilenetv2.yaml --dataset-root $env:PLANTVILLAGE_ROOT --manifest datasets/splits/manifest.csv --dry-run
```

WSL2/Linux:

```bash
python -m src.training.train --model mobilenetv2 --config configs/train_mobilenetv2.yaml --dataset-root "$PLANTVILLAGE_ROOT" --manifest datasets/splits/manifest.csv --dry-run
```

Dry-run xác minh manifest/contract/files/checksums theo pipeline, nhưng không khởi tạo mạng, không kiểm tra VRAM, không tải weights và không chứng minh batch size an toàn.

Batch size 16 là cấu hình, chưa benchmark trên RTX 4050 6 GB. Để thận trọng khi người phụ trách cho phép training sau này, bắt đầu bằng `--batch-size 8`; chỉ thử tăng lên 16 sau khi quan sát VRAM thực tế và xác nhận không OOM. Đây là khuyến nghị an toàn ban đầu, không phải kết quả benchmark.

## 7. Tests trước khi báo sẵn sàng

```bash
python -m pytest -q
python -m compileall -q app src scripts tests
python scripts/validate_dataset.py --help
python -m src.training.train --model mobilenetv2 --config configs/train_mobilenetv2.yaml --dry-run
```

Khi dataset/manifest chưa được phát hành, validator phải báo `MANIFEST_PENDING_DATASET`; dry-run có thể báo không có shared dataset và bỏ qua data checks. Đây là **PENDING**, không phải xác nhận data-ready. Không chạy training thật trong bước chuẩn bị này.

## 8. Artifacts, Git và PR

Khi training được phê duyệt, model/checkpoints/metrics được ghi dưới `artifacts/runs/<run_id>/` (ví dụ `best.keras`, `mobilenetv2.keras`, `class_names.json`, `metrics.json`, `training_history.csv`, checksum). Không commit model/weights, dataset ảnh, credentials, `.env` hoặc `reports/`.

Commit thay đổi review được trên nhánh riêng:

```powershell
git status --short
git diff --check
git add docs/TRAINING_MACHINE_B.md
git diff --cached --name-only
git diff --cached --check
git commit -m "train: prepare mobilenetv2 experiment"
git push -u origin train/mobilenetv2
```

Mở Pull Request từ `train/mobilenetv2` vào `main`; không push trực tiếp lên main, không force-push. Chỉ merge sau review manifest hash, class mapping, test set, preprocessing, metadata và diff artifacts.
