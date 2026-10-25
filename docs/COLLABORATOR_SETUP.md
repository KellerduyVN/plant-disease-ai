# Hướng dẫn cộng tác viên và chuẩn bị huấn luyện

## Truy cập private repository

Chủ repository mời cộng tác viên thủ công trong GitHub: mở repository → **Settings → Collaborators** (hoặc **Collaborators and teams**) → **Add people**, chọn đúng tài khoản GitHub và gửi lời mời. Chủ dự án không tự động thay đổi quyền truy cập. Cộng tác viên cần chấp nhận lời mời trước khi clone. Xem [hướng dẫn GitHub chính thức](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository).

```powershell
git clone https://github.com/KellerduyVN/plant-disease-ai.git
cd plant-disease-ai
git switch main
git pull --ff-only origin main
```

Nếu HTTPS yêu cầu xác thực, dùng Git Credential Manager/GitHub CLI theo chính sách của người dùng; không đặt token vào URL, source, `.env` được commit hoặc report.

## Cài môi trường trên Windows

Frontend, unit tests và training CPU có thể chạy trong venv Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/check_environment.py --json
python -m pytest -q
```

TensorFlow trên Windows native chỉ dùng CPU. GPU TensorFlow trên Windows yêu cầu WSL2/Linux cho TensorFlow hiện đại. Chưa có thông tin xác minh GPU của cộng tác viên; `nvidia-smi` chỉ kiểm tra driver/GPU, còn TensorFlow phải tự liệt kê GPU bằng lệnh ở phần WSL2.

## Cài môi trường WSL2 cho GPU NVIDIA

Chỉ dùng nếu máy đã được cấu hình WSL2, bản Ubuntu tương thích và GPU pass-through hoạt động. Không cài driver/CUDA thủ công theo hướng dẫn chung của dự án:

```bash
# From a WSL clone; if the repository was cloned in Windows, cd to its actual /mnt/<drive>/... path instead.
git clone https://github.com/KellerduyVN/plant-disease-ai.git ~/plant-disease-ai
cd ~/plant-disease-ai
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-wsl-gpu.txt
python scripts/check_environment.py --json
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

Chỉ xem máy là GPU-ready nếu TensorFlow trong chính venv WSL2 liệt kê GPU. Nếu không, dừng ở CPU; không tự cài driver/CUDA hoặc đổi môi trường hệ thống.

## Dataset đúng và không tải nhầm biến thể

Nguồn dự kiến: Kaggle `abdallahalidev/plantvillage-dataset`, chỉ nhánh **`color/`**. Không ghép `grayscale/` hoặc `segmented/`. Hai file EDA và `datasets/splits/class_names.json` đã có trong baseline. Ảnh gốc không ở Git; canonical manifest và dataset contract hiện chưa có (`MANIFEST_PENDING_DATASET`).

Có thể tải thủ công bằng Kaggle CLI sau khi cấu hình tài khoản và quyền truy cập dataset:

```powershell
New-Item -ItemType Directory -Force datasets\raw | Out-Null
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p datasets\raw --unzip
Get-ChildItem datasets\raw -Directory -Recurse | Where-Object Name -eq 'color' | Select-Object -ExpandProperty FullName
```

Không commit credential `kaggle.json`. Kiểm tra các nhánh `color` tìm được, chọn đúng nhánh một lần rồi cấu hình root:

```powershell
$env:PLANTVILLAGE_ROOT = 'D:\data\plantvillage-dataset\color'
python scripts/validate_dataset.py --dataset-root $env:PLANTVILLAGE_ROOT --json
```

Trong WSL2:

```bash
export PLANTVILLAGE_ROOT=/mnt/d/data/plantvillage-dataset/color
python scripts/validate_dataset.py --dataset-root "$PLANTVILLAGE_ROOT" --json
```

Khi manifest/contract còn thiếu, validator phải hiện `MANIFEST_PENDING_DATASET` và exit code 2. Điều này là trạng thái có chủ ý: **không tự split dữ liệu trên laptop cộng tác viên**. Người quản lý dataset cần deep-scan và phát hành cùng `manifest.csv`, `dataset_contract.json`, `class_names.json`, `split_warnings.json` cho cả hai máy trước khi train.

Khi canonical metadata được phát hành, kiểm tra đường dẫn manifest resolve trên máy hiện tại:

```powershell
python scripts/validate_dataset.py --dataset-root $env:PLANTVILLAGE_ROOT
python scripts/validate_dataset.py --dataset-root $env:PLANTVILLAGE_ROOT --verify-hashes
```

Lệnh thứ hai re-hash từng file ảnh nên có thể mất thời gian. Validator kiểm tra 38 lớp, ánh xạ nhãn, contract/fingerprint, file paths, split names và leakage từ path/hash/group đã biết.

## Điều kiện cho phép training

Trước tiên `validate_dataset.py` phải trả `READY`; hai máy cần cùng manifest hash và dataset fingerprint. Sau đó chạy dry-run config theo hướng dẫn riêng của Machine A hoặc Machine B. Dry-run pipeline không xác nhận TensorFlow/GPU; kiểm tra GPU riêng bằng TensorFlow trong venv. Chỉ bắt đầu training sau khi chủ dự án phê duyệt tải ImageNet weights nếu chưa có cache, xác nhận quota/tài nguyên, và thống nhất test set.

## Chạy giao diện

```powershell
python -m streamlit run app/main.py
```

Khi chưa có weights thật, giao diện sẽ hiển thị model chưa sẵn sàng; không có kết quả dự đoán giả.
