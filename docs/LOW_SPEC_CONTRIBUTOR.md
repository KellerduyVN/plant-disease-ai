# Hướng dẫn contributor — Dell Vostro 3400 / Data QA / CPU inference

## Mục tiêu và giới hạn

Máy mục tiêu: Intel Core i7-1165G7, NVIDIA MX330 2 GB, RAM 16 GB, Windows 64-bit. Nhánh này dành cho Data QA, frontend test và đo inference CPU. Không cần WSL2, không dùng GPU training, không bắt đầu CNN/MobileNetV2 training.

Nhánh `feature/data-qa-low-spec` dựa trên baseline `main`. Dataset PlantVillage hiện chưa có trong workspace; `datasets/splits/manifest.csv` và `dataset_contract.json` chưa được phát hành. Trạng thái hiện tại là `MANIFEST_PENDING_DATASET`. Không tự chia dữ liệu hoặc sửa contract.

## Clone và checkout nhánh

Chủ repo phải mời bạn vào private repository trước khi clone. Sau khi nhận lời mời:

```powershell
git clone https://github.com/KellerduyVN/plant-disease-ai.git
cd plant-disease-ai
git fetch origin
git switch --track origin/feature/data-qa-low-spec
git status --short --branch
```

Nếu đã clone và có local branch:

```powershell
git switch feature/data-qa-low-spec
git pull --ff-only origin feature/data-qa-low-spec
```

## Python environment

Dùng Python 3.12 64-bit. Profile nhẹ cho Data QA, unit tests và Streamlit không cài TensorFlow:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install streamlit==1.66.1 numpy==1.26.4 Pillow==12.3.0 PyYAML==6.0.3 matplotlib==3.10.8 pytest==9.1.1
```

Nếu muốn tải dataset bằng Kaggle CLI, cài riêng `python -m pip install kaggle==2.2.5` và cấu hình credentials qua Kaggle; không commit `kaggle.json`. Có thể tải bằng browser để không cần Kaggle CLI.

TensorFlow chỉ cần nếu có `.keras` weights thật và muốn benchmark inference. Cài Windows native CPU package (không CUDA/GPU):

```powershell
python -m pip install tensorflow==2.21.0
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

Trên máy MX330, benchmark script vẫn ép chạy `/CPU:0`. Không cần cài WSL2, CUDA hoặc driver mới. Lệnh TensorFlow trên máy thực tế nên trả danh sách GPU trống nếu chỉ dùng CPU; MX330 không được tự xem là TensorFlow-ready.

## Dataset PlantVillage

Nguồn chia sẻ là Kaggle `abdallahalidev/plantvillage-dataset`; chỉ dùng nhánh `color/`, giữ nguyên 38 lớp. Không tải dữ liệu vào Git. Download qua Kaggle CLI (sau khi có quyền) hoặc browser, rồi chọn đúng một thư mục `color` trong cấu trúc giải nén.

```powershell
New-Item -ItemType Directory -Force datasets\raw | Out-Null
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p datasets\raw --unzip
Get-ChildItem datasets\raw -Directory -Recurse | Where-Object Name -eq 'color' | Select-Object -ExpandProperty FullName
$env:PLANTVILLAGE_ROOT = 'D:\data\plantvillage-dataset\color'
```

Thay ví dụ đường dẫn bằng đường dẫn local thật. Không gộp các nhánh `color/`, `grayscale/`, `segmented/`.

## Data QA

Từ project root, kiểm tra metadata/ảnh và manifest hiện có:

```powershell
python scripts/data_qa.py --dataset-root $env:PLANTVILLAGE_ROOT --json
```

Khi có canonical manifest/contract:

```powershell
python scripts/data_qa.py --dataset-root $env:PLANTVILLAGE_ROOT
python scripts/data_qa.py --dataset-root $env:PLANTVILLAGE_ROOT --verify-hashes
python scripts/data_qa.py --dataset-root $env:PLANTVILLAGE_ROOT --deep --verify-hashes
```

`--deep` giải mã/hash ảnh và tìm exact/near duplicates nên có thể chậm; chỉ chạy khi chủ động QA. Công cụ chỉ đọc dataset/manifest, không sinh split hay ghi đè file. Nếu canonical manifest chưa có, kết quả phải là `PENDING` và chỉ ra `MANIFEST_PENDING_DATASET`; đợi dataset custodian phát manifest/contract dùng chung.

Chạy unit/compile checks nhẹ:

```powershell
python -m pytest -q
python -m compileall -q app src scripts tests
python scripts/data_qa.py --help
python scripts/benchmark_inference.py --help
```

Test Streamlit AppTest sẽ `SKIPPED` nếu Streamlit chưa cài. Checklist thủ công ở dưới vẫn có thể chuẩn bị mà chưa có weights.

## Frontend QA checklist

Sau khi profile nhẹ được cài, chạy `python -m streamlit run app/main.py`, mở URL local và kiểm tra:

1. Streamlit khởi động không có exception/import error.
2. Trang Nhận diện chấp nhận ảnh PNG/JPG hợp lệ ≥32×32, hiển thị preview RGB.
3. Upload dữ liệu hỏng, file rỗng/quá lớn hoặc định dạng không hỗ trợ được báo lỗi, không gọi predictor.
4. Dùng JPEG có EXIF Orientation để xác nhận ảnh được xoay đúng.
5. Khi chưa có model weights, UI hiển thị model chưa sẵn sàng, không tạo label/confidence giả.
6. Metadata model sai preprocessing/class mapping bị từ chối.
7. Khi có model thật, xác nhận Top-1, confidence và Top-K khớp response predictor.
8. Kiểm tra menu, hướng dẫn, thông báo lỗi và trang dữ liệu hiển thị tiếng Việt; EDA lấy từ JSON/CSV đã cung cấp.

Một số kiểm tra upload/EXIF, model-not-ready, metadata, Top-K mock contract và Vietnamese strings đã có unit tests. Mock chỉ kiểm tra adapter contract, không được tính là inference benchmark.

## CPU inference benchmark — chỉ khi có weights thật

Benchmark cần cả `<model>.keras`, `class_names.json` model metadata và một ảnh thật. Nó kiểm tra 38 class labels, model output chiều 38, preprocessing/input shape, và chạy inference trên CPU. Nó không đo accuracy.

```powershell
python scripts/benchmark_inference.py --model cnn --model-dir artifacts/runs/<cnn-run-id> --image "$env:PLANTVILLAGE_ROOT\Tomato___healthy\<image>.JPG" --warmup 3 --iterations 30
python scripts/benchmark_inference.py --model mobilenetv2 --model-dir artifacts/runs/<mobilenetv2-run-id> --image "$env:PLANTVILLAGE_ROOT\Tomato___healthy\<image>.JPG" --warmup 3 --iterations 30
```

Thay run id, class folder và filename bằng file thực. Nếu weights/metadata/image thiếu, lệnh trả `PENDING`; không dùng mock model để báo latency. Kết quả ghi model-load time, latency mean/median/p95, thời gian predict một ảnh và RAM process trước/sau load/inference. Mỗi laptop có tốc độ khác nhau; không so sánh số đo khi khác CPU, dependency, power mode hoặc model artifact.

## Commit, push và Pull Request

```powershell
git status --short
git diff --check
git add docs/LOW_SPEC_CONTRIBUTOR.md scripts/data_qa.py scripts/benchmark_inference.py tests/test_low_spec_qa.py
git diff --cached --name-only
git diff --cached --check
git commit -m "test: add low-spec data QA checks"
git push origin feature/data-qa-low-spec
```

Không stage `reports/`, `datasets/raw/`, `.keras`, checkpoint, secrets, `.env` hoặc artifact output. Không force-push. Mở GitHub → **Pull requests → New pull request**, chọn `feature/data-qa-low-spec` làm compare và `main` làm base; yêu cầu review trước khi merge. Nếu có conflict hoặc branch remote đi trước, fetch/pull/rebase an toàn và phối hợp reviewer; không dùng `reset --hard` hoặc `git clean`.
