# Plant Disease Detection AI

Dự án học phần Xử lý ảnh và Thị giác máy tính của Nhóm 11, Học viện Hàng không Việt Nam. Ứng dụng phân loại bệnh lá cây bằng CNN và MobileNetV2 trên PlantVillage, với giao diện Streamlit.

## Trạng thái

- PlantVillage FAST EDA đã xác nhận 54.305 ảnh và 38 lớp trong nhánh `color/`.
- `datasets/splits/class_names.json` khóa mapping nhãn theo thứ tự EDA.
- Ảnh dataset chưa có trong workspace; `manifest.csv` và `dataset_contract.json` chưa được sinh. Trạng thái hiện tại: **MANIFEST_PENDING_DATASET**.
- Chưa có model weights hoặc kết quả huấn luyện thực nghiệm. Không có metrics accuracy/F1 nào được công bố.
- `main` là baseline. Chưa tạo nhánh train cho tới khi có canonical manifest.

## Kiến trúc

- `app/`: ứng dụng Streamlit, nhận ảnh, kiểm tra trạng thái model và hiển thị kết quả.
- `src/data/`, `src/training/`, `src/models/`, `src/inference/`: pipeline dữ liệu, huấn luyện và suy luận.
- `notebooks/`: EDA, preprocessing và các notebook hỗ trợ.
- `configs/`: cấu hình CNN và MobileNetV2.
- `datasets/splits/`: metadata chia tập dùng chung; không lưu ảnh dataset trong Git.
- `artifacts/`: model và kết quả thực nghiệm cục bộ, bị ignore.

## Quick start

Python 3.12 được dùng làm môi trường chung. Trên Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app/main.py
```

TensorFlow trên Windows native dùng CPU. Để dùng GPU NVIDIA từ Windows, chạy môi trường Linux/WSL2 với `requirements-wsl-gpu.txt` và xác nhận TensorFlow nhận GPU trước khi huấn luyện. Xem [hướng dẫn cộng tác viên](docs/COLLABORATOR_SETUP.md).

## Quy trình dữ liệu và huấn luyện

Hai máy phải dùng cùng dataset branch `color/`, cùng `class_names.json`, `manifest.csv` và `dataset_contract.json`. Không tự chia dataset riêng trên laptop. Máy CNN dùng [Machine A guide](docs/TRAINING_MACHINE_A.md); máy MobileNetV2 dùng [Machine B guide](docs/TRAINING_MACHINE_B.md). Tham khảo thêm [dataset contract](docs/DATASET_CONTRACT.md) và [Git workflow](docs/GIT_WORKFLOW.md).

Đặt dataset root qua `PLANTVILLAGE_ROOT` hoặc truyền `--dataset-root`. Script `python scripts/validate_dataset.py --help` kiểm tra dataset và trạng thái contract. Nếu manifest còn pending, không bắt đầu training.

## Dữ liệu, artifacts và báo cáo

Không commit PlantVillage images, weights/checkpoints, Kaggle credentials, `.env` hoặc thư mục `reports/`. EDA summary/CSV, class mapping và tài liệu kỹ thuật nhỏ có thể chia sẻ; manifest và contract chỉ đưa lên sau khi được tạo và xác minh từ dataset thật.
