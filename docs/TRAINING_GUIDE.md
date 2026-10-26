# Hướng dẫn chạy EDA PlantVillage và huấn luyện cục bộ

## Môi trường Python

Các phiên bản thư viện trực tiếp được pin trong `requirements.txt` cho Python 3.12. Trên Windows native, TensorFlow dùng CPU; từ TensorFlow 2.11 trở lên GPU không được hỗ trợ trên Windows native. Cài trong virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Để dùng GPU NVIDIA từ Windows, cần môi trường WSL2/Linux và cài profile riêng trong virtual environment Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-wsl-gpu.txt
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

Profile WSL2 dùng `tensorflow[and-cuda]` cùng phiên bản TensorFlow trong requirements chính. Không tự cài CUDA/cuDNN riêng hoặc thay driver nếu chưa kiểm tra yêu cầu TensorFlow và phê duyệt. GPU chỉ được coi là sẵn sàng khi lệnh TensorFlow trên đúng máy liệt kê thiết bị GPU; `nvidia-smi` một mình không xác nhận TensorFlow GPU.

Machine A hiện có RTX 4060 Laptop GPU nhưng TensorFlow chưa được cài/kiểm tra. Machine B chưa được kiểm kê; không có kết luận tương thích hoặc trạng thái GPU-ready cho máy này. Xem [TensorFlow pip installation guide](https://www.tensorflow.org/install/pip) để kiểm tra yêu cầu hệ điều hành, driver và Python hiện hành.

## Trạng thái dataset contract

FAST EDA đã được xác nhận chạy trên Kaggle, nhưng FAST EDA không tạo split manifest. `datasets/splits/class_names.json` đã được khóa từ EDA; `manifest.csv` và `dataset_contract.json` chưa được sinh từ ảnh thực: trạng thái là **MANIFEST_PENDING_DATASET**. Không chạy training cho tới khi canonical manifest/contract được tạo và cả hai máy dùng chính xác cùng các file đó. Kiểm tra cục bộ bằng `python scripts/validate_dataset.py --dataset-root "$env:PLANTVILLAGE_ROOT"`.

---

## Hướng dẫn Kaggle EDA

## Huấn luyện cục bộ sau khi đã duyệt dataset contract

Cả hai laptop cần cùng nhánh color, cùng manifest tại datasets/splits/manifest.csv và dataset_contract.json. Mỗi máy đặt PLANTVILLAGE_ROOT tới thư mục color cục bộ; đường dẫn trong manifest là tương đối.

Chỉ dry-run kiểm tra config trước:

    python -m src.training.train --model cnn --config configs/train_cnn.yaml --dataset-root "$env:PLANTVILLAGE_ROOT" --manifest datasets/splits/manifest.csv --dry-run
    python -m src.training.train --model mobilenetv2 --config configs/train_mobilenetv2.yaml --dataset-root "$env:PLANTVILLAGE_ROOT" --manifest datasets/splits/manifest.csv --dry-run

Sau khi TensorFlow/device, dataset, manifest và resource limits đã được xác nhận, bắt đầu từng run riêng:

    python -m src.training.train --model cnn --config configs/train_cnn.yaml --dataset-root "$env:PLANTVILLAGE_ROOT" --manifest datasets/splits/manifest.csv
    python -m src.training.train --model mobilenetv2 --config configs/train_mobilenetv2.yaml --dataset-root "$env:PLANTVILLAGE_ROOT" --manifest datasets/splits/manifest.csv

Training mặc định ghi một run riêng dưới artifacts/runs/ theo run ID. Mỗi run ghi config.json trước khi fit, history.csv theo epoch, checkpoint best_model.keras được chọn bằng val_accuracy, metrics.json sau đánh giá test cuối cùng, training_curves.png, confusion_matrix.png, model .keras, class_names.json và SHA256SUMS.txt. training_history.csv được giữ như bản sao tương thích với giao diện hiện tại. Test chỉ được đọc sau khi đã hoàn tất chọn checkpoint bằng validation; không dùng test để chọn mô hình. Run ID đã tồn tại sẽ bị từ chối thay vì ghi đè. Nếu bị gián đoạn trong fit, config/history/checkpoint có thể dùng để tiếp tục qua --resume; metrics và biểu đồ chỉ được ghi sau khi hoàn tất đánh giá. Resume tạo run ID/thư mục mới và chép history trước đó vào run mới.

MobileNetV2 fine-tuning so sánh checkpoint giai đoạn đầu và fine-tune bằng validation accuracy; test vẫn chỉ được đọc sau quyết định đó. MobileNetV2 config yêu cầu ImageNet weights; nếu chưa có cache, CLI dừng và yêu cầu thêm --allow-weight-download sau khi người vận hành duyệt tải weights. Không cần truyền cờ này cho CNN.

Máy Windows native có thể chạy TensorFlow CPU. GPU training TensorFlow hiện yêu cầu WSL2; xác minh GPU trong TensorFlow bằng lệnh Python trước khi chọn `--device gpu`. Trên WSL2, cài profile trong `requirements-wsl-gpu.txt`, rồi xác nhận thiết bị bằng `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`. Xem `docs/DATASET_CONTRACT.md` để kiểm tra manifest dùng chung.

## Tạo notebook và gắn dataset

1. Đăng nhập Kaggle, mở **Code → New Notebook** và chọn ngôn ngữ Python.
2. Trong panel **Input**, chọn **Add Input**, tìm dataset PlantVillage mà nhóm được phép sử dụng, rồi bấm **Add**. Dữ liệu sẽ được mount read-only dưới `/kaggle/input/`.
3. Tải `notebooks/01_dataset_eda.ipynb` lên notebook bằng **File → Import Notebook** (hoặc mở notebook đã upload vào Kaggle). Notebook EDA tự dò các thư mục input phổ biến. Nếu không tìm đúng dataset, sửa dòng `DATASET_ROOT=find_dataset_root()` thành thư mục cụ thể hiển thị trong panel Input.
4. Chạy **Run All** để thực thi tuần tự. GPU không cần cho EDA hay preprocessing. Kaggle có thể xếp hàng khi GPU đang bận; GPU bật ở **Settings → Accelerator → GPU** khi tới sprint training, sau đó session có thể khởi động lại. Xem [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) để biết giao diện/tùy chọn hiện hành.
5. `notebooks/02_preprocessing.ipynb` là notebook kiểm tra/preprocessing và có thể sinh kết quả trong Kaggle session. Không dùng mỗi output notebook làm chuẩn chung nếu chưa đối chiếu contract. Người quản lý dataset cần tạo/kiểm tra một canonical manifest từ danh sách ảnh thật bằng `python scripts/build_dataset_manifest.py`, phát hành cùng contract/mapping, rồi hai máy chỉ xác thực và dùng cùng bản đó; không tự chia lại ở máy B.

## Dữ liệu và giới hạn

- Không tải dataset tự động; Add Input chỉ gắn dataset đã chọn vào session.
- Số ảnh/lớp, nhãn, kích thước, lỗi, phân bố và ảnh mẫu được tính từ file thực tế khi chạy notebook. Không dùng số liệu minh họa làm kết quả.
- Near-duplicate dùng average hash 64-bit và ngưỡng Hamming ≤5. Đây là kiểm tra heuristic; có thể bỏ sót ảnh crop/đổi sáng mạnh hoặc gom nhầm ảnh khác nhau. Không có leaf/source ID nên không thể chứng minh hai ảnh là cùng một lá.
- Lớp có ít hơn ba nhóm độc lập hoặc bị thiếu ở một split được cảnh báo. Tỷ lệ 70/15/15 không bị âm thầm thay đổi; cần thêm mẫu hoặc xin duyệt phương án loại lớp khỏi đánh giá/để train-only.
- Notebook không train model, không cần bật GPU, không tải pretrained weights.

## Môi trường khác

Có thể đặt biến `PLANTVILLAGE_ROOT` trỏ tới thư mục dữ liệu trên Colab hoặc Windows, hoặc sửa `DATASET_ROOT` trong notebook. Cấu trúc mong đợi là thư mục ảnh con theo lớp; notebook tìm ảnh đệ quy và lấy tên thư mục chứa ảnh làm nhãn.
