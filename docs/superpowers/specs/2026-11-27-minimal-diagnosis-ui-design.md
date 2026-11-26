# Minimal Diagnosis UI Design

## Intent

Rút gọn Streamlit thành một màn hình chẩn đoán bệnh lá duy nhất. Người dùng chỉ cần chọn model, tải ảnh, xem ảnh đầu vào và nhận kết quả gồm bệnh dự đoán cùng loại cây/lá.

## Goals

- Bỏ sidebar navigation và các tab/page phụ khỏi trải nghiệm người dùng.
- Giữ CNN/MobileNetV2 vì cả hai vẫn là model inference thật.
- Chỉ hiển thị uploaded image, predicted disease và plant/leaf type.
- Không hiển thị treatment advice, botanical information, model analysis, model comparison, dataset/review hay system dashboard.
- Giữ fail-closed warning tối thiểu khi checkpoint chưa được duyệt.

## Non-goals

- Không xóa model builders, predictor, artifact validator hay training pipeline.
- Không thay đổi model weights, dataset contract, class mapping hoặc preprocessing.
- Không thêm API/dependency mới.

## Chosen approach

Một single-screen app: `app/main.py` render trực tiếp detection page, bỏ route/sidebar/footer phụ khỏi UI. `app/pages/detection.py` được tinh giản để bỏ sample gallery, camera, crop filter, image transformations, botanical details và các panel phụ; giữ model selector, uploader, preview và diagnosis. Backend adapter vẫn cung cấp model readiness và prediction.

## Acceptance

- Không còn navigation radio/tab tới các page phụ.
- UI còn model selector, image uploader, uploaded-image preview, diagnosis disease và plant type.
- Không xuất hiện treatment/care/botanical advice trong output.
- Không có approved checkpoint thì không hiển thị prediction giả; chỉ hiển thị trạng thái kỹ thuật.
- Existing tests pass và app khởi động được.
