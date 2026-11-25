# Trạng thái triển khai Plant Disease AI

Cập nhật: 2026-11-02. Trạng thái tổng thể: **PARTIAL — đang chờ review dataset và còn các bước nghiệm thu độc lập**.

## Khôi phục workspace

- Workspace: `C:\Project\plant-disease-ai`.
- Branch: `hotfix/manifest-duplicate-quarantine`.
- HEAD: `cb0640808794304b67f5b1ac96efb60eeafdfb53`.
- Worktree có thay đổi chưa commit trong `app/`, `docs/UI_SPEC.md`, `notebooks/`, `src/`, `tests/` và `artifacts/`. Không có thao tác reset/clean/revert trong lần khôi phục này.
- Process local đang chạy: Streamlit PID 38484 tại `http://127.0.0.1:8512` (loopback). Không phát hiện local training process. Kaggle kernel `phamvandong/05-kaggle-preliminary-training` trả `KernelWorkerStatus.COMPLETE`.
- QA `.venv` dùng Python 3.11.9/TensorFlow 2.21.0; `pip check` sạch. `scripts/run_app.ps1` hiện chấp nhận Python 3.11 và 3.12, kiểm tra dependency pins và giữ Python 3.12 làm mặc định. TensorFlow trên Windows native chỉ có CPU; không cài đặt hoặc sửa cấu hình hệ thống.

## Trạng thái theo hạng mục

| Hạng mục | Trạng thái | Bằng chứng và phần còn thiếu |
|---|---|---|
| Dataset màu | Có dữ liệu, chưa release | `datasets/raw/PlantVillage_Dataset/plantvillage dataset/color`: 54.305 ảnh/38 lớp. Cùng thư mục gốc còn grayscale và segmented; không dùng thay nhánh màu. |
| Manifest/contract | `REVIEW_REQUIRED` | Bundle preflight ở `artifacts/kaggle_bridge/local_preflight_sprint11/`, 54.303 dòng; split 38.011/8.147/8.145. `datasets/splits/` hiện chỉ có `class_names.json`, chưa có canonical manifest/contract. |
| Near-duplicate review | Chưa có quyết định người dùng | Audit exhaustive checksum `f17dce330b28e40329643326d71f6a42827de4d438503337b478711e28bd69c8`; 1.580 cặp: 40 critical, 657 nguy cơ cross-split, 63 khác nhãn cùng split, 818 cùng nhãn/cùng split, 2 endpoint quarantine. 419 cặp chạm test bị khóa. DB `review_history=0`, `review_current=0`. |
| CNN | Preliminary hoàn tất | `artifacts/runs/cnn-prelim-5ep/`: 5 epoch; `test_evaluation=NOT RUN`; release `REVIEW_REQUIRED`; `inference_eligible=false`. Có `best_model.keras`, `cnn.keras`, history, metadata và SHA file. |
| MobileNetV2 | Preliminary hoàn tất | `artifacts/runs/mobilenetv2-prelim-5ep/`: 5 epoch; `test_evaluation=NOT RUN`; release `REVIEW_REQUIRED`; `inference_eligible=false`. Có `best_model.keras`, `mobilenetv2.keras`, history, metadata và SHA file. |
| Kaggle | Job preliminary đã kết thúc | CLI trả `COMPLETE`. Không có chỉ thị cần khởi chạy lại; ưu tiên bảo toàn output và chỉ resume khi gate/điều kiện phù hợp. |
| Resume pipeline | Đã gia cố và preflight checkpoint thật | `src/training/train.py` kiểm tra metadata, manifest/fingerprint, checksum trước khi load. Cả hai `best_model.keras` thực tế đều khớp preflight contract và SHA trong `SHA256SUMS.txt`; MobileNetV2 preliminary được đánh dấu cần fine-tune khi resume hợp lệ. `inference_eligible=false` và gate vẫn chặn release. |
| Inference | Smoke QA, chưa release | Predictor thật chạy trên một ảnh validation cho mỗi model trong QA `.venv`, bằng chế độ QA explicit `--allow-preliminary`; kết quả mới ở `artifacts/qa/recovery_cnn_preliminary_20261102.json` và `artifacts/qa/recovery_mobilenetv2_preliminary_20261102.json`. Không phải đánh giá toàn tập. Artifact validator từ chối cả hai run ở đường release với `PRELIMINARY_RUN_REQUIRES_EXPLICIT_ALLOW`. Chưa có checkpoint trong `artifacts/models/`. |
| Streamlit/UI | Đã triển khai; thiếu nghiệm thu model hợp lệ | Có 5 trang nghiệp vụ và trang review. Báo cáo sprint ghi Playwright đã kiểm tra điều hướng, upload, chọn CNN/MobileNetV2, chart, responsive và trạng thái thiếu checkpoint. Không thể chứng nhận E2E inference release trước khi có checkpoint được duyệt. |
| Tự động hóa | Một phần | Full suite đạt 158 passed trên Python 3.12.10 (60,02 giây) và QA .venv Python 3.11.9/TensorFlow 2.21.0 (76,07 giây); pip check sạch. Launcher được kiểm tra thực tế trên cổng 8513 với `-RequireInference`; Playwright xác minh upload, chọn cả hai model và gate thiếu checkpoint. Còn ca acceptance inference release chờ dataset gate. |
| Đánh giá test | Chưa chạy theo chủ đích | Test split chưa được mở; mọi metric hiện có từ preliminary chỉ là train/validation và không phải benchmark cuối. |
| Tài liệu và demo | Đang tiếp tục | Đã khôi phục `PROJECT_COMPLETION_PLAN.md`, `IMPLEMENTATION_STATUS.md`, `DATASET_AUDIT_REPORT.md` và `TRAINING_REPORT.md` từ bằng chứng hiện có. Các báo cáo evaluation/acceptance/demo chỉ được hoàn thiện từ bằng chứng tương ứng. |

## Kiểm tra bổ sung đã thực hiện trong lần khôi phục

- Đọc `docs/DATASET_CONTRACT.md`; xác nhận contract phải qua human review và generator không tự đặt `READY`.
- Bộ nạp review đọc được 1.580 cặp và xác nhận contract `REVIEW_REQUIRED`; fingerprint audit đầy đủ khớp fingerprint nguồn scan trong contract, còn fingerprint manifest được xác minh riêng. Hai fingerprint có vai trò khác nhau.
- Thống kê split-cross từ loader: 303 train↔validation, 336 test↔train, 58 test↔validation. Tổng 697 cặp khác split; không ảnh test nào được mở bởi kiểm tra metadata này.
- Kiểm tra filesystem chỉ đọc: nhánh màu có 54.305 ảnh; bundle manifest có 54.303 dòng; không decode hoặc đánh giá ảnh test.
- Kiểm tra tiến trình: Streamlit còn hoạt động; Kaggle preliminary `COMPLETE`; không khởi chạy training.
- Resume preflight chỉ đọc metadata/checksum của hai checkpoint thật, đối chiếu với preflight contract: cả CNN và MobileNetV2 đều tương thích theo helper; SHA-256 lần lượt `9563585bd443947790c05f19586623ac54177bf3e38d68d23fee745e79410f52` và `d9949eaf52ec1d440528c703bd6927c229237d8193513cf1e2e4d7906bf6f621`. Đây không phải phê duyệt release hay lệnh training.
- Kiểm tra artifact validator trên hai run thật: đường release từ chối cả hai vì preliminary; chỉ nhánh `allow_preliminary=True` mới cho phép kiểm tra nội dung run. Standalone QA hiển thị cảnh báo rõ rằng contract vẫn `REVIEW_REQUIRED` và validation đã dùng để chọn checkpoint.
- Chạy `python -m pytest -q tests/test_experiment_evaluation.py tests/test_inference.py tests/test_inference_inputs.py tests/test_preprocessing.py tests/test_import_model_artifact.py`: 40 passed. Không thay đổi predictor vì luồng explicit preliminary là chức năng QA có cảnh báo; ứng dụng phát hành có adapter/gate riêng.
- Tạo `docs/DATASET_AUDIT_REPORT.md` từ dữ liệu audit exhaustive và loader hiện hành; phân tầng 1.580 cặp, similarity, nhóm test bị khóa và trạng thái 0 quyết định; không mở ảnh test hoặc tự kết luận cặp nào.
- Tạo `docs/TRAINING_REPORT.md` từ config/history/preliminary_metrics/SHA256SUMS của hai run; ghi rõ metric chỉ thuộc validation selection, 5 epoch, MobileNetV2 chưa fine-tune và test `NOT RUN`.

## Frontend và hỗ trợ review dataset — 02-11-2026

- Kiểm thử Playwright trên phiên Streamlit sạch: 6 route đạt trên desktop và 390×844; 0 lỗi JavaScript, không tràn ngang.
- Upload ảnh validation thật, preview và lựa chọn CNN/MobileNetV2 đã kiểm tra. Cả hai model đều bị chặn an toàn khi thiếu checkpoint được duyệt; không có dự đoán/độ tin cậy giả.
- Trang review tải audit exhaustive đúng SHA-256, hiển thị 1.580 cặp, 103 cross-label, 697 cross-split, 419 cặp test bị khóa và 1.161 cặp mở được ảnh. Nhóm khác nhãn/khác split đứng đầu hàng đợi.
- Review store tại artifacts/dataset_review/review_decisions.sqlite3 có 0 quyết định hiện hành và 0 sự kiện lịch sử; hash chain hợp lệ. Không có quyết định nào được lưu trong kiểm thử.
- Biểu đồ phân tích/so sánh dùng metric và hình validation sơ bộ; trang dataset dùng thống kê thật và không dựng split khi canonical manifest còn thiếu.
- `docs/DATASET_REVIEW_GUIDE.md` hiện có phân tầng audit 40 cặp khác nhãn/khác split, 657 cùng nhãn/khác split, 63 khác nhãn/cùng split, 818 cùng nhãn/cùng split; kèm mức verifier và số cặp test bị khóa.
- Rà soát accessibility: ảnh có alt, nút hiển thị có tên; phát hiện các trang nhận diện/phân tích/so sánh/dataset/system dùng H2 làm tiêu đề đầu, khác với H1 ở trang review. Có thêm vấn đề nút ảnh mẫu bị rút gọn trên desktop. app/ thuộc quyền Antigravity nên ghi nhận trong báo cáo, không chỉnh sửa.
- Chi tiết: reports/codex/sprint_11/TEST_REPORT.md và reports/codex/sprint_11/ACCEPTANCE_TEST_REPORT.md. Trạng thái nghiệm thu vẫn NOT ACCEPTED do thiếu phê duyệt dataset và checkpoint release.

## Giới hạn và quyết định chưa được thực hiện

- Chưa review hoặc phê duyệt cặp nào thay người có thẩm quyền.
- Không chuyển contract sang `READY`; không đổi split/nhãn, không loại ảnh; không mở test split.
- Không dùng checkpoint preliminary làm model phát hành; không ghi checkpoint vào `artifacts/models/`.
- Không có metric test cuối cùng hoặc khẳng định độ chính xác phát hành.
- Không commit/push, không xóa dữ liệu, không đổi driver hoặc cấu hình hệ thống.

## Việc tiếp theo

1. Tiếp tục lưu quyết định review do người dùng thực hiện và xuất báo cáo đã/đang/chưa review; giữ 419 cặp test bị khóa theo chính sách hiện tại.
2. Hoàn thiện kiểm thử độc lập của preprocessing, predictor, checkpoint gate và lỗi UI mà không cần mở test split.
3. Sau khi contract được duyệt hợp lệ, xác minh manifest/checksum, chọn resume từ checkpoint tương thích, chạy official training nếu còn cần.
4. Chỉ mở test cho đánh giá khoa học sau khi model selection hoàn tất và release gate cho phép.
5. Tích hợp model được duyệt, chạy bộ TC-01…TC-15, cập nhật `SPRINT_REPORT.md`, tài liệu vận hành và báo cáo nghiệm thu.
