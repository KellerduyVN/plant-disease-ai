# Báo cáo huấn luyện CNN và MobileNetV2

Cập nhật: 2026-11-02
Trạng thái: **PRELIMINARY — không phải training/release chính thức.**

## Tóm tắt và giới hạn diễn giải

Hai run hiện có là thí nghiệm preliminary 5 epoch trên train/validation. `validation` đã được dùng để chọn checkpoint, nên metric dưới đây là metric trên selection set, có thể lạc quan và không phải ước lượng độc lập. Cả hai run ghi `test_evaluation=NOT RUN`, `release_status=REVIEW_REQUIRED`, `inference_eligible=false`. Không dùng các run này làm checkpoint phát hành hoặc kết luận mô hình nào tốt hơn trên test.

Không có training local/Kaggle mới được khởi chạy khi lập báo cáo. Kaggle CLI trả trạng thái kernel `phamvandong/05-kaggle-preliminary-training`: `KernelWorkerStatus.COMPLETE`; không thấy local training process.

## Nguồn và danh tính dữ liệu

- Run directories: `artifacts/runs/cnn-prelim-5ep/` và `artifacts/runs/mobilenetv2-prelim-5ep/`.
- Dataset version: `pv-d1bfb7d262d750f1`.
- Dataset fingerprint: `d1bfb7d262d750f14381f5819a97b2a7cfd29c14c40f93c9016224b2e92c86b8`.
- Manifest hash: `eabe96926dd2659a3ac490e68f0a6a39b94fbcbf4d6a1e06a95c87fe5584bd9c`.
- Mapping: 38 lớp theo thứ tự trong `class_names.json` của từng run.
- Audit uncertain dùng fingerprint nguồn `c5d8cdd2890da9149961ac15f77a1d30f821f818f53b59f2cc949a5ebf37aac2`. Mỗi run ghi 1.431 endpoint ảnh uncertain bị loại: 1.029 hàng train, 198 validation, 202 test. Đây là thông tin lọc theo audit; test evaluation vẫn không chạy.
- Manifest preflight: 38.011 train, 8.147 validation, 8.145 test trước lọc. Số sample train/validation thực dùng sau lọc lần lượt 36.982/7.949. Pipeline preliminary không mở test để đánh giá.

## Môi trường và cấu hình

| Thuộc tính | CNN | MobileNetV2 |
|---|---|---|
| Run ID | `cnn-prelim-5ep` | `mobilenetv2-prelim-5ep` |
| Run state | `PRELIMINARY_COMPLETED` | `PRELIMINARY_COMPLETED` |
| Framework | TensorFlow 2.20.0 | TensorFlow 2.20.0 |
| Python | 3.13.15 | 3.13.15 |
| Thiết bị ghi trong run | `/GPU:0`, Tesla T4 (2 GPU được liệt kê) | `/GPU:0`, Tesla T4 (2 GPU được liệt kê) |
| Số epoch thực tế | 5 | 5 |
| Batch size | 32 | 16 |
| Seed | 42 | 42 |
| Input/preprocessing | 224×224×3 RGB, `cnn_0_1` | 224×224×3 RGB, `mobilenetv2_minus1_1` |
| Optimizer / learning rate | Adam / 0,001 | Adam / 0,0005 |
| Thời gian train ghi nhận | 485,734 giây | 454,472 giây |
| Git commit trong run metadata | `null` | `null` |

MobileNetV2 config dự kiến 8 epoch base và 5 epoch fine-tune trên 30 lớp cuối. Preliminary run chỉ ghi 5 epoch; do nhánh preliminary không chạy fine-tune, giai đoạn fine-tune còn phải thực hiện khi một run chính thức được phép tiếp tục.

## Kết quả validation của các run preliminary

Các số dưới đây được đọc từ `preliminary_metrics.json`; accuracy/precision/recall/F1 hiển thị dưới dạng phần trăm để dễ đọc. Không phải test metrics.

| Mô hình | Epoch validation tốt nhất | Val loss | Val accuracy | Macro precision | Macro recall | Macro F1 | Train accuracy epoch cuối | Số tham số |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN | 3 | 0,8320 | 74,29% | 80,28% | 63,71% | 63,80% | 81,25% | 98.822 |
| MobileNetV2 | 5 | 0,1661 | 94,59% | 94,36% | 93,21% | 93,64% | 94,02% | 2.306.662 |

Validation confusion matrix và classification report nằm trong run directories, với scope `validation; checkpoint selection used validation`. Không so sánh trực tiếp các số này như benchmark cuối: cấu hình/kiến trúc khác nhau, chỉ có 5 epoch và selection set không độc lập.

## Checkpoint và kiểm tra tính toàn vẹn

Các SHA-256 dưới đây được đối chiếu với `SHA256SUMS.txt` trong từng run:

| Mô hình | Artifact | Kích thước | SHA-256 |
|---|---|---:|---|
| CNN | `best_model.keras` | 1.250.904 byte | `9563585bd443947790c05f19586623ac54177bf3e38d68d23fee745e79410f52` |
| CNN | `cnn.keras` | 455.570 byte | `5266eadf3b4ac480512d530fa7828ee13292f37acbbb0d4cedda74cd414ec147` |
| MobileNetV2 | `best_model.keras` | 10.204.747 byte | `d9949eaf52ec1d440528c703bd6927c229237d8193513cf1e2e4d7906bf6f621` |
| MobileNetV2 | `mobilenetv2.keras` | 9.808.500 byte | `10628fb1fd4116d73cc4fcf5bf31560b1c781ead4fac2803ad681663ee41e4b1` |

Resume compatibility preflight đã kiểm tra metadata và checksum của `best_model.keras` cho cả hai run so với giá trị contract preflight. Đây chỉ chứng minh các file hiện khớp metadata/checksum và tương thích theo helper; không chứng minh model đã được phê duyệt, không mở gate huấn luyện và không xác nhận source commit (run metadata không lưu commit SHA).

## Smoke inference riêng

Artifact `artifacts/qa/inference_local_preliminary_20261102.json` ghi một ảnh validation duy nhất (`Apple___Apple_scab`) chạy qua predictor thật trên CPU Windows/TensorFlow 2.21.0:

- CNN: dự đoán `Apple___Apple_scab`, khớp nhãn của ảnh; confidence 0,7807.
- MobileNetV2: dự đoán `Apple___Apple_scab`, khớp nhãn của ảnh; confidence 0,9891.

Đây là smoke QA một ảnh, không phải dataset evaluation. Confidence chưa được hiệu chuẩn, ảnh thuộc validation và không thể dùng để tuyên bố chất lượng tổng quát. Cả hai checkpoint ở lần chạy này vẫn `inference_eligible=false`; chúng không được chép vào `artifacts/models/`.

Trong lần khôi phục 02-11-2026, smoke được tái chạy từ QA `.venv` (Python 3.11.9/TensorFlow 2.21.0, native Windows CPU) bằng `scripts/validate_model_artifact.py --allow-preliminary --repeats 1`. CNN và MobileNetV2 đều trả `status=PASS`, mapping 38 lớp hợp lệ và top-1 khớp nhãn của cùng ảnh validation. Kết quả riêng: `artifacts/qa/recovery_cnn_preliminary_20261102.json` và `artifacts/qa/recovery_mobilenetv2_preliminary_20261102.json`. Đây vẫn chỉ là QA một ảnh; không đọc test, không thay đổi release gate và không dùng checkpoint preliminary cho phát hành. `scripts/run_app.ps1` hiện chấp nhận Python 3.11 khi dependency pins đúng; Python 3.12 vẫn là mặc định.

## Việc còn lại trước training/evaluation chính thức

1. Hoàn tất review near-duplicate và xử lý theo chính sách; hiện contract vẫn `REVIEW_REQUIRED` và review DB chưa có quyết định.
2. Người có thẩm quyền phải xác nhận release theo `docs/DATASET_CONTRACT.md`; báo cáo này không thay thế xác nhận đó.
3. Sau gate hợp lệ, xác minh canonical manifest/checksum và checkpoint provenance. Resume nếu danh tính dữ liệu/config còn khớp; nếu không, ghi rõ lý do cần train lại. Không mặc định khởi chạy Kaggle job mới.
4. Chạy đầy đủ cấu hình chính thức, bao gồm MobileNetV2 fine-tune; lưu metadata/checksum, training curves và log cho run mới.
5. Chỉ sau khi model selection hoàn tất mới thực hiện evaluation test độc lập theo contract và cập nhật báo cáo khoa học riêng.
