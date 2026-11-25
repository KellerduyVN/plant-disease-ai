# Thiết kế exact training resume — chưa hoàn tất

## Trạng thái

P0 **PARTIAL**. `--resume` đang bị chặn. Các module `src/training/resume_storage.py`, `resume_callbacks.py` và `resume_augmentation.py` là thành phần thử nghiệm, chưa phải đường training được hỗ trợ.

## Checkpoint và metadata

`best_model.keras` phục vụ model selection theo validation. Generation `last` dự kiến phục vụ tiếp tục từ cuối epoch. Generation thử nghiệm chứa `last.keras`, `metadata.json` và `metadata.sha256`; metadata bao gồm schema 2, loại checkpoint, epoch và checksum model. API kiểm tra nghiêm ngặt còn yêu cầu fingerprint config, dataset, split, class mapping, preprocessing; phiên bản TensorFlow/Keras; optimizer iterations, learning rate, history, callback, data order, cấu hình và Dropout RNG.

Các trường bắt buộc và kiểu cơ bản chưa đủ chứng minh tính tương thích: loader production phải xây dựng fingerprint từ dữ liệu đã xác minh, kiểm tra nội dung và cấu trúc callback, đối chiếu optimizer với model được load và xác nhận chính sách RNG được hỗ trợ.

## Lưu trữ và khôi phục

Module thử nghiệm ghi vào staging, flush file, kiểm SHA-256 rồi đổi tên thư mục sang generation riêng. Checkpoint cũ không bị ghi đè. Process bị dừng giữa copy để lại staging và generation cũ vẫn kiểm tra được. Chưa chứng minh độ bền khi mất điện hoặc atomicity trên mọi filesystem Windows; không xóa staging nếu chưa xác minh không có writer đang chạy.

Loader thử nghiệm load `.keras` không compile lại, kiểm iterations và learning rate, khôi phục Dropout seed cùng EarlyStopping. Callback `LastGenerationCheckpoint` cần chạy sau callback EarlyStopping ở cuối epoch. Luồng chính hiện vẫn dùng shuffle/augmentation có trạng thái; nó chưa hỗ trợ exact resume. Hàm `build_train_epoch` thử nghiệm tạo thứ tự và augmentation stateless theo seed, epoch và đường dẫn tương đối, nhưng chưa nối vào CLI.

## Giới hạn

Kiểm thử ba process với model nhỏ, ảnh tổng hợp, Adam, Dropout, thứ tự stateless và EarlyStopping đạt numerical equivalence với `rtol=1e-6`, `atol=1e-7` trên CPU. Không suy diễn kết quả này cho GPU, phép toán không deterministic, scheduler khác, callback tùy ý, MobileNetV2 fine-tuning hoặc pipeline production. Checkpoint Kaggle v14 thiếu bằng chứng lineage/callback/data order nên không được exact-resume; warm-start là run riêng và chưa triển khai.
