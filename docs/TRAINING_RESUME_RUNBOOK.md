# Runbook training resume — chưa được hỗ trợ

Không dùng `--resume` cho đến khi P0 được nghiệm thu. CLI hiện trả `EXACT_RESUME_UNAVAILABLE`; không thay đổi guard để vượt lỗi. Không dùng `best_model.keras` làm last checkpoint, không suy epoch từ cuối history và không sửa checkpoint Kaggle v14.

Để chạy kiểm thử thành phần trên Windows với môi trường đã có TensorFlow:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_resume_storage.py tests/test_training_cli.py
```

Khi có generation thử nghiệm, kiểm tra `metadata.json`, `metadata.sha256` và `last.keras` bằng `verify_generation`. Kết quả kiểm checksum chỉ xác nhận tính toàn vẹn file theo metadata, chưa xác nhận có thể exact-resume. Nếu generation thiếu, checksum sai hoặc cấu hình khác, dừng; giữ nguyên generation trước và lưu bằng chứng để điều tra. Staging chưa hoàn tất không phải checkpoint hợp lệ và không được xóa khi có writer đang hoạt động.

Trước khi mở resume cần: tích hợp epoch dataset stateless và callback vào CLI, lưu metadata đầy đủ và lineage, kiểm thử scheduler/callback/Dropout/data order qua restart, failure injection và so sánh uninterrupted với resumed cho cấu hình được hỗ trợ. Đánh giá trên held-out test và training official chỉ thực hiện sau khi dataset contract được phê duyệt; hiện contract vẫn `REVIEW_REQUIRED`.
