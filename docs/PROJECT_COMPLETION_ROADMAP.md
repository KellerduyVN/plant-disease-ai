# Roadmap hoàn thiện Plant Disease AI

Mốc này dựa trên `reports/codex/sprint_12/PROJECT_FULL_AUDIT.md`. Chưa có căn cứ để ước tính thời gian review thủ công.

| Ưu tiên và nhiệm vụ | Điều kiện bắt đầu / phụ thuộc | Tiêu chí hoàn thành, kiểm thử và artifact |
|---|---|---|
| P0 — Review uncertain | Audit exhaustive và trang `app/pages/dataset_review.py`; reviewer có thẩm quyền | Lưu quyết định có thể truy vết; thống nhất cách xử lý 419 cặp liên quan test trước khi mở ảnh test |
| P0 — Release dataset | Review và quyết định của chủ sở hữu dữ liệu | Validator xác nhận manifest, contract, audit và checksum; contract chỉ READY sau phê duyệt chính thức |
| P1 — Xác minh checkpoint | Hai run trong `artifacts/runs/`; TensorFlow chạy được | Load model, kiểm tra mapping và preprocessing; xác minh optimizer state trước khi tuyên bố resume |
| P1 — Training official | P0 hoàn tất, cấu hình và GPU được xác minh | Hai model dùng cùng manifest; lưu history, config, checkpoint và thời gian; không dùng test chọn model |
| P2 — Inference | Checkpoint đủ eligibility và import qua `scripts/import_model_artifact.py` | Kiểm tra checksum, mapping 38 lớp, preprocessing, top-k, ảnh lỗi và suy luận thật |
| P2 — Frontend | Antigravity tích hợp model hợp lệ | Kiểm tra năm trang, upload, chọn model, lỗi và responsive trên trình duyệt |
| P3 — Đánh giá độc lập | Dataset và model được phê duyệt | Đánh giá held-out test theo quy trình, lưu metrics, per-class report, confusion matrix và latency |
| P3 — End-to-end | Inference và evaluation sẵn sàng | Chạy pytest và Playwright; kiểm tra artifact, upload, thiếu checkpoint, responsive và demo; ghi bằng chứng |
| P4 — Tài liệu và demo | Artifact đã được kiểm chứng | Hoàn thiện hướng dẫn, báo cáo evaluation và nghiệm thu; phân biệt validation preliminary với official test |

Chủ sở hữu dữ liệu cần quyết định người review, chính sách xử lý cross-label/cross-split, các cặp liên quan test và phê duyệt release. Codex tiếp tục kiểm tra artifact và công cụ trong phạm vi sở hữu; không phê duyệt thay reviewer hoặc sửa frontend của Antigravity.
