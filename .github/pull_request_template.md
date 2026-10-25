## Tóm tắt

<!-- Nêu mục tiêu và nhánh máy (CNN hoặc MobileNetV2). -->

## Dataset contract

- [ ] Dùng canonical manifest đã được phát hành; không tự chia trên máy này.
- [ ] Ghi dataset version / manifest hash:
- [ ] Giữ nguyên class order 38 nhãn.
- [ ] Test split chỉ dùng cho đánh giá cuối.

## Kiểm tra

- [ ] `python -m pytest -q`
- [ ] `python scripts/validate_dataset.py --dataset-root ...`
- [ ] Dry-run cấu hình mô hình tương ứng
- [ ] Không đưa dataset ảnh, model weights, credentials, `.env` hoặc `reports/` vào commit

## Review notes

<!-- Mô tả metrics thực tế nếu có, thiết bị/runtime, hạn chế hoặc rủi ro. Không ghi metrics chưa đo. -->
