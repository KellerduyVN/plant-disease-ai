# Báo cáo kiểm toán dataset PlantVillage

Cập nhật: 2026-11-02
Trạng thái: **PARTIAL — `REVIEW_REQUIRED`; chưa có quyết định/phê duyệt của người có thẩm quyền.**

## Phạm vi và nguồn bằng chứng

Báo cáo này tóm tắt metadata của bundle preflight và audit near-duplicate exhaustive hiện được cấu hình trong công cụ review. Nó không thay thế `docs/DATASET_CONTRACT.md`, không phải biên bản phê duyệt dataset và không kết luận cặp nào là trùng lặp/sai nhãn.

- Dataset màu: `datasets/raw/PlantVillage_Dataset/plantvillage dataset/color`.
- Manifest, contract và audit integrity: `artifacts/kaggle_bridge/local_preflight_sprint11/`.
- Audit exhaustive được review page ghim: `artifacts/kaggle_bridge/sprint10_inputs/all_uncertain.json`.
- Checksum audit exhaustive: `f17dce330b28e40329643326d71f6a42827de4d438503337b478711e28bd69c8`.
- Artifact quyết định: `artifacts/dataset_review/review_decisions.sqlite3`.
- Hướng dẫn thao tác: [DATASET_REVIEW_GUIDE.md](DATASET_REVIEW_GUIDE.md).

Các số đếm ảnh chỉ dựa trên inventory filesystem. Tải review dùng metadata manifest/audit; lần kiểm tra này không mở bytes ảnh thuộc test split.

## Dataset và manifest preflight

| Thuộc tính | Giá trị đã kiểm tra |
|---|---:|
| Biến thể màu | 54.305 ảnh, 38 thư mục lớp |
| Manifest preflight | 54.303 dòng dữ liệu |
| Train | 38.011 |
| Validation | 8.147 |
| Test | 8.145 |
| Dataset fingerprint trong contract/manifest | `d1bfb7d262d750f14381f5819a97b2a7cfd29c14c40f93c9016224b2e92c86b8` |
| Manifest hash | `eabe96926dd2659a3ac490e68f0a6a39b94fbcbf4d6a1e06a95c87fe5584bd9c` |
| Contract status | `REVIEW_REQUIRED` |

Bundle manifest là preflight artifact, chưa phải canonical manifest đã được phê duyệt tại `datasets/splits/manifest.csv`. Thư mục canonical hiện có `class_names.json` nhưng chưa có manifest/contract chính thức. Không dùng hai trạng thái này thay cho nhau.

Audit exhaustive ghi fingerprint nguồn integrity scan `c5d8cdd2890da9149961ac15f77a1d30f821f818f53b59f2cc949a5ebf37aac2`; contract review loader đối chiếu fingerprint này với `integrity_scan.dataset_fingerprint`, đồng thời xác minh riêng manifest fingerprint/hash ở trên. Hai giá trị mô tả hai đầu vào kiểm tra khác nhau; loader đã nạp thành công và xác minh các quan hệ tương ứng.

## Kết quả near-duplicate audit

Audit exhaustive xác nhận toàn bộ uncertain pairs đã được đưa vào bundle review (`all_uncertain_included=true`, `source_samples_exhaustive=true`, `uncertain_pairs_complete=true`). Tổng quan candidate audit:

| Trạng thái audit | Số cặp |
|---|---:|
| Candidate | 2.407.037 |
| Verified | 3 |
| Uncertain | 1.580 |
| Rejected | 2.405.454 |

Ba cặp `verified` là cùng nhãn; không có verified cross-label. Đây là phân loại thuật toán, không phải quyết định thủ công. Trong 1.580 uncertain, các mức rủi ro được ánh xạ từ label/split như sau:

| Nhóm | Khác nhãn | Khác split | Số cặp | Ưu tiên review |
|---|---:|---:|---:|---|
| Critical | Có | Có | 40 | Trước tiên: vừa có nguy cơ sai nhãn vừa có nguy cơ leakage |
| High split | Không | Có | 657 | Cao: cross-split leakage |
| High label | Có | Không | 63 | Cao: xung đột nhãn tiềm năng |
| Standard | Không | Không | 818 | Review theo hàng đợi sau nhóm rủi ro cao |
| Quarantined endpoint | Chưa xác định split cho endpoint | — | 2 | Cần đối chiếu audit quarantine; không tự đưa endpoint vào split |
| **Tổng** | **103 cặp khác nhãn** | **697 cặp khác split** | **1.580** | — |

Chi tiết 697 cặp cross-split: 303 train↔validation, 336 test↔train và 58 test↔validation. Trong 103 cặp cross-label, 83 cặp không chạm test; 20 cặp còn lại bị khóa theo quy tắc hiện hành.

### Mức similarity trong nhóm uncertain

Verifier audit dùng thumbnail grayscale 32×32 và RGB 8×8, kiểm tra các phép quay 90°/180°/270° và lật ngang. Ngưỡng verified được ghi trong contract: SSIM ≥ 0,985; grayscale MAE ≤ 4/255; RGB thumbnail MAE ≤ 8/255. Kết quả đếm số điều kiện verified mà mỗi uncertain pair chạm:

| Số điều kiện đạt | Số cặp |
|---:|---:|
| 0/3 | 1.062 |
| 1/3 | 514 |
| 2/3 | 4 |
| 3/3 | 0 |

Khoảng uncertain theo audit dùng SSIM ≥ 0,90, grayscale MAE ≤ 15/255 và RGB thumbnail MAE ≤ 32/255. Similarity chỉ sắp xếp hàng đợi, không chứng minh cùng một lá/ảnh. Phân tích toàn ảnh có thể bỏ sót crop, thay đổi phối cảnh hoặc quan hệ nguồn không được ghi nhận.

## Quyền truy cập review và trạng thái quyết định

Tình trạng quyết định lưu bền vững tại lần kiểm tra này:

| Trạng thái | Số cặp |
|---|---:|
| Có quyết định được lưu | 0 |
| Đã kết luận trùng lặp/không trùng lặp | 0 |
| Được đánh dấu cần kiểm tra thêm/nghi ngờ sai nhãn | 0 |
| Chưa có quyết định, hiện được phép review | 1.161 |
| Đang khóa do chạm test split | 419 |

- Review loader nạp 1.580 cặp; 1.161 cặp không chạm test được phép xem/review. Hai endpoint quarantine vẫn phải được xử lý theo audit, không tự gán split.
- 419 cặp có ít nhất một endpoint test bị khóa: giao diện không hiển thị ảnh, đường dẫn, nhãn hay metric theo cặp và không cho ghi quyết định. Test split chưa được mở.
- Hàng đợi ưu tiên cross-label/cross-split, sau đó cross-label, cross-split cùng nhãn, quarantine và nhóm còn lại; độ gần ngưỡng verifier dùng để sắp xếp trong từng nhóm.
- Quyết định hợp lệ của người review: `Trùng lặp`, `Không trùng lặp`, `Cần kiểm tra thêm`, `Nghi ngờ sai nhãn`. Ghi chú và tên người review được lưu vào SQLite append-only/hash-chain.
- Số quyết định hiện tại: `review_current=0`, `review_history=0`. Không có cặp nào được báo cáo là đã review hoặc kết luận.

## Hành động không được suy ra từ audit

Độ tương đồng không tự cho phép loại ảnh, đổi split, sửa nhãn, thay quarantine hoặc chuyển contract sang `READY`. Chỉ đề xuất chuyển trạng thái sau khi hoàn tất đầy đủ điều kiện tại [DATASET_CONTRACT.md](DATASET_CONTRACT.md) và nhận được xác nhận rõ ràng từ người có thẩm quyền. Cho tới lúc đó, không mở test split và không sử dụng checkpoint preliminary làm checkpoint phát hành.

## Cập nhật khi có review

Sau mỗi phiên review, cập nhật artifact SQLite và xuất JSON summary/JSONL history/CSV queue từ giao diện; ghi rõ đã review, đã kết luận, còn cần kiểm tra thêm, chưa review và đang khóa do test. Báo cáo này chỉ được sửa bằng số liệu artifact mới; không suy diễn phê duyệt từ việc số cặp đã xem tăng lên.
