# Hướng dẫn review near-duplicate dataset

## Mục đích và trạng thái hiện tại

Trang **Review dữ liệu** hỗ trợ người có thẩm quyền kiểm tra các cặp ảnh `uncertain` trong audit đầy đủ. Kết quả đo độ tương đồng chỉ giúp sắp xếp hàng đợi; nó không chứng minh hai ảnh là cùng một ảnh, không sửa nhãn/split và không loại bỏ ảnh.

Tại thời điểm tạo công cụ, audit có 1.580 cặp uncertain: 103 cặp khác nhãn, 697 cặp khác split và 419 cặp có ít nhất một endpoint thuộc test. Trong 1.580 cặp, 4 cặp chạm 2/3 ngưỡng verifier, 514 chạm 1/3 và 1.062 không chạm ngưỡng nào; không cặp nào chạm cả 3 ngưỡng verified. Các số liệu này mô tả kết quả audit, không phải kết luận review.

Contract vẫn ở `REVIEW_REQUIRED`. Chưa có xác nhận rằng người dùng đã review hoặc phê duyệt các cặp. Tập test vẫn bị khóa và không được dùng cho quyết định hiện tại.

## Phân tầng rủi ro của audit hiện tại

| Nhóm cặp | Số lượng | Ý nghĩa để ưu tiên |
| --- | ---: | --- |
| Khác nhãn và khác split | 40 | Ưu tiên cao nhất: vừa cần người xem xét nhãn, vừa có nguy cơ rò rỉ giữa các split. |
| Cùng nhãn, khác split | 657 | Nguy cơ rò rỉ giữa các split; đây là các cặp ngoài 40 cặp khác nhãn/khác split. |
| Khác nhãn, cùng split | 63 | Cần người có thẩm quyền xem xét nhãn; không phải cặp cross-split. |
| Cùng nhãn, cùng split | 818 | Mức ưu tiên thấp hơn về rò rỉ split, nhưng vẫn cần review vì audit chưa kết luận. |

Bốn nhóm trên cộng thành 1.578 cặp; audit còn ghi nhận 2 endpoint thuộc quarantine. Tổng cross-split là 697 cặp (40 + 657). Tổng khác nhãn là 103 cặp (40 + 63). Có 419 cặp chạm test và bị khóa khỏi chế độ xem ảnh/ghi quyết định; còn 1.161 cặp review được trong giao diện. Không dùng số endpoint quarantine để tự loại ảnh hay sửa manifest.

| Ngưỡng verifier đạt được | Số cặp | Diễn giải |
| --- | ---: | --- |
| 0/3 | 1.062 | Không đạt ngưỡng verifier nào. |
| 1/3 | 514 | Đạt một trong ba ngưỡng. |
| 2/3 | 4 | Đạt hai trong ba ngưỡng; cần ưu tiên xem ảnh. |
| 3/3 | 0 | Không có cặp nào được verifier đánh dấu verified. |

Các mức này là tín hiệu sắp hàng đợi, không phải xác suất trùng lặp hoặc kết luận của người review.

## Mở công cụ

Từ thư mục gốc repository, chạy:

```powershell
.\scripts\run_app.ps1
```

Trong thanh điều hướng, chọn **Review dữ liệu**. Nếu thiếu manifest/audit, fingerprint không khớp, hoặc dữ liệu nguồn không đầy đủ, trang sẽ báo lỗi và không hiển thị danh sách review.

## Thứ tự và mức ưu tiên

Hàng đợi xếp các cặp khác nhãn trước: cặp khác nhãn đồng thời khác split đứng trước, tiếp đến các cặp khác nhãn còn lại. Sau đó là cặp khác split cùng nhãn, endpoint quarantine/chưa gán split, rồi các cặp cùng nhãn/cùng split. Trong mỗi nhóm, các cặp gần ngưỡng verified hơn được đưa lên trước.

Bảng tổng hợp bao gồm toàn bộ audit. Bộ lọc và ảnh chỉ làm việc với 1.161 cặp không chạm test. Cặp có endpoint test bị ẩn ảnh, đường dẫn, nhãn, metric theo cặp và không thể ghi quyết định. Bảng vẫn cho biết số lượng cặp đang khóa theo mức ưu tiên.

## Review từng cặp

Với cặp đang hiển thị, giao diện cho biết hai ảnh, nhãn, split, các chỉ số SSIM/MAE/aHash, mức ưu tiên và lý do gắn cờ. Chọn một trong bốn trạng thái:

- **Trùng lặp**: người review xác nhận cặp là trùng lặp.
- **Không trùng lặp**: người review xác nhận chúng là ảnh khác nhau.
- **Cần kiểm tra thêm**: chưa đủ căn cứ để kết luận; cặp vẫn nằm trong hàng đợi cần quyết định.
- **Nghi ngờ sai nhãn**: cần người có thẩm quyền kiểm tra nhãn; phải ghi chú lý do.

Nhập tên người review trước khi lưu. Có thể thêm ghi chú cho mọi quyết định. Lựa chọn `Cần quyết định` trong bộ lọc mặc định giữ lại các cặp chưa review và các cặp đã được đánh dấu cần kiểm tra thêm/nghi ngờ sai nhãn. `Đã kết luận` chỉ gồm lựa chọn trùng lặp hoặc không trùng lặp.

## Lưu quyết định và tiếp tục review

Quyết định được lưu cục bộ trong SQLite tại:

```text
artifacts/dataset_review/review_decisions.sqlite3
```

Đóng ứng dụng không xóa dữ liệu. Mỗi lần lưu tạo một sự kiện mới trong lịch sử append-only, gồm người review, ghi chú, thời gian, số phiên bản và hash nối chuỗi; trạng thái hiện tại được cập nhật để thuận tiện tiếp tục. Ứng dụng kiểm tra chuỗi lịch sử trước khi ghi. Nếu phát hiện lịch sử không hợp lệ, quyết định mới sẽ bị khóa cho tới khi được kiểm tra.

Trang cung cấp file JSON tổng hợp trạng thái hiện tại, CSV cho hàng đợi không chạm test và JSONL lịch sử. Lưu các file xuất cùng quyết định review theo quy trình lưu trữ của nhóm; file SQLite là bản làm việc bền vững trên máy chạy app.

## Báo cáo và điều kiện phát hành

Trang phân biệt số cặp đã được review ban đầu, số cặp đã kết luận, số cặp còn cần quyết định/review tiếp, cặp chưa review và số cặp bị khóa do test. `Cần kiểm tra thêm` và `Nghi ngờ sai nhãn` không được tính là kết luận cuối cùng.

Review các cặp không tự thay đổi `manifest.csv`, `dataset_contract.json`, nhãn, split, ảnh gốc, quarantine hay checkpoint. Không chuyển contract sang `READY` dựa riêng vào điểm tương đồng hoặc dữ liệu do trang review tạo ra. Chỉ đề xuất bước phát hành sau khi đáp ứng đầy đủ điều kiện trong [DATASET_CONTRACT.md](DATASET_CONTRACT.md) và người có thẩm quyền xác nhận rõ ràng theo quy trình release của dự án. Tập test chỉ được mở cho đánh giá cuối cùng theo contract.
