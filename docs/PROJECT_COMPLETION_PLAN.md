# Kế hoạch hoàn thiện Plant Disease AI

Cập nhật: 2026-11-02. Đây là kế hoạch tiếp tục từ trạng thái đang có, không phải khởi tạo lại dự án.

## Phạm vi và nguyên tắc

- Mục tiêu là hoàn thiện pipeline dữ liệu → huấn luyện → checkpoint → inference thật → Streamlit → kiểm thử và nghiệm thu.
- Không xóa hoặc ghi đè mã nguồn, dataset, checkpoint hay artifact hiện hữu; không commit/push.
- Dataset đang `REVIEW_REQUIRED`. Chỉ người có thẩm quyền mới có thể quyết định các cặp audit và phê duyệt contract. Không mở test split, sửa nhãn, đổi split hay dùng checkpoint preliminary như checkpoint phát hành.
- Tái sử dụng các checkpoint và log đang có. Chỉ huấn luyện tiếp sau khi release gate hợp lệ và đã xác định không thể tiếp tục an toàn từ checkpoint hiện hữu.
- Không thay đổi hệ điều hành, driver, firewall hoặc cấu hình máy ngoài phạm vi dự án. Không thêm framework frontend khi Streamlit đáp ứng yêu cầu.
- `AGENTS.md` phân định `app/` và `docs/UI_SPEC.md` cho Antigravity. Phần do Codex tiếp tục ưu tiên `src/`, ML tests và tài liệu kỹ thuật ML; không sửa các vùng sở hữu đó.

## Điểm xuất phát đã kiểm kê

- Branch `hotfix/manifest-duplicate-quarantine`, HEAD `cb0640808794304b67f5b1ac96efb60eeafdfb53`; worktree có thay đổi chưa commit cần được bảo toàn.
- Dataset màu ở `datasets/raw/PlantVillage_Dataset/plantvillage dataset/color`: 54.305 ảnh, 38 thư mục lớp. Các bản `grayscale` và `segmented` cũng tồn tại; không trộn chúng vào nhánh màu.
- Manifest preflight 54.303 dòng ở `artifacts/kaggle_bridge/local_preflight_sprint11/manifest.csv`, cùng contract/audit có fingerprint `d1bfb7d262d750f1...`; split: train 38.011, validation 8.147, test 8.145. `datasets/splits/manifest.csv` và contract canonical chưa được đặt.
- Contract bundle còn `REVIEW_REQUIRED`. Audit đầy đủ có 1.580 uncertain: 40 khác nhãn/khác split, 657 cùng nhãn/khác split, 63 khác nhãn/cùng split, 818 cùng nhãn/cùng split và 2 endpoint quarantine/chưa split. Có 419 cặp chạm test đang bị khóa trong giao diện. SQLite review hiện có 0 quyết định.
- Có hai run preliminary, mỗi mô hình 5 epoch, có checkpoint/log nhưng `test_evaluation=NOT RUN`, `inference_eligible=false`. `artifacts/models/` rỗng. Kaggle kernel preliminary hiện `COMPLETE`; không có local training process đang chạy.
- Inference thật đã được smoke-test trên một ảnh validation cho mỗi model; đây không phải đánh giá đầy đủ hay checkpoint phát hành. Streamlit và review UI đã có kiểm thử trình duyệt theo báo cáo sprint 11; không được suy rộng kết quả này thành nghiệm thu inference release.

## Lộ trình, điều kiện ra và trạng thái

| Giai đoạn | Trạng thái | Điều kiện để chuyển tiếp |
|---|---|---|
| 0. Khôi phục/kiểm kê | Hoàn tất lần khôi phục 02-11-2026 | Git, tiến trình, dataset, checkpoint, run, review store và Kaggle job đã được đối chiếu; worktree được giữ nguyên. |
| 1. Dataset/release gate | Chờ review có thẩm quyền | Review đầy đủ audit theo contract; giải quyết cảnh báo/quarantine theo chính sách; xác minh inventory, manifest, hash và mapping; chỉ người được quyền mới phê duyệt `READY`. |
| 2. Môi trường local | Đã chuẩn bị cho CPU inference/E2E; GPU local không khả dụng | QA .venv Python 3.11.9/TensorFlow 2.21.0, pip check sạch; `scripts/run_app.ps1` chấp nhận Python 3.11/3.12 và kiểm tra dependency pins, mặc định chọn 3.12 khi chưa có .venv. Native Windows CPU-only. Training chính thức vẫn chờ dataset gate; không sửa driver/cấu hình hệ thống. |
| 3–4. CNN và MobileNetV2 | Preliminary đã có; official còn chờ | Khi gate hợp lệ, xác thực checkpoint/manifest, resume nếu tương thích, lưu metadata và log. MobileNetV2 phải hoàn tất fine-tune theo config. |
| 5. Kaggle | Pipeline/job preliminary có | Chỉ chạy job mới nếu thực sự cần; xác thực trạng thái, artifact, checksum và quyền truy cập trước khi tải/tiếp tục. Không gửi dữ liệu nhạy cảm hoặc phát sinh dịch vụ tính phí. |
| 6. Registry/checkpoint | Chưa đạt phát hành | Metadata, checksum, class mapping, preprocessing, provenance và trạng thái release khớp; chỉ đưa model đã được duyệt vào registry. |
| 7. Inference | Smoke một ảnh; nghiệm thu còn thiếu | Chạy predictor thật với checkpoint được duyệt; kiểm chứng preprocessing, mapping, top-k, lỗi file và cả CNN/MobileNetV2. |
| 8. Frontend Streamlit | Phần giao diện đã triển khai; nghiệm thu inference còn thiếu | Kiểm thử trình duyệt với inference thật khi có model hợp lệ; giữ 5 trang nghiệp vụ, responsive, accessible, không metric/dự đoán giả. |
| 9. Đánh giá khoa học | Chưa chạy | Chỉ sau khi release gate cho phép: một lần đánh giá độc lập trên test, xuất metric/per-class/confusion matrix/latency/size và phân tích hạn chế. |
| 10. End-to-end | Một phần | Hoàn thành các ca TC-01…TC-15 trong chỉ thị gốc với ảnh thật và model hợp lệ; ghi rõ ca chưa thực hiện hoặc không có dữ liệu. |
| 11. Kiểm thử tự động | Một phần | Bổ sung/chạy unit, integration, inference, mapping, checkpoint, UI, error-handling và acceptance tests; không đánh dấu PASS nếu không chạy. |
| 12. Tối ưu | Chưa nghiệm thu | Đo thời gian tải/inference, RAM/VRAM và UI; chỉ tối ưu sau khi có baseline và không làm giảm chất lượng đã đo. |
| 13. Tài liệu/báo cáo | Đang tiếp tục | Duy trì status này; hoàn thiện các báo cáo audit/training/evaluation/test/acceptance/demo/final khi có bằng chứng tương ứng. |
| 14. Demo | Chưa sẵn sàng | Chỉ đưa vào kịch bản những chức năng và metric đã kiểm chứng bằng model được duyệt. |

## Trình tự công việc tiếp theo

1. Duy trì giao diện review và artifact lịch sử; tổng hợp tiến độ quyết định mà không tự review thay người dùng.
2. Trong khi chờ review, hoàn thiện các kiểm thử độc lập không mở test split: unit/integration cho preprocessing, inference adapter, checkpoint gate, lỗi file và khởi động lại UI.
3. Kiểm tra lại tính tương thích resume cho từng checkpoint và pipeline; không khởi chạy training chỉ để thử.
4. Sau khi đủ điều kiện và có phê duyệt thực sự, tạo/publish canonical metadata theo `docs/DATASET_CONTRACT.md`, xác thực lại dữ liệu và gate.
5. Chọn resume hoặc training dựa trên provenance/checksum/config; huấn luyện official CNN và MobileNetV2, theo dõi log và bảo toàn run preliminary.
6. Đóng băng model selection trước khi mở test; chạy evaluation độc lập một lần và lưu kết quả thực.
7. Tích hợp checkpoint được duyệt, chạy kiểm thử trình duyệt/end-to-end, hoàn thiện báo cáo và kịch bản demo.

## Điều kiện nghiệm thu cuối

Chỉ báo cáo hoàn thành toàn bộ khi mọi điều kiện trong phần “Điều kiện nghiệm thu cuối cùng” của chỉ thị gốc được chứng minh: dataset được duyệt; hai model/checkpoint tương thích; inference thật và upload an toàn; test độc lập và metric khoa học; frontend hoạt động ổn định; đủ ca end-to-end/tài liệu/bằng chứng; không dùng số liệu giả; không làm mất dữ liệu. Trạng thái `READY` không được suy ra từ việc audit UI đã tạo hoặc từ test phần mềm.
