# HANDOVER — Plant Disease Detection AI

**Ngày tạo:** 2026-11-26 | **Commit:** `07abe6be98a5fe42faafe5e0816e502b649c5d0c` | **Người tạo:** AI Agent  
**Trạng thái:** Sẵn sàng bàn giao về mặt code/documentation; **chưa sẵn sàng release ML** vì canonical dataset state và test evaluation còn thiếu (`docs/HANDOVER.md:12-17`, `scripts/check_environment.py:1-200`).

## 1. Executive summary

Đây là một Python monolith cho bài toán image classification bệnh cây trên PlantVillage, với Streamlit frontend, pipeline dữ liệu, CNN/MobileNetV2 training và inference (`README.md:1-23`, `app/main.py:1-136`, `src/models/cnn.py:1-80`, `src/models/mobilenetv2.py:1-120`).

Đã xác minh tại lần bàn giao:

- Branch `main` sạch và đồng bộ `origin/main`; HEAD là commit nêu trên (`git status --short --branch`, `git log -1`).
- Full test: `200 passed, 25 skipped`; `pip check` sạch.
- Dataset màu local có 54.305 ảnh; staging manifest có 54.303 data rows. Hai số này chưa khớp và canonical files dưới `datasets/splits/` còn thiếu.
- Có preliminary checkpoints trong `artifacts/runs/`, nhưng artifact validator và tài liệu training coi chúng là preliminary; không dùng để công bố production accuracy (`src/inference/artifacts.py:20-150`, `docs/TRAINING_REPORT.md`).
- Entry point UI là `app/main.py:88-136`; chạy bằng Streamlit.

Blocker đầu tiên cho người tiếp nhận: xác định đúng `dataset_root`, rebuild canonical manifest/contract, giải quyết lệch 2 ảnh và hoàn tất duplicate/near-duplicate review trước khi train release.

## 2. Project map

```text
.
├── app/                         # Streamlit UI, do Antigravity sở hữu
│   ├── components/              # header, sidebar, cards, charts, viewer
│   ├── pages/                   # detection, analysis, comparison, dataset...
│   ├── services/                # artifact, inference, dataset review
│   └── main.py                  # UI entry point
├── artifacts/                   # local/staging outputs, ignored release artifacts
│   ├── runs/                    # preliminary checkpoints
│   ├── kaggle_bridge/           # Kaggle bundles and pulled kernels
│   ├── metrics/                 # preliminary metrics
│   ├── qa/                      # inference/QA JSON
│   └── visual_qa/               # screenshots/logs
├── configs/                     # YAML model/training configs, class mapping
├── datasets/                    # raw data and shared split metadata
├── docs/                        # technical docs; this file is the handover
├── notebooks/                   # EDA, preprocessing, training/evaluation notebooks
├── scripts/                     # dataset, Kaggle, packaging, validation CLIs
├── src/
│   ├── data/                    # contract, manifest, loader, preprocessing
│   ├── evaluation/              # evaluation pipeline
│   ├── inference/               # predictor, validation, artifact gates, camera
│   ├── models/                  # CNN and MobileNetV2
│   └── training/                # train/resume/tracking
├── tests/                       # pytest suite
├── requirements.txt             # Python dependencies
└── AGENTS.md                   # ownership/report rules
```

Đã đọc ưu tiên: `README.md`, `AGENTS.md`, `app/main.py`, `app/pages/*.py`, `app/services/*.py`, `src/data/*.py`, `src/inference/*.py`, `src/models/*.py`, `src/training/*.py`, `configs/*.yaml`, `scripts/*.py`, `tests/*.py`, `.github/` và các tài liệu training/dataset/release.  
Bỏ qua theo yêu cầu: `.git`, `.venv`, `__pycache__`, cache pytest và các binary/image/checkpoint lớn; không bỏ qua metadata, source, test và report liên quan.

## 3. Runtime, framework và entry points

| Thành phần | Giá trị | Bằng chứng |
|---|---|---|
| Language | Python | `src/**/*.py`, `requirements.txt:1-14` |
| UI framework | Streamlit 1.66.1 | `requirements.txt:4`, `app/main.py:9` |
| ML framework | TensorFlow 2.21.0 | `requirements.txt:5` |
| Test | pytest 9.1.1 | `requirements.txt:11`, `tests/` |
| Config | YAML/JSON | `configs/*.yaml`, `configs/class_names.json` |
| OS verified | Windows 11 | output `scripts/check_environment.py` |
| Python verified | 3.12.10 | output `scripts/check_environment.py` |
| UI entry | `python -m streamlit run app/main.py` | `README.md:25-32`, `app/main.py:88-136` |
| Training entry | `python -m src.training.train` | `src/training/train.py:1-31`, `src/training/train.py:...` |
| Dataset CLIs | `scripts/validate_dataset.py`, `scripts/build_dataset_manifest.py` | file paths tồn tại |

Không tìm thấy `package.json`, `pyproject.toml`, `go.mod`, `Cargo.toml`, `composer.json` hoặc `*.csproj`; source of truth cho dependency là `requirements.txt` và `requirements-wsl-gpu.txt` (`requirements.txt:1-14`, `requirements-wsl-gpu.txt:1-10`).

## 4. Architecture

### Pattern

Kiến trúc là **modular monolith / layered ML application**, không phải microservice. UI gọi service/inference; data, model, training và evaluation được tách module trong `src/` (`app/main.py:16-30`, `src/inference/streamlit_demo.py:13-16`, `src/data/contract.py:16-180`, `src/training/train.py:18-22`).

### Layer responsibilities

| Layer | Trách nhiệm | File |
|---|---|---|
| Presentation | Streamlit pages/components, session state, CSS | `app/main.py:33-136`, `app/pages/` |
| Application services | Load artifact, adapt inference, dataset review, botanical info | `app/services/` |
| Inference | Decode/validate image, load model, predict, camera worker | `src/inference/*.py` |
| Data | Manifest, contract, fingerprint, split, preprocessing, augmentation | `src/data/*.py` |
| Domain/model | CNN, MobileNetV2 | `src/models/*.py` |
| Training | config, datasets, checkpoint/resume, experiment tracking | `src/training/*.py` |
| Evaluation | metrics/report generation | `src/evaluation/evaluate.py` |
| Operations | dataset/Kaggle/package/validation scripts | `scripts/*.py` |

### Main request → response flow

```mermaid
sequenceDiagram
    actor User
    participant UI as app/main.py
    participant Page as app/pages/detection.py
    participant Adapter as app/services/inference_adapter.py
    participant Validate as src/inference/input_validation.py
    participant Predictor as src/inference/predictor.py
    participant Gate as src/inference/artifacts.py
    participant TF as TensorFlow model
    User->>UI: Upload image / select model
    UI->>Page: Render detection page
    Page->>Adapter: Request prediction
    Adapter->>Validate: Decode and validate bytes
    Adapter->>Gate: Validate approved run directory
    Gate-->>Adapter: Eligible / rejected
    Adapter->>Predictor: predict(image, model)
    Predictor->>TF: Load cached model and infer
    TF-->>Predictor: logits/probabilities
    Predictor-->>Adapter: label, confidence, top-k
    Adapter-->>Page: result or safe error
    Page-->>User: Prediction / release-gate warning
```

### Strengths

- Dataset identity có fingerprint, manifest validation và contract generation (`src/data/contract.py:16-180`).
- Artifact validation có checksum/release gate và explicit preliminary allowance (`src/inference/artifacts.py:12-150`).
- Input image được decode/validate trước inference (`src/inference/input_validation.py:1-80`).
- Training có resume/preflight và experiment tracking (`src/training/train.py:31-186`, `src/training/resume_storage.py`).
- Test suite bao phủ data, inference, training CLI, Kaggle package và resume (`tests/`).

### Weaknesses

- Canonical dataset files chưa được publish vào `datasets/splits/`; staging manifest lệch dataset local 2 ảnh.
- Runtime check hiện báo `tensorflow: None` dù requirements pin TensorFlow; môi trường chạy cần được cài/xác minh lại (`scripts/check_environment.py` output).
- Preliminary artifacts nhiều hơn release artifacts; dễ nhầm nếu không đi qua `validate_run_directory`.
- Không có HTTP API/DB layer; toàn bộ application state nằm filesystem/local SQLite review store khi dùng dataset review (`app/services/dataset_review.py`).

## 5. Data model & database

### Dataset manifest schema

Manifest staging có các cột: `path`, `label`, `class_index`, `split`, `sha256`, `group_id`, `width`, `height` (`artifacts/kaggle_bridge/sprint10_inputs/manifest.csv:1`). Contract chứa `contract_version`, `dataset_version`, `dataset_fingerprint`, `manifest_hash`, `dataset_variant`, class names và class-to-index (`artifacts/kaggle_bridge/sprint10_inputs/dataset_contract.json:1-100`).

| Entity | Fields | Key/constraint | File |
|---|---|---|---|
| Manifest row | path, label, class_index, split, sha256, group_id, width, height | `split` phải thuộc train/validation/test; hash và class mapping được validate | `src/data/contract.py:39-129` |
| Dataset contract | version/fingerprints/variant/class mapping | fingerprint phải khớp manifest/dataset; near-duplicate review có thể gate release | `src/data/contract.py:130-220` |
| Review decision | pair identity, decision, reviewer/timestamp/hash chain | SQLite review history/current; schema cần đọc runtime store | `app/services/dataset_review.py` |

### Database status

Không tìm thấy migration framework, ORM models hoặc application relational DB. SQLite chỉ được dùng cho dataset review artifact; tên bảng/cột đầy đủ chưa được xác minh từ migration vì không có migrations (`app/services/dataset_review.py`, `artifacts/visual_qa/frontend/*.sqlite3`).

```mermaid
erDiagram
    MANIFEST_ROW {
        string path PK
        string label
        int class_index
        string split
        string sha256
        string group_id
        int width
        int height
    }
    DATASET_CONTRACT {
        string dataset_version PK
        string dataset_fingerprint
        string manifest_hash
        string dataset_variant
        json class_to_index
    }
    REVIEW_DECISION {
        string pair_id PK
        string decision
        string reviewer
        datetime decided_at
        string chain_hash
    }
    DATASET_CONTRACT ||--o{ MANIFEST_ROW : validates
    DATASET_CONTRACT ||--o{ REVIEW_DECISION : gates
```

❓ Chưa xác định — schema SQLite runtime chính xác, migration/seed command và backup procedure; xác minh bằng cách đọc `app/services/dataset_review.py` tại nơi khởi tạo connection/schema và chạy app review trên clean DB.

## 6. API / routes

Project không expose REST/GraphQL HTTP API. “Routes” là Streamlit page navigation, được đăng ký/render trong `app/main.py:16-30` và các file dưới `app/pages/`.

| Method | Path/page | Auth? | Input | Output | Handler/file |
|---|---|---|---|---|---|
| UI event | Detection | Không thấy auth layer | upload image, model selection, camera | prediction/result or gate warning | `app/pages/detection.py`, `app/services/inference_adapter.py` |
| UI event | Model Analysis | Không thấy auth layer | model/run metadata | charts/analysis | `app/pages/model_analysis.py` |
| UI event | Model Comparison | Không thấy auth layer | available model artifacts | comparison view | `app/pages/model_comparison.py` |
| UI event | Dataset Overview | Không thấy auth layer | dataset metadata | statistics/charts | `app/pages/dataset_overview.py` |
| UI event | Dataset Review | Không thấy auth layer | pair decision | review state/summary | `app/pages/dataset_review.py`, `app/services/dataset_review.py` |
| UI event | System Info | Không thấy auth layer | none | environment/system status | `app/pages/system_info.py` |

Middleware/API gateway/rate-limit/CORS không áp dụng cho application nội bộ hiện tại. Streamlit server là boundary chính; production exposure cần reverse proxy/auth policy riêng.

## 7. Business logic cốt lõi

### 7.1 Dataset inventory → canonical contract

`build_dataset_manifest.py`/`src/data/manifest.py` scan dataset, tạo records, split theo seed/ratio và gọi contract validation (`src/data/manifest.py:17-120`). Contract tính manifest/dataset fingerprint và từ chối dữ liệu sai class/hash/path (`src/data/contract.py:16-129`). Side-effect là ghi CSV/JSON artifacts.

### 7.2 Near-duplicate review

Audit script tạo các cặp nghi ngờ, phân loại cross-split/cross-label và review store ghi quyết định. Review chưa hoàn tất nên training release phải bị chặn theo contract gate (`scripts/audit_near_duplicates.py`, `src/data/contract.py:130-161`, `docs/DATASET_AUDIT_REPORT.md`).

### 7.3 Training

`train.py` load YAML config, đọc verified manifest, validate dataset/contract, dựng `tf.data`, build model và lưu checkpoint/history/metadata (`src/training/train.py:31-186`). Resume yêu cầu metadata/checksum/identity tương thích; không nên bypass preflight.

### 7.4 Inference

`predictor.predict` xác định model path dưới `artifacts/models` hoặc `model_dir`, load cached TensorFlow model, preprocess ảnh về `IMAGE_SIZE` và trả top-k (`src/inference/predictor.py:11-120`). `input_validation.decode_uploaded_image` chặn file không decode được và giới hạn kích thước (`src/inference/input_validation.py:16-80`).

### 7.5 Artifact release gate

`validate_run_directory` kiểm tra expected model, metadata, class mapping, checksum và preliminary policy (`src/inference/artifacts.py:20-150`). Preliminary chỉ được mở bằng cờ explicit cho QA; production path không được mặc định dùng cờ này.

### 7.6 External diagnostics

Ảnh ngoài dataset được chạy ở `artifacts/external_diagnostics/`; kết quả có prediction/top-k/confidence trong `artifacts/external_diagnostics/status.json`. Đây là diagnostic, không phải benchmark test.

### Flow phức tạp: training resume

```mermaid
sequenceDiagram
    actor Operator
    participant CLI as src/training/train.py
    participant Contract as src/data/contract.py
    participant Store as src/training/resume_storage.py
    participant Model as src/models/*.py
    participant TF as TensorFlow
    participant Output as artifacts/runs/<run>
    Operator->>CLI: start/resume with config and manifest
    CLI->>Contract: validate manifest, contract, review and fingerprints
    Contract-->>CLI: pass or fail gate
    CLI->>Store: inspect checkpoint metadata/checksum
    Store-->>CLI: compatible state or reject
    CLI->>Model: build CNN/MobileNetV2
    CLI->>TF: fit datasets with callbacks
    TF-->>Output: checkpoint, history, metrics
    CLI->>Output: write metadata and SHA256SUMS
```

Business rules quan trọng: `IMAGE_SIZE`, dropout/model defaults và split ratios nằm trong source/config; preliminary allowance là explicit flag; release không được tự động suy ra từ validation metrics (`src/data/preprocessing.py`, `src/models/*.py`, `src/training/train.py`, `configs/*.yaml`).

## 8. Auth & security

| Hạng mục | Đánh giá | Bằng chứng / hành động |
|---|---|---|
| Auth/JWT/session/OAuth | ❓ Chưa xác định / không thấy auth application | Không có auth module trong `app/`, `src/`; cần xác minh deployment boundary |
| Role/permission | ❌ Chưa có bằng chứng | UI hiện là local Streamlit; `app/main.py:88-136` |
| Password hashing | ❌ Không áp dụng/không thấy | Không có user system |
| Secret management | ⚠️ Cần kiểm tra deployment | Không commit `.env`/credentials; kiểm tra `.gitignore:1-100` và CI |
| Input validation | ✅ Có | `src/inference/input_validation.py:16-80` |
| Artifact integrity | ✅ Có | `src/inference/artifacts.py:12-150` |
| File upload limits | ✅ Có giới hạn decode | `src/inference/input_validation.py:16-80` |
| SQL injection | ⚠️ Chưa xác minh | SQLite review store cần audit query construction trong `app/services/dataset_review.py` |
| XSS/CSRF/CORS/rate-limit | ⚠️ Không có middleware evidence | Streamlit boundary; cần reverse proxy policy nếu public |
| Secrets committed | ❓ Chưa xác định hoàn toàn | Chạy `git grep -n -I -E 'API_KEY|SECRET|TOKEN|PASSWORD'` và secret scanner trước deploy |

Nếu expose Streamlit ra mạng: đặt authentication/reverse proxy, HTTPS, upload size limit ở proxy, rate-limit và không mount credentials vào browser/session. Không thấy database/API credential trong lần quét hiện tại.

## 9. Config & environment

| Biến/setting | Mô tả | Bắt buộc? | Mẫu/giá trị | Dùng ở |
|---|---|---|---|---|
| `PLANTVILLAGE_ROOT` | dataset root | Có khi validate/train | path local tới `color/` | `README.md:35-43`, `scripts/validate_dataset.py` |
| `--dataset-root` | override dataset root | Tùy CLI | path local | `scripts/validate_dataset.py` |
| `--allow-preliminary` | mở QA preliminary | Không dùng release | false mặc định | `src/inference/artifacts.py`, tests |
| model config YAML | model/optimizer/epochs/split settings | Có khi train | `configs/train_*.yaml` | `src/training/train.py:31-80` |
| class mapping | 38 class indices | Có | `configs/class_names.json` | `src/data/*`, `artifacts/runs/*` |

Dependency/config files: `requirements.txt`, `requirements-wsl-gpu.txt`, `.streamlit/`, `configs/*.yaml`, `configs/class_names.json`, `.github/` nếu có pipeline. Không tìm thấy `.env.example`, Dockerfile, docker-compose hoặc nginx config trong repository.

Dev/local dùng Windows + Python 3.12 và có thể CPU; WSL GPU được hướng dẫn riêng (`README.md:25-32`, `requirements-wsl-gpu.txt`). Staging/prod deployment contract chưa có file chính thức.

## 10. Build / run / deploy

### Local setup đã xác minh

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app/main.py
```

Nguồn: `README.md:25-32`. Trước training cần set dataset root và validate:

```powershell
$env:PLANTVILLAGE_ROOT = 'C:\path\to\PlantVillage_Dataset\plantvillage dataset\color'
python scripts/validate_dataset.py --help
python scripts/build_dataset_manifest.py --help
```

Không chạy migrate/seed vì không có DB migration system. Không có production build artifact ngoài Streamlit process; deploy recipe/rollback/DB backup chính thức chưa được tìm thấy.

### Kaggle

Kaggle bridge/package scripts và bundle metadata nằm ở `scripts/kaggle_bridge.py`, `scripts/build_sprint10_kaggle_package.py`, `scripts/preflight_kaggle_bundle.py`, `docs/KAGGLE_BRIDGE.md`. Phải preflight bundle trước upload; không dùng bundle staging làm canonical source nếu chưa fingerprint lại.

### CI/CD

❓ Chưa xác định — cần kiểm tra toàn bộ `.github/workflows/` bằng `Get-ChildItem .github/workflows` và mở từng YAML. Lần quét không xác nhận được pipeline deploy production.

## 11. Testing

Framework là pytest (`requirements.txt:11`). Lệnh xác minh:

```powershell
python -m pytest -q
# 200 passed, 25 skipped
python -m pip check
# No broken requirements found.
```

| Module | Test | Ưu tiên bổ sung |
|---|---|---|
| Data contract/manifest | Có: `tests/test_dataset_contract.py`, `test_shared_manifest.py`, `test_dataset_readiness.py` | Cao: canonical filesystem acceptance |
| Preprocessing/inference | Có: `tests/test_preprocessing.py`, `test_inference.py`, `test_inference_inputs.py` | TB: full approved checkpoint matrix |
| Training CLI/resume | Có: `test_training_cli.py`, `test_resume_storage.py` | Cao: real end-to-end training smoke sau dataset gate |
| Artifact import/validation | Có: `test_import_model_artifact.py`, `test_experiment_evaluation.py` | Cao: release checkpoint acceptance |
| Kaggle packaging | Có nhiều tests package/preflight/bridge | TB: remote job evidence contract |
| Duplicate audit/review | Có CLI/unit coverage | Cao: human review completion and persistence |
| Streamlit UI | Có indirect tests/artifacts; không thấy full browser test source trong `tests/` | TB/Cao: repeatable E2E with approved model |
| Security/deployment | ❌ Chưa thấy dedicated tests | Cao nếu public deployment |

Coverage percentage không được xác định vì không chạy `pytest-cov` trong lần audit; cần chạy `python -m pytest --cov=src --cov=app` nếu plugin được cài.

## 12. Tech debt & known issues

| ID | Loại | Mô tả | File | Ưu tiên | Gợi ý fix |
|---|---|---|---|---|---|
| TD-001 | Data correctness | Dataset local 54.305 ảnh, staging manifest 54.303 rows | `datasets/raw/.../color`, `artifacts/kaggle_bridge/sprint10_inputs/manifest.csv:1` | P0 | Rebuild manifest và tìm 2 ảnh lệch |
| TD-002 | Release gate | `datasets/splits/manifest.csv` và contract chưa có | `scripts/check_environment.py` output | P0 | Publish canonical files sau human review |
| TD-003 | Environment | TensorFlow không được nhận bởi Python 3.12 dù requirements pin 2.21.0 | `requirements.txt:5`, `scripts/check_environment.py` output | P0 | Cài/verify env CPU hoặc WSL GPU |
| TD-004 | ML validity | Preliminary 5-epoch output chưa phải benchmark test | `artifacts/runs/*`, `docs/TRAINING_REPORT.md` | P0 | Chạy test evaluation với contract approved |
| TD-005 | Deployment | Không có auth/CI deploy/rollback recipe được xác minh | `app/main.py`, `.github/`, docs | P1 | Define deployment boundary and runbook |
| TD-006 | Observability | Chưa có metrics/structured logging production | `app/`, `src/inference/` | P2 | Add request latency/error/model telemetry |
| TD-007 | DB schema | Review SQLite schema/migrations không được đóng gói rõ | `app/services/dataset_review.py` | P1 | Document schema, backup and integrity check |

Grep `TODO/FIXME/HACK/XXX` và dependency CVE chưa được coi là kết luận security: cần chạy explicit scanner/lockfile audit. Repository không có lockfile chuẩn Python; `requirements.txt` là pin trực tiếp (`requirements.txt:1-14`).

## 13. Coding conventions

- Python module/file dùng `snake_case`; class dùng `PascalCase`; constants dùng `UPPER_SNAKE_CASE` — thấy ở `src/inference/predictor.py:11`, `src/data/contract.py:16`, các class worker trong `src/inference/realtime.py`.
- Type hints và `from __future__ import annotations` được dùng trong data/inference/training (`src/inference/predictor.py:1-9`, `src/data/contract.py:1-4`).
- Config/data identity truyền explicit qua arguments thay vì global mutation (`src/training/train.py:31-98`).
- Error nên trả về structured result hoặc raise lỗi có ngữ cảnh; predictor dùng `_response` và artifact validator trả validation result (`src/inference/predictor.py:18-24`, `src/inference/artifacts.py:20-150`).
- Feature mới nên đặt đúng layer: data → `src/data/`, model → `src/models/`, training → `src/training/`, UI service → `app/services/`, UI view → `app/pages/`, test tương ứng → `tests/`.
- Git log dùng commit mô tả theo dạng `feat:`, `fix:`, `docs:`; giữ branch feature/hotfix và không commit/push nếu chưa được yêu cầu (`git log -20`).

Ví dụ pattern inference:

```python
def predict(image, model_name, top_k=3, *, model_dir=None):
    # validate input, resolve artifact, preprocess, infer, return structured result
    ...
```

Nguồn: `src/inference/predictor.py:95-120`.

## 14. Roadmap đề xuất

### 🔥 Gấp — tuần 1–2

| Việc | Lý do/khu vực | Effort |
|---|---|---|
| Rebuild canonical manifest/contract; xử lý lệch 2 ảnh | Data correctness, `src/data/`, `datasets/splits/` | M |
| Hoàn tất near-duplicate review và release gate | Ngăn leakage/cross-split contamination | M/L |
| Chuẩn hóa TensorFlow environment CPU/WSL GPU | Training reproducibility | S/M |
| Chạy test evaluation và import approved checkpoint | Release validity | M |

### ⚙️ Nên làm — tháng 1–2

| Việc | Lý do/khu vực | Effort |
|---|---|---|
| Thêm CI chạy pytest, manifest/preflight và artifact validation | Prevent regression | S/M |
| Viết deployment/auth/upload security runbook | Giảm rủi ro nếu public UI | M |
| Document SQLite review schema/backup | Operational recovery | S |
| Thêm E2E Streamlit với approved checkpoint | Acceptance repeatability | M |

### 🚀 Mở rộng — quý

| Việc | Lý do/khu vực | Effort |
|---|---|---|
| Model registry/versioned release artifacts | Traceability giữa dataset-model-UI | M/L |
| Monitoring latency, confidence drift, error rate | Observability | M |
| Batch inference/API adapter tách khỏi Streamlit | Scale/integration | L |

### Ba feature khả thi nhất

1. **Approved model registry**: chọn model theo dataset fingerprint, contract version và checksum; giảm nhầm preliminary artifact (`src/inference/artifacts.py`).
2. **Inference feedback queue**: lưu ảnh/label correction có consent để tạo dataset review; cần privacy policy trước khi bật.
3. **Batch diagnosis/export**: upload nhiều ảnh, xuất CSV/JSON với label, confidence, top-k và model metadata; tái sử dụng predictor (`src/inference/predictor.py`).

## 15. Hướng dẫn tiếp nhận ngay

1. Đọc `AGENTS.md`, `docs/DATASET_CONTRACT.md`, `docs/DATASET_AUDIT_REPORT.md`, `docs/TRAINING_REPORT.md`, `docs/TRAINING_RESUME_RUNBOOK.md`.
2. Chạy `git status --short --branch` và giữ working tree sạch.
3. Chạy `python -m pytest -q` để xác nhận baseline.
4. Xác định dataset root màu thật; không dùng `datasets/raw/color` nếu path không tồn tại.
5. Rebuild/validate manifest; không bắt đầu training trước khi canonical gate pass.
6. Chỉ dùng `--allow-preliminary` cho QA có chủ đích; không dùng cho release.
7. Sửa `src/`/tests/configs theo ownership; không sửa `app/` hoặc `docs/UI_SPEC.md` nếu chưa được Antigravity bàn giao.

## 16. Open questions / thiếu thông tin

- ❓ Dataset root canonical trên máy tiếp nhận là path nào? Xác minh bằng `scripts/check_environment.py` và `scripts/validate_dataset.py --help`.
- ❓ Hai ảnh lệch giữa dataset và manifest là ảnh nào? So sánh relative paths + SHA256 từ dataset scan và `manifest.csv`.
- ❓ CI/CD pipeline hiện có deploy thật không? Kiểm tra `.github/workflows/` và repository settings.
- ❓ UI sẽ chạy local-only hay public internet? Quyết định này thay đổi auth, TLS, rate-limit và upload security.
- ❓ SQLite review store có cần backup/restore production không? Xác minh owner và retention policy.
- ❓ Test benchmark cuối cần metric/threshold nào? Chốt với team trước khi đánh dấu model approved.

## 17. Tự đánh giá

| Tiêu chí | Điểm (1–5) | Nhận xét |
|---|---:|---|
| Đầy đủ | 4 | Bao phủ 17 mục và các layer chính; deployment/CVEs cần môi trường/owner xác nhận thêm. |
| Chính xác | 4 | Các kết luận chính dựa trên source, test output và artifact hiện tại; các phần chưa xác minh được đánh dấu rõ. |
| Dễ hiểu | 4 | Có project map, bảng và thứ tự xử lý; repo ML có nhiều artifact lịch sử nên vẫn cần đọc docs liên quan. |
| Hành động được | 5 | Có blocker, lệnh baseline, P0/P1/P2 và acceptance criteria. |
| Mermaid render được | 5 | Dùng `sequenceDiagram` và `erDiagram` với cú pháp fenced Markdown chuẩn. |

Ba điểm yếu của handover:

1. Không thể xác nhận deployment production, CI/CD và auth boundary chỉ từ filesystem hiện tại.
2. Không thể xác định chính xác hai ảnh lệch nếu chưa chạy lại scan/hash đối chiếu đầy đủ.
3. Coverage phần trăm và dependency CVE chưa được đo trong lần audit này.

Ba câu hỏi cần team cũ trả lời:

1. Canonical dataset/manifest nào là source of truth được phê duyệt để train release?
2. Ai là owner quyết định duplicate review và metric threshold cho model approval?
3. Mục tiêu deploy là local demo, private server hay public service?

