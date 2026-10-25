# Git workflow cho hai máy huấn luyện

## Quy tắc nhánh

- `main` là baseline ổn định, không train trực tiếp trên đây.
- `train/cnn` chỉ dành cho Machine A.
- `train/mobilenetv2` chỉ dành cho Machine B.
- Chỉ tạo hai nhánh sau khi `main` có canonical `manifest.csv`, `dataset_contract.json` và `class_names.json` đã được kiểm tra.
- Hai nhánh phải bắt đầu từ cùng một commit `main`. Mỗi người chỉ push nhánh của mình; tích hợp qua Pull Request.
- Không commit dataset ảnh, model weights/checkpoint, credentials, `.env`, caches hay `reports/`.

## Tạo nhánh sau khi điều kiện dữ liệu đạt

Trên Machine A:

```powershell
git switch main
git pull --ff-only origin main
git switch -c train/cnn
```

Trên Machine B:

```powershell
git switch main
git pull --ff-only origin main
git switch -c train/mobilenetv2
```

Không tạo branches trước khi manifest chính thức được merge/publish trên main. Mỗi branch chỉ chứa thay đổi code/config liên quan mô hình; run outputs ở `artifacts/` bị ignore.

## Commit, push và Pull Request

```powershell
git status --short
git diff --check
git add src/training/train.py configs/train_cnn.yaml docs/TRAINING_MACHINE_A.md
git diff --cached --name-only
git diff --cached --check
git commit -m "train: <cnn-or-mobilenetv2> experiment setup"
git push -u origin train/cnn
```

Machine B thay tên branch bằng `train/mobilenetv2`. Trước push, xác nhận không có `reports/`, dataset files, weights, token hoặc file lớn trong staged list. Không dùng `git add -f`, `git push --force`, `git reset --hard` hay `git clean -fd`.

Mở GitHub → **Pull requests → New pull request**, chọn branch train làm compare và `main` làm base. Chỉ merge sau khi reviewer xác nhận cùng manifest hash/dataset version, tests, metadata/preprocessing model và không có secrets/weights. Không sửa trực tiếp cùng file trên hai nhánh nếu có thể tách ownership.

Nếu main được cập nhật trong lúc làm việc, đồng bộ an toàn trước PR:

```powershell
git fetch origin
git rebase origin/main
```

Nếu rebase báo conflict, dừng và phối hợp người sửa file đó; không dùng lệnh hard reset hay force push để bỏ conflict.

## Mời cộng tác viên vào private repo

Chủ repo thực hiện thủ công trong GitHub: **Settings → Collaborators (or Collaborators and teams) → Add people**, chọn account đúng và gửi lời mời. Cộng tác viên chấp nhận invitation trước khi `git clone`. Không dùng token trong lệnh clone và không đưa credential vào repository.
