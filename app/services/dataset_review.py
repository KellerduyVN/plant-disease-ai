"""Dataset near-duplicate review data and append-only decision storage.

Review decisions are separate from the canonical manifest and never mutate
images, labels, split membership, or the dataset release status.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import csv
import io
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from src.data.contract import dataset_fingerprint, manifest_fingerprint


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_BUNDLE_DIR = PROJECT_ROOT / "artifacts" / "kaggle_bridge" / "local_preflight_sprint11"
EXHAUSTIVE_AUDIT_PATH = PROJECT_ROOT / "artifacts" / "kaggle_bridge" / "sprint10_inputs" / "all_uncertain.json"
DATASET_ROOT = PROJECT_ROOT / "datasets" / "raw" / "PlantVillage_Dataset" / "plantvillage dataset" / "color"
REVIEW_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "dataset_review"
REVIEW_DB_PATH = REVIEW_ARTIFACT_DIR / "review_decisions.sqlite3"

# Pinned in the preliminary notebook; prevents the review UI from silently
# switching to an incomplete 500-row sample from near_duplicate_audit.json.
EXPECTED_EXHAUSTIVE_AUDIT_SHA256 = "f17dce330b28e40329643326d71f6a42827de4d438503337b478711e28bd69c8"
EXPECTED_UNCERTAIN_COUNT = 1580

DECISIONS = {
    "duplicate": "Trùng lặp",
    "not_duplicate": "Không trùng lặp",
    "needs_more_review": "Cần kiểm tra thêm",
    "suspected_mislabeled": "Nghi ngờ sai nhãn",
}

RISK_LABELS = {
    "critical": "Rất cao · khác nhãn và khác split",
    "high_split": "Cao · có nguy cơ rò rỉ giữa split",
    "high_label": "Cao · khác nhãn",
    "quarantined": "Cao · endpoint quarantine/chưa có split",
    "standard": "Cần phân định · cùng nhãn/cùng split",
}


class ReviewDataError(RuntimeError):
    """Raised when the review evidence is missing, incomplete, or inconsistent."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pair_id(path_a: str, path_b: str, audit_sha256: str) -> str:
    ordered = sorted((path_a, path_b))
    identity = audit_sha256 + "\0" + ordered[0] + "\0" + ordered[1]
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _check_relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or ".." in path.parts or "\\" in value
            or ":" in value):
        raise ReviewDataError(f"Đường dẫn mẫu không an toàn trong audit: {value!r}")
    return path


def _split_for_path(path: str, rows_by_path: dict[str, dict[str, str]], quarantined: dict[str, dict[str, Any]]) -> str:
    row = rows_by_path.get(path)
    if row:
        return row["split"]
    if path in quarantined:
        return "quarantined"
    return "unknown"


def load_review_dataset(
    *,
    bundle_dir: Path = CANONICAL_BUNDLE_DIR,
    exhaustive_audit_path: Path = EXHAUSTIVE_AUDIT_PATH,
    expected_audit_sha256: str | None = EXPECTED_EXHAUSTIVE_AUDIT_SHA256,
) -> dict[str, Any]:
    """Load and validate all uncertain pairs; read metadata only, not image bytes."""
    bundle_dir = Path(bundle_dir)
    contract_path = bundle_dir / "dataset_contract.json"
    manifest_path = bundle_dir / "manifest.csv"
    near_audit_path = bundle_dir / "near_duplicate_audit.json"
    quarantine_path = bundle_dir / "quarantine_audit.json"
    required = (contract_path, manifest_path, near_audit_path, quarantine_path, Path(exhaustive_audit_path))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ReviewDataError("Thiếu artifact review bắt buộc: " + ", ".join(missing))

    audit_hash = _sha256(Path(exhaustive_audit_path))
    if expected_audit_sha256 and audit_hash != expected_audit_sha256:
        raise ReviewDataError("SHA-256 của audit đầy đủ không khớp giá trị đã ghim.")

    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8-sig"))
        near_audit = json.loads(near_audit_path.read_text(encoding="utf-8-sig"))
        quarantine_audit = json.loads(quarantine_path.read_text(encoding="utf-8-sig"))
        exhaustive = json.loads(Path(exhaustive_audit_path).read_text(encoding="utf-8-sig"))
        with manifest_path.open("r", newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, json.JSONDecodeError, csv.Error) as exc:
        raise ReviewDataError(f"Không đọc được bộ audit/manifest: {exc}") from exc

    if contract.get("release_status") != "REVIEW_REQUIRED":
        raise ReviewDataError("Contract không còn ở trạng thái REVIEW_REQUIRED; dừng nạp review.")
    if (contract.get("manifest_hash") != manifest_fingerprint(rows)
            or contract.get("dataset_fingerprint") != dataset_fingerprint(rows)):
        raise ReviewDataError("Manifest không khớp fingerprint trong contract.")
    if _sha256(near_audit_path) != contract.get("near_duplicate_audit_sha256"):
        raise ReviewDataError("Checksum near-duplicate audit không khớp contract.")
    if _sha256(quarantine_path) != contract.get("quarantine_audit_sha256"):
        raise ReviewDataError("Checksum quarantine audit không khớp contract.")
    if exhaustive.get("dataset_fingerprint") != contract.get("integrity_scan", {}).get("dataset_fingerprint"):
        raise ReviewDataError("Audit đầy đủ và contract tham chiếu hai fingerprint nguồn khác nhau.")
    if not (exhaustive.get("uncertain_pairs_complete") is True
            and exhaustive.get("source_samples_exhaustive") is True
            and exhaustive.get("all_uncertain_included") is True):
        raise ReviewDataError("Audit đầy đủ không xác nhận đủ toàn bộ cặp uncertain.")

    counts = exhaustive.get("counts", {})
    if counts.get("uncertain") != EXPECTED_UNCERTAIN_COUNT:
        raise ReviewDataError(f"Số cặp uncertain không đúng kỳ vọng: {counts.get('uncertain')}.")
    if near_audit.get("counts") != counts:
        raise ReviewDataError("Số đếm near-duplicate audit không khớp audit đầy đủ.")
    if not isinstance(exhaustive.get("samples"), dict):
        raise ReviewDataError("Audit đầy đủ thiếu danh sách cặp theo nhóm.")

    rows_by_path = {row["path"]: row for row in rows}
    quarantined_rows = {
        entry["path"]: entry
        for entry in quarantine_audit.get("quarantined_samples", [])
        if isinstance(entry, dict) and isinstance(entry.get("path"), str)
    }
    pair_records = (
        list(exhaustive["samples"].get("uncertain_same_label", []))
        + list(exhaustive["samples"].get("uncertain_cross_label", []))
    )
    if len(pair_records) != EXPECTED_UNCERTAIN_COUNT:
        raise ReviewDataError(f"Audit có {len(pair_records)} bản ghi; yêu cầu đủ {EXPECTED_UNCERTAIN_COUNT}.")

    rules = exhaustive.get("verification", {})
    verified_rule = rules.get("verified_rule", {})
    if verified_rule != near_audit.get("verification", {}).get("verified_rule"):
        raise ReviewDataError("Quy tắc verified trong các audit không đồng nhất.")

    pairs: list[dict[str, Any]] = []
    pair_ids: set[str] = set()
    for record in pair_records:
        path_a, path_b = record.get("path_a"), record.get("path_b")
        if not isinstance(path_a, str) or not isinstance(path_b, str) or path_a == path_b:
            raise ReviewDataError("Audit chứa cặp có đường dẫn thiếu hoặc trùng nhau.")
        _check_relative_path(path_a)
        _check_relative_path(path_b)

        label_a, label_b = record.get("label_a"), record.get("label_b")
        row_a, row_b = rows_by_path.get(path_a), rows_by_path.get(path_b)
        quarantined_a, quarantined_b = quarantined_rows.get(path_a), quarantined_rows.get(path_b)
        if row_a and row_a["label"] != label_a:
            raise ReviewDataError(f"Nhãn audit không khớp manifest cho endpoint A: {path_a}")
        if row_b and row_b["label"] != label_b:
            raise ReviewDataError(f"Nhãn audit không khớp manifest cho endpoint B: {path_b}")
        if not row_a and (not quarantined_a or quarantined_a.get("label") != label_a):
            raise ReviewDataError(f"Endpoint A không có trong manifest/quarantine audit: {path_a}")
        if not row_b and (not quarantined_b or quarantined_b.get("label") != label_b):
            raise ReviewDataError(f"Endpoint B không có trong manifest/quarantine audit: {path_b}")

        split_a = _split_for_path(path_a, rows_by_path, quarantined_rows)
        split_b = _split_for_path(path_b, rows_by_path, quarantined_rows)
        touches_test = "test" in (split_a, split_b)
        cross_split = split_a in {"train", "validation", "test"} and split_b in {"train", "validation", "test"} and split_a != split_b
        cross_label = label_a != label_b
        ss = float(record["ssim"])
        gray_mae = float(record["mae_gray_0_255"])
        rgb_mae = float(record["mae_rgb_0_255"])
        distance = int(record["distance"])

        similarity_hits = sum((
            ss >= float(verified_rule["ssim_min"]),
            gray_mae <= float(verified_rule["grayscale_mae_max"]),
            rgb_mae <= float(verified_rule["rgb_thumbnail_mae_max"]),
        ))
        if similarity_hits == 3:
            similarity_band = "Mâu thuẫn: đạt 3 ngưỡng verified nhưng bị ghi uncertain"
        elif similarity_hits == 2:
            similarity_band = "Rất gần ngưỡng verified (2/3 chỉ số)"
        elif similarity_hits == 1:
            similarity_band = "Có một chỉ số chạm ngưỡng verified (1/3)"
        else:
            similarity_band = "Trong vùng uncertain, chưa chạm ngưỡng verified"

        if cross_split and cross_label:
            risk_tier = "critical"
        elif cross_split:
            risk_tier = "high_split"
        elif cross_label:
            risk_tier = "high_label"
        elif split_a in {"quarantined", "unknown"} or split_b in {"quarantined", "unknown"}:
            risk_tier = "quarantined"
        else:
            risk_tier = "standard"

        pair_id = _pair_id(path_a, path_b, audit_hash)
        if pair_id in pair_ids:
            raise ReviewDataError("Audit có cặp đường dẫn lặp lại.")
        pair_ids.add(pair_id)
        pairs.append({
            "pair_id": pair_id,
            "path_a": path_a,
            "path_b": path_b,
            "label_a": label_a,
            "label_b": label_b,
            "split_a": split_a,
            "split_b": split_b,
            "cross_split": bool(cross_split),
            "cross_label": bool(cross_label),
            "touches_test": touches_test,
            "reviewable": not touches_test,
            "risk_tier": risk_tier,
            "risk_label": RISK_LABELS[risk_tier],
            "similarity_band": similarity_band,
            "similarity_thresholds_met": similarity_hits,
            "distance": distance,
            "ssim": ss,
            "mae_gray_0_255": gray_mae,
            "mae_rgb_0_255": rgb_mae,
            "quarantined_endpoint": split_a == "quarantined" or split_b == "quarantined",
            "record": record,
        })

    pair_ids_by_tier = Counter(pair["risk_tier"] for pair in pairs)
    split_pairs = Counter()
    for pair in pairs:
        if pair["cross_split"]:
            split_pairs[" ↔ ".join(sorted((pair["split_a"], pair["split_b"]))) ] += 1
    return {
        "pairs": pairs,
        "reviewable_pairs": [pair for pair in pairs if pair["reviewable"]],
        "contract": contract,
        "audit": exhaustive,
        "verification": rules,
        "audit_sha256": audit_hash,
        "source_fingerprint": contract.get("integrity_scan", {}).get("dataset_fingerprint"),
        "manifest_fingerprint": contract["dataset_fingerprint"],
        "manifest_path": manifest_path,
        "dataset_root": DATASET_ROOT,
        "quarantined_paths": set(quarantined_rows),
        "risk_counts": dict(pair_ids_by_tier),
        "cross_split_counts": dict(split_pairs),
    }


def resolve_review_image(relative_path: str, *, dataset_root: Path = DATASET_ROOT) -> Path:
    """Resolve one non-test image path without allowing traversal outside the dataset."""
    relative = _check_relative_path(relative_path)
    root = Path(dataset_root).resolve()
    target = root.joinpath(*relative.parts).resolve()
    if target != root and root not in target.parents:
        raise ReviewDataError("Đường dẫn ảnh nằm ngoài thư mục dataset.")
    if not target.is_file():
        raise ReviewDataError(f"Không tìm thấy ảnh nguồn: {relative_path}")
    return target


class ReviewStore:
    """SQLite-backed current decisions plus a tamper-evident append-only history."""

    def __init__(self, db_path: Path = REVIEW_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS review_history (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pair_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    reviewer TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    previous_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS review_current (
                    pair_id TEXT PRIMARY KEY,
                    decision TEXT NOT NULL,
                    reviewer TEXT NOT NULL,
                    note TEXT NOT NULL,
                    updated_utc TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    event_id INTEGER NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS review_history_no_update
                    BEFORE UPDATE ON review_history BEGIN
                    SELECT RAISE(ABORT, 'review_history is append-only');
                END;
                CREATE TRIGGER IF NOT EXISTS review_history_no_delete
                    BEFORE DELETE ON review_history BEGIN
                    SELECT RAISE(ABORT, 'review_history is append-only');
                END;
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=10000")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def save_decision(
        self,
        pair: dict[str, Any],
        decision: str,
        reviewer: str,
        note: str = "",
    ) -> dict[str, Any]:
        if pair.get("touches_test") or not pair.get("reviewable"):
            raise ValueError("Không thể lưu quyết định cho cặp có endpoint thuộc test split.")
        if (not isinstance(pair.get("pair_id"), str) or len(pair["pair_id"]) != 64
                or any(character not in "0123456789abcdef" for character in pair["pair_id"])):
            raise ValueError("Mã cặp review không hợp lệ.")
        if decision not in DECISIONS:
            raise ValueError("Lựa chọn review không hợp lệ.")
        reviewer = str(reviewer).strip()
        note = str(note).strip()
        if not reviewer:
            raise ValueError("Cần ghi tên người review.")
        if decision == "suspected_mislabeled" and not note:
            raise ValueError("Cần ghi lý do khi chọn 'Nghi ngờ sai nhãn'.")
        if len(reviewer) > 120 or len(note) > 2000:
            raise ValueError("Tên người review tối đa 120 ký tự; ghi chú tối đa 2.000 ký tự.")

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                "SELECT revision FROM review_current WHERE pair_id = ?", (pair["pair_id"],)
            ).fetchone()
            revision = (current["revision"] + 1) if current else 1
            last = connection.execute(
                "SELECT event_hash FROM review_history ORDER BY event_id DESC LIMIT 1"
            ).fetchone()
            previous_hash = last["event_hash"] if last else ""
            created_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
            payload = {
                "pair_id": pair["pair_id"],
                "decision": decision,
                "reviewer": reviewer,
                "note": note,
                "created_utc": created_utc,
                "revision": revision,
                "previous_hash": previous_hash,
            }
            event_hash = hashlib.sha256(
                json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            cursor = connection.execute(
                """INSERT INTO review_history
                   (pair_id,decision,reviewer,note,created_utc,revision,previous_hash,event_hash)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (pair["pair_id"], decision, reviewer, note, created_utc, revision, previous_hash, event_hash),
            )
            event_id = cursor.lastrowid
            connection.execute(
                """INSERT INTO review_current
                   (pair_id,decision,reviewer,note,updated_utc,revision,event_id)
                   VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(pair_id) DO UPDATE SET
                     decision=excluded.decision, reviewer=excluded.reviewer, note=excluded.note,
                     updated_utc=excluded.updated_utc, revision=excluded.revision, event_id=excluded.event_id""",
                (pair["pair_id"], decision, reviewer, note, created_utc, revision, event_id),
            )
        return {**payload, "event_id": event_id, "event_hash": event_hash}

    def current_decisions(self) -> dict[str, dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM review_current").fetchall()
        return {row["pair_id"]: dict(row) for row in rows}

    def history(self, pair_id: str | None = None, *, limit: int = 500) -> list[dict[str, Any]]:
        with self._connect() as connection:
            if pair_id:
                rows = connection.execute(
                    "SELECT * FROM review_history WHERE pair_id = ? ORDER BY event_id DESC LIMIT ?",
                    (pair_id, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM review_history ORDER BY event_id DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(row) for row in rows]

    def verify_history(self) -> tuple[bool, int | None]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM review_history ORDER BY event_id").fetchall()
        previous_hash = ""
        latest_by_pair: dict[str, sqlite3.Row] = {}
        for row in rows:
            payload = {
                "pair_id": row["pair_id"], "decision": row["decision"],
                "reviewer": row["reviewer"], "note": row["note"],
                "created_utc": row["created_utc"], "revision": row["revision"],
                "previous_hash": row["previous_hash"],
            }
            expected = hashlib.sha256(
                json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if row["previous_hash"] != previous_hash or row["event_hash"] != expected:
                return False, row["event_id"]
            previous_hash = row["event_hash"]
            latest_by_pair[row["pair_id"]] = row
        with self._connect() as connection:
            current_rows = connection.execute("SELECT * FROM review_current").fetchall()
        current_by_pair = {row["pair_id"]: row for row in current_rows}
        if set(current_by_pair) != set(latest_by_pair):
            return False, None
        for pair_id, latest in latest_by_pair.items():
            current = current_by_pair[pair_id]
            if any(current[key] != latest[key] for key in ("decision", "reviewer", "note", "revision", "event_id")):
                return False, latest["event_id"]
        return True, None

    def export_history_jsonl(self) -> str:
        history = self.history(limit=10_000_000)
        history.reverse()
        return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in history)

    def export_summary(self, pairs: list[dict[str, Any]]) -> str:
        decisions = self.current_decisions()
        risk_counts = Counter(pair["risk_tier"] for pair in pairs)
        similarity_counts = Counter(pair["similarity_band"] for pair in pairs)
        summary: dict[str, Any] = {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "audit_sha256": EXPECTED_EXHAUSTIVE_AUDIT_SHA256,
            "total_uncertain_pairs": len(pairs),
            "reviewable_without_test_endpoint": sum(not pair["touches_test"] for pair in pairs),
            "held_test_endpoint": sum(pair["touches_test"] for pair in pairs),
            "contract_release_status": "REVIEW_REQUIRED",
            "contract_changed": False,
            "manifest_or_labels_changed": False,
            "cross_split_pairs": sum(pair["cross_split"] for pair in pairs),
            "cross_label_pairs": sum(pair["cross_label"] for pair in pairs),
            "quarantined_endpoint_pairs": sum(pair["quarantined_endpoint"] for pair in pairs),
            "pairs_by_risk": dict(risk_counts),
            "pairs_by_similarity_band": dict(similarity_counts),
            "pairs_by_decision": {},
            "reviewed": 0,
            "finalized": 0,
            "needs_followup": 0,
            "pending": 0,
            "pending_restricted_test": sum(pair["touches_test"] for pair in pairs),
        }
        risk_counts: dict[str, Counter[str]] = {}
        decision_counts = Counter()
        for pair in pairs:
            risk = pair["risk_tier"]
            current = decisions.get(pair["pair_id"])
            status = current["decision"] if current else "pending"
            risk_counts.setdefault(risk, Counter())[status] += 1
            decision_counts[status] += 1
            if current:
                summary["reviewed"] += 1
                if current["decision"] in {"duplicate", "not_duplicate"}:
                    summary["finalized"] += 1
                else:
                    summary["needs_followup"] += 1
            else:
                summary["pending"] += 1
                summary["needs_followup"] += 1
        summary["pairs_by_risk"] = {key: dict(value) for key, value in risk_counts.items()}
        summary["pairs_by_decision"] = dict(decision_counts)
        return json.dumps(summary, ensure_ascii=False, indent=2)

    def export_reviewable_queue_csv(self, pairs: list[dict[str, Any]]) -> str:
        decisions = self.current_decisions()
        buffer = io.StringIO(newline="")
        fields = (
            "pair_id", "risk_tier", "cross_split", "cross_label", "similarity_band",
            "distance", "ssim", "mae_gray_0_255", "mae_rgb_0_255",
            "label_a", "split_a", "path_a", "label_b", "split_b", "path_b",
            "decision", "reviewer", "note", "revision",
        )
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        for pair in sorted((item for item in pairs if item["reviewable"]), key=lambda item: _review_sort_key(item)):
            current = decisions.get(pair["pair_id"], {})
            writer.writerow({key: pair.get(key, current.get(key, "")) for key in fields})
        return buffer.getvalue()


def _review_sort_key(pair: dict[str, Any]) -> tuple[Any, ...]:
    rank = {"critical": 0, "high_split": 1, "high_label": 2, "quarantined": 3, "standard": 4}
    return (
        rank[pair["risk_tier"]],
        -pair["similarity_thresholds_met"],
        -pair["ssim"],
        pair["mae_gray_0_255"],
        pair["mae_rgb_0_255"],
        pair["distance"],
        pair["pair_id"],
    )

