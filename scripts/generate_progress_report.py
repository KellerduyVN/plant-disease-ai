"""Generate a factual project progress report from available dataset/model artifacts."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.preflight_kaggle_bundle import preflight
from src.inference.artifacts import validate_run_directory


def _model_records(runs_dir):
    output = {}
    for model in ("cnn", "mobilenetv2"):
        found = []
        if Path(runs_dir).is_dir():
            for run_dir in Path(runs_dir).iterdir():
                if not run_dir.is_dir():
                    continue
                try:
                    artifact = validate_run_directory(run_dir, expected_model=model, allow_preliminary=True)
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                meta, metrics = artifact["metadata"], artifact["metrics"]
                if artifact["preliminary"]:
                    row = {"model": model, "status": "MEASURED_VALIDATION_ONLY",
                           "evaluation_scope": "train_validation_only",
                           "accuracy": metrics.get("validation_accuracy"),
                           "loss": metrics.get("validation_loss"),
                           "precision": metrics.get("validation_macro_precision"),
                           "recall": metrics.get("validation_macro_recall"),
                           "f1": metrics.get("validation_macro_f1"),
                           "training_seconds": metrics.get("training_seconds"),
                           "checkpoint_size_bytes": (run_dir / "best_model.keras").stat().st_size,
                           "latency_ms": None, "run_id": artifact["config"].get("run_id", run_dir.name),
                           "_modified": run_dir.stat().st_mtime}
                else:
                    test = metrics["test"]
                    classification = metrics["test_classification"]
                    row = {"model": model, "status": "MEASURED_OFFICIAL_TEST",
                           "evaluation_scope": "official_test", "accuracy": test.get("accuracy"),
                           "loss": test.get("loss"), "precision": classification.get("macro_precision"),
                           "recall": classification.get("macro_recall"), "f1": classification.get("macro_f1"),
                           "training_seconds": metrics.get("training_seconds"),
                           "checkpoint_size_bytes": (run_dir / "best_model.keras").stat().st_size,
                           "latency_ms": metrics.get("latency_ms"),
                           "run_id": artifact["config"].get("run_id", run_dir.name),
                           "_modified": run_dir.stat().st_mtime}
                found.append(row)
        if found:
            output[model] = max(found, key=lambda row: row["_modified"])
            output[model].pop("_modified", None)
        else:
            output[model] = {"model": model, "status": "NOT_RUN", "evaluation_scope": "NOT_RUN",
                             "accuracy": None, "loss": None, "precision": None, "recall": None,
                             "f1": None, "training_seconds": None, "checkpoint_size_bytes": None,
                             "latency_ms": None, "run_id": None}
    return output


def generate_report(*, bundle_dir=None, dataset_root=None, runs_dir=ROOT / "artifacts" / "runs",
                    dataset_summary=ROOT / "dataset_kaggle" / "dataset_summary.json"):
    bundle = Path(bundle_dir) if bundle_dir else ROOT / "datasets" / "splits"
    if all((bundle / name).is_file() for name in ("manifest.csv", "dataset_contract.json",
                                                   "quarantine_audit.json", "near_duplicate_audit.json")):
        integrity = preflight(bundle, dataset_root=dataset_root)
    else:
        integrity = {"status": "BUNDLE_PENDING", "integrity": "NOT_CHECKED",
                     "training_readiness": "BLOCKED", "errors": ["One or more canonical bundle files are absent."],
                     "warnings": []}
    contract_path = bundle / "dataset_contract.json"
    summary_path = Path(dataset_summary)
    contract = {}
    summary = {}
    if contract_path.is_file():
        try:
            contract = json.loads(contract_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            pass
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            pass
    classes = contract.get("class_names") or summary.get("class_names") or []
    counts = contract.get("split_counts") or integrity.get("manifest", {}).get("split_counts")
    models = _model_records(runs_dir)
    return {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dataset": {"source": contract.get("dataset_source") or summary.get("dataset_source") or summary.get("source") or summary.get("root") or "N/A",
                        "image_count": contract.get("source_image_count") or summary.get("total_images") or "N/A",
                        "class_count": contract.get("class_count") or (len(classes) if classes else "N/A"),
                        "class_names": classes or None, "split_counts": counts or "N/A",
                        "integrity_status": integrity["status"], "integrity": integrity["integrity"],
                        "release_status": contract.get("release_status", "MISSING"),
                        "training_readiness": integrity.get("training_readiness", "BLOCKED")},
            "models": models, "integrity_details": integrity,
            "pending": ["Kaggle bundle generation and complete preflight validation",
                        "Explicit dataset release approval (contract is not auto-approved)",
                        "CNN and MobileNetV2 run artifacts with verified metrics/checkpoints",
                        "Frontend integration and acceptance by Antigravity"]}


def render_markdown(data):
    d = data["dataset"]
    split_display = json.dumps(d["split_counts"], ensure_ascii=False) if isinstance(d["split_counts"], dict) else "N/A"
    lines = ["# Plant Disease AI — Progress Report", "", f"Generated (UTC): {data['created_at_utc']}", "",
             "## Dataset", "", f"- Source: {d['source']}", f"- Images: {d['image_count']}",
             f"- Classes: {d['class_count']}", f"- Split counts: `{split_display}`",
             "- Overview values come from the available EDA summary; they are not canonical-bundle verification.",
             f"- Bundle integrity: **{d['integrity_status']}** ({d['integrity']})",
             f"- Contract release status: **{d['release_status']}**",
             f"- Training readiness: **{d['training_readiness']}**", "",
             "Class names: " + (", ".join(d["class_names"]) if d["class_names"] else "N/A"), "",
             "## Experiments", "",
             "| Model | Status | Scope | Accuracy | Loss | Precision | Recall | F1 | Train seconds | Checkpoint bytes | Latency ms | Run |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for model in ("cnn", "mobilenetv2"):
        row = data["models"][model]
        values = [model, row["status"], row["evaluation_scope"]]
        values += ["N/A" if row.get(k) is None else str(row[k]) for k in
                   ("accuracy", "loss", "precision", "recall", "f1", "training_seconds",
                    "checkpoint_size_bytes", "latency_ms")]
        values += [row["run_id"] or "N/A"]
        lines.append("| " + " | ".join(values) + " |")
    lines += ["", "Preliminary rows use train/validation only and are not official test results. Missing values are `N/A`; no synthetic metrics are generated.",
              "", "## Remaining steps", ""]
    lines += [f"- {item}" for item in data["pending"]]
    if d["release_status"] == "REVIEW_REQUIRED":
        lines += ["", "**Warning:** dataset contract is `REVIEW_REQUIRED`; this report does not approve it or bypass the training release gate."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "artifacts" / "runs")
    parser.add_argument("--dataset-summary", type=Path, default=ROOT / "dataset_kaggle" / "dataset_summary.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports" / "codex" / "sprint_10" / "EXPERIMENT_PROGRESS_REPORT.md")
    args = parser.parse_args(argv)
    data = generate_report(bundle_dir=args.bundle, dataset_root=args.dataset_root, runs_dir=args.runs_dir,
                           dataset_summary=args.dataset_summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_markdown(data), encoding="utf-8")
    print(f"Progress report: {args.output}")
    print(f"Dataset integrity: {data['dataset']['integrity_status']}; training readiness: {data['dataset']['training_readiness']}")
    print("CNN: " + data["models"]["cnn"]["status"] + "; MobileNetV2: " + data["models"]["mobilenetv2"]["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
