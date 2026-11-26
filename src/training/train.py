"""Independent CNN/MobileNetV2 training CLI with portable manifest validation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import socket
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from pathlib import PurePosixPath

import yaml

from src.data.contract import validate_manifest, validate_verified_near_pairs
from src.data.preprocessing import IMAGE_SIZE
from src.training import experiment_tracking

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIGS = {
    "cnn": ROOT / "configs" / "train_cnn.yaml",
    "mobilenetv2": ROOT / "configs" / "train_mobilenetv2.yaml",
}


def load_config(model_name, config_path=None):
    path = Path(config_path) if config_path else DEFAULT_CONFIGS[model_name]
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if config.get("model") != model_name:
        raise ValueError(f"Config model must be {model_name!r}")
    for field in ("seed", "input_shape", "preprocessing", "training"):
        if field not in config:
            raise ValueError(f"Config is missing {field!r}")
    if list(config["input_shape"]) != list(IMAGE_SIZE) + [3]:
        raise ValueError("Only input_shape [224, 224, 3] is supported")
    expected = "cnn_0_1" if model_name == "cnn" else "mobilenetv2_minus1_1"
    if config["preprocessing"] != expected:
        raise ValueError(f"{model_name} must use preprocessing={expected}")
    training = config["training"]
    if int(training.get("batch_size", 0)) < 1 or int(training.get("epochs", 0)) < 1:
        raise ValueError("training.batch_size and training.epochs must be positive")
    return config, path.resolve()


def _read_verified_manifest(manifest_path, dataset_root, *, allow_review_required=False,
                            verify_hashes=True):
    validation = validate_manifest(manifest_path, dataset_root, verify_files=True,
                                    verify_hashes=verify_hashes, logger=print)
    contract_path = Path(manifest_path).parent / "dataset_contract.json"
    if not contract_path.is_file():
        raise FileNotFoundError(f"Shared dataset contract is missing beside manifest: {contract_path}")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    release_status = contract.get("release_status")
    if release_status != "READY" and not (allow_review_required and release_status == "REVIEW_REQUIRED"):
        raise ValueError("Shared dataset contract is not explicitly released for training; review and approve all evidence first.")
    audit_digest = contract.get("quarantine_audit_sha256")
    if audit_digest:
        audit_path = contract_path.parent / "quarantine_audit.json"
        if not audit_path.is_file() or _sha256_file(audit_path) != audit_digest:
            raise ValueError("Quarantine audit is missing or its SHA-256 differs from the dataset contract.")
    if str(contract.get("contract_version", "0")) >= "1.3":
        if not audit_digest:
            raise ValueError("Canonical contract does not reference its quarantine audit checksum.")
        near_audit_digest = contract.get("near_duplicate_audit_sha256")
        if not near_audit_digest:
            raise ValueError("Canonical contract does not reference its near-duplicate audit checksum.")
    near_audit_digest = contract.get("near_duplicate_audit_sha256")
    if near_audit_digest:
        near_audit_path = contract_path.parent / "near_duplicate_audit.json"
        if not near_audit_path.is_file() or _sha256_file(near_audit_path) != near_audit_digest:
            raise ValueError("Near-duplicate audit is missing or its SHA-256 differs from the dataset contract.")
    if str(contract.get("contract_version", "0")) >= "1.3":
        validate_verified_near_pairs(validation, contract_path.parent / "quarantine_audit.json")
    for field in ("manifest_hash", "dataset_fingerprint", "class_to_index"):
        if contract.get(field) != validation[field]:
            raise ValueError(f"Shared dataset contract mismatch in {field}; do not train on a divergent manifest.")
    if contract.get("class_names") != validation["class_names"]:
        raise ValueError("Shared dataset contract class_names order differs from manifest indices.")
    if contract.get("split_counts") != validation["counts"]:
        raise ValueError("Shared dataset contract split counts differ from manifest rows.")
    if contract.get("dataset_version") != f"pv-{validation['dataset_fingerprint'][:16]}":
        raise ValueError("Shared dataset contract dataset_version does not match the content fingerprint.")
    if contract.get("dataset_variant") != "color":
        raise ValueError("Training contract must identify the PlantVillage color variant.")
    for split in ("train", "validation", "test"):
        if not any(row["split"] == split for row in validation["rows"]):
            raise ValueError(f"Manifest has no samples in {split}; refusing to train/evaluate.")
    validation["release_status"] = release_status
    return validation


def _filter_preliminary_uncertain(validation, contract_path, dataset_root, audit_path):
    """Exclude every endpoint in a cache-recomputed exhaustive uncertainty audit.

    This is a quarantined exploration view over the canonical manifest. It does not
    alter the manifest/contract and deliberately does not make test evaluation valid.
    """
    audit_path = Path(audit_path)
    if not audit_path.is_file():
        raise FileNotFoundError(f"PRELIMINARY_AUDIT_REQUIRED: {audit_path}")
    payload = json.loads(audit_path.read_text(encoding="utf-8-sig"))
    if payload.get("recomputed_from_cache") is not True or payload.get("cache_status") != "hit":
        raise ValueError("PRELIMINARY_AUDIT_NOT_CACHE_VERIFIED: recompute exhaustive uncertainty from a compatible cache.")
    if payload.get("status") != "REVIEW_REQUIRED":
        raise ValueError("PRELIMINARY_AUDIT_INVALID_STATUS: audit must retain REVIEW_REQUIRED status.")
    if payload.get("uncertain_pairs_complete") is not True:
        raise ValueError("PRELIMINARY_AUDIT_INCOMPLETE: all uncertain pairs are required.")
    if payload.get("source_samples_exhaustive") is not True:
        raise ValueError("PRELIMINARY_AUDIT_INCOMPLETE: exhaustive source sampling was not confirmed.")
    contract_path = Path(contract_path)
    contract = json.loads(contract_path.read_text(encoding="utf-8-sig"))
    integrity = contract.get("integrity_scan") or {}
    expected_fingerprint = integrity.get("dataset_fingerprint")
    if not expected_fingerprint or payload.get("dataset_fingerprint") != expected_fingerprint:
        raise ValueError("PRELIMINARY_AUDIT_FINGERPRINT_MISMATCH: audit and canonical source inventory differ.")
    samples = payload.get("samples")
    if not isinstance(samples, dict):
        raise ValueError("PRELIMINARY_AUDIT_INVALID: stratified samples are missing.")
    same_pairs = samples.get("uncertain_same_label", [])
    cross_pairs = samples.get("uncertain_cross_label", [])
    if samples.get("uncertain_unstratified", []):
        raise ValueError("PRELIMINARY_AUDIT_UNSTRATIFIED: uncertain pairs without both labels are not accepted.")
    counts = payload.get("counts") or {}
    if int(counts.get("uncertain", -1)) != len(same_pairs) + len(cross_pairs):
        raise ValueError("PRELIMINARY_AUDIT_COUNT_MISMATCH: uncertainty list does not match aggregate count.")

    root = Path(dataset_root).resolve()
    rows_by_path = {row["path"]: row for row in validation["rows"]}
    suspicious_paths = set()
    unique_pairs = set()
    for category, pairs, cross_label in (("same", same_pairs, False), ("cross", cross_pairs, True)):
        for index, pair in enumerate(pairs):
            path_labels = ((pair.get("path_a"), pair.get("label_a")),
                           (pair.get("path_b"), pair.get("label_b")))
            if any(not path or not label for path, label in path_labels):
                raise ValueError(f"PRELIMINARY_AUDIT_INVALID: missing path/label in {category} pair {index}.")
            if any(label not in validation["class_names"] for _, label in path_labels):
                raise ValueError(f"PRELIMINARY_AUDIT_UNKNOWN_CLASS: {category} pair {index}.")
            if (path_labels[0][1] == path_labels[1][1]) == cross_label:
                raise ValueError(f"PRELIMINARY_AUDIT_LABEL_STRATUM_MISMATCH: {category} pair {index}.")
            pair_paths = []
            for relative, label in path_labels:
                portable = PurePosixPath(relative)
                if portable.is_absolute() or ".." in portable.parts or "\\" in relative:
                    raise ValueError(f"PRELIMINARY_AUDIT_PATH_INVALID: {relative}")
                target = (root / Path(*portable.parts)).resolve()
                try:
                    target.relative_to(root)
                except ValueError as exc:
                    raise ValueError(f"PRELIMINARY_AUDIT_PATH_ESCAPE: {relative}") from exc
                relative_parts = PurePosixPath(relative).parts
                actual_label = target.parent.name
                if len(relative_parts) >= 3:
                    actual_label = f"{relative_parts[-3]}___{relative_parts[-2]}"
                if not target.is_file() or actual_label != label:
                    raise ValueError(f"PRELIMINARY_AUDIT_SOURCE_MISMATCH: {relative} / {label}")
                manifest_row = rows_by_path.get(relative)
                if manifest_row is not None and manifest_row["label"] != label:
                    raise ValueError(f"PRELIMINARY_AUDIT_LABEL_MISMATCH: {relative}")
                suspicious_paths.add(relative)
                pair_paths.append(relative)
            pair_key = tuple(sorted(pair_paths))
            if pair_key in unique_pairs:
                raise ValueError(f"PRELIMINARY_AUDIT_DUPLICATE_PAIR: {pair_key}")
            unique_pairs.add(pair_key)
    filtered_rows = [row for row in validation["rows"] if row["path"] not in suspicious_paths]
    excluded_by_split = {split: sum(row["split"] == split and row["path"] in suspicious_paths
                                    for row in validation["rows"])
                         for split in ("train", "validation", "test")}
    for split in ("train", "validation"):
        present = {row["class_index"] for row in filtered_rows if row["split"] == split}
        missing = sorted(set(range(len(validation["class_names"]))) - present)
        if missing:
            raise ValueError(f"PRELIMINARY_SPLIT_EMPTY_CLASS: {split} loses class indices {missing} after quarantine.")
    return filtered_rows, {"excluded_unique_images": len(suspicious_paths),
                           "excluded_manifest_rows_by_split": excluded_by_split,
                           "uncertain_same_label_pairs": len(same_pairs),
                           "uncertain_cross_label_pairs": len(cross_pairs),
                           "uncertain_pairs_total": len(unique_pairs),
                           "audit_fingerprint": payload["dataset_fingerprint"],
                           "cache_source_id": payload.get("cache_source_id")}


def _datasets(tf, rows, class_count, config, seed, batch_size, *, include_test=True):
    import numpy as np
    preprocessing = config["preprocessing"]

    def make(split, augment):
        selected = [row for row in rows if row["split"] == split]
        paths = np.asarray([row["resolved_path"] for row in selected], dtype=str)
        labels = np.asarray([row["class_index"] for row in selected], dtype=np.int32)
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
        if augment:
            dataset = dataset.shuffle(len(selected), seed=seed, reshuffle_each_iteration=True)

        def decode(path, label):
            content = tf.io.read_file(path)
            image = tf.io.decode_image(content, channels=3, expand_animations=False)
            image.set_shape([None, None, 3])
            image = tf.image.resize(image, _resize_dimensions(config["input_shape"]), antialias=True)
            image = tf.cast(image, tf.float32)
            if preprocessing == "cnn_0_1":
                image = image / 255.0
            else:
                image = image / 127.5 - 1.0
            if augment:
                image = tf.image.random_flip_left_right(image, seed=seed)
                image = tf.image.random_flip_up_down(image, seed=seed + 1)
                image = tf.image.random_brightness(image, max_delta=0.08, seed=seed + 2)
                if preprocessing == "cnn_0_1":
                    image = tf.clip_by_value(image, 0.0, 1.0)
                else:
                    image = tf.clip_by_value(image, -1.0, 1.0)
            return image, tf.one_hot(label, class_count)

        dataset = dataset.map(decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
        return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    train_ds, validation_ds = make("train", True), make("validation", False)
    return train_ds, validation_ds, make("test", False) if include_test else None


def _resize_dimensions(input_shape):
    """Return TensorFlow's expected [height, width], excluding channels."""
    return tuple(input_shape[:2])


def _set_device(tf, requested):
    gpus = tf.config.list_physical_devices("GPU")
    if requested == "gpu" and not gpus:
        raise RuntimeError("GPU requested but TensorFlow reports no GPU; use --device cpu or verify the runtime.")
    use_gpu = bool(gpus) and requested != "cpu"
    if use_gpu:
        for device in gpus:
            try:
                tf.config.experimental.set_memory_growth(device, True)
            except RuntimeError:
                pass
    return ("/GPU:0" if use_gpu else "/CPU:0"), (gpus if use_gpu else [])


def _compile_model(tf, model, config, learning_rate=None):
    lr = learning_rate or float(config["training"]["learning_rate"])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])


def _classification_metrics(y_true, y_pred, class_names):
    """Return deterministic per-class and macro classification metrics."""
    import numpy as np
    truth = np.asarray(y_true, dtype=np.int64).reshape(-1)
    predicted = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if truth.shape != predicted.shape or not len(truth):
        raise ValueError("Evaluation labels and predictions must be non-empty and have equal length")
    count = len(class_names)
    if np.any(truth < 0) or np.any(truth >= count) or np.any(predicted < 0) or np.any(predicted >= count):
        raise ValueError("Evaluation class index is outside class_names")
    matrix = np.zeros((count, count), dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    per_class = []
    for index, name in enumerate(class_names):
        tp = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted_count = int(matrix[:, index].sum())
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"class_name": name, "precision": precision, "recall": recall,
                          "f1_score": f1, "support": support})
    return {"class_names": list(class_names), "macro_precision": sum(x["precision"] for x in per_class) / count,
            "macro_recall": sum(x["recall"] for x in per_class) / count,
            "macro_f1": sum(x["f1_score"] for x in per_class) / count,
            "per_class": per_class, "confusion_matrix": matrix.tolist()}


def _evaluate_classification(model, test_ds, class_names):
    import numpy as np
    true_labels = []
    for _, labels in test_ds:
        true_labels.extend(np.argmax(labels.numpy(), axis=1).tolist())
    probabilities = model.predict(test_ds, verbose=0)
    predicted_labels = np.argmax(probabilities, axis=1)
    return _classification_metrics(true_labels, predicted_labels, class_names)


def _cached_mobilenet_weights():
    cache = Path.home() / ".keras" / "models"
    return any(cache.glob("mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"))


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_resume_checkpoint(checkpoint_path, model_name, config, validation):
    """Legacy identity checks only; these do not establish exact resume safety.

    The public training entry point rejects resume before reaching this helper.
    A checksummed legacy model does not prove epoch, callback or RNG state.
    """
    checkpoint = Path(checkpoint_path).resolve()
    if not checkpoint.is_file() or checkpoint.suffix != ".keras":
        raise ValueError("--resume must point to an existing .keras checkpoint")

    metadata_path = checkpoint.parent / "class_names.json"
    if not metadata_path.is_file():
        raise ValueError("RESUME_METADATA_MISSING: class_names.json must accompany the checkpoint")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("RESUME_METADATA_INVALID: class_names.json is unreadable") from exc
    if not isinstance(metadata, dict):
        raise ValueError("RESUME_METADATA_INVALID: expected a JSON object")

    expected = {
        "model_name": model_name,
        "class_names": validation["class_names"],
        "class_to_index": validation["class_to_index"],
        "preprocessing": config["preprocessing"],
        "input_shape": list(config["input_shape"]),
        "dataset_fingerprint": validation["dataset_fingerprint"],
        "manifest_hash": validation["manifest_hash"],
    }
    for field, value in expected.items():
        actual = metadata.get(field)
        if field == "input_shape" and actual is not None:
            actual = list(actual)
        if actual != value:
            raise ValueError(f"RESUME_COMPATIBILITY_MISMATCH: {field}")
    if not isinstance(metadata.get("run_id"), str) or not metadata["run_id"]:
        raise ValueError("RESUME_METADATA_INVALID: run_id is required")
    if "release_status" not in metadata or "inference_eligible" not in metadata:
        raise ValueError("RESUME_METADATA_INVALID: release fields are required")

    sums_path = checkpoint.parent / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise ValueError("RESUME_CHECKSUM_MISSING: SHA256SUMS.txt must accompany the checkpoint")
    expected_sha256 = None
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-1].lstrip("*") == checkpoint.name:
            expected_sha256 = parts[0]
            break
    actual_sha256 = _sha256_file(checkpoint)
    if expected_sha256 is None or expected_sha256 != actual_sha256:
        raise ValueError("RESUME_CHECKSUM_MISMATCH: checkpoint is not covered by a matching SHA-256 entry")

    try:
        display_path = checkpoint.relative_to(ROOT).as_posix()
    except ValueError:
        display_path = checkpoint.name
    return {
        "path": display_path,
        "checkpoint_sha256": actual_sha256,
        "source_run_id": metadata["run_id"],
        "source_release_status": metadata["release_status"],
        "source_inference_eligible": metadata["inference_eligible"],
        "source_experiment_mode": metadata.get("experiment_mode"),
        "resume_requires_finetune": (
            model_name == "mobilenetv2"
            and metadata.get("experiment_mode") == "preliminary_experiment"
        ),
    }


def _verify_manifest_rows(rows, *, scope):
    for index, row in enumerate(rows, start=1):
        actual = _sha256_file(row["resolved_path"])
        if actual != row["sha256"]:
            raise ValueError(f"{scope} image SHA-256 mismatch: {row['path']}")
        if index % 1000 == 0:
            print(f"{scope} SHA-256 verification: {index}/{len(rows)} images", flush=True)
    print(f"{scope} SHA-256 verified: {len(rows)} images.", flush=True)


def _preliminary_training_rows(rows):
    """Return only image content that preliminary training will consume."""
    return [row for row in rows if row["split"] in {"train", "validation"}]


def _verified_smoke_rows(rows, batch_size):
    """Select and content-verify the exact rows consumed by one smoke batch per split."""
    train_rows = sorted((row for row in rows if row["split"] == "train"),
                        key=lambda row: row["path"])[:batch_size]
    validation_rows = sorted((row for row in rows if row["split"] == "validation"),
                             key=lambda row: row["path"])[:batch_size]
    if len(train_rows) != batch_size or len(validation_rows) != batch_size:
        raise ValueError("Preliminary smoke requires one full train and validation batch.")
    selected = train_rows + validation_rows
    _verify_manifest_rows(selected, scope="Preliminary smoke")
    print(f"Preliminary smoke batch scope: {batch_size} train + {batch_size} validation.",
          flush=True)
    return selected


def run_training(args):
    if args.resume:
        raise ValueError("EXACT_RESUME_UNAVAILABLE: checkpoint, optimizer, epoch and callback state cannot yet be restored exactly; use a separately tracked warm-start experiment only after implementation and verification.")
    model_name = args.model
    config, config_path = load_config(model_name, args.config)
    dataset_root = Path(args.dataset_root or config.get("dataset_root") or os.environ.get("PLANTVILLAGE_ROOT", "datasets/raw"))
    manifest_path = Path(args.manifest or config.get("manifest") or "datasets/splits/manifest.csv")
    if args.dry_run:
        print(f"Model: {model_name}\nConfig: {config_path}\nDataset root: {dataset_root.resolve()}\nManifest: {manifest_path.resolve()}")
        if manifest_path.is_file() and dataset_root.is_dir():
            validation = _read_verified_manifest(manifest_path, dataset_root)
            print("Manifest verified:", validation["manifest_hash"])
            print("Dataset fingerprint:", validation["dataset_fingerprint"])
            print("Portable class mapping:", validation["class_to_index"])
            print("Split counts:", validation["counts"])
        else:
            print("No real shared manifest/dataset found; data checks skipped. No training was started.")
        return 0
    if args.smoke_test:
        if args.preliminary_experiment or args.preliminary_smoke:
            raise ValueError("Synthetic --smoke-test cannot be combined with preliminary dataset training.")
        return run_synthetic_smoke(model_name, args.device)

    if args.preliminary_smoke and not args.preliminary_experiment:
        raise ValueError("--preliminary-smoke requires --preliminary-experiment.")
    if args.preliminary_experiment and not args.uncertain_audit:
        raise ValueError("--preliminary-experiment requires a complete cache-recomputed --uncertain-audit.")
    if args.preliminary_experiment and args.resume:
        raise ValueError("Preliminary experiments must start fresh; --resume is not supported in this mode.")
    validation = _read_verified_manifest(
        manifest_path, dataset_root,
        allow_review_required=args.preliminary_experiment,
        verify_hashes=not args.preliminary_experiment)
    preliminary_info = None
    if args.preliminary_experiment:
        contract_path = Path(manifest_path).parent / "dataset_contract.json"
        validation = dict(validation)
        validation["rows"], preliminary_info = _filter_preliminary_uncertain(
            validation, contract_path, dataset_root, args.uncertain_audit)
        print("PRELIMINARY EXPERIMENT: canonical release gate remains REVIEW_REQUIRED.")
        print("Excluded uncertain endpoints:", json.dumps(preliminary_info, ensure_ascii=False))
        if not args.preliminary_smoke:
            used_rows = _preliminary_training_rows(validation["rows"])
            _verify_manifest_rows(used_rows, scope="Preliminary train/validation")
    resume_info = _validate_resume_checkpoint(args.resume, model_name, config, validation) if args.resume else None
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is not installed. No training was started.") from exc
    experiment_tracking.require_plotting_dependency()
    device, gpus = _set_device(tf, args.device)
    seed = int(args.seed if args.seed is not None else config["seed"])
    tf.keras.utils.set_random_seed(seed)
    training = config["training"]
    batch_size = int(args.batch_size or training["batch_size"])
    epochs = 1 if args.preliminary_smoke else int(args.epochs or training["epochs"])
    if batch_size < 1 or epochs < 1:
        raise ValueError("epochs and batch size must be positive")
    if args.preliminary_smoke:
        validation = dict(validation)
        validation["rows"] = _verified_smoke_rows(validation["rows"], batch_size)
    weights = config.get("weights")
    if (model_name == "mobilenetv2" and not args.resume and weights == "imagenet"
            and not _cached_mobilenet_weights() and not args.allow_weight_download):
        raise RuntimeError("ImageNet weights are not cached. Review network/download implications, then use --allow-weight-download explicitly.")

    run_id = args.run_id or experiment_tracking.make_run_id(model_name)
    base_output = Path(args.output_dir or config.get("output_dir") or ROOT / "artifacts" / "runs")
    run_dir = experiment_tracking.reserve_run_dir(base_output, run_id)
    train_ds, validation_ds, test_ds = _datasets(
        tf, validation["rows"], len(validation["class_names"]), config, seed, batch_size,
        include_test=not args.preliminary_experiment)

    if args.resume:
        checkpoint = Path(args.resume).resolve()
        if not checkpoint.is_file() or checkpoint.suffix != ".keras":
            raise ValueError("--resume must point to an existing .keras checkpoint")
        model = tf.keras.models.load_model(checkpoint)
        previous_history = checkpoint.parent / "training_history.csv"
        if not previous_history.is_file():
            previous_history = checkpoint.parent / "history.csv"
        start_epoch = 0
        if previous_history.is_file():
            with previous_history.open("r", newline="", encoding="utf-8") as stream:
                completed = [int(row["epoch"]) for row in csv.DictReader(stream) if row.get("epoch", "").isdigit()]
            if completed:
                start_epoch = max(completed) + 1
        experiment_tracking.copy_resume_history(checkpoint.parent, run_dir)
    elif model_name == "cnn":
        from src.models.cnn import build_cnn
        model = build_cnn(len(validation["class_names"]), input_shape=tuple(config["input_shape"]),
                          dropout=float(config.get("dropout", 0.3)))
        start_epoch = 0
    else:
        from src.models.mobilenetv2 import build_mobilenetv2
        model = build_mobilenetv2(len(validation["class_names"]), input_shape=tuple(config["input_shape"]),
                                  dropout=float(config.get("dropout", 0.3)), weights=weights,
                                  freeze_backbone=True)
        start_epoch = 0
    _compile_model(tf, model, config)
    checkpoint_path = run_dir / "best_model.keras"
    gpu_details = []
    for item in gpus:
        details = tf.config.experimental.get_device_details(item)
        gpu_details.append({"logical_name": item.name,
                            "details": {key: str(value) for key, value in details.items()}})
    run_config = experiment_tracking.make_run_config(
        model_name=model_name, run_id=run_id, config=config, config_path=config_path,
        seed=seed, batch_size=batch_size, epochs=epochs, device=device,
        gpu_details=gpu_details, tensorflow_version=tf.__version__, validation=validation)
    if resume_info:
        run_config["resumed_from"] = resume_info
    run_config["status"] = "RUNNING"
    if args.preliminary_experiment:
        run_config["experiment_mode"] = "preliminary_experiment"
        run_config["preliminary_audit"] = preliminary_info
        run_config["test_evaluation"] = "NOT RUN: unresolved residual leakage risk; test split is withheld"
        run_config["warning"] = "Exploratory train/validation results only; not a canonical release or final benchmark."
    if args.preliminary_smoke:
        run_config["smoke_scope"] = "one training batch and one validation batch for one epoch"
    experiment_tracking.write_json(run_dir / "config.json", run_config)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint_path), monitor="val_accuracy",
                                           save_best_only=True, mode="max"),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(training.get("patience", 5)),
                                         restore_best_weights=True),
        tf.keras.callbacks.CSVLogger(str(run_dir / "history.csv"), append=True),
    ]
    fit_started_at = time.perf_counter()
    fit_completed_at = None
    validation_evaluation_seconds = None
    with tf.device(device):
        fit_options = {}
        if args.preliminary_smoke:
            fit_options = {"steps_per_epoch": 1, "validation_steps": 1}
        model.fit(train_ds, validation_data=validation_ds, initial_epoch=start_epoch,
                  epochs=start_epoch + epochs,
                  callbacks=callbacks, verbose=1, **fit_options)
        fit_completed_at = time.perf_counter()
        if (not args.preliminary_experiment and model_name == "mobilenetv2"
                and int(training.get("fine_tune_epochs", 0)) > 0
                and (not args.resume or resume_info["resume_requires_finetune"])):
            backbone = model.get_layer("mobilenetv2_1.00_224")
            backbone.trainable = True
            trainable_tail = int(training.get("fine_tune_layers", 30))
            for layer in backbone.layers[:-trainable_tail]:
                layer.trainable = False
            for layer in backbone.layers:
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False
            _compile_model(tf, model, config, learning_rate=float(training["learning_rate"]) * 0.1)
            fine_start = start_epoch + epochs
            fine_tune_checkpoint = run_dir / "fine_tune_candidate.keras"
            fine_tune_callbacks = [
                tf.keras.callbacks.ModelCheckpoint(str(fine_tune_checkpoint), monitor="val_accuracy",
                                                   save_best_only=True, mode="max"),
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(training.get("patience", 5)),
                                                 restore_best_weights=True),
                tf.keras.callbacks.CSVLogger(str(run_dir / "history.csv"), append=True),
            ]
            model.fit(train_ds, validation_data=validation_ds, initial_epoch=fine_start,
                      epochs=fine_start + int(training["fine_tune_epochs"]),
                      callbacks=fine_tune_callbacks, verbose=1)
            if fine_tune_checkpoint.is_file():
                base_candidate = tf.keras.models.load_model(checkpoint_path)
                fine_candidate = tf.keras.models.load_model(fine_tune_checkpoint)
                base_validation = base_candidate.evaluate(validation_ds, return_dict=True, verbose=0)
                fine_validation = fine_candidate.evaluate(validation_ds, return_dict=True, verbose=0)
                if experiment_tracking.fine_tune_candidate_is_better(base_validation, fine_validation):
                    import shutil
                    shutil.copy2(fine_tune_checkpoint, checkpoint_path)
            fine_tune_checkpoint.unlink(missing_ok=True)
        if not checkpoint_path.is_file():
            raise RuntimeError("Training ended without a validation-selected best checkpoint")
        if args.preliminary_experiment and args.preliminary_smoke:
            # The smoke route validates a single train/validation batch only; do not
            # sweep the full validation set or emit experiment metrics here.
            model = tf.keras.models.load_model(checkpoint_path, compile=False)
            model.save(run_dir / f"{model_name}.keras")
        elif args.preliminary_experiment:
            # Report validation-only diagnostics for the validation-selected checkpoint.
            # These are selection-set metrics and are not an unbiased final estimate.
            validation_eval_started = time.perf_counter()
            model = tf.keras.models.load_model(checkpoint_path, compile=False)
            _compile_model(tf, model, config)
            validation_values = model.evaluate(validation_ds, return_dict=True, verbose=1)
            validation_classification = _evaluate_classification(
                model, validation_ds, validation["class_names"])
            validation_evaluation_seconds = round(time.perf_counter() - validation_eval_started, 3)
            model.save(run_dir / f"{model_name}.keras")
        else:
            # Test data is opened only for final evaluation after checkpoint selection.
            model = tf.keras.models.load_model(checkpoint_path)
            test_values = model.evaluate(test_ds, return_dict=True, verbose=1)
            classification_values = _evaluate_classification(model, test_ds, validation["class_names"])
            final_model = run_dir / f"{model_name}.keras"
            model.save(final_model)

    model_version = f"{model_name}-{run_id}"
    metadata = {
        "class_names": validation["class_names"],
        "class_to_index": validation["class_to_index"],
        "preprocessing": config["preprocessing"],
        "input_shape": config["input_shape"],
        "model_version": model_version,
        "dataset_version": f"pv-{validation['dataset_fingerprint'][:16]}",
        "dataset_fingerprint": validation["dataset_fingerprint"],
        "manifest_hash": validation["manifest_hash"],
        "model_name": model_name,
        "run_id": run_id,
        "seed": seed,
        "config": config,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_model": platform.processor(),
        "python": platform.python_version(),
        "device": device,
        "gpu_devices": gpu_details,
        "release_status": "REVIEW_REQUIRED" if args.preliminary_experiment else validation["release_status"],
        "inference_eligible": not args.preliminary_experiment,
    }
    if resume_info:
        metadata["resumed_from"] = resume_info
    if args.preliminary_experiment:
        metadata["experiment_mode"] = "preliminary_experiment"
    (run_dir / "class_names.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.preliminary_experiment and not args.preliminary_smoke:
        history_rows = list(csv.DictReader((run_dir / "history.csv").open("r", newline="", encoding="utf-8")))
        if not history_rows:
            raise RuntimeError("Preliminary run ended without real history rows")
        best_row = max(history_rows, key=lambda row: float(row.get("val_accuracy", "-inf")))
        latest_row = history_rows[-1]
        preliminary_metrics = {
            "evaluation_scope": "train_validation_only",
            "test_evaluation": "NOT RUN",
            "warning": "Validation was also used for checkpoint selection; these are not final or test metrics.",
            "training_seconds": round(fit_completed_at - fit_started_at, 3),
            "validation_evaluation_seconds": validation_evaluation_seconds,
            "epochs_recorded": len(history_rows),
            "best_validation_epoch": int(best_row["epoch"]) + 1,
            "validation_loss": float(validation_values["loss"]),
            "validation_accuracy": float(validation_values["accuracy"]),
            "best_validation_accuracy": float(best_row["val_accuracy"]),
            "best_validation_loss": float(best_row["val_loss"]),
            "validation_macro_precision": validation_classification["macro_precision"],
            "validation_macro_recall": validation_classification["macro_recall"],
            "validation_macro_f1": validation_classification["macro_f1"],
            "last_epoch_training_accuracy": float(latest_row["accuracy"]),
            "last_epoch_training_loss": float(latest_row["loss"]),
            "excluded_uncertain": preliminary_info,
            "train_samples_used": sum(row["split"] == "train" for row in validation["rows"]),
            "validation_samples_used": sum(row["split"] == "validation" for row in validation["rows"]),
            "parameter_count": int(model.count_params()),
            "checkpoint_file": checkpoint_path.name,
            "checkpoint_size_bytes": checkpoint_path.stat().st_size,
            "confusion_matrix_scope": "validation; checkpoint selection used validation",
            "classification_report_scope": "validation; checkpoint selection used validation",
        }
        (run_dir / "preliminary_metrics.json").write_text(
            json.dumps(preliminary_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        (run_dir / "validation_classification_report.json").write_text(
            json.dumps({"scope": "validation_selection_set",
                        "metrics": validation_classification["per_class"],
                        "macro_precision": validation_classification["macro_precision"],
                        "macro_recall": validation_classification["macro_recall"],
                        "macro_f1": validation_classification["macro_f1"]},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        experiment_tracking.write_confusion_matrix(
            validation["class_names"], validation_classification["confusion_matrix"],
            run_dir / "validation_confusion_matrix.png")
        run_config["status"] = "PRELIMINARY_COMPLETED"
    elif args.preliminary_smoke:
        run_config["status"] = "SMOKE_COMPLETED"
    else:
        (run_dir / "metrics.json").write_text(json.dumps({"test": test_values,
            "test_classification": classification_values}, indent=2, ensure_ascii=False), encoding="utf-8")
    experiment_tracking.publish_compat_history(run_dir)
    experiment_tracking.write_training_curves(run_dir / "history.csv", run_dir / "training_curves.png")
    if not args.preliminary_experiment:
        experiment_tracking.write_confusion_matrix(validation["class_names"],
            classification_values["confusion_matrix"], run_dir / "confusion_matrix.png")
        run_config["status"] = "COMPLETED"
    run_config["epochs_completed"] = sum(1 for _ in csv.DictReader(
        (run_dir / "history.csv").open("r", newline="", encoding="utf-8")))
    experiment_tracking.write_json(run_dir / "config.json", run_config)
    if not args.preliminary_experiment:
        checksum = _sha256_file(final_model)
        best_checksum = _sha256_file(checkpoint_path)
        (run_dir / "SHA256SUMS.txt").write_text(
            f"{checksum}  {final_model.name}\n{best_checksum}  {checkpoint_path.name}\n", encoding="utf-8")
    else:
        checksum = _sha256_file(run_dir / f"{model_name}.keras")
        best_checksum = _sha256_file(checkpoint_path)
        (run_dir / "SHA256SUMS.txt").write_text(
            f"{checksum}  {model_name}.keras\n{best_checksum}  {checkpoint_path.name}\n", encoding="utf-8")
    print(f"Completed run {run_id}; artifacts saved under {run_dir}. Run directory is isolated per machine.")
    return 0


def run_synthetic_smoke(model_name, device="cpu"):
    """One synthetic optimizer step; never saved or reported as real training."""
    try:
        import numpy as np
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Synthetic smoke test needs TensorFlow and NumPy; no real training was attempted.") from exc
    tf.keras.utils.set_random_seed(123)
    selected_device, _ = _set_device(tf, device)
    if model_name == "cnn":
        from src.models.cnn import build_cnn
        model = build_cnn(2, input_shape=(32, 32, 3), dropout=0.0)
    else:
        from src.models.mobilenetv2 import build_mobilenetv2
        model = build_mobilenetv2(2, input_shape=(32, 32, 3), dropout=0.0,
                                  weights=None, freeze_backbone=True)
    model.compile(optimizer="adam", loss="categorical_crossentropy")
    with tf.device(selected_device):
        values = np.zeros((2, 32, 32, 3), dtype=np.float32)
        targets = np.eye(2, dtype=np.float32)
        model.train_on_batch(values, targets)
    print("Synthetic smoke step passed; no files/metrics saved. This is not a real dataset training result.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train one local model using the shared PlantVillage manifest.")
    parser.add_argument("--model", required=True, choices=("cnn", "mobilenetv2"))
    parser.add_argument("--config")
    parser.add_argument("--dataset-root")
    parser.add_argument("--manifest")
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--resume", help="Continue from a checksummed checkpoint matching the approved manifest and model metadata")
    parser.add_argument("--allow-weight-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--preliminary-experiment", action="store_true",
                        help="Exploratory train/validation-only mode; does not approve or bypass canonical release gate")
    parser.add_argument("--uncertain-audit",
                        help="Exhaustive audit bundle recomputed from a compatible deep cache")
    parser.add_argument("--preliminary-smoke", action="store_true",
                        help="Real data smoke: one train batch and one validation batch for one epoch")
    args = parser.parse_args(argv)
    try:
        return run_training(args)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
