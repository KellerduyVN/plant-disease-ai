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
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.data.contract import validate_manifest
from src.data.preprocessing import IMAGE_SIZE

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


def _read_verified_manifest(manifest_path, dataset_root):
    validation = validate_manifest(manifest_path, dataset_root, verify_files=True,
                                    verify_hashes=True, logger=print)
    contract_path = Path(manifest_path).parent / "dataset_contract.json"
    if not contract_path.is_file():
        raise FileNotFoundError(f"Shared dataset contract is missing beside manifest: {contract_path}")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("release_status", "READY") != "READY":
        raise ValueError("Shared dataset contract is not released for training; review quarantine/warnings first.")
    audit_digest = contract.get("quarantine_audit_sha256")
    if audit_digest:
        audit_path = contract_path.parent / "quarantine_audit.json"
        if not audit_path.is_file() or _sha256_file(audit_path) != audit_digest:
            raise ValueError("Quarantine audit is missing or its SHA-256 differs from the dataset contract.")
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
    return validation


def _datasets(tf, rows, class_count, config, seed, batch_size):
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
            image = tf.image.resize(image, config["input_shape"], antialias=True)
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

    return make("train", True), make("validation", False), make("test", False)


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


def run_training(args):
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
        return run_synthetic_smoke(model_name, args.device)

    validation = _read_verified_manifest(manifest_path, dataset_root)
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is not installed. No training was started.") from exc
    device, gpus = _set_device(tf, args.device)
    seed = int(args.seed if args.seed is not None else config["seed"])
    tf.keras.utils.set_random_seed(seed)
    training = config["training"]
    batch_size = int(args.batch_size or training["batch_size"])
    epochs = int(args.epochs or training["epochs"])
    if batch_size < 1 or epochs < 1:
        raise ValueError("epochs and batch size must be positive")
    weights = config.get("weights")
    if (model_name == "mobilenetv2" and not args.resume and weights == "imagenet"
            and not _cached_mobilenet_weights() and not args.allow_weight_download):
        raise RuntimeError("ImageNet weights are not cached. Review network/download implications, then use --allow-weight-download explicitly.")

    run_id = args.run_id or f"{model_name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    base_output = Path(args.output_dir or config.get("output_dir") or ROOT / "artifacts" / "runs")
    run_dir = (base_output / run_id).resolve()
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite run artifacts: {run_dir}")
    run_dir.mkdir(parents=True)
    train_ds, validation_ds, test_ds = _datasets(
        tf, validation["rows"], len(validation["class_names"]), config, seed, batch_size)

    if args.resume:
        checkpoint = Path(args.resume).resolve()
        if not checkpoint.is_file() or checkpoint.suffix != ".keras":
            raise ValueError("--resume must point to an existing .keras checkpoint")
        model = tf.keras.models.load_model(checkpoint)
        previous_history = checkpoint.parent / "training_history.csv"
        start_epoch = 0
        if previous_history.is_file():
            with previous_history.open("r", newline="", encoding="utf-8") as stream:
                completed = [int(row["epoch"]) for row in csv.DictReader(stream) if row.get("epoch", "").isdigit()]
            if completed:
                start_epoch = max(completed) + 1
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
    checkpoint_path = run_dir / "best.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint_path), monitor="val_accuracy",
                                           save_best_only=True, mode="max"),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(training.get("patience", 5)),
                                         restore_best_weights=True),
        tf.keras.callbacks.CSVLogger(str(run_dir / "training_history.csv"), append=True),
    ]
    with tf.device(device):
        model.fit(train_ds, validation_data=validation_ds, initial_epoch=start_epoch,
                  epochs=start_epoch + epochs,
                  callbacks=callbacks, verbose=1)
        if model_name == "mobilenetv2" and int(training.get("fine_tune_epochs", 0)) > 0 and not args.resume:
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
            model.fit(train_ds, validation_data=validation_ds, initial_epoch=fine_start,
                      epochs=fine_start + int(training["fine_tune_epochs"]), callbacks=callbacks, verbose=1)
        test_values = model.evaluate(test_ds, return_dict=True, verbose=1)
        classification_values = _evaluate_classification(model, test_ds, validation["class_names"])
        final_model = run_dir / f"{model_name}.keras"
        model.save(final_model)

    model_version = f"{model_name}-{run_id}"
    gpu_details = []
    for item in gpus:
        details = tf.config.experimental.get_device_details(item)
        gpu_details.append({"logical_name": item.name,
                            "details": {key: str(value) for key, value in details.items()}})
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
    }
    (run_dir / "class_names.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps({"test": test_values,
        "test_classification": classification_values}, indent=2, ensure_ascii=False), encoding="utf-8")
    checksum = _sha256_file(final_model)
    (run_dir / "SHA256SUMS.txt").write_text(f"{checksum}  {final_model.name}\n", encoding="utf-8")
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
    parser.add_argument("--resume")
    parser.add_argument("--allow-weight-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    try:
        return run_training(args)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
