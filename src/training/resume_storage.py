"""Immutable generation storage; this is not yet an exact-resume implementation."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import uuid
from pathlib import Path


def fingerprint(value):
    """Hash canonical UTF-8 JSON; list order remains significant."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_training_metadata(*, model_architecture, config, validation, seed,
                            tensorflow_version, keras_version):
    """Build portable identity fields from a previously validated manifest."""
    required = ("dataset_fingerprint", "manifest_hash", "class_names", "class_to_index")
    if not isinstance(validation, dict) or any(key not in validation for key in required):
        raise ValueError("CHECKPOINT_VALIDATION_METADATA_MISSING")
    names, mapping = validation["class_names"], validation["class_to_index"]
    if (not isinstance(names, list) or not names or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names) or mapping != {name: i for i, name in enumerate(names)}):
        raise ValueError("CHECKPOINT_CLASS_MAPPING_INVALID")
    if not isinstance(config, dict) or "preprocessing" not in config or "input_shape" not in config:
        raise ValueError("CHECKPOINT_CONFIG_INVALID")
    portable = {key: value for key, value in config.items()
                if key not in {"dataset_root", "manifest", "output_dir"}}
    return {"model_architecture": model_architecture, "training_config": portable,
            "config_fingerprint": fingerprint(portable),
            "dataset_fingerprint": validation["dataset_fingerprint"],
            "split_fingerprint": validation["manifest_hash"],
            "class_mapping_fingerprint": fingerprint({"class_names": names, "class_to_index": mapping}),
            "preprocessing_fingerprint": fingerprint({"preprocessing": config["preprocessing"], "input_shape": config["input_shape"]}),
            "seed": seed, "tensorflow_version": tensorflow_version, "keras_version": keras_version}


def epoch_sample_seed(seed, epoch, relative_path):
    """Create a deterministic TensorFlow stateless seed for one sample and epoch."""
    if type(seed) is not int or type(epoch) is not int or epoch < 0 or not isinstance(relative_path, str) or not relative_path:
        raise ValueError("DATA_ORDER_SEED_INVALID")
    digest = bytes.fromhex(fingerprint([seed, epoch, relative_path]))
    return tuple(int.from_bytes(digest[i:i + 4], "big") & 0x7fffffff for i in (0, 4))


def deterministic_epoch_order(paths, *, seed, epoch):
    """Return a reproducible permutation independent of the input enumeration order."""
    paths = list(paths)
    if any(not isinstance(path, str) or not path for path in paths) or len(set(paths)) != len(paths):
        raise ValueError("DATA_ORDER_PATHS_INVALID")
    return sorted(paths, key=lambda path: (epoch_sample_seed(seed, epoch, path), path))


def validate_history(history, *, completed_epoch):
    """Require zero-based epochs 0 through completed_epoch - 1 exactly."""
    if type(completed_epoch) is not int or completed_epoch < 0 or not isinstance(history, list):
        raise ValueError("CHECKPOINT_HISTORY_MISMATCH")
    if len(history) != completed_epoch:
        raise ValueError("CHECKPOINT_HISTORY_MISMATCH")
    for epoch, row in enumerate(history):
        if not isinstance(row, dict) or type(row.get("epoch")) is not int or row["epoch"] != epoch:
            raise ValueError("CHECKPOINT_HISTORY_MISMATCH")


def encode_callback_weights(weights):
    """Serialize numeric callback weights; these can be large for real models."""
    import numpy as np
    result = []
    for weight in weights:
        array = np.asarray(weight)
        if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
            raise ValueError("CALLBACK_WEIGHT_INVALID")
        result.append({"dtype": array.dtype.str, "shape": list(array.shape), "values": array.tolist()})
    return result


def decode_callback_weights(payload):
    import numpy as np
    if not isinstance(payload, list):
        raise ValueError("CALLBACK_WEIGHT_INVALID")
    result = []
    try:
        for item in payload:
            dtype = np.dtype(item["dtype"])
            if dtype.kind not in "biuf":
                raise ValueError("CALLBACK_WEIGHT_INVALID")
            array = np.asarray(item["values"], dtype=dtype)
            if list(array.shape) != item["shape"] or not np.isfinite(array).all():
                raise ValueError("CALLBACK_WEIGHT_INVALID")
            result.append(array)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("CALLBACK_WEIGHT_INVALID") from exc
    return result


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def commit_generation(root, model_file, metadata):
    """Publish a new directory only after both artifacts have been flushed.

    An interrupted write can leave a private staging directory; callers must not
    use one as a resume source. Existing generations are never overwritten.
    """
    if type(metadata.get("completed_epoch")) is not int or metadata["completed_epoch"] < 0:
        raise ValueError("CHECKPOINT_EPOCH_INVALID")
    if "history" in metadata:
        validate_history(metadata["history"], completed_epoch=metadata["completed_epoch"])
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ident = uuid.uuid4().hex
    stage = root / (".staging-" + ident)
    destination = root / ("generation-" + ident)
    stage.mkdir()
    try:
        model = stage / "last.keras"
        with Path(model_file).open("rb") as src, model.open("xb") as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        payload = dict(metadata, schema_version=2, checkpoint_type="last", checkpoint_sha256=_sha256(model))
        with (stage / "metadata.json").open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        with (stage / "metadata.sha256").open("x", encoding="ascii") as stream:
            stream.write(_sha256(stage / "metadata.json") + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if _sha256(model) != payload["checkpoint_sha256"]:
            raise ValueError("CHECKPOINT_SHA256_MISMATCH")
        stage.rename(destination)
        return destination
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def commit_keras_model(root, model, metadata):
    """Save a Keras model before publishing an immutable generation."""
    optimizer = getattr(model, "optimizer", None)
    if optimizer is None or not getattr(optimizer, "built", False):
        raise ValueError("CHECKPOINT_OPTIMIZER_NOT_READY")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".model-staging-", dir=root) as temp:
        model_file = Path(temp) / "last.keras"
        model.save(model_file)
        import numpy as np
        import tensorflow as tf
        restored = tf.keras.models.load_model(model_file)
        if len(model.weights) != len(restored.weights) or any(
            not np.array_equal(a.numpy(), b.numpy())
            for a, b in zip(model.weights, restored.weights)
        ):
            raise ValueError("CHECKPOINT_MODEL_RESTORE_MISMATCH")
        restored_optimizer = getattr(restored, "optimizer", None)
        if restored_optimizer is None or len(optimizer.variables) != len(restored_optimizer.variables):
            raise ValueError("CHECKPOINT_OPTIMIZER_RESTORE_MISMATCH")
        if any(not np.array_equal(a.numpy(), b.numpy())
               for a, b in zip(optimizer.variables, restored_optimizer.variables)):
            raise ValueError("CHECKPOINT_OPTIMIZER_RESTORE_MISMATCH")
        return commit_generation(root, model_file, metadata)


def verify_generation(generation, *, expected=None):
    generation = Path(generation)
    if not generation.name.startswith("generation-") or not all((generation / name).is_file() for name in ("last.keras", "metadata.json", "metadata.sha256")):
        raise ValueError("CHECKPOINT_INCOMPLETE")
    try:
        expected_metadata_sha = (generation / "metadata.sha256").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError) as exc:
        raise ValueError("CHECKPOINT_METADATA_INVALID") from exc
    if expected_metadata_sha != _sha256(generation / "metadata.json"):
        raise ValueError("CHECKPOINT_METADATA_SHA256_MISMATCH")
    try:
        metadata = json.loads((generation / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("CHECKPOINT_METADATA_INVALID") from exc
    if not isinstance(metadata, dict):
        raise ValueError("CHECKPOINT_METADATA_INVALID")
    if metadata.get("schema_version") != 2 or metadata.get("checkpoint_type") != "last":
        raise ValueError("CHECKPOINT_SCHEMA_INVALID")
    if type(metadata.get("completed_epoch")) is not int or metadata["completed_epoch"] < 0:
        raise ValueError("CHECKPOINT_EPOCH_INVALID")
    if "history" in metadata:
        validate_history(metadata["history"], completed_epoch=metadata["completed_epoch"])
    if metadata.get("checkpoint_sha256") != _sha256(generation / "last.keras"):
        raise ValueError("CHECKPOINT_SHA256_MISMATCH")
    if expected is not None:
        if not isinstance(expected, dict) or not expected:
            raise ValueError("CHECKPOINT_EXPECTATIONS_INVALID")
        for name, value in expected.items():
            if name not in metadata or metadata[name] != value:
                raise ValueError(f"CHECKPOINT_COMPATIBILITY_MISMATCH: {name}")
    return metadata


def verify_exact_metadata(generation, *, expected):
    """Validate a prospective exact checkpoint; this does not enable resume."""
    metadata = verify_generation(generation)
    required = ("model_architecture", "optimizer_iterations", "learning_rate", "history", "training_config",
                "config_fingerprint", "dataset_fingerprint", "split_fingerprint",
                "class_mapping_fingerprint", "preprocessing_fingerprint", "seed",
                "callback_state", "data_order_state", "dropout_rng", "tensorflow_version", "keras_version")
    missing = [name for name in required if name not in metadata or metadata[name] is None]
    if missing:
        raise ValueError(f"EXACT_RESUME_METADATA_INCOMPLETE: {', '.join(missing)}")
    iterations = metadata["optimizer_iterations"]
    learning_rate = metadata["learning_rate"]
    if type(iterations) is not int or iterations < 0:
        raise ValueError("CHECKPOINT_OPTIMIZER_ITERATIONS_INVALID")
    if type(learning_rate) not in (float, int) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("CHECKPOINT_LEARNING_RATE_INVALID")
    for field in ("config_fingerprint", "dataset_fingerprint", "split_fingerprint",
                  "class_mapping_fingerprint", "preprocessing_fingerprint"):
        value = metadata[field]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"CHECKPOINT_FINGERPRINT_INVALID: {field}")
    if (type(metadata["seed"]) is not int or not isinstance(metadata["callback_state"], dict)
            or not isinstance(metadata["data_order_state"], dict) or not isinstance(metadata["dropout_rng"], dict)
            or not isinstance(metadata["training_config"], dict)):
        raise ValueError("CHECKPOINT_STATE_INVALID")
    if fingerprint(metadata["training_config"]) != metadata["config_fingerprint"]:
        raise ValueError("CHECKPOINT_CONFIG_FINGERPRINT_MISMATCH")
    expected_fields = {"config_fingerprint", "dataset_fingerprint", "split_fingerprint",
                       "class_mapping_fingerprint", "preprocessing_fingerprint",
                       "tensorflow_version", "keras_version", "model_architecture", "seed"}
    if not isinstance(expected, dict) or not expected_fields.issubset(expected):
        raise ValueError("CHECKPOINT_EXPECTATIONS_INVALID")
    validate_history(metadata["history"], completed_epoch=metadata["completed_epoch"])
    for name, value in expected.items():
        if name not in metadata or metadata[name] != value:
            raise ValueError(f"CHECKPOINT_COMPATIBILITY_MISMATCH: {name}")
    return metadata
