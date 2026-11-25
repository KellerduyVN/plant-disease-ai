import json
import os
import subprocess
import sys

import pytest

from src.training import resume_storage


def test_generation_roundtrip_and_reject_corruption(tmp_path):
    source = tmp_path / "model.keras"
    source.write_bytes(b"synthetic checkpoint")
    root = tmp_path / "checkpoints"
    generation = resume_storage.commit_generation(root, source, {"completed_epoch": 1})
    assert resume_storage.verify_generation(generation)["completed_epoch"] == 1
    (generation / "last.keras").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="CHECKPOINT_SHA256_MISMATCH"):
        resume_storage.verify_generation(generation)


def test_incomplete_generation_is_not_committed(tmp_path):
    incomplete = tmp_path / "generation-incomplete"
    incomplete.mkdir()
    (incomplete / "metadata.json").write_text(json.dumps({"schema_version": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="CHECKPOINT_INCOMPLETE"):
        resume_storage.verify_generation(incomplete)


def test_interrupted_copy_preserves_previous_generation(tmp_path, monkeypatch):
    source = tmp_path / "source.keras"
    source.write_bytes(b"previous model")
    root = tmp_path / "runs"
    previous = resume_storage.commit_generation(root, source, {"completed_epoch": 1})

    def interrupted(src, dst):
        dst.write(b"partial")
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(resume_storage.shutil, "copyfileobj", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        resume_storage.commit_generation(root, source, {"completed_epoch": 2})
    assert resume_storage.verify_generation(previous)["completed_epoch"] == 1
    assert list(root.iterdir()) == [previous]


def test_process_exit_during_write_preserves_previous_generation(tmp_path):
    source = tmp_path / "source.keras"
    source.write_bytes(b"previous model")
    root = tmp_path / "runs"
    previous = resume_storage.commit_generation(root, source, {"completed_epoch": 1})
    script = '''
import os, sys
from src.training import resume_storage
def crash(src, dst):
    dst.write(b"partial")
    dst.flush()
    os._exit(91)
resume_storage.shutil.copyfileobj = crash
resume_storage.commit_generation(sys.argv[1], sys.argv[2], {"completed_epoch": 2})
'''
    process = subprocess.run([sys.executable, "-c", script, str(root), str(source)], timeout=30)
    assert process.returncode == 91
    assert resume_storage.verify_generation(previous)["completed_epoch"] == 1
    staging = [path for path in root.iterdir() if path.name.startswith(".staging-")]
    assert len(staging) == 1
    with pytest.raises(ValueError, match="CHECKPOINT_INCOMPLETE"):
        resume_storage.verify_generation(staging[0])


def test_concurrent_writers_publish_distinct_generations(tmp_path):
    source = tmp_path / "source.keras"
    source.write_bytes(b"synthetic model")
    root = tmp_path / "runs"
    script = '''
import sys
from src.training.resume_storage import commit_generation
commit_generation(sys.argv[1], sys.argv[2], {"completed_epoch": 1})
'''
    processes = [subprocess.Popen([sys.executable, "-c", script, str(root), str(source)])
                 for _ in range(2)]
    assert [process.wait(timeout=30) for process in processes] == [0, 0]
    generations = list(root.glob("generation-*"))
    assert len(generations) == 2
    assert all(resume_storage.verify_generation(path)["completed_epoch"] == 1
               for path in generations)


def test_best_checkpoint_path_cannot_be_verified_as_generation(tmp_path):
    best = tmp_path / "best_model.keras"
    best.write_bytes(b"model selection")
    with pytest.raises(ValueError, match="CHECKPOINT_INCOMPLETE"):
        resume_storage.verify_generation(best)


@pytest.mark.parametrize("value", [None, -1, True, "2"])
def test_generation_rejects_invalid_completed_epoch(tmp_path, value):
    source = tmp_path / "model.keras"
    source.write_bytes(b"model")
    with pytest.raises(ValueError, match="CHECKPOINT_EPOCH_INVALID"):
        resume_storage.commit_generation(tmp_path / "runs", source, {"completed_epoch": value})


def test_invalid_metadata_schema_is_rejected(tmp_path):
    source = tmp_path / "model.keras"
    source.write_bytes(b"model")
    generation = resume_storage.commit_generation(tmp_path / "runs", source, {"completed_epoch": 1})
    metadata = json.loads((generation / "metadata.json").read_text(encoding="utf-8"))
    metadata["schema_version"] = 999
    (generation / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="CHECKPOINT_METADATA_SHA256_MISMATCH"):
        resume_storage.verify_generation(generation)


def test_non_object_metadata_is_rejected_even_with_matching_digest(tmp_path):
    import hashlib
    source = tmp_path / "model.keras"
    source.write_bytes(b"model")
    generation = resume_storage.commit_generation(tmp_path / "runs", source, {"completed_epoch": 1})
    data = b"[]"
    (generation / "metadata.json").write_bytes(data)
    (generation / "metadata.sha256").write_text(hashlib.sha256(data).hexdigest(), encoding="ascii")
    with pytest.raises(ValueError, match="CHECKPOINT_METADATA_INVALID"):
        resume_storage.verify_generation(generation)


@pytest.mark.parametrize("field", ["config_fingerprint", "dataset_fingerprint", "split_fingerprint", "class_mapping_fingerprint", "preprocessing_fingerprint"])
def test_generation_rejects_expected_fingerprint_mismatch(tmp_path, field):
    source = tmp_path / "model.keras"
    source.write_bytes(b"model")
    metadata = {"completed_epoch": 1, field: "a" * 64}
    generation = resume_storage.commit_generation(tmp_path / "runs", source, metadata)
    with pytest.raises(ValueError, match="CHECKPOINT_COMPATIBILITY_MISMATCH"):
        resume_storage.verify_generation(generation, expected={field: "b" * 64})


def test_fingerprint_is_stable_for_mapping_order_and_sensitive_to_values():
    a = {"model": "cnn", "training": {"seed": 42, "batch_size": 32}}
    b = {"training": {"batch_size": 32, "seed": 42}, "model": "cnn"}
    assert resume_storage.fingerprint(a) == resume_storage.fingerprint(b)
    b["training"]["seed"] = 43
    assert resume_storage.fingerprint(a) != resume_storage.fingerprint(b)


def test_fingerprint_rejects_nonfinite_numbers():
    with pytest.raises(ValueError):
        resume_storage.fingerprint({"learning_rate": float("nan")})


def test_training_metadata_is_portable_and_rejects_inconsistent_mapping():
    config = {"preprocessing": "cnn_0_1", "input_shape": [224, 224, 3], "dataset_root": "C:/local"}
    validation = {"dataset_fingerprint": "a" * 64, "manifest_hash": "b" * 64,
                  "class_names": ["a", "b"], "class_to_index": {"a": 0, "b": 1}}
    def build():
        return resume_storage.build_training_metadata(model_architecture="cnn", config=config,
            validation=validation, seed=42, tensorflow_version="2.21", keras_version="3.15")
    first = build()
    config["dataset_root"] = "/different/machine"
    assert build() == first
    validation["class_to_index"] = {"a": 1, "b": 0}
    with pytest.raises(ValueError, match="CHECKPOINT_CLASS_MAPPING_INVALID"):
        build()
    validation["class_names"] = ["a", "a"]
    validation["class_to_index"] = {"a": 1}
    with pytest.raises(ValueError, match="CHECKPOINT_CLASS_MAPPING_INVALID"):
        build()


def test_epoch_sample_seed_is_stable_and_separates_samples_and_epochs():
    seed = resume_storage.epoch_sample_seed(42, 3, "Apple/image.jpg")
    assert seed == resume_storage.epoch_sample_seed(42, 3, "Apple/image.jpg")
    assert seed != resume_storage.epoch_sample_seed(42, 4, "Apple/image.jpg")
    assert seed != resume_storage.epoch_sample_seed(42, 3, "Apple/other.jpg")
    assert len(seed) == 2 and all(0 <= part < 2**31 for part in seed)


def test_deterministic_epoch_order_is_permutation_and_order_independent():
    paths = [f"class/image-{i}.jpg" for i in range(40)]
    order = resume_storage.deterministic_epoch_order(paths, seed=42, epoch=3)
    assert set(order) == set(paths)
    assert order == resume_storage.deterministic_epoch_order(list(reversed(paths)), seed=42, epoch=3)
    assert order != resume_storage.deterministic_epoch_order(paths, seed=42, epoch=4)
    with pytest.raises(ValueError, match="DATA_ORDER_PATHS_INVALID"):
        resume_storage.deterministic_epoch_order([paths[0], paths[0]], seed=42, epoch=3)


def test_stateless_augmentation_repeats_for_same_sample_epoch():
    tf = pytest.importorskip("tensorflow")
    import numpy as np
    from src.training.resume_augmentation import augment_image
    image = tf.reshape(tf.linspace(0.0, 1.0, 48), (4, 4, 3))
    seed = resume_storage.epoch_sample_seed(42, 3, "class/image.jpg")
    a = augment_image(image, seed, "cnn_0_1").numpy()
    b = augment_image(image, seed, "cnn_0_1").numpy()
    np.testing.assert_array_equal(a, b)
    assert a.min() >= 0 and a.max() <= 1
    with pytest.raises(ValueError, match="PREPROCESSING_UNSUPPORTED"):
        augment_image(image, seed, "unknown")


def test_train_epoch_dataset_is_reproducible_and_rejects_test_rows(tmp_path):
    tf = pytest.importorskip("tensorflow")
    import numpy as np
    from PIL import Image
    from src.training.resume_augmentation import build_train_epoch
    rows = []
    for index in range(3):
        path = tmp_path / f"{index}.png"
        Image.fromarray(np.full((8, 8, 3), index * 50, dtype=np.uint8)).save(path)
        rows.append({"path": f"class/{index}.png", "resolved_path": path,
                     "class_index": index % 2, "split": "train"})
    def build():
        return build_train_epoch(rows, epoch=2, seed=42, batch_size=2,
                                 class_count=2, input_shape=(8, 8, 3), preprocessing="cnn_0_1")
    first = [(x.numpy(), y.numpy()) for x, y in build()]
    second = [(x.numpy(), y.numpy()) for x, y in build()]
    for (x1, y1), (x2, y2) in zip(first, second, strict=True):
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(y1, y2)
    with pytest.raises(ValueError, match="EXACT_EPOCH_TRAIN_ONLY"):
        build_train_epoch([dict(rows[0], split="test")], epoch=2, seed=42, batch_size=2,
                          class_count=2, input_shape=(8, 8, 3), preprocessing="cnn_0_1")


def test_train_epoch_dataset_repeats_across_processes(tmp_path):
    pytest.importorskip("tensorflow")
    import numpy as np
    from PIL import Image
    for index in range(3):
        Image.fromarray(np.full((8, 8, 3), index * 70, dtype=np.uint8)).save(tmp_path / f"{index}.png")
    script = '''
import hashlib, sys
from pathlib import Path
from src.training.resume_augmentation import build_train_epoch
root = Path(sys.argv[1])
rows = [{"path": f"class/{i}.png", "resolved_path": root / f"{i}.png", "class_index": i % 2, "split": "train"} for i in range(3)]
ds = build_train_epoch(rows, epoch=2, seed=42, batch_size=2, class_count=2, input_shape=(8,8,3), preprocessing="cnn_0_1")
h = hashlib.sha256()
for x, y in ds:
    h.update(x.numpy().tobytes()); h.update(y.numpy().tobytes())
print(h.hexdigest())
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3", TF_ENABLE_ONEDNN_OPTS="0")
    outputs = [subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, env=env,
                              capture_output=True, text=True, timeout=60).stdout.strip() for _ in range(2)]
    assert outputs[0] == outputs[1] and len(outputs[0]) == 64


@pytest.mark.parametrize("epochs", [[0, 2], [0, 1, 1], [1, 2], [0]])
def test_history_requires_exact_contiguous_epoch_lineage(epochs):
    with pytest.raises(ValueError, match="CHECKPOINT_HISTORY_MISMATCH"):
        resume_storage.validate_history([{"epoch": epoch} for epoch in epochs], completed_epoch=2)


def test_history_accepts_exact_completed_epochs():
    resume_storage.validate_history([{"epoch": 0}, {"epoch": 1}], completed_epoch=2)


def test_generation_rejects_history_inconsistent_with_epoch(tmp_path):
    source = tmp_path / "model.keras"
    source.write_bytes(b"model")
    with pytest.raises(ValueError, match="CHECKPOINT_HISTORY_MISMATCH"):
        resume_storage.commit_generation(tmp_path / "runs", source,
                                         {"completed_epoch": 2, "history": [{"epoch": 0}]})


def test_exact_resume_metadata_rejects_incomplete_legacy_generation(tmp_path):
    source = tmp_path / "model.keras"
    source.write_bytes(b"model")
    generation = resume_storage.commit_generation(tmp_path / "runs", source, {"completed_epoch": 1})
    with pytest.raises(ValueError, match="EXACT_RESUME_METADATA_INCOMPLETE"):
        resume_storage.verify_exact_metadata(generation, expected={})


def test_early_stopping_best_weights_are_not_json_state():
    tf = pytest.importorskip("tensorflow")
    import numpy as np
    callback = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                               restore_best_weights=True)
    callback.on_train_begin()
    callback.best_weights = [np.zeros((2, 2), dtype="float32")]
    with pytest.raises(TypeError):
        json.dumps(callback.best_weights, allow_nan=False)


def test_encode_decode_callback_weights_preserves_shape_dtype_and_values():
    import numpy as np
    original = [np.arange(6, dtype="float32").reshape(2, 3), np.array([7], dtype="int32")]
    encoded = resume_storage.encode_callback_weights(original)
    decoded = resume_storage.decode_callback_weights(json.loads(json.dumps(encoded)))
    for a, b in zip(original, decoded, strict=True):
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        np.testing.assert_array_equal(a, b)


def test_decode_callback_weights_rejects_wrong_shape():
    with pytest.raises(ValueError, match="CALLBACK_WEIGHT_INVALID"):
        resume_storage.decode_callback_weights([{"dtype": "float32", "shape": [3], "values": [1, 2]}])


def test_restorable_early_stopping_restores_after_train_begin():
    tf = pytest.importorskip("tensorflow")
    import numpy as np
    from src.training.resume_callbacks import RestorableEarlyStopping
    original = RestorableEarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    original.on_train_begin()
    original.best = 0.25
    original.wait = 2
    original.best_epoch = 4
    original.best_weights = [np.arange(4, dtype="float32")]
    state = json.loads(json.dumps(original.snapshot()))
    restored = RestorableEarlyStopping(monitor="val_loss", patience=3,
                                      restore_best_weights=True, resume_state=state)
    restored.on_train_begin()
    assert (restored.best, restored.wait, restored.best_epoch) == (0.25, 2, 4)
    np.testing.assert_array_equal(restored.best_weights[0], original.best_weights[0])


def test_epoch_callback_commits_model_history_and_callback_state(tmp_path):
    tf = pytest.importorskip("tensorflow")
    import numpy as np
    from src.training.resume_callbacks import (RestorableEarlyStopping, LastGenerationCheckpoint,
                                               load_experimental_generation)
    model = tf.keras.Sequential([tf.keras.Input((2,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.train_on_batch(np.ones((1, 2), dtype="float32"), np.ones((1, 1), dtype="float32"))
    early = RestorableEarlyStopping(monitor="val_loss", mode="min", patience=2)
    early.set_model(model)
    early.on_train_begin()
    early.on_epoch_end(0, {"val_loss": 0.5})
    callback = LastGenerationCheckpoint(tmp_path / "runs", metadata={"lineage": "fixture"}, early_stopping=early)
    callback.set_model(model)
    callback.on_epoch_end(0, {"loss": 0.7, "val_loss": 0.5})
    metadata = resume_storage.verify_generation(callback.last_generation)
    assert metadata["completed_epoch"] == 1
    assert metadata["history"][0]["val_loss"] == 0.5
    assert metadata["callback_state"]["early_stopping"]["best"] == 0.5
    assert metadata["optimizer_iterations"] == 1
    restored, resumed_early, loaded = load_experimental_generation(
        str(callback.last_generation), expected={"lineage": "fixture"},
        early_stopping_config={"monitor": "val_loss", "mode": "min", "patience": 2})
    resumed_early.on_train_begin()
    assert resumed_early.best == 0.5
    assert int(restored.optimizer.iterations.numpy()) == 1
    assert loaded["history"] == metadata["history"]


def test_experimental_loader_rejects_optimizer_iteration_mismatch(tmp_path):
    tf = pytest.importorskip("tensorflow")
    import numpy as np
    from src.training.resume_callbacks import load_experimental_generation
    model = tf.keras.Sequential([tf.keras.Input((2,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.train_on_batch(np.ones((1, 2), dtype="float32"), np.ones((1, 1), dtype="float32"))
    metadata = {"completed_epoch": 1, "history": [{"epoch": 0}], "lineage": "fixture",
                "optimizer_iterations": 999, "learning_rate": 0.001, "dropout_rng": {},
                "callback_state": {}, "data_order_state": {"algorithm": "sha256-epoch-path-v1", "next_epoch": 1}}
    generation = resume_storage.commit_keras_model(tmp_path / "runs", model, metadata)
    with pytest.raises(ValueError, match="CHECKPOINT_OPTIMIZER_ITERATIONS_MISMATCH"):
        load_experimental_generation(generation, expected={"lineage": "fixture"},
                                     early_stopping_config={"monitor": "val_loss"})


def test_epoch_callback_generation_loads_in_new_process(tmp_path):
    pytest.importorskip("tensorflow")
    script = '''
import json, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from src.training.resume_callbacks import (RestorableEarlyStopping, LastGenerationCheckpoint,
                                           load_experimental_generation)
root, action = Path(sys.argv[1]), sys.argv[2]
config = {"monitor": "val_loss", "mode": "min", "patience": 2}
if action == "write":
    tf.keras.utils.set_random_seed(41)
    m = tf.keras.Sequential([tf.keras.Input((2,)), tf.keras.layers.Dropout(.2, seed=17), tf.keras.layers.Dense(1)], name="fixture")
    m.compile(optimizer="adam", loss="mse")
    m.train_on_batch(np.ones((1,2), dtype="float32"), np.ones((1,1), dtype="float32"))
    early = RestorableEarlyStopping(**config); early.set_model(m); early.on_train_begin()
    early.on_epoch_end(0, {"val_loss": .5})
    checkpoint = LastGenerationCheckpoint(root / "runs", metadata={"lineage": "fixture"}, early_stopping=early)
    checkpoint.set_model(m); checkpoint.on_epoch_end(0, {"loss": .7, "val_loss": .5})
    (root / "path.txt").write_text(str(checkpoint.last_generation))
    (root / "expected.json").write_text(json.dumps(m(tf.ones((1,2)), training=True).numpy().tolist()))
else:
    path = Path((root / "path.txt").read_text())
    m, early, meta = load_experimental_generation(path, expected={"lineage": "fixture"}, early_stopping_config=config)
    early.on_train_begin()
    assert meta["completed_epoch"] == 1 and early.best == .5 and int(m.optimizer.iterations.numpy()) == 1
    np.testing.assert_allclose(m(tf.ones((1,2)), training=True).numpy(), json.loads((root / "expected.json").read_text()), rtol=1e-6, atol=1e-7)
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3")
    for action in ("write", "read"):
        subprocess.run([sys.executable, "-c", script, str(tmp_path), action], check=True,
                       env=env, capture_output=True, text=True, timeout=60)


def test_experimental_resume_with_dropout_and_epoch_order_matches_continuous(tmp_path):
    pytest.importorskip("tensorflow")
    script = '''
import json, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from src.training.resume_callbacks import RestorableEarlyStopping, LastGenerationCheckpoint, load_experimental_generation
from src.training.resume_storage import deterministic_epoch_order
root, mode = Path(sys.argv[1]), sys.argv[2]
tf.keras.utils.set_random_seed(123)
tf.config.experimental.enable_op_determinism()
config = {"monitor": "val_loss", "mode": "min", "patience": 10}
if mode == "resume":
    path = Path((root / "path.txt").read_text())
    m, early, meta = load_experimental_generation(path, expected={"lineage": "fixture"}, early_stopping_config=config)
    history, start, end = meta["history"], 2, 4
else:
    m = tf.keras.Sequential([tf.keras.Input((2,)), tf.keras.layers.Dropout(.2, seed=17), tf.keras.layers.Dense(1)], name="fixture")
    m.compile(optimizer=tf.keras.optimizers.Adam(.001), loss="mse")
    early, history, start, end = RestorableEarlyStopping(**config), [], 0, (4 if mode == "full" else 2)
early.set_model(m); early.on_train_begin()
cb = LastGenerationCheckpoint(root / ("runs-" + mode), metadata={"lineage": "fixture"}, early_stopping=early, history=history)
cb.set_model(m)
for epoch in range(start, end):
    order = deterministic_epoch_order(["a", "b"], seed=42, epoch=epoch)
    losses = []
    for key in order:
        x = np.array([[1., 2.]] if key == "a" else [[2., 1.]], dtype="float32")
        m.reset_metrics(); losses.append(float(m.train_on_batch(x, np.array([[1.]], dtype="float32"))))
    logs = {"loss": sum(losses) / len(losses), "val_loss": 1.0 - epoch * .1}
    early.on_epoch_end(epoch, logs); cb.on_epoch_end(epoch, logs)
if mode == "partial":
    (root / "path.txt").write_text(str(cb.last_generation))
else:
    result = {"weights": [v.numpy().tolist() for v in m.weights], "optimizer": [v.numpy().tolist() for v in m.optimizer.variables], "history": cb.history, "callback": early.snapshot()}
    (root / (mode + ".json")).write_text(json.dumps(result))
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3", TF_ENABLE_ONEDNN_OPTS="0")
    for action in ("full", "partial", "resume"):
        subprocess.run([sys.executable, "-c", script, str(tmp_path), action], check=True,
                       env=env, capture_output=True, text=True, timeout=60)
    import numpy as np
    full = json.loads((tmp_path / "full.json").read_text())
    resumed = json.loads((tmp_path / "resume.json").read_text())
    for key in ("weights", "optimizer"):
        for a, b in zip(full[key], resumed[key], strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
    assert full["callback"] == resumed["callback"]
    for a, b in zip(full["history"], resumed["history"], strict=True):
        assert a["epoch"] == b["epoch"]
        np.testing.assert_allclose([a["loss"], a["val_loss"]], [b["loss"], b["val_loss"]], rtol=1e-6, atol=1e-7)


def test_stateless_image_dataset_checkpoint_restart_equivalence(tmp_path):
    pytest.importorskip("tensorflow")
    import numpy as np
    from PIL import Image
    for index in range(2):
        Image.fromarray(np.full((8, 8, 3), 50 + index * 80, dtype=np.uint8)).save(tmp_path / f"{index}.png")
    script = '''
import json, sys
from pathlib import Path
import tensorflow as tf
from src.training.resume_augmentation import build_train_epoch
from src.training.resume_callbacks import RestorableEarlyStopping, LastGenerationCheckpoint, load_experimental_generation
root, mode = Path(sys.argv[1]), sys.argv[2]
tf.keras.utils.set_random_seed(123); tf.config.experimental.enable_op_determinism()
rows = [{"path": f"class/{i}.png", "resolved_path": root / f"{i}.png", "class_index": i, "split": "train"} for i in range(2)]
config = {"monitor": "val_loss", "mode": "min", "patience": 10}
if mode == "resume":
    model, early, meta = load_experimental_generation(Path((root / "last.txt").read_text()), expected={"lineage": "fixture"}, early_stopping_config=config)
    history, start, end = meta["history"], 1, 2
else:
    model = tf.keras.Sequential([tf.keras.Input((8,8,3)), tf.keras.layers.Flatten(), tf.keras.layers.Dropout(.2, seed=7), tf.keras.layers.Dense(2, activation="softmax")], name="fixture")
    model.compile(optimizer=tf.keras.optimizers.Adam(.001), loss="categorical_crossentropy")
    early, history, start, end = RestorableEarlyStopping(**config), [], 0, (2 if mode == "full" else 1)
early.set_model(model); early.on_train_begin()
cb = LastGenerationCheckpoint(root / ("runs-" + mode), metadata={"lineage": "fixture"}, early_stopping=early, history=history); cb.set_model(model)
for epoch in range(start, end):
    ds = build_train_epoch(rows, epoch=epoch, seed=42, batch_size=1, class_count=2, input_shape=(8,8,3), preprocessing="cnn_0_1")
    losses = []
    for x, y in ds:
        model.reset_metrics(); losses.append(float(model.train_on_batch(x, y)))
    logs = {"loss": sum(losses)/len(losses), "val_loss": 1.0 - epoch * .1}
    early.on_epoch_end(epoch, logs); cb.on_epoch_end(epoch, logs)
if mode == "partial":
    (root / "last.txt").write_text(str(cb.last_generation))
else:
    (root / (mode + ".json")).write_text(json.dumps({"weights": [v.numpy().tolist() for v in model.weights], "optimizer": [v.numpy().tolist() for v in model.optimizer.variables], "history": cb.history, "callback": early.snapshot()}))
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3", TF_ENABLE_ONEDNN_OPTS="0")
    for action in ("full", "partial", "resume"):
        subprocess.run([sys.executable, "-c", script, str(tmp_path), action], check=True,
                       env=env, capture_output=True, text=True, timeout=60)
    full = json.loads((tmp_path / "full.json").read_text())
    resumed = json.loads((tmp_path / "resume.json").read_text())
    for key in ("weights", "optimizer"):
        for a, b in zip(full[key], resumed[key], strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
    assert full["callback"] == resumed["callback"]
    for a, b in zip(full["history"], resumed["history"], strict=True):
        np.testing.assert_allclose([a["loss"], a["val_loss"]], [b["loss"], b["val_loss"]], rtol=1e-6, atol=1e-7)


def test_restored_early_stopping_matches_uninterrupted_decision():
    tf = pytest.importorskip("tensorflow")
    from src.training.resume_callbacks import RestorableEarlyStopping
    def make(state=None):
        callback = RestorableEarlyStopping(monitor="val_loss", mode="min", patience=2,
                                          resume_state=state)
        callback.set_model(tf.keras.Sequential())
        callback.on_train_begin()
        return callback
    continuous, partial = make(), make()
    for epoch, loss in enumerate([0.5, 0.4, 0.45]):
        continuous.on_epoch_end(epoch, {"val_loss": loss})
        partial.on_epoch_end(epoch, {"val_loss": loss})
    resumed = make(json.loads(json.dumps(partial.snapshot())))
    continuous.on_epoch_end(3, {"val_loss": 0.46})
    resumed.on_epoch_end(3, {"val_loss": 0.46})
    assert continuous.model.stop_training is True
    assert resumed.model.stop_training is True
    assert continuous.snapshot() == resumed.snapshot()


def test_restorable_early_stopping_rejects_incompatible_patience():
    pytest.importorskip("tensorflow")
    from src.training.resume_callbacks import RestorableEarlyStopping
    original = RestorableEarlyStopping(monitor="val_loss", mode="min", patience=3)
    original.on_train_begin()
    restored = RestorableEarlyStopping(monitor="val_loss", mode="min", patience=2,
                                      resume_state=original.snapshot())
    with pytest.raises(ValueError, match="CALLBACK_CONFIG_MISMATCH"):
        restored.on_train_begin()


def test_restorable_early_stopping_nonzero_min_delta_after_first_epoch():
    tf = pytest.importorskip("tensorflow")
    from src.training.resume_callbacks import RestorableEarlyStopping
    original = RestorableEarlyStopping(monitor="val_loss", mode="min", patience=3, min_delta=0.1)
    original.set_model(tf.keras.Sequential())
    original.on_train_begin()
    original.on_epoch_end(0, {"val_loss": 1.0})
    resumed = RestorableEarlyStopping(monitor="val_loss", mode="min", patience=3, min_delta=0.1,
                                     resume_state=original.snapshot())
    resumed.set_model(tf.keras.Sequential())
    resumed.on_train_begin()
    resumed.on_epoch_end(1, {"val_loss": 0.95})
    original.on_epoch_end(1, {"val_loss": 0.95})
    assert resumed.wait == original.wait


def test_early_stopping_state_survives_process_restart(tmp_path):
    pytest.importorskip("tensorflow")
    script = '''
import json, sys
from pathlib import Path
import tensorflow as tf
from src.training.resume_callbacks import RestorableEarlyStopping
path, action = Path(sys.argv[1]), sys.argv[2]
state = json.loads(path.read_text()) if action == "read" else None
cb = RestorableEarlyStopping(monitor="val_loss", mode="min", patience=2, resume_state=state)
cb.set_model(tf.keras.Sequential())
cb.on_train_begin()
if action == "write":
    for epoch, loss in enumerate([0.5, 0.4, 0.45]):
        cb.on_epoch_end(epoch, {"val_loss": loss})
    path.write_text(json.dumps(cb.snapshot()))
else:
    cb.on_epoch_end(3, {"val_loss": 0.46})
    assert cb.model.stop_training and cb.stopped_epoch == 3
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3")
    for action in ("write", "read"):
        subprocess.run([sys.executable, "-c", script, str(tmp_path / "state.json"), action],
                       check=True, env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("field,value,error", [
    ("optimizer_iterations", -1, "CHECKPOINT_OPTIMIZER_ITERATIONS_INVALID"),
    ("optimizer_iterations", True, "CHECKPOINT_OPTIMIZER_ITERATIONS_INVALID"),
    ("learning_rate", -0.1, "CHECKPOINT_LEARNING_RATE_INVALID"),
    ("learning_rate", "0.001", "CHECKPOINT_LEARNING_RATE_INVALID"),
])
def test_exact_metadata_rejects_invalid_optimizer_values(tmp_path, field, value, error):
    source = tmp_path / "model.keras"
    source.write_bytes(b"model")
    metadata = {"completed_epoch": 0, "model_architecture": "cnn", "optimizer_iterations": 1,
                "learning_rate": 0.001, "history": [], "seed": 42,
                "callback_state": {}, "data_order_state": {}, "dropout_rng": {}, "training_config": {}, "tensorflow_version": "2.21.0",
                "keras_version": "3.15.1"}
    for key in ("config_fingerprint", "dataset_fingerprint", "split_fingerprint",
                "class_mapping_fingerprint", "preprocessing_fingerprint"):
        metadata[key] = "a" * 64
    metadata[field] = value
    generation = resume_storage.commit_generation(tmp_path / "runs", source, metadata)
    with pytest.raises(ValueError, match=error):
        resume_storage.verify_exact_metadata(generation, expected={})


def test_exact_metadata_rejects_invalid_fingerprint(tmp_path):
    source = tmp_path / "model.keras"
    source.write_bytes(b"model")
    metadata = {"completed_epoch": 0, "model_architecture": "cnn", "optimizer_iterations": 1,
                "learning_rate": 0.001, "history": [], "seed": 42,
                "callback_state": {}, "data_order_state": {}, "dropout_rng": {}, "training_config": {}, "tensorflow_version": "2.21.0",
                "keras_version": "3.15.1"}
    for key in ("config_fingerprint", "dataset_fingerprint", "split_fingerprint",
                "class_mapping_fingerprint", "preprocessing_fingerprint"):
        metadata[key] = "a" * 64
    metadata["config_fingerprint"] = "not-a-sha256"
    generation = resume_storage.commit_generation(tmp_path / "runs", source, metadata)
    with pytest.raises(ValueError, match="CHECKPOINT_FINGERPRINT_INVALID"):
        resume_storage.verify_exact_metadata(generation, expected={})


def test_exact_metadata_rejects_config_digest_not_matching_content(tmp_path):
    source = tmp_path / "model.keras"
    source.write_bytes(b"model")
    metadata = {"completed_epoch": 0, "model_architecture": "cnn", "optimizer_iterations": 1,
                "learning_rate": .001, "history": [], "seed": 42, "callback_state": {},
                "data_order_state": {}, "dropout_rng": {}, "training_config": {"batch_size": 32},
                "tensorflow_version": "2.21.0", "keras_version": "3.15.1"}
    for key in ("config_fingerprint", "dataset_fingerprint", "split_fingerprint",
                "class_mapping_fingerprint", "preprocessing_fingerprint"):
        metadata[key] = "a" * 64
    generation = resume_storage.commit_generation(tmp_path / "runs", source, metadata)
    with pytest.raises(ValueError, match="CHECKPOINT_CONFIG_FINGERPRINT_MISMATCH"):
        resume_storage.verify_exact_metadata(generation, expected={})


def test_exact_metadata_rejects_seed_mismatch(tmp_path):
    source = tmp_path / "model.keras"
    source.write_bytes(b"model")
    config = {"batch_size": 32}
    metadata = {"completed_epoch": 0, "model_architecture": "cnn", "optimizer_iterations": 1,
                "learning_rate": .001, "history": [], "seed": 42, "callback_state": {},
                "data_order_state": {}, "dropout_rng": {}, "training_config": config,
                "tensorflow_version": "2.21.0", "keras_version": "3.15.1"}
    for key in ("dataset_fingerprint", "split_fingerprint", "class_mapping_fingerprint", "preprocessing_fingerprint"):
        metadata[key] = "a" * 64
    metadata["config_fingerprint"] = resume_storage.fingerprint(config)
    generation = resume_storage.commit_generation(tmp_path / "runs", source, metadata)
    expected = {key: metadata[key] for key in ("config_fingerprint", "dataset_fingerprint", "split_fingerprint",
                "class_mapping_fingerprint", "preprocessing_fingerprint", "tensorflow_version", "keras_version", "model_architecture", "seed")}
    expected["seed"] = 43
    with pytest.raises(ValueError, match="CHECKPOINT_COMPATIBILITY_MISMATCH: seed"):
        resume_storage.verify_exact_metadata(generation, expected=expected)


def test_exact_metadata_accepts_consistent_identity(tmp_path):
    source = tmp_path / "model.keras"
    source.write_bytes(b"synthetic")
    config = {"preprocessing": "cnn_0_1", "input_shape": [224, 224, 3]}
    validation = {"dataset_fingerprint": "a" * 64, "manifest_hash": "b" * 64,
                  "class_names": ["a", "b"], "class_to_index": {"a": 0, "b": 1}}
    metadata = resume_storage.build_training_metadata(model_architecture="cnn", config=config,
        validation=validation, seed=42, tensorflow_version="2.21", keras_version="3.15")
    metadata.update(completed_epoch=1, optimizer_iterations=2, learning_rate=.001,
                    history=[{"epoch": 0}], callback_state={}, data_order_state={}, dropout_rng={})
    generation = resume_storage.commit_generation(tmp_path / "runs", source, metadata)
    expected = {key: metadata[key] for key in ("config_fingerprint", "dataset_fingerprint", "split_fingerprint",
                "class_mapping_fingerprint", "preprocessing_fingerprint", "tensorflow_version", "keras_version", "model_architecture", "seed")}
    assert resume_storage.verify_exact_metadata(generation, expected=expected)["completed_epoch"] == 1


def test_real_keras_model_and_optimizer_survive_generation(tmp_path):
    tf = pytest.importorskip("tensorflow")
    import numpy as np
    tf.keras.utils.set_random_seed(19)
    model = tf.keras.Sequential([tf.keras.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    model.train_on_batch(np.array([[1., 2.], [3., 4.]], dtype="float32"),
                         np.array([[1.], [0.]], dtype="float32"))
    source = tmp_path / "source.keras"
    model.save(source)
    generation = resume_storage.commit_generation(tmp_path / "generations", source, {"completed_epoch": 1})
    resume_storage.verify_generation(generation)
    restored = tf.keras.models.load_model(generation / "last.keras")
    assert int(restored.optimizer.iterations.numpy()) == int(model.optimizer.iterations.numpy())
    assert len(restored.optimizer.variables) == len(model.optimizer.variables)
    for left, right in zip(model.weights, restored.weights):
        np.testing.assert_array_equal(left.numpy(), right.numpy())
    for left, right in zip(model.optimizer.variables, restored.optimizer.variables):
        np.testing.assert_array_equal(left.numpy(), right.numpy())


def test_dropout_seed_state_restoration_preserves_next_output(tmp_path):
    tf = pytest.importorskip("tensorflow")
    import numpy as np
    from src.training.resume_callbacks import snapshot_dropout_rng, restore_dropout_rng
    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dropout(0.5, seed=7),
                                 tf.keras.layers.Dense(1)])
    inputs = tf.ones((2, 4))
    model(inputs, training=True)
    state = snapshot_dropout_rng(model)
    model.save(tmp_path / "model.keras")
    expected = model(inputs, training=True).numpy()
    restored = tf.keras.models.load_model(tmp_path / "model.keras")
    restore_dropout_rng(restored, state)
    np.testing.assert_array_equal(restored(inputs, training=True).numpy(), expected)
    with pytest.raises(ValueError, match="DROPOUT_RNG_STRUCTURE_MISMATCH"):
        restore_dropout_rng(restored, {})


def test_dropout_rng_restores_across_process_restart(tmp_path):
    pytest.importorskip("tensorflow")
    script = '''
import json, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from src.training.resume_callbacks import snapshot_dropout_rng, restore_dropout_rng
root, mode = Path(sys.argv[1]), sys.argv[2]
x = tf.ones((2, 4))
if mode == "write":
    tf.keras.utils.set_random_seed(42)
    m = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dropout(.5, seed=7), tf.keras.layers.Dense(1)], name="model")
    m(x, training=True)
    state = snapshot_dropout_rng(m)
    m.save(root / "model.keras")
    (root / "state.json").write_text(json.dumps(state))
    (root / "output.json").write_text(json.dumps(m(x, training=True).numpy().tolist()))
else:
    m = tf.keras.models.load_model(root / "model.keras")
    restore_dropout_rng(m, json.loads((root / "state.json").read_text()))
    np.testing.assert_array_equal(m(x, training=True).numpy(), json.loads((root / "output.json").read_text()))
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3")
    for action in ("write", "read"):
        subprocess.run([sys.executable, "-c", script, str(tmp_path), action], check=True,
                       env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("architecture", ["cnn", "mobilenetv2"])
def test_project_architecture_dropout_rng_roundtrip(tmp_path, architecture):
    tf = pytest.importorskip("tensorflow")
    import numpy as np
    from src.models.cnn import build_cnn
    from src.models.mobilenetv2 import build_mobilenetv2
    from src.training.resume_callbacks import snapshot_dropout_rng, restore_dropout_rng
    tf.keras.utils.set_random_seed(42)
    model = (build_cnn(3, input_shape=(32, 32, 3)) if architecture == "cnn" else
             build_mobilenetv2(3, input_shape=(32, 32, 3), weights=None))
    x = tf.ones((1, 32, 32, 3))
    model(x, training=True)
    state = snapshot_dropout_rng(model)
    assert state
    path = tmp_path / "model.keras"
    model.save(path)
    expected = model(x, training=True).numpy()
    restored = tf.keras.models.load_model(path)
    restore_dropout_rng(restored, state)
    np.testing.assert_allclose(restored(x, training=True).numpy(), expected, rtol=1e-6, atol=1e-7)


def test_cnn_train_step_after_reload_matches_uninterrupted(tmp_path):
    tf = pytest.importorskip("tensorflow")
    import numpy as np
    from src.models.cnn import build_cnn
    from src.training.resume_callbacks import snapshot_dropout_rng, restore_dropout_rng
    tf.keras.utils.set_random_seed(123)
    tf.config.experimental.enable_op_determinism()
    model = build_cnn(3, input_shape=(32, 32, 3))
    model.compile(optimizer=tf.keras.optimizers.Adam(.001), loss="categorical_crossentropy")
    x = np.ones((1, 32, 32, 3), dtype="float32")
    y = np.array([[1., 0., 0.]], dtype="float32")
    model.train_on_batch(x, y)
    state = snapshot_dropout_rng(model)
    model.save(tmp_path / "cnn.keras")
    model.train_on_batch(x, y)
    restored = tf.keras.models.load_model(tmp_path / "cnn.keras")
    restore_dropout_rng(restored, state)
    restored.train_on_batch(x, y)
    assert int(model.optimizer.iterations.numpy()) == int(restored.optimizer.iterations.numpy()) == 2
    for a, b in zip(model.weights, restored.weights, strict=True):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-5, atol=1e-6)


def test_mobilenet_train_step_after_reload_matches_uninterrupted(tmp_path):
    tf = pytest.importorskip("tensorflow")
    import numpy as np
    from src.models.mobilenetv2 import build_mobilenetv2
    from src.training.resume_callbacks import snapshot_dropout_rng, restore_dropout_rng
    tf.keras.utils.set_random_seed(123)
    tf.config.experimental.enable_op_determinism()
    model = build_mobilenetv2(3, input_shape=(32, 32, 3), weights=None, freeze_backbone=True)
    model.compile(optimizer=tf.keras.optimizers.Adam(.001), loss="categorical_crossentropy")
    x = np.ones((1, 32, 32, 3), dtype="float32")
    y = np.array([[1., 0., 0.]], dtype="float32")
    model.train_on_batch(x, y)
    state = snapshot_dropout_rng(model)
    model.save(tmp_path / "mobilenet.keras")
    model.train_on_batch(x, y)
    restored = tf.keras.models.load_model(tmp_path / "mobilenet.keras")
    restore_dropout_rng(restored, state)
    restored.train_on_batch(x, y)
    assert int(model.optimizer.iterations.numpy()) == int(restored.optimizer.iterations.numpy()) == 2
    for a, b in zip(model.weights, restored.weights, strict=True):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-5, atol=1e-6)


def test_commit_keras_model_saves_model_without_overwriting_existing(tmp_path):
    tf = pytest.importorskip("tensorflow")
    import numpy as np
    model = tf.keras.Sequential([tf.keras.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.train_on_batch(np.array([[1., 2.]], dtype="float32"), np.array([[1.]], dtype="float32"))
    root = tmp_path / "runs"
    first = resume_storage.commit_keras_model(root, model, {"completed_epoch": 0})
    second = resume_storage.commit_keras_model(root, model, {"completed_epoch": 0})
    assert first != second
    for generation in (first, second):
        assert resume_storage.verify_generation(generation)["completed_epoch"] == 0
        assert tf.keras.models.load_model(generation / "last.keras").output_shape == (None, 1)


def test_commit_keras_model_rejects_unbuilt_optimizer(tmp_path):
    tf = pytest.importorskip("tensorflow")
    model = tf.keras.Sequential([tf.keras.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    with pytest.raises(ValueError, match="CHECKPOINT_OPTIMIZER_NOT_READY"):
        resume_storage.commit_keras_model(tmp_path / "runs", model, {"completed_epoch": 0})


def test_keras_generation_restores_in_new_process(tmp_path):
    pytest.importorskip("tensorflow")
    script = '''
import json, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from src.training.resume_storage import commit_generation, verify_generation
root = Path(sys.argv[1])
if sys.argv[2] == "write":
    tf.keras.utils.set_random_seed(23)
    m = tf.keras.Sequential([tf.keras.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    m.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    m.train_on_batch(np.array([[1., 2.]], dtype="float32"), np.array([[1.]], dtype="float32"))
    m.save(root / "source.keras")
    g = commit_generation(root / "runs", root / "source.keras", {"completed_epoch": 1})
    (root / "generation.txt").write_text(str(g), encoding="utf-8")
    data = {"weights": [v.numpy().tolist() for v in m.weights],
            "optimizer": [v.numpy().tolist() for v in m.optimizer.variables]}
    (root / "expected.json").write_text(json.dumps(data), encoding="utf-8")
else:
    g = Path((root / "generation.txt").read_text(encoding="utf-8"))
    assert verify_generation(g)["completed_epoch"] == 1
    m = tf.keras.models.load_model(g / "last.keras")
    expected = json.loads((root / "expected.json").read_text(encoding="utf-8"))
    for actual, want in zip(m.weights, expected["weights"], strict=True):
        np.testing.assert_array_equal(actual.numpy(), want)
    for actual, want in zip(m.optimizer.variables, expected["optimizer"], strict=True):
        np.testing.assert_array_equal(actual.numpy(), want)
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3")
    for action in ("write", "read"):
        subprocess.run([sys.executable, "-c", script, str(tmp_path), action],
                       check=True, env=env, capture_output=True, text=True, timeout=60)


def test_synthetic_continuation_matches_uninterrupted_across_processes(tmp_path):
    pytest.importorskip("tensorflow")
    script = '''
import json, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from src.training.resume_storage import commit_generation, verify_generation
root, mode = Path(sys.argv[1]), sys.argv[2]
tf.keras.utils.set_random_seed(123)
tf.config.experimental.enable_op_determinism()
x = np.array([[1., 2.], [2., 1.]], dtype="float32")
y = np.array([[1.], [0.]], dtype="float32")
if mode == "resume":
    g = Path((root / "generation.txt").read_text(encoding="utf-8"))
    assert verify_generation(g)["completed_epoch"] == 2
    model = tf.keras.models.load_model(g / "last.keras")
    history = json.loads((root / "partial.json").read_text(encoding="utf-8"))
    start, end = 2, 4
else:
    model = tf.keras.Sequential([tf.keras.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    history, start, end = [], 0, (4 if mode == "full" else 2)
for epoch in range(start, end):
    model.reset_metrics()
    loss = model.train_on_batch(x, y)
    history.append(float(loss))
if mode == "partial":
    model.save(root / "partial.keras")
    g = commit_generation(root / "runs", root / "partial.keras", {"completed_epoch": 2})
    (root / "generation.txt").write_text(str(g), encoding="utf-8")
    (root / "partial.json").write_text(json.dumps(history), encoding="utf-8")
else:
    out = {"weights": [v.numpy().tolist() for v in model.weights],
           "optimizer": [v.numpy().tolist() for v in model.optimizer.variables],
           "history": history, "iterations": int(model.optimizer.iterations.numpy())}
    (root / (mode + ".json")).write_text(json.dumps(out), encoding="utf-8")
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3", TF_ENABLE_ONEDNN_OPTS="0")
    for action in ("full", "partial", "resume"):
        subprocess.run([sys.executable, "-c", script, str(tmp_path), action],
                       check=True, env=env, capture_output=True, text=True, timeout=60)
    import numpy as np
    full = json.loads((tmp_path / "full.json").read_text(encoding="utf-8"))
    resumed = json.loads((tmp_path / "resume.json").read_text(encoding="utf-8"))
    assert full["iterations"] == resumed["iterations"] == 4
    for key in ("weights", "optimizer", "history"):
        for a, b in zip(full[key], resumed[key], strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
