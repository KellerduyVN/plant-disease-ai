"""Build a self-contained Kaggle notebook that only needs the Corn/Tomato image dataset."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "07_kaggle_tomato_corn_self_contained_training.ipynb"

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}

def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)}

def build():
    cells = [
        md("""# Plant Disease AI — Self-contained Corn/Tomato training

This notebook requires only the attached image dataset with Corn and Tomato folders.
It does not require the project ZIP/package dataset.

The run is an exploratory preliminary training run: CNN and MobileNetV2 are trained for five epochs and saved under /kaggle/working/tomato_corn_14.
"""),
        code("""from pathlib import Path
import json, os, random, time, zipfile
import numpy as np
import tensorflow as tf

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working/tomato_corn_14")
WORK.mkdir(parents=True, exist_ok=True)

candidates = []
for p in INPUT.rglob("tomato_corn"):
    if (p / "Corn").is_dir() and (p / "Tomato").is_dir():
        candidates.append(p.resolve())
if not candidates:
    for p in INPUT.rglob("Corn"):
        if p.is_dir() and (p.parent / "Tomato").is_dir():
            candidates.append(p.parent.resolve())
if not candidates:
    image_zips = [p for p in INPUT.rglob("tomato_corn.zip")]
    if len(image_zips) == 1:
        image_root = WORK / "image_data"
        image_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(image_zips[0]) as archive:
            archive.extractall(image_root)
        extracted = image_root / "tomato_corn"
        if (extracted / "Corn").is_dir() and (extracted / "Tomato").is_dir():
            candidates.append(extracted.resolve())
if len(set(candidates)) != 1:
    raise RuntimeError(
        "Không tìm thấy duy nhất dataset ảnh Corn/Tomato. "
        f"Đã thấy candidates={candidates}; mounts={[str(p) for p in INPUT.iterdir()]}"
    )
DATASET_ROOT = candidates[0]
print("Dataset root:", DATASET_ROOT)
print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))
if not tf.config.list_physical_devices("GPU"):
    raise RuntimeError("GPU chưa bật. Vào Notebook Settings > Accelerator > GPU rồi Restart session.")
"""),
        code("""# Discover the 14 class folders and count images.
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
class_dirs = sorted([p for crop in ("Corn", "Tomato")
                     for p in (DATASET_ROOT / crop).iterdir() if p.is_dir()])
class_names = [p.relative_to(DATASET_ROOT).as_posix() for p in class_dirs]
counts = {
    name: sum(1 for f in directory.rglob("*") if f.is_file() and f.suffix.lower() in VALID_EXT)
    for name, directory in zip(class_names, class_dirs)
}
print("Class count:", len(class_names))
print("Image count:", sum(counts.values()))
for name, count in counts.items():
    print(f"{name}: {count}")
if len(class_names) != 14:
    raise RuntimeError(f"Expected 14 classes, found {len(class_names)}")
"""),
        code("""IMG_SIZE = (224, 224)
BATCH_CNN = 32
BATCH_MOBILE = 16
VAL_SPLIT = 0.20
AUTOTUNE = tf.data.AUTOTUNE

# The dataset has two levels: crop/class/image. Build a recursive file list
# because image_dataset_from_directory expects classes at one directory level.
all_paths, all_labels = [], []
for label, directory in enumerate(class_dirs):
    paths = sorted([str(p) for p in directory.rglob("*")
                    if p.is_file() and p.suffix.lower() in VALID_EXT])
    cut = max(1, int(len(paths) * (1 - VAL_SPLIT)))
    all_paths.extend(paths[:cut])
    all_labels.extend([label] * cut)
    val_paths = paths[cut:]
    if "_validation_paths" not in globals():
        _validation_paths, _validation_labels = [], []
    _validation_paths.extend(val_paths)
    _validation_labels.extend([label] * len(val_paths))

def _load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    return image, label

def make_dataset(paths, labels, batch_size, shuffle):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        dataset = dataset.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    return dataset.map(_load_image, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)

train_cnn = make_dataset(all_paths, all_labels, BATCH_CNN, True)
val_cnn = make_dataset(_validation_paths, _validation_labels, BATCH_CNN, False)
print("Train images:", len(all_paths), "Validation images:", len(_validation_paths))
"""),
        code("""def build_cnn():
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Rescaling(1./255)(inputs)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="cnn_tomato_corn")

def build_mobilenet():
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    backbone = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_shape=(224, 224, 3))
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="mobilenetv2_tomato_corn")

def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

cnn = compile_model(build_cnn(), 1e-3)
mobilenet = compile_model(build_mobilenet(), 5e-4)
cnn.summary()
mobilenet.summary()
"""),
        code("""def train_and_save(model, name, dataset, validation):
    start = time.time()
    history = model.fit(dataset, validation_data=validation, epochs=5, verbose=1)
    (WORK / f"{name}_history.json").write_text(json.dumps({key: [float(value) for value in values] for key, values in history.history.items()}, indent=2), encoding="utf-8")
    model_path = WORK / f"{name}.keras"
    model.save(model_path)
    metrics = {
        "model": name,
        "class_names": class_names,
        "epochs": 5,
        "train_accuracy_last": float(history.history["accuracy"][-1]),
        "validation_accuracy_last": float(history.history["val_accuracy"][-1]),
        "validation_loss_last": float(history.history["val_loss"][-1]),
        "seconds": round(time.time() - start, 2),
        "scope": "preliminary_validation_only",
    }
    (WORK / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics

cnn_metrics = train_and_save(cnn, "cnn_tomato_corn_14", train_cnn, val_cnn)
"""),
        code("""# MobileNetV2 uses the same file lists with a smaller batch size.
train_mobile = make_dataset(all_paths, all_labels, BATCH_MOBILE, True)
val_mobile = make_dataset(_validation_paths, _validation_labels, BATCH_MOBILE, False)
mobile_metrics = train_and_save(mobilenet, "mobilenetv2_tomato_corn_14", train_mobile, val_mobile)
"""),
        code("""print("Finished. Download these files from /kaggle/working/tomato_corn_14:")
for p in sorted(WORK.iterdir()):
    print(p.name, p.stat().st_size, "bytes")
"""),
    ]
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUTPUT)
    print("cells=", len(cells))

if __name__ == "__main__":
    build()

