"""Stateless augmentation for prospective epoch-reproducible training."""
import tensorflow as tf
from src.training.resume_storage import deterministic_epoch_order, epoch_sample_seed


def augment_image(image, seed, preprocessing):
    if preprocessing not in {"cnn_0_1", "mobilenetv2_minus1_1"}:
        raise ValueError("PREPROCESSING_UNSUPPORTED")
    seeds = tf.random.experimental.stateless_split(tf.convert_to_tensor(seed, dtype=tf.int32), 3)
    image = tf.image.stateless_random_flip_left_right(image, seeds[0])
    image = tf.image.stateless_random_flip_up_down(image, seeds[1])
    image = tf.image.stateless_random_brightness(image, max_delta=0.08, seed=seeds[2])
    lower = 0.0 if preprocessing == "cnn_0_1" else -1.0
    return tf.clip_by_value(image, lower, 1.0)


def build_train_epoch(rows, *, epoch, seed, batch_size, class_count, input_shape, preprocessing):
    """Build one stateless train epoch from already validated manifest rows."""
    if preprocessing not in {"cnn_0_1", "mobilenetv2_minus1_1"}:
        raise ValueError("PREPROCESSING_UNSUPPORTED")
    if (not rows or type(batch_size) is not int or batch_size < 1 or type(class_count) is not int
            or class_count < 1 or len(input_shape) != 3 or input_shape[2] != 3):
        raise ValueError("EXACT_EPOCH_CONFIG_INVALID")
    if any(row.get("split") != "train" for row in rows):
        raise ValueError("EXACT_EPOCH_TRAIN_ONLY")
    if any(type(row.get("class_index")) is not int or not 0 <= row["class_index"] < class_count for row in rows):
        raise ValueError("EXACT_EPOCH_LABEL_INVALID")
    by_path = {row["path"]: row for row in rows}
    ordered = deterministic_epoch_order([row["path"] for row in rows], seed=seed, epoch=epoch)
    absolute = [str(by_path[path]["resolved_path"]) for path in ordered]
    labels = [int(by_path[path]["class_index"]) for path in ordered]
    seeds = [epoch_sample_seed(seed, epoch, path) for path in ordered]
    dataset = tf.data.Dataset.from_tensor_slices((absolute, labels, seeds))

    def decode(path, label, sample_seed):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, tuple(input_shape[:2]), antialias=True)
        image = tf.cast(image, tf.float32)
        image = image / 255.0 if preprocessing == "cnn_0_1" else image / 127.5 - 1.0
        return augment_image(image, sample_seed, preprocessing), tf.one_hot(label, class_count)

    return dataset.map(decode, num_parallel_calls=1, deterministic=True).batch(batch_size).prefetch(1)
