"""Callbacks for experimental exact-resume integration; not wired into training yet."""
import tensorflow as tf
from pathlib import Path

from src.training.resume_storage import (commit_keras_model, decode_callback_weights,
                                         encode_callback_weights, validate_history, verify_generation)


def _dropout_layers(model):
    found = {}
    def visit(layer, path):
        if isinstance(layer, tf.keras.layers.Dropout):
            found[path] = layer
        for child in getattr(layer, "layers", []):
            visit(child, path + "/" + child.name)
    visit(model, model.name)
    return found


def snapshot_dropout_rng(model):
    return {path: layer.seed_generator.state.numpy().tolist()
            for path, layer in _dropout_layers(model).items()}


def restore_dropout_rng(model, state):
    layers = _dropout_layers(model)
    if not isinstance(state, dict) or set(state) != set(layers):
        raise ValueError("DROPOUT_RNG_STRUCTURE_MISMATCH")
    for path, layer in layers.items():
        value = state[path]
        if not isinstance(value, list) or len(value) != 2 or any(type(v) is not int or v < 0 for v in value):
            raise ValueError("DROPOUT_RNG_STATE_INVALID")
        layer.seed_generator.state.assign(value)


class RestorableEarlyStopping(tf.keras.callbacks.EarlyStopping):
    """Restore state after Keras resets it at the beginning of fit()."""

    def __init__(self, *, resume_state=None, **kwargs):
        super().__init__(**kwargs)
        self._resume_state = resume_state
        self._configured_min_delta = float(self.min_delta)

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        if self._resume_state is not None:
            state = self._resume_state
            if state.get("config") != self._resume_config():
                raise ValueError("CALLBACK_CONFIG_MISMATCH")
            self.best = state["best"]
            self.wait = state["wait"]
            self.stopped_epoch = state["stopped_epoch"]
            self.best_epoch = state["best_epoch"]
            self.best_weights = (decode_callback_weights(state["best_weights"])
                                 if state["best_weights"] is not None else None)
            self._resume_state = None

    def _resume_config(self):
        return {"monitor": self.monitor, "mode": self.mode, "patience": self.patience,
                "min_delta": self._configured_min_delta, "baseline": self.baseline,
                "restore_best_weights": self.restore_best_weights,
                "start_from_epoch": self.start_from_epoch}

    def snapshot(self):
        return {"config": self._resume_config(), "best": None if self.best is None else float(self.best),
                "wait": int(self.wait), "stopped_epoch": int(self.stopped_epoch),
                "best_epoch": int(self.best_epoch),
                "best_weights": (encode_callback_weights(self.best_weights)
                                 if self.best_weights is not None else None)}


class LastGenerationCheckpoint(tf.keras.callbacks.Callback):
    """Experimental epoch-end generation; place after callbacks being captured."""

    def __init__(self, root, *, metadata, early_stopping, history=None):
        super().__init__()
        self.root = root
        self.metadata = dict(metadata)
        self.early_stopping = early_stopping
        self.history = list(history or [])
        self.last_generation = None

    def on_epoch_end(self, epoch, logs=None):
        record = {"epoch": int(epoch)}
        record.update({key: float(value) for key, value in (logs or {}).items()})
        candidate = self.history + [record]
        validate_history(candidate, completed_epoch=int(epoch) + 1)
        metadata = dict(self.metadata, completed_epoch=int(epoch) + 1, history=candidate,
                        callback_state={"early_stopping": self.early_stopping.snapshot()},
                        data_order_state={"algorithm": "sha256-epoch-path-v1", "next_epoch": int(epoch) + 1},
                        dropout_rng=snapshot_dropout_rng(self.model),
                        optimizer_iterations=int(self.model.optimizer.iterations.numpy()),
                        learning_rate=float(tf.keras.backend.get_value(self.model.optimizer.learning_rate)))
        generation = commit_keras_model(self.root, self.model, metadata)
        self.history = candidate
        self.last_generation = generation


def load_experimental_generation(generation, *, expected, early_stopping_config):
    """Restore experimental state; caller must separately prove data-order equivalence."""
    generation = Path(generation)
    metadata = verify_generation(generation, expected=expected)
    validate_history(metadata.get("history"), completed_epoch=metadata["completed_epoch"])
    if metadata.get("data_order_state") != {"algorithm": "sha256-epoch-path-v1", "next_epoch": metadata["completed_epoch"]}:
        raise ValueError("CHECKPOINT_DATA_ORDER_STATE_MISMATCH")
    model = tf.keras.models.load_model(str(generation / "last.keras"))
    if model.optimizer is None or int(model.optimizer.iterations.numpy()) != metadata.get("optimizer_iterations"):
        raise ValueError("CHECKPOINT_OPTIMIZER_ITERATIONS_MISMATCH")
    actual_lr = float(tf.keras.backend.get_value(model.optimizer.learning_rate))
    if actual_lr != metadata.get("learning_rate"):
        raise ValueError("CHECKPOINT_LEARNING_RATE_MISMATCH")
    restore_dropout_rng(model, metadata.get("dropout_rng"))
    state = metadata.get("callback_state", {}).get("early_stopping")
    if not isinstance(state, dict):
        raise ValueError("CHECKPOINT_CALLBACK_STATE_MISSING")
    callback = RestorableEarlyStopping(resume_state=state, **early_stopping_config)
    if state.get("config") != callback._resume_config():
        raise ValueError("CALLBACK_CONFIG_MISMATCH")
    return model, callback, metadata
