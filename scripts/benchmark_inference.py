"""Measure real Keras model CPU inference; does not train or fabricate metrics."""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from src.data.preprocessing import preprocess_image
from src.inference import predictor


def _memory_usage():
    """Return current and peak resident memory bytes using only stdlib APIs."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.kernel32.GetCurrentProcess.argtypes = []
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
                                                             ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                                                             wintypes.DWORD]
        ctypes.windll.psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        process = ctypes.windll.kernel32.GetCurrentProcess()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
            return {"current_rss_bytes": None, "peak_rss_bytes": None}
        return {"current_rss_bytes": int(counters.WorkingSetSize),
                "peak_rss_bytes": int(counters.PeakWorkingSetSize)}
    try:
        with open("/proc/self/status", encoding="ascii") as stream:
            values = {line.split(":", 1)[0]: line.split(":", 1)[1].strip()
                      for line in stream if ":" in line}
        current = int(values["VmRSS"].split()[0]) * 1024
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = int(peak if sys.platform == "darwin" else peak * 1024)
        return {"current_rss_bytes": current, "peak_rss_bytes": peak_bytes}
    except (OSError, KeyError, ValueError, ImportError):
        return {"current_rss_bytes": None, "peak_rss_bytes": None}


def _percentile(values, percentile):
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def run_benchmark(model_name, model_dir, image_path, *, warmup=3, iterations=30, expected_classes=38,
                  class_names_path=None):
    if model_name not in predictor.SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {model_name}")
    model_dir = Path(model_dir)
    model_path = model_dir / f"{model_name}.keras"
    metadata_path = model_dir / "class_names.json"
    if not model_path.is_file() or not metadata_path.is_file():
        return {"status": "PENDING", "reason": "Real model weights and class_names.json are required.",
                "weights_exist": model_path.is_file(), "metadata_exist": metadata_path.is_file()}
    if not Path(image_path).is_file():
        return {"status": "PENDING", "reason": "A real image file is required for inference measurement."}
    if warmup < 0 or iterations < 1:
        raise ValueError("warmup must be nonnegative and iterations must be positive")

    metadata = predictor._load_metadata(metadata_path)
    names = metadata["class_names"]
    mapping = metadata["class_to_index"]
    shared_path = Path(class_names_path) if class_names_path else ROOT / "datasets" / "splits" / "class_names.json"
    if not shared_path.is_file():
        return {"status": "PENDING", "reason": "Shared datasets/splits/class_names.json is required to verify label order."}
    try:
        shared_classes = json.loads(shared_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Shared class mapping is unreadable: {exc}") from exc
    if names != shared_classes.get("class_names") or mapping != shared_classes.get("class_to_index"):
        raise ValueError("Model metadata class mapping/order differs from shared class_names.json")
    expected_prep = "cnn_0_1" if model_name == "cnn" else "mobilenetv2_minus1_1"
    if len(names) != expected_classes:
        raise ValueError(f"Model metadata has {len(names)} classes; expected {expected_classes}.")
    if mapping != {name: i for i, name in enumerate(names)}:
        raise ValueError("class_to_index does not match class_names order")
    if metadata["preprocessing"] != expected_prep:
        raise ValueError(f"{model_name} requires preprocessing={expected_prep}")
    if metadata.get("model_name") not in (None, model_name):
        raise ValueError("Model metadata model_name does not match selected model")

    try:
        import tensorflow as tf
    except ImportError as exc:
        return {"status": "PENDING", "reason": f"TensorFlow is unavailable: {exc}"}
    if tf.config.list_physical_devices("GPU"):
        try:
            tf.config.set_visible_devices([], "GPU")
        except RuntimeError as exc:
            raise RuntimeError("TensorFlow initialized devices before CPU-only isolation; restart a clean process.") from exc

    memory_before = _memory_usage()
    load_started = time.perf_counter()
    model = tf.keras.models.load_model(model_path, compile=False)
    model_load_seconds = time.perf_counter() - load_started
    memory_after_load = _memory_usage()
    model_input_shape = getattr(model, "input_shape", None)
    if model_input_shape is not None and list(model_input_shape[-3:]) != [224, 224, 3]:
        raise ValueError("Model input shape must end in [224,224,3]")

    with Image.open(image_path) as source:
        rgb = predictor._to_rgb(source)
    tensor = preprocess_image(rgb, predictor.PREPROCESSING[metadata["preprocessing"]])[None, ...]
    if list(tensor.shape) != [1, 224, 224, 3]:
        raise ValueError(f"Preprocessed image has unexpected shape {tensor.shape}")
    with tf.device("/CPU:0"):
        output = None
        for _ in range(warmup):
            output = np.asarray(model.predict(tensor, verbose=0))
        latencies_ms = []
        for _ in range(iterations):
            started = time.perf_counter()
            output = np.asarray(model.predict(tensor, verbose=0))
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
    if output.ndim == 2 and output.shape[0] == 1:
        output = output[0]
    if output.ndim != 1 or output.shape[0] != expected_classes:
        raise ValueError(f"Model output does not contain exactly {expected_classes} class scores")
    if not np.isfinite(output).all() or np.any(output < 0) or np.any(output > 1):
        raise ValueError("Model output contains invalid non-probability scores")
    memory_after = _memory_usage()
    return {"status": "PASS", "benchmark": "real_model_cpu_inference", "model_name": model_name,
            "weights": str(model_path.resolve()), "image": str(Path(image_path).resolve()),
            "device": "/CPU:0", "input_shape": [1, 224, 224, 3], "class_count": len(names),
            "preprocessing": metadata["preprocessing"], "model_load_seconds": model_load_seconds,
            "prediction": {"label": names[int(np.argmax(output))], "score": float(np.max(output))},
            "warmup_iterations": warmup, "measurement_iterations": iterations,
            "latency_ms": {"mean": statistics.fmean(latencies_ms), "median": statistics.median(latencies_ms),
                           "p95": _percentile(latencies_ms, 0.95), "single_image_last": latencies_ms[-1]},
            "memory": {"before_model_load": memory_before, "after_model_load": memory_after_load,
                       "after_inference": memory_after}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("cnn", "mobilenetv2"))
    parser.add_argument("--model-dir", required=True, help="Directory containing <model>.keras and class_names.json")
    parser.add_argument("--image", required=True, help="A real local image for inference timing")
    parser.add_argument("--class-names", default="datasets/splits/class_names.json",
                        help="Canonical shared class order to compare with model metadata")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--expected-classes", type=int, default=38)
    args = parser.parse_args(argv)
    try:
        result = run_benchmark(args.model, args.model_dir, args.image, warmup=args.warmup,
                               iterations=args.iterations, expected_classes=args.expected_classes,
                               class_names_path=args.class_names)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] == "PASS" else 2
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
