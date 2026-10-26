"""Validate one completed Keras run and perform a real single-image inference smoke test."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inference.artifacts import validate_run_directory
from src.inference import predictor


def benchmark(run_dir, image_path, *, allow_preliminary=False, repeats=10, device="cpu"):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    artifact = validate_run_directory(run_dir, allow_preliminary=allow_preliminary)
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"INFERENCE_IMAGE_NOT_FOUND: {image_path}")
    with Image.open(image_path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    cold_started = time.perf_counter()
    first = predictor.predict(image, artifact["model_name"], top_k=3, model_dir=artifact["run_dir"])
    cold_latency = time.perf_counter() - cold_started
    if first["status"] != "ok":
        raise RuntimeError(f"INFERENCE_SMOKE_FAILED: {first['message']}")
    latencies = []
    result = first
    for _ in range(repeats):
        started = time.perf_counter()
        result = predictor.predict(image, artifact["model_name"], top_k=3, model_dir=artifact["run_dir"])
        latencies.append(time.perf_counter() - started)
        if result["status"] != "ok":
            raise RuntimeError(f"INFERENCE_BENCHMARK_FAILED: {result['message']}")
    median_seconds = statistics.median(latencies)
    model = predictor._load_model(artifact["model_path"], str(artifact["model_path"].resolve()))
    return {
        "status": "PASS",
        "model_name": artifact["model_name"],
        "run_dir": str(artifact["run_dir"]),
        "evaluation_scope": "train_validation_only" if artifact["preliminary"] else "completed_run",
        "class_count": len(artifact["metadata"]["class_names"]),
        "class_mapping_valid": True,
        "preprocessing": artifact["metadata"]["preprocessing"],
        "input_shape": artifact["metadata"]["input_shape"],
        "parameter_count": int(model.count_params()),
        "checkpoint_size_bytes": artifact["model_path"].stat().st_size,
        "image_size": list(image.size),
        "cold_start_plus_first_prediction_ms": cold_latency * 1000.0,
        "latency_median_ms": median_seconds * 1000.0,
        "latency_p95_ms": float(np.percentile(latencies, 95)) * 1000.0,
        "effective_fps": 1.0 / median_seconds if median_seconds else None,
        "top_3": result["top_k"],
        "device_requested": device,
        "warning": "Scores are uncalibrated; benchmark is one-image inference throughput, not video FPS.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "auto"), default="cpu")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--allow-preliminary", action="store_true",
                        help="Explicitly permit a completed REVIEW_REQUIRED train/validation experiment")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    try:
        result = benchmark(args.run_dir, args.image, allow_preliminary=args.allow_preliminary,
                           repeats=args.repeats, device=args.device)
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"status": "FAIL", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
