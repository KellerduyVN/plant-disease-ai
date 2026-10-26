import json
import threading
import time

import numpy as np

from src.inference.realtime import LatestFrameInferenceWorker
from src.inference.streamlit_demo import load_vietnamese_mapping


def _wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def test_worker_serializes_inference_and_keeps_only_latest_pending_frame():
    first_started = threading.Event()
    release_first = threading.Event()
    calls = []

    def infer(frame):
        value = int(frame[0, 0, 0])
        calls.append(value)
        if value == 1:
            first_started.set()
            assert release_first.wait(2.0)
        return {"status": "ok", "top_k": [{"label": str(value)}]}

    worker = LatestFrameInferenceWorker(infer, min_interval_seconds=0.01)
    try:
        worker.set_continuous(True)
        worker.offer_frame(np.full((2, 2, 3), 1, dtype=np.uint8))
        assert first_started.wait(1.0)
        worker.offer_frame(np.full((2, 2, 3), 2, dtype=np.uint8))
        worker.offer_frame(np.full((2, 2, 3), 3, dtype=np.uint8))
        release_first.set()
        assert _wait_until(lambda: len(calls) == 2)
        assert calls == [1, 3]
        snapshot = worker.snapshot()
        assert snapshot["replaced_frames"] >= 1
        assert snapshot["inferences"] == 2
        assert snapshot["latest_result"]["top_k"][0]["label"] == "3"
    finally:
        release_first.set()
        worker.close()


def test_manual_capture_queues_one_frame_without_continuous_mode():
    completed = threading.Event()
    calls = []

    def infer(frame):
        calls.append(int(frame[0, 0, 0]))
        completed.set()
        return {"status": "ok"}

    worker = LatestFrameInferenceWorker(infer, min_interval_seconds=0)
    try:
        assert worker.request_latest() is False
        worker.offer_frame(np.full((2, 2, 3), 8, dtype=np.uint8))
        assert worker.request_latest() is True
        assert completed.wait(1.0)
        assert calls == [8]
        assert worker.snapshot()["effective_fps"] == 0.0
    finally:
        worker.close()


def test_closed_worker_drops_frames_and_clears_preview():
    worker = LatestFrameInferenceWorker(lambda frame: {"status": "ok"})
    worker.offer_frame(np.zeros((2, 2, 3), dtype=np.uint8))
    worker.close()
    assert worker.stopped
    assert worker.offer_frame(np.ones((2, 2, 3), dtype=np.uint8)) is False
    assert worker.snapshot()["latest_frame"] is None


def test_vietnamese_mapping_requires_exact_complete_class_coverage(tmp_path):
    classes = ["leaf_a", "leaf_b"]
    path = tmp_path / "class_names_vi.json"
    path.write_text(json.dumps({"leaf_a": "Lá A", "leaf_b": "Lá B"}), encoding="utf-8")
    assert load_vietnamese_mapping(path, classes) == {"leaf_a": "Lá A", "leaf_b": "Lá B"}
    path.write_text(json.dumps({"leaf_a": "Lá A"}), encoding="utf-8")
    assert load_vietnamese_mapping(path, classes) is None
    path.write_text(json.dumps({"leaf_a": "Lá A", "leaf_b": " "}), encoding="utf-8")
    assert load_vietnamese_mapping(path, classes) is None
