"""Bounded latest-frame worker for real-time camera inference."""
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np


class LatestFrameInferenceWorker:
    """Run one inference at a time and keep at most the newest waiting frame."""

    def __init__(self, infer, *, min_interval_seconds=0.4, fps_window_seconds=5.0):
        if min_interval_seconds < 0 or fps_window_seconds <= 0:
            raise ValueError("Invalid frame worker timing configuration")
        self._infer = infer
        self._min_interval = float(min_interval_seconds)
        self._fps_window = float(fps_window_seconds)
        self._condition = threading.Condition()
        self._continuous = False
        self._stopped = False
        self._pending = None
        self._latest_frame = None
        self._latest_result = None
        self._busy = False
        self._last_started = 0.0
        self._last_latency = None
        self._completed_at = None
        self._completed_times = deque()
        self._inferences = 0
        self._replaced_frames = 0
        self._errors = 0
        self._thread = threading.Thread(target=self._run, name="plant-ai-camera-inference", daemon=True)
        self._thread.start()

    @property
    def stopped(self):
        with self._condition:
            return self._stopped

    def set_continuous(self, enabled: bool):
        with self._condition:
            if self._stopped:
                return
            self._continuous = bool(enabled)
            if not self._continuous and self._pending is not None and not self._pending[1]:
                self._pending = None
            self._condition.notify_all()

    def offer_frame(self, frame):
        """Keep a private latest preview frame; enqueue only when continuous mode is on."""
        array = np.asarray(frame)
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError("Camera frame must have HxWx3 RGB shape")
        snapshot = np.ascontiguousarray(array).copy()
        with self._condition:
            if self._stopped:
                return False
            self._latest_frame = snapshot
            if self._continuous:
                self._queue_locked(snapshot, force=False)
            return True

    def request_latest(self):
        """Queue one manual snapshot asynchronously, even if continuous mode is off."""
        with self._condition:
            if self._stopped or self._latest_frame is None:
                return False
            self._queue_locked(self._latest_frame, force=True)
            return True

    def _queue_locked(self, frame, *, force):
        if self._pending is not None:
            self._replaced_frames += 1
        self._pending = (frame.copy(), bool(force))
        self._condition.notify_all()

    def _run(self):
        while True:
            with self._condition:
                while not self._stopped and self._pending is None:
                    self._condition.wait()
                if self._stopped:
                    return
                frame, force = self._pending
                remaining = self._min_interval - (time.monotonic() - self._last_started)
                if remaining > 0:
                    self._condition.wait(timeout=remaining)
                    continue  # Re-read the pending slot; newer frames replace stale ones.
                self._pending = None
                if not force and not self._continuous:
                    continue
                self._busy = True
                self._last_started = time.monotonic()

            started = time.perf_counter()
            try:
                result = self._infer(frame)
            except Exception as exc:  # Keep worker alive and surface the failure to UI.
                result = {"status": "error", "message": f"Inference failed: {exc}"}
            latency = time.perf_counter() - started

            with self._condition:
                self._latest_result = result
                self._last_latency = latency
                self._completed_at = time.monotonic()
                self._completed_times.append(self._completed_at)
                self._inferences += 1
                self._errors += int(result.get("status") != "ok")
                cutoff = self._completed_at - self._fps_window
                while self._completed_times and self._completed_times[0] < cutoff:
                    self._completed_times.popleft()
                self._busy = False
                self._condition.notify_all()

    def snapshot(self):
        with self._condition:
            now = time.monotonic()
            times = list(self._completed_times)
            elapsed = max(0.0, now - times[0]) if len(times) > 1 else 0.0
            fps = (len(times) - 1) / elapsed if elapsed > 0 else 0.0
            return {
                "latest_frame": None if self._latest_frame is None else self._latest_frame.copy(),
                "latest_result": self._latest_result,
                "busy": self._busy,
                "last_latency_ms": None if self._last_latency is None else self._last_latency * 1000.0,
                "effective_fps": fps,
                "inferences": self._inferences,
                "replaced_frames": self._replaced_frames,
                "errors": self._errors,
            }

    def close(self, timeout=1.0):
        with self._condition:
            if self._stopped:
                return
            self._stopped = True
            self._pending = None
            self._latest_frame = None
            self._condition.notify_all()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=max(0.0, timeout))
