"""Pytest configuration and environment fixtures."""

# Pre-import TensorFlow on Windows before pandas/pyarrow to prevent DLL initialization collision
try:
    import tensorflow as tf
except Exception:
    pass
