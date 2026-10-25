# ML interface

## Inference contract

Call predict(image, model_name, top_k=3), where image is a PIL image, an image path, or an H×W×3 RGB NumPy array. model_name is cnn or mobilenetv2.

The function always returns a JSON-compatible object:

    {
      "status": "ok" | "error",
      "label": "class name" | null,
      "confidence": number | null,
      "top_k": [{"label": "class name", "confidence": number}],
      "model_name": "cnn",
      "message": "human-readable result"
    }

Errors have status=error, a null label/confidence, and an empty top_k. The function does not invent a prediction when model files, metadata, image, or TensorFlow are unavailable. Confidence is the model's output score; do not interpret it as calibrated confidence without calibration evaluation.

## Artifact layout and metadata

By default, the predictor loads:

    artifacts/models/<model_name>/<model_name>.keras
    artifacts/models/<model_name>/class_names.json

class_names.json must be a JSON object containing:

    {
      "class_names": ["class_a", "class_b"],
      "class_to_index": {"class_a": 0, "class_b": 1},
      "preprocessing": "cnn_0_1",
      "input_shape": [224, 224, 3],
      "model_version": "0.1.0",
      "dataset_version": "plantvillage-<identified-version>"
    }

class_names order must match the model output indices. class_to_index, when provided, must exactly match that order. Keep the same mapping for every split and use the stored metadata to decode inference output. model_dir can override the default artifact directory for tests or alternate storage.

Preprocessing must be cnn_0_1 for CNN (RGB float values in [0,1]) or mobilenetv2_minus1_1 for MobileNetV2 (RGB float values in [-1,1]). The model input shape must be 224×224×3. Outputs must be finite class probabilities in [0,1], with one value per class.

## Model design

CNN baseline: Conv2D(32)-BN-ReLU-MaxPool, Conv2D(64)-BN-ReLU-MaxPool, Conv2D(128)-BN-ReLU-MaxPool, GlobalAveragePooling, Dropout(0.3), Dense(num_classes, softmax).

MobileNetV2 transfer learning: include_top=False, freeze the backbone initially, then GlobalAveragePooling, Dropout, and Dense(num_classes, softmax). Fine-tuning belongs to the later training sprint. The predictor does not download weights; missing .keras files return an error result.

## Leakage-aware dataset handling

Class names are sorted from the valid dataset records and mapped once via label_mapping; do not derive separate mappings per split. Exact SHA-256 duplicates and average-hash near-duplicate groups are kept together during splits. Average hash is heuristic and may miss crops, rotations, strong lighting changes, or falsely group images with similar layouts. Without a leaf/source identifier, the pipeline cannot prove that two files depict the same leaf.
